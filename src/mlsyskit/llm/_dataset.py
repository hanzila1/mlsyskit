"""
mlsyskit.llm._dataset
~~~~~~~~~~~~~~~~~~~~~~
Dataset manager for LLM evaluation.

The core problem this solves: you change a prompt and have no idea
whether it got better or worse. This module gives you a versioned
collection of real examples from your use case, a one-command run
against any prompt + model, and a scored results table that makes
improvement or regression immediately visible.

Usage
-----
    from mlsyskit.llm import Dataset, Tracker

    tracker = Tracker()

    ds = Dataset.create("support_evals", tracker=tracker)
    ds.add("How do I reset my password?",
           expected="Must mention email link and 15-minute expiry")
    ds.add("I was charged twice",
           expected="Must acknowledge, apologize, explain refund process")

    def my_model(prompt: str) -> str:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

    results = ds.run(
        prompt_template="You are a support agent. Help with: {input}",
        model_fn=my_model,
        evaluator="contains",
        name="support_v3",
    )

    print(results.summary())
    results.export("results.html")

    # After changing the prompt:
    results_v2 = ds.run(prompt_template_v2, my_model, evaluator="contains",
                        name="support_v4")
    comparison = Dataset.compare(results, results_v2)
    print(comparison.summary())
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from mlsyskit.llm._dataset_store import DatasetStore
from mlsyskit.llm._evaluators import EvalScore, score as eval_score


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ExampleResult:
    """
    Score for a single example in a dataset run.

    Attributes
    ----------
    example_id  : UUID of the example
    input       : the input text sent to the model
    expected    : the expected output or rubric criteria
    response    : the model's actual response
    passed      : True if the example passed evaluation
    score       : 0.0 to 1.0
    reasoning   : why it passed or failed
    cost_usd    : cost of this single call (None if unknown)
    latency_ms  : round-trip latency in milliseconds
    tags        : tags attached to this example
    error       : error message if the model call failed
    """
    example_id: str
    input: str
    expected: str
    response: Optional[str]
    passed: bool
    score: float
    reasoning: str
    cost_usd: Optional[float]
    latency_ms: Optional[float]
    tags: list[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class EvalResult:
    """
    Complete results from one dataset run.

    Attributes
    ----------
    run_id          : UUID of this run
    name            : human-readable name for this run
    dataset_name    : name of the dataset that was run
    prompt_template : the prompt template used
    evaluator       : evaluator name used
    model           : model name (if provided)
    results         : list of ExampleResult — one per example
    started_at      : ISO timestamp
    completed_at    : ISO timestamp
    """
    run_id: str
    name: str
    dataset_name: str
    prompt_template: str
    evaluator: str
    model: Optional[str]
    results: list[ExampleResult]
    started_at: str
    completed_at: str

    # ------------------------------------------------------------------
    # Core statistics
    # ------------------------------------------------------------------

    @property
    def pass_rate(self) -> float:
        """Fraction of examples that passed (0.0 to 1.0)."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def avg_cost_usd(self) -> Optional[float]:
        costs = [r.cost_usd for r in self.results if r.cost_usd is not None]
        return sum(costs) / len(costs) if costs else None

    @property
    def total_cost_usd(self) -> Optional[float]:
        costs = [r.cost_usd for r in self.results if r.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def avg_latency_ms(self) -> Optional[float]:
        latencies = [r.latency_ms for r in self.results if r.latency_ms is not None]
        return sum(latencies) / len(latencies) if latencies else None

    @property
    def avg_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def failures(self) -> list[ExampleResult]:
        """Return only the examples that failed."""
        return [r for r in self.results if not r.passed]

    def passes(self) -> list[ExampleResult]:
        """Return only the examples that passed."""
        return [r for r in self.results if r.passed]

    def errors(self) -> list[ExampleResult]:
        """Return examples where the model call itself errored."""
        return [r for r in self.results if r.error is not None]

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def table(self) -> pd.DataFrame:
        """
        Full results as a pandas DataFrame.

        Columns: input, expected, response, passed, score, reasoning,
                 cost_usd, latency_ms, tags, error.
        """
        return pd.DataFrame([
            {
                "input":       r.input,
                "expected":    r.expected,
                "response":    r.response,
                "passed":      r.passed,
                "score":       r.score,
                "reasoning":   r.reasoning,
                "cost_usd":    r.cost_usd,
                "latency_ms":  r.latency_ms,
                "tags":        ", ".join(r.tags),
                "error":       r.error,
            }
            for r in self.results
        ])

    def summary(self) -> str:
        """Human-readable summary of this run."""
        lines = [
            f"Run: '{self.name}'  |  Dataset: '{self.dataset_name}'",
            f"Evaluator: {self.evaluator}  |  Model: {self.model or 'not recorded'}",
            f"",
            f"  Pass rate:     {self.pass_rate:.1%}  "
            f"({self.n_passed}/{len(self.results)} examples)",
            f"  Avg score:     {self.avg_score:.3f}",
        ]
        if self.avg_cost_usd is not None:
            lines.append(
                f"  Avg cost:      ${self.avg_cost_usd:.5f} per call"
                f"  (total: ${self.total_cost_usd:.5f})"
            )
        if self.avg_latency_ms is not None:
            lines.append(f"  Avg latency:   {self.avg_latency_ms:.0f}ms")
        if self.failures():
            lines.append(f"")
            lines.append(f"  Failed examples ({self.n_failed}):")
            for r in self.failures()[:5]:
                preview = r.input[:60] + ("..." if len(r.input) > 60 else "")
                lines.append(f"    ✗ '{preview}'")
                lines.append(f"      → {r.reasoning}")
            if self.n_failed > 5:
                lines.append(f"    ... and {self.n_failed - 5} more")
        return "\n".join(lines)

    def assert_pass_rate(self, min_rate: float = 0.80) -> None:
        """
        Raise AssertionError if pass rate is below the threshold.

        Use in CI pipelines to fail the build if prompt quality drops.

        Parameters
        ----------
        min_rate : minimum acceptable pass rate (default: 0.80 = 80%)

        Examples
        --------
        ::

            # In your CI script:
            results = ds.run(prompt, model_fn, evaluator="contains")
            results.assert_pass_rate(min_rate=0.85)
            # Exits with code 1 if pass rate < 85%
        """
        if self.pass_rate < min_rate:
            raise AssertionError(
                f"Pass rate {self.pass_rate:.1%} is below minimum "
                f"{min_rate:.1%}. "
                f"Run '{self.name}' failed {self.n_failed}/{len(self.results)} "
                f"examples.\n"
                f"First failure: {self.failures()[0].reasoning if self.failures() else 'N/A'}"
            )

    def export(self, output: str | Path = "eval_results.html") -> Path:
        """
        Export results to a self-contained HTML report.

        Parameters
        ----------
        output : path to write the HTML file

        Returns
        -------
        Path to the written file.
        """
        from mlsyskit.llm._dataset_report import generate_eval_report
        out = Path(output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        generate_eval_report(result=self, output_path=out)
        return out

    def __repr__(self) -> str:
        return (
            f"EvalResult(name='{self.name}', "
            f"pass_rate={self.pass_rate:.1%}, "
            f"n={len(self.results)})"
        )


@dataclass
class ComparisonResult:
    """
    Side-by-side comparison of two EvalResult runs.

    Tells you exactly what improved and what regressed when
    you change a prompt or switch models.

    Attributes
    ----------
    baseline : the first (older) EvalResult
    candidate : the second (newer) EvalResult
    """
    baseline: EvalResult
    candidate: EvalResult

    def improvements(self) -> list[dict[str, Any]]:
        """Examples that FAILED in baseline but PASS in candidate."""
        baseline_failures = {r.input for r in self.baseline.failures()}
        return [
            {"input": r.input, "expected": r.expected,
             "response": r.response, "reasoning": r.reasoning}
            for r in self.candidate.passes()
            if r.input in baseline_failures
        ]

    def regressions(self) -> list[dict[str, Any]]:
        """Examples that PASSED in baseline but FAIL in candidate."""
        baseline_passes = {r.input for r in self.baseline.passes()}
        return [
            {"input": r.input, "expected": r.expected,
             "response": r.response, "reasoning": r.reasoning}
            for r in self.candidate.failures()
            if r.input in baseline_passes
        ]

    def unchanged_passes(self) -> int:
        """Examples that passed in both runs."""
        bp = {r.input for r in self.baseline.passes()}
        cp = {r.input for r in self.candidate.passes()}
        return len(bp & cp)

    def unchanged_failures(self) -> int:
        """Examples that failed in both runs."""
        bf = {r.input for r in self.baseline.failures()}
        cf = {r.input for r in self.candidate.failures()}
        return len(bf & cf)

    def pass_rate_delta(self) -> float:
        """Change in pass rate: positive means improvement."""
        return self.candidate.pass_rate - self.baseline.pass_rate

    def cost_delta(self) -> Optional[float]:
        """Change in avg cost per call: negative means cheaper."""
        if self.baseline.avg_cost_usd is None or self.candidate.avg_cost_usd is None:
            return None
        return self.candidate.avg_cost_usd - self.baseline.avg_cost_usd

    def latency_delta(self) -> Optional[float]:
        """Change in avg latency ms: negative means faster."""
        if self.baseline.avg_latency_ms is None or self.candidate.avg_latency_ms is None:
            return None
        return self.candidate.avg_latency_ms - self.baseline.avg_latency_ms

    def summary(self) -> str:
        """Human-readable comparison summary."""
        delta = self.pass_rate_delta()
        direction = "▲" if delta > 0 else ("▼" if delta < 0 else "─")
        lines = [
            f"Comparison: '{self.baseline.name}' → '{self.candidate.name}'",
            f"",
            f"  Pass rate:    {self.baseline.pass_rate:.1%} → "
            f"{self.candidate.pass_rate:.1%}  "
            f"{direction} {abs(delta):.1%}",
        ]
        cd = self.cost_delta()
        if cd is not None:
            cost_dir = "▲ more expensive" if cd > 0 else "▼ cheaper"
            lines.append(
                f"  Avg cost:     ${self.baseline.avg_cost_usd:.5f} → "
                f"${self.candidate.avg_cost_usd:.5f}  ({cost_dir})"
            )
        ld = self.latency_delta()
        if ld is not None:
            lat_dir = "▲ slower" if ld > 0 else "▼ faster"
            lines.append(
                f"  Avg latency:  {self.baseline.avg_latency_ms:.0f}ms → "
                f"{self.candidate.avg_latency_ms:.0f}ms  ({lat_dir})"
            )
        lines += [
            f"",
            f"  Improvements: {len(self.improvements())} "
            f"(failed → passed)",
            f"  Regressions:  {len(self.regressions())} "
            f"(passed → failed)",
            f"  Unchanged ✓:  {self.unchanged_passes()}",
            f"  Unchanged ✗:  {self.unchanged_failures()}",
        ]
        if self.regressions():
            lines.append(f"")
            lines.append(f"  Regressions (first 3):")
            for r in self.regressions()[:3]:
                preview = r["input"][:60] + ("..." if len(r["input"]) > 60 else "")
                lines.append(f"    ✗ '{preview}'")
        return "\n".join(lines)

    def export(self, output: str | Path = "comparison.html") -> Path:
        """Export comparison to a self-contained HTML report."""
        from mlsyskit.llm._dataset_report import generate_comparison_report
        out = Path(output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        generate_comparison_report(comparison=self, output_path=out)
        return out

    def __repr__(self) -> str:
        delta = self.pass_rate_delta()
        sign = "+" if delta >= 0 else ""
        return (
            f"ComparisonResult("
            f"baseline='{self.baseline.name}', "
            f"candidate='{self.candidate.name}', "
            f"delta={sign}{delta:.1%})"
        )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Dataset:
    """
    A versioned collection of (input, expected) eval examples.

    Build it once from real production data or designed test cases.
    Run it against any prompt + model with one call.
    Compare runs to measure improvement or catch regressions.

    Parameters
    ----------
    dataset_id : UUID for this dataset
    name       : human-readable name
    store      : DatasetStore instance
    tracker    : optional Tracker — if provided, every run is logged
                 automatically as an LLM experiment

    Notes
    -----
    Create via Dataset.create() or Dataset.load() — do not instantiate directly.
    """

    def __init__(
        self,
        dataset_id: str,
        name: str,
        store: DatasetStore,
        tracker=None,
    ) -> None:
        self._id = dataset_id
        self._name = name
        self._store = store
        self._tracker = tracker

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        name: str,
        description: Optional[str] = None,
        db_path: str | Path = "mlsyskit.db",
        tracker=None,
    ) -> "Dataset":
        """
        Create a new empty dataset.

        Parameters
        ----------
        name        : unique name for this dataset
        description : optional description of what this dataset tests
        db_path     : path to the SQLite file (same as your Tracker's db_path)
        tracker     : optional Tracker instance — if provided, all runs are
                      automatically logged as experiments in the tracker

        Examples
        --------
        ::

            # Standalone — no tracker
            ds = Dataset.create("support_evals")

            # With tracker integration
            tracker = Tracker()
            ds = Dataset.create("support_evals", tracker=tracker,
                                db_path=tracker.db_path)
        """
        store = DatasetStore(db_path)
        dataset_id = str(uuid.uuid4())
        store.create_dataset(dataset_id, name, description, _utcnow())
        return cls(dataset_id, name, store, tracker)

    @classmethod
    def load(
        cls,
        name: str,
        db_path: str | Path = "mlsyskit.db",
        tracker=None,
    ) -> "Dataset":
        """
        Load an existing dataset by name.

        Parameters
        ----------
        name    : the name used when Dataset.create() was called
        db_path : path to the SQLite file

        Raises
        ------
        KeyError : if no dataset with this name exists
        """
        store = DatasetStore(db_path)
        data = store.get_dataset(name)
        if data is None:
            raise KeyError(
                f"No dataset named '{name}' found in {db_path}. "
                f"Create it with Dataset.create('{name}')."
            )
        return cls(data["id"], data["name"], store, tracker)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        input_col: str = "input",
        expected_col: str = "expected",
        name: Optional[str] = None,
        description: Optional[str] = None,
        db_path: str | Path = "mlsyskit.db",
        tracker=None,
        tags_col: Optional[str] = None,
    ) -> "Dataset":
        """
        Create a dataset from a CSV file.

        Parameters
        ----------
        path         : path to the CSV file
        input_col    : column name for the input text (default: "input")
        expected_col : column name for expected output (default: "expected")
        name         : dataset name — defaults to the filename without extension
        tags_col     : optional column containing comma-separated tags

        Examples
        --------
        ::

            ds = Dataset.from_csv(
                "support_tickets.csv",
                input_col="user_message",
                expected_col="ideal_response",
                name="support_evals_q1",
            )
        """
        p = Path(path)
        dataset_name = name or p.stem
        ds = cls.create(dataset_name, description=description,
                        db_path=db_path, tracker=tracker)
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if input_col not in row or expected_col not in row:
                    raise ValueError(
                        f"CSV must have columns '{input_col}' and '{expected_col}'. "
                        f"Found: {list(row.keys())}"
                    )
                tags = None
                if tags_col and tags_col in row:
                    tags = [t.strip() for t in row[tags_col].split(",") if t.strip()]
                ds.add(input_text=row[input_col], expected=row[expected_col], tags=tags)
        return ds

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        name: Optional[str] = None,
        description: Optional[str] = None,
        db_path: str | Path = "mlsyskit.db",
        tracker=None,
    ) -> "Dataset":
        """
        Create a dataset from a JSON file.

        Expected format: list of objects with "input" and "expected" keys.
        Optional: "tags" key with a list of strings.

        Examples
        --------
        ::

            # JSON format:
            # [{"input": "...", "expected": "...", "tags": ["easy"]}, ...]

            ds = Dataset.from_json("eval_cases.json", name="my_evals")
        """
        p = Path(path)
        dataset_name = name or p.stem
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON file must contain a list of objects.")
        ds = cls.create(dataset_name, description=description,
                        db_path=db_path, tracker=tracker)
        for item in data:
            if "input" not in item or "expected" not in item:
                raise ValueError(
                    "Each JSON object must have 'input' and 'expected' keys."
                )
            ds.add(
                input_text=item["input"],
                expected=item["expected"],
                tags=item.get("tags"),
            )
        return ds

    # ------------------------------------------------------------------
    # Adding examples
    # ------------------------------------------------------------------

    def add(
        self,
        input_text: str,
        expected: str,
        tags: Optional[list[str]] = None,
    ) -> str:
        """
        Add one example to this dataset.

        Parameters
        ----------
        input_text : the input that will be passed to the model
                     (via the prompt template's {input} variable)
        expected   : the expected output or evaluation criteria.
                     For "exact" evaluator: the exact string the model should return.
                     For "contains" evaluator: key phrases the response must include.
                     For "rubric" evaluator: a plain-English quality rubric.
        tags       : optional list of labels for filtering

        Returns
        -------
        str : the example's UUID

        Examples
        --------
        ::

            # For exact match (classification)
            ds.add("The food was amazing!", expected="positive")

            # For contains check (support response)
            ds.add("How do I cancel my subscription?",
                   expected="cancel, settings, billing",
                   tags=["billing", "cancellation"])

            # For rubric evaluation
            ds.add("Summarise the Q3 earnings report",
                   expected="Is it under 100 words and covers revenue and profit?")
        """
        if not input_text or not input_text.strip():
            raise ValueError("input_text cannot be empty.")
        if not expected or not expected.strip():
            raise ValueError("expected cannot be empty.")

        example_id = str(uuid.uuid4())
        self._store.add_example(
            example_id=example_id,
            dataset_id=self._id,
            input_text=input_text.strip(),
            expected=expected.strip(),
            tags=tags,
            created_at=_utcnow(),
        )
        return example_id

    def remove(self, example_id: str) -> None:
        """Remove an example by its UUID."""
        self._store.delete_example(example_id)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def run(
        self,
        prompt_template: str,
        model_fn: Callable[[str], str],
        evaluator: str = "contains",
        name: Optional[str] = None,
        model: Optional[str] = None,
        tags: Optional[list[str]] = None,
        judge_fn: Optional[Callable[[str], str]] = None,
        must_contain: Optional[list[str]] = None,
        pattern: Optional[str] = None,
        rubric: Optional[str] = None,
        stop_on_error: bool = False,
    ) -> EvalResult:
        """
        Run this dataset against a prompt template and model function.

        Parameters
        ----------
        prompt_template : prompt with an ``{input}`` placeholder.
                          Example: ``"Classify as positive/negative: {input}"``
        model_fn        : callable that takes a rendered prompt string and
                          returns the model's response string. This is your
                          own LLM client — mlsyskit never touches your API key.
        evaluator       : one of ``"exact"``, ``"contains"``, ``"regex"``,
                          ``"rubric"`` — or a custom registered evaluator name
        name            : name for this run — auto-generated if omitted
        model           : model name for display/tracking (e.g. ``"gpt-4o-mini"``)
        tags            : filter — only run examples with these tags
        judge_fn        : required for ``evaluator="rubric"`` — your LLM client
        must_contain    : for ``evaluator="contains"`` — list of required strings
        pattern         : for ``evaluator="regex"`` — the regex pattern
        rubric          : for ``evaluator="rubric"`` — plain-English criteria
                          (overrides the example's expected field as the rubric)
        stop_on_error   : if True, raise on first model call error (default: False)

        Returns
        -------
        EvalResult

        Examples
        --------
        ::

            # Exact match — classification
            results = ds.run(
                "Classify sentiment as positive/negative/neutral: {input}",
                model_fn=my_llm,
                evaluator="exact",
                name="sentiment_v2",
            )

            # Contains check — support responses
            results = ds.run(
                "You are a support agent. Answer: {input}",
                model_fn=my_llm,
                evaluator="contains",
                name="support_v3",
            )

            # Rubric — open-ended quality
            results = ds.run(
                "Summarise this article in 2 sentences: {input}",
                model_fn=my_llm,
                evaluator="rubric",
                rubric="Is it under 60 words and covers the main finding?",
                judge_fn=my_llm,
                name="summarise_v4",
            )
        """
        if "{input}" not in prompt_template:
            raise ValueError(
                "prompt_template must contain an {input} placeholder. "
                "Example: 'Classify this text: {input}'"
            )

        examples = self._store.get_examples(self._id, tags=tags)
        if not examples:
            raise ValueError(
                f"Dataset '{self._name}' has no examples"
                + (f" matching tags {tags}" if tags else "")
                + ". Add examples with ds.add() before running."
            )

        run_id = str(uuid.uuid4())
        run_name = name or f"{self._name}_run_{run_id[:8]}"
        started_at = _utcnow()

        self._store.create_run(
            run_id=run_id,
            dataset_id=self._id,
            name=run_name,
            prompt_template=prompt_template,
            evaluator=evaluator,
            model=model,
            started_at=started_at,
            n_examples=len(examples),
        )

        example_results: list[ExampleResult] = []
        eval_kwargs: dict[str, Any] = {}
        if must_contain:
            eval_kwargs["must_contain"] = must_contain
        if pattern:
            eval_kwargs["pattern"] = pattern
        if judge_fn:
            eval_kwargs["judge_fn"] = judge_fn

        for ex in examples:
            rendered = prompt_template.replace("{input}", ex["input"])
            t0 = time.perf_counter()
            response_text = None
            error_msg = None
            cost = None
            eval_result_score: Optional[EvalScore] = None

            try:
                response_text = model_fn(rendered)
                latency_ms = (time.perf_counter() - t0) * 1000

                # Use rubric kwarg as expected if provided
                effective_expected = rubric if rubric else ex["expected"]

                eval_result_score = eval_score(
                    evaluator_name=evaluator,
                    response=response_text,
                    expected=effective_expected,
                    input_text=ex["input"],
                    **eval_kwargs,
                )

            except Exception as e:
                latency_ms = (time.perf_counter() - t0) * 1000
                error_msg = str(e)
                if stop_on_error:
                    raise
                eval_result_score = EvalScore(
                    passed=False,
                    score=0.0,
                    reasoning=f"Model call failed: {error_msg}",
                    evaluator=evaluator,
                )

            result_id = str(uuid.uuid4())
            self._store.add_result(
                result_id=result_id,
                run_id=run_id,
                example_id=ex["id"],
                response=response_text,
                passed=eval_result_score.passed,
                score=eval_result_score.score,
                reasoning=eval_result_score.reasoning,
                cost_usd=cost,
                latency_ms=latency_ms,
                error=error_msg,
            )

            example_results.append(ExampleResult(
                example_id=ex["id"],
                input=ex["input"],
                expected=ex["expected"],
                response=response_text,
                passed=eval_result_score.passed,
                score=eval_result_score.score,
                reasoning=eval_result_score.reasoning,
                cost_usd=cost,
                latency_ms=latency_ms,
                tags=ex.get("tags") or [],
                error=error_msg,
            ))

        completed_at = _utcnow()
        n_passed = sum(1 for r in example_results if r.passed)
        pass_rate = n_passed / len(example_results) if example_results else 0.0
        costs = [r.cost_usd for r in example_results if r.cost_usd is not None]
        latencies = [r.latency_ms for r in example_results if r.latency_ms is not None]
        avg_cost = sum(costs) / len(costs) if costs else None
        avg_latency = sum(latencies) / len(latencies) if latencies else None

        # Log to Phase 1 tracker if provided
        tracker_exp_id = None
        if self._tracker is not None:
            tracker_exp_id = self._tracker.log(
                name=run_name,
                prompt=prompt_template,
                response=f"Dataset run: {n_passed}/{len(example_results)} passed ({pass_rate:.1%})",
                model=model or "unknown",
                tags=["dataset-run", self._name, evaluator],
            )

        self._store.finish_run(
            run_id=run_id,
            completed_at=completed_at,
            n_passed=n_passed,
            pass_rate=pass_rate,
            avg_cost_usd=avg_cost,
            avg_latency_ms=avg_latency,
            tracker_exp_id=tracker_exp_id,
        )

        return EvalResult(
            run_id=run_id,
            name=run_name,
            dataset_name=self._name,
            prompt_template=prompt_template,
            evaluator=evaluator,
            model=model,
            results=example_results,
            started_at=started_at,
            completed_at=completed_at,
        )

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    @staticmethod
    def compare(baseline: EvalResult, candidate: EvalResult) -> ComparisonResult:
        """
        Compare two EvalResult runs side by side.

        Returns a ComparisonResult showing improvements, regressions,
        and changes in cost and latency between the two runs.

        Parameters
        ----------
        baseline  : the reference run (older / current prompt)
        candidate : the run to evaluate (newer / proposed prompt)

        Examples
        --------
        ::

            results_v3 = ds.run(prompt_v3, model_fn, evaluator="contains",
                                name="support_v3")
            results_v4 = ds.run(prompt_v4, model_fn, evaluator="contains",
                                name="support_v4")
            comparison = Dataset.compare(results_v3, results_v4)
            print(comparison.summary())
            comparison.export("comparison.html")
        """
        return ComparisonResult(baseline=baseline, candidate=candidate)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Export this dataset to a JSON file.

        The exported file can be shared, committed to git, or loaded
        on another machine with Dataset.from_json().

        Parameters
        ----------
        path : output path for the JSON file
        """
        examples = self._store.get_examples(self._id)
        data = {
            "name": self._name,
            "examples": [
                {
                    "input": e["input"],
                    "expected": e["expected"],
                    "tags": e.get("tags") or [],
                }
                for e in examples
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False),
                               encoding="utf-8")

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def examples(self, tags: Optional[list[str]] = None) -> pd.DataFrame:
        """
        Return all examples as a pandas DataFrame.

        Parameters
        ----------
        tags : optional list of tags to filter by

        Returns
        -------
        pd.DataFrame with columns: id, input, expected, tags, created_at
        """
        data = self._store.get_examples(self._id, tags=tags)
        return pd.DataFrame(data) if data else pd.DataFrame(
            columns=["id", "input", "expected", "tags", "created_at"]
        )

    def size(self, tags: Optional[list[str]] = None) -> int:
        """Number of examples in this dataset."""
        if tags:
            return len(self._store.get_examples(self._id, tags=tags))
        return self._store.count_examples(self._id)

    def tags(self) -> list[str]:
        """All unique tags used across examples in this dataset."""
        examples = self._store.get_examples(self._id)
        all_tags: set[str] = set()
        for e in examples:
            for t in (e.get("tags") or []):
                all_tags.add(t)
        return sorted(all_tags)

    def runs(self) -> pd.DataFrame:
        """
        Return all previous runs of this dataset as a DataFrame.

        Columns: id, name, evaluator, model, pass_rate, avg_cost_usd,
                 avg_latency_ms, n_examples, n_passed, started_at.
        """
        data = self._store.list_runs(self._id)
        return pd.DataFrame(data) if data else pd.DataFrame()

    @property
    def name(self) -> str:
        return self._name

    @property
    def id(self) -> str:
        return self._id

    def __repr__(self) -> str:
        n = self._store.count_examples(self._id)
        return f"Dataset(name='{self._name}', examples={n})"
