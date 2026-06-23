"""
mlsyskit.llm._tracker
~~~~~~~~~~~~~~~~~~~~~~
The Tracker class — the main entry point for all LLM experiment tracking.

Usage
-----
    from mlsyskit.llm import Tracker

    tracker = Tracker()

    with tracker.experiment("prompt_v3") as exp:
        exp.log_prompt("Summarise: {text}", inputs={"text": doc})
        response = client.chat.completions.create(...)
        exp.log_response(
            content=response.choices[0].message.content,
            model=response.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )
        exp.tag("summarise", "gpt4o")

    print(tracker.cost_summary())
    tracker.report(output="report.html")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from mlsyskit.llm._costs import CostCalculator
from mlsyskit.llm._experiment import Experiment
from mlsyskit.llm._store import Store


class Tracker:
    """
    Local LLM experiment tracker backed by SQLite.

    Tracks prompts, responses, token usage, costs, and latency
    for any LLM provider. Everything stored in a single local file —
    no cloud accounts, no data leaving your machine.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file.
        Defaults to ``mlsyskit.db`` in the current working directory.
        Pass ``':memory:'`` for an ephemeral in-memory database (useful in tests).

    Examples
    --------
    ::

        # Default — creates mlsyskit.db in current directory
        tracker = Tracker()

        # Custom path
        tracker = Tracker(db_path="~/my_project/llm_runs.db")

        # In-memory (tests)
        tracker = Tracker(db_path=":memory:")
    """

    def __init__(
        self,
        db_path: str | Path = "mlsyskit.db",
        custom_rates: Optional[dict] = None,
    ) -> None:
        self._store = Store(db_path)
        self._costs = CostCalculator(custom_rates=custom_rates)

    # ------------------------------------------------------------------
    # Creating experiments
    # ------------------------------------------------------------------

    def experiment(self, name: str) -> Experiment:
        """
        Start a new LLM experiment.

        Must be used as a context manager. The experiment is automatically
        marked ``success`` on clean exit, or ``error`` if an exception is
        raised inside the block.

        Parameters
        ----------
        name : human-readable identifier for this experiment.
               Tip: use versioned names like ``"rag_v3"`` or
               ``"summariser_gpt4o_concise"`` to make comparison easy.

        Returns
        -------
        Experiment
            Context manager instance.

        Examples
        --------
        ::

            with tracker.experiment("customer_support_v4") as exp:
                exp.log_prompt("You are a helpful agent. {query}",
                               inputs={"query": user_input})
                response = openai_client.chat.completions.create(...)
                exp.log_response(
                    content=response.choices[0].message.content,
                    model=response.model,
                    input_tokens=response.usage.prompt_tokens,
                    output_tokens=response.usage.completion_tokens,
                )
                exp.tag("support", "v4")
        """
        return Experiment(name=name, store=self._store)

    def log(
        self,
        name: str,
        prompt: str,
        response: str,
        model: str,
        provider: Optional[str] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        latency_ms: Optional[float] = None,
        cost_usd: Optional[float] = None,
        tags: Optional[list[str]] = None,
    ) -> str:
        """
        Log a completed LLM call directly — without a context manager.

        Use this when you already have the response and want to record
        it after the fact, or when wrapping existing code is impractical.

        Parameters
        ----------
        name          : experiment name
        prompt        : the prompt text sent to the model
        response      : the response text received
        model         : model name (e.g. ``"gpt-4o"``)
        provider      : provider name — inferred from model if omitted
        input_tokens  : number of input tokens
        output_tokens : number of output tokens
        latency_ms    : round-trip latency in milliseconds
        cost_usd      : cost in USD — auto-calculated if token counts provided
        tags          : list of tag strings

        Returns
        -------
        str
            The experiment ID (UUID).

        Examples
        --------
        ::

            exp_id = tracker.log(
                name="translation_v1",
                prompt="Translate to French: Hello world",
                response="Bonjour le monde",
                model="gpt-4o-mini",
                input_tokens=12,
                output_tokens=4,
            )
        """
        import platform
        import sys
        import uuid
        from datetime import datetime, timezone
        from mlsyskit import __version__

        now = datetime.now(timezone.utc).isoformat()
        exp_id = str(uuid.uuid4())

        # Auto-calculate cost
        if cost_usd is None and input_tokens and output_tokens:
            cost_usd = self._costs.calculate(model, input_tokens, output_tokens)

        # Infer provider
        from mlsyskit.llm._experiment import _infer_provider
        if provider is None:
            provider = _infer_provider(model)

        self._store.create_experiment(
            exp_id=exp_id, name=name, started_at=now,
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            platform=platform.system(), mlsyskit_version=__version__,
        )
        self._store.log_prompt(exp_id=exp_id, template=prompt,
                               rendered=prompt, input_vars=None)
        self._store.log_response(
            exp_id=exp_id, content=response,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_usd=cost_usd, finish_reason=None,
        )
        self._store.finish_experiment(
            exp_id=exp_id, status="success", ended_at=now,
            latency_ms=latency_ms or 0.0,
            model=model, provider=provider, error=None,
        )
        if tags:
            self._store.add_tags(exp_id, tags)
        return exp_id

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def experiments(
        self,
        tag: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        status: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return all experiments as a pandas DataFrame.

        Parameters
        ----------
        tag      : filter by tag
        model    : filter by model name
        provider : filter by provider
        status   : filter by status (``"success"``, ``"error"``, ``"running"``)

        Returns
        -------
        pd.DataFrame
            Columns: id, name, status, started_at, ended_at, latency_ms,
            provider, model, error, python_version, platform, mlsyskit_version.
            Sorted by started_at descending (most recent first).
            Returns an empty DataFrame if no experiments exist.

        Examples
        --------
        ::

            tracker.experiments()
            tracker.experiments(tag="rag")
            tracker.experiments(model="gpt-4o", status="success")
        """
        data = self._store.list_experiments(
            tag=tag, model=model, provider=provider, status=status
        )
        return pd.DataFrame(data) if data else pd.DataFrame()

    def get(self, exp_id_or_name: str) -> Optional[dict[str, Any]]:
        """
        Get full details for a single experiment.

        Returns a dict with keys: id, name, status, started_at, ended_at,
        latency_ms, model, provider, prompt, response, tags, artifacts.
        Returns None if not found.

        Examples
        --------
        ::

            data = tracker.get("rag_v3")
            print(data["response"]["content"])
            print(data["response"]["cost_usd"])
        """
        return self._store.get_full_experiment(exp_id_or_name)

    def best(
        self,
        metric: str = "cost_usd",
        higher_is_better: bool = False,
        n: int = 5,
    ) -> pd.DataFrame:
        """
        Return the top N experiments sorted by a metric.

        Parameters
        ----------
        metric           : one of ``"cost_usd"``, ``"latency_ms"``,
                           ``"input_tokens"``, ``"output_tokens"``,
                           ``"total_tokens"``
        higher_is_better : ``False`` for cost/latency (lower is better),
                           ``True`` for token counts if you want the most verbose
        n                : number of results to return (default: 5)

        Returns
        -------
        pd.DataFrame with a ``metric_value`` column for the sorted metric.

        Examples
        --------
        ::

            tracker.best("cost_usd")                   # cheapest runs
            tracker.best("latency_ms")                 # fastest runs
            tracker.best("cost_usd", n=10)             # top 10 cheapest
        """
        data = self._store.get_best_by_metric(
            metric=metric, n=n, higher_is_better=higher_is_better
        )
        return pd.DataFrame(data) if data else pd.DataFrame()

    def compare(self, experiment_names: list[str]) -> pd.DataFrame:
        """
        Compare multiple experiments side by side.

        Returns a DataFrame with one column per experiment and rows for
        prompt template, response content, model, tokens, cost, latency,
        and all tags.

        Parameters
        ----------
        experiment_names : list of experiment names or UUIDs

        Returns
        -------
        pd.DataFrame
            Index: field names. Columns: experiment names.

        Examples
        --------
        ::

            df = tracker.compare(["rag_v1", "rag_v2", "rag_v3"])
            print(df)
        """
        if not experiment_names:
            return pd.DataFrame()

        records: dict[str, dict] = {}
        for name in experiment_names:
            data = self._store.get_full_experiment(name)
            if data is None:
                continue

            col: dict[str, Any] = {}
            col["model"]       = data.get("model")
            col["provider"]    = data.get("provider")
            col["status"]      = data.get("status")
            col["latency_ms"]  = data.get("latency_ms")

            prompt = data.get("prompt") or {}
            col["prompt_template"] = prompt.get("template")

            response = data.get("response") or {}
            col["response_preview"] = (response.get("content") or "")[:120]
            col["input_tokens"]     = response.get("input_tokens")
            col["output_tokens"]    = response.get("output_tokens")
            col["total_tokens"]     = response.get("total_tokens")
            col["cost_usd"]         = response.get("cost_usd")

            col["tags"] = ", ".join(data.get("tags") or [])
            records[data["name"]] = col

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df.index.name = "field"
        return df

    def delete(self, exp_id_or_name: str) -> None:
        """
        Permanently delete an experiment and all its data.

        Raises
        ------
        KeyError
            If no experiment with that name or ID exists.
        """
        exp = self._store.get_experiment(exp_id_or_name)
        if exp is None:
            raise KeyError(
                f"No experiment found with id or name: '{exp_id_or_name}'"
            )
        self._store.delete_experiment(exp["id"])

    # ------------------------------------------------------------------
    # Cost analysis
    # ------------------------------------------------------------------

    def cost_summary(self) -> dict[str, Any]:
        """
        Return a cost summary across all successful experiments.

        Returns a dict with:
        - ``total``: overall counts, total cost, total tokens
        - ``by_model``: cost and latency breakdown per model
        - ``by_tag``: cost breakdown per tag

        Examples
        --------
        ::

            summary = tracker.cost_summary()
            print(f"Total spent: ${summary['total']['total_cost']:.4f}")
            print(summary['by_model'])
        """
        return self._store.cost_summary()

    def set_rate(
        self,
        model: str,
        input_per_1k: float,
        output_per_1k: float,
        provider: str = "custom",
    ) -> None:
        """
        Add or override a model pricing rate.

        Useful for fine-tuned models, private deployments, or when
        provider pricing changes.

        Parameters
        ----------
        model         : model name (case-insensitive)
        input_per_1k  : USD per 1,000 input tokens
        output_per_1k : USD per 1,000 output tokens
        provider      : provider name for display purposes

        Examples
        --------
        ::

            tracker.set_rate("my-fine-tuned-gpt4", 0.01, 0.03)
        """
        self._costs.set_rate(model, input_per_1k, output_per_1k, provider)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report(
        self,
        output: str | Path = "mlsyskit_report.html",
        experiments: Optional[list[str]] = None,
    ) -> Path:
        """
        Generate a self-contained HTML report.

        Opens in any browser — no internet connection required.
        Includes experiment table, cost breakdown, model comparison,
        and prompt/response previews.

        Parameters
        ----------
        output      : path to write the HTML file
        experiments : optional list of experiment names/ids to include.
                      If omitted, all experiments are included.

        Returns
        -------
        Path
            Path to the generated HTML file.

        Examples
        --------
        ::

            tracker.report()
            tracker.report(output="reports/v3_comparison.html")
            tracker.report(experiments=["rag_v1", "rag_v2"])
        """
        from mlsyskit.llm._report import generate_report

        out = Path(output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        if experiments:
            exp_data = [
                self._store.get_full_experiment(e)
                for e in experiments
            ]
            exp_data = [e for e in exp_data if e is not None]
        else:
            all_exps = self._store.list_experiments()
            exp_data = [
                self._store.get_full_experiment(e["id"])
                for e in all_exps
            ]
            exp_data = [e for e in exp_data if e is not None]

        cost_data = self._store.cost_summary()
        generate_report(exp_data=exp_data, cost_data=cost_data, output_path=out)
        return out

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def db_path(self) -> Path:
        """Path to the underlying SQLite database file."""
        return self._store.db_path

    def __repr__(self) -> str:
        return f"Tracker(db_path='{self._store.db_path}')"
