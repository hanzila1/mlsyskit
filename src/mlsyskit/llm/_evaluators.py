"""
mlsyskit.llm._evaluators
~~~~~~~~~~~~~~~~~~~~~~~~~
Built-in evaluators for scoring LLM responses against expected outputs.

Four evaluators ship out of the box — all deterministic except rubric,
which uses your own LLM client and never sends data to a third party.

Evaluator contract
------------------
Every evaluator is a callable that takes:
    response : str   — the LLM's actual response
    expected : str   — the expected output or criteria
    **kwargs         — evaluator-specific configuration

And returns an EvalScore dataclass:
    passed    : bool  — did the response pass?
    score     : float — 0.0 to 1.0
    reasoning : str   — human-readable explanation of the verdict

Built-in evaluators
-------------------
exact    — response matches expected exactly (case-insensitive strip)
contains — response contains all required strings
regex    — response matches a regular expression pattern
rubric   — LLM-as-judge against a plain-English rubric (uses your client)

Custom evaluators
-----------------
    from mlsyskit.llm._evaluators import evaluator

    @evaluator("json_valid")
    def json_valid(response, expected, **kwargs):
        import json
        try:
            json.loads(response)
            return True, 1.0, "Valid JSON"
        except Exception as e:
            return False, 0.0, f"Invalid JSON: {e}"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

_REGISTRY: dict[str, Callable] = {}


@dataclass
class EvalScore:
    """
    Result of evaluating a single LLM response.

    Attributes
    ----------
    passed    : True if the response meets the evaluation criteria
    score     : numeric score between 0.0 (complete failure) and 1.0 (perfect)
    reasoning : human-readable explanation of why it passed or failed
    evaluator : name of the evaluator that produced this result
    """
    passed: bool
    score: float
    reasoning: str
    evaluator: str

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"EvalScore({status}, score={self.score:.2f}, evaluator='{self.evaluator}')"


def evaluator(name: str):
    """
    Decorator to register a custom evaluator.

    The decorated function must accept (response, expected, **kwargs)
    and return (passed: bool, score: float, reasoning: str).

    Examples
    --------
    ::

        from mlsyskit.llm._evaluators import evaluator

        @evaluator("json_valid")
        def json_valid(response, expected, **kwargs):
            import json
            try:
                parsed = json.loads(response)
                return True, 1.0, f"Valid JSON with {len(parsed)} keys"
            except Exception as e:
                return False, 0.0, f"Invalid JSON: {e}"

        # Use in a dataset run:
        results = ds.run(prompt_template, model_fn, evaluator="json_valid")
    """
    def decorator(fn: Callable) -> Callable:
        _REGISTRY[name] = fn
        return fn
    return decorator


def get_evaluator(name: str) -> Callable:
    """Return an evaluator function by name. Raises ValueError if not found."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown evaluator '{name}'. "
            f"Available: {available}. "
            f"Register a custom evaluator with @evaluator('name')."
        )
    return _REGISTRY[name]


def score(
    evaluator_name: str,
    response: str,
    expected: str,
    **kwargs: Any,
) -> EvalScore:
    """
    Score a response using a named evaluator.

    Parameters
    ----------
    evaluator_name : name of the evaluator to use
    response       : the LLM's actual response text
    expected       : expected output or evaluation criteria
    **kwargs       : passed to the evaluator (e.g. must_contain, pattern, judge_fn)

    Returns
    -------
    EvalScore
    """
    fn = get_evaluator(evaluator_name)
    passed, score_val, reasoning = fn(response, expected, **kwargs)
    return EvalScore(
        passed=bool(passed),
        score=float(max(0.0, min(1.0, score_val))),
        reasoning=str(reasoning),
        evaluator=evaluator_name,
    )


# ---------------------------------------------------------------------------
# Built-in evaluator: exact
# ---------------------------------------------------------------------------

@evaluator("exact")
def _exact(response: str, expected: str, **kwargs) -> tuple[bool, float, str]:
    """
    Pass if the response exactly matches the expected output.
    Comparison is case-insensitive and strips leading/trailing whitespace.

    Best for: classification labels, yes/no answers, structured codes.

    Examples
    --------
    ::

        results = ds.run(prompt, model_fn, evaluator="exact")
        # Example: expected="POSITIVE", response="positive" → PASS
        # Example: expected="POSITIVE", response="The sentiment is positive" → FAIL
    """
    r = response.strip().lower()
    e = expected.strip().lower()
    if r == e:
        return True, 1.0, f"Exact match: '{response.strip()}'"
    return False, 0.0, (
        f"Expected '{expected.strip()}' but got '{response.strip()[:80]}'"
        + ("..." if len(response.strip()) > 80 else "")
    )


# ---------------------------------------------------------------------------
# Built-in evaluator: contains
# ---------------------------------------------------------------------------

@evaluator("contains")
def _contains(
    response: str,
    expected: str,
    must_contain: Optional[list[str]] = None,
    mode: str = "all",
    case_sensitive: bool = False,
    **kwargs,
) -> tuple[bool, float, str]:
    """
    Pass if the response contains required strings.

    Parameters
    ----------
    must_contain    : list of strings that must appear in the response.
                      If not provided, uses the expected string as a single item.
    mode            : "all" (default) — all strings must appear (AND logic).
                      "any" — at least one string must appear (OR logic).
    case_sensitive  : if True, comparison is case-sensitive (default: False)

    Best for: support responses that must mention specific policies,
    summaries that must include key facts, responses that must acknowledge
    certain information.

    Examples
    --------
    ::

        results = ds.run(
            prompt, model_fn,
            evaluator="contains",
            must_contain=["refund", "3-5 business days"],
        )
    """
    terms = must_contain if must_contain else [expected]
    check_response = response if case_sensitive else response.lower()

    found = []
    missing = []
    for term in terms:
        check_term = term if case_sensitive else term.lower()
        if check_term in check_response:
            found.append(term)
        else:
            missing.append(term)

    if mode == "any":
        passed = len(found) > 0
        score_val = len(found) / len(terms) if terms else 0.0
        if passed:
            return True, score_val, f"Found required term(s): {found}"
        return False, 0.0, f"None of the required terms found: {terms}"
    else:
        passed = len(missing) == 0
        score_val = len(found) / len(terms) if terms else 0.0
        if passed:
            return True, 1.0, f"All {len(terms)} required term(s) found"
        return False, score_val, (
            f"Missing {len(missing)}/{len(terms)} required term(s): {missing}"
        )


# ---------------------------------------------------------------------------
# Built-in evaluator: regex
# ---------------------------------------------------------------------------

@evaluator("regex")
def _regex(
    response: str,
    expected: str,
    pattern: Optional[str] = None,
    flags: int = re.IGNORECASE,
    **kwargs,
) -> tuple[bool, float, str]:
    """
    Pass if the response matches a regular expression pattern.

    Parameters
    ----------
    pattern : regex pattern to match against the response.
              If not provided, uses the expected string as the pattern.
    flags   : regex flags (default: re.IGNORECASE)

    Best for: format validation — does the response contain a valid date,
    email address, phone number, JSON object, or specific structure?

    Examples
    --------
    ::

        # Date extraction
        results = ds.run(
            prompt, model_fn,
            evaluator="regex",
            pattern=r"\\d{4}-\\d{2}-\\d{2}",
        )

        # Email extraction
        results = ds.run(
            prompt, model_fn,
            evaluator="regex",
            pattern=r"[\\w.+-]+@[\\w-]+\\.[\\w.]+",
        )
    """
    use_pattern = pattern if pattern is not None else expected
    try:
        match = re.search(use_pattern, response, flags)
        if match:
            return True, 1.0, f"Pattern matched: '{match.group()}'"
        return False, 0.0, (
            f"Pattern '{use_pattern}' not found in response: "
            f"'{response[:80]}'" + ("..." if len(response) > 80 else "")
        )
    except re.error as e:
        return False, 0.0, f"Invalid regex pattern '{use_pattern}': {e}"


# ---------------------------------------------------------------------------
# Built-in evaluator: rubric (LLM-as-judge)
# ---------------------------------------------------------------------------

_RUBRIC_PROMPT = """You are an objective evaluator. Score the following LLM response against the rubric.

RUBRIC: {rubric}

USER INPUT: {input}

LLM RESPONSE: {response}

Evaluate strictly. Respond in this exact format:
VERDICT: PASS or FAIL
SCORE: a number from 0.0 to 1.0
REASONING: one sentence explaining your verdict"""


@evaluator("rubric")
def _rubric(
    response: str,
    expected: str,
    judge_fn: Optional[Callable[[str], str]] = None,
    input_text: Optional[str] = None,
    **kwargs,
) -> tuple[bool, float, str]:
    """
    Pass if the response meets a plain-English rubric, judged by your own LLM.

    No data is sent to a third-party eval service. Uses the same LLM client
    you already have. The judge prompt is transparent and inspectable.

    Parameters
    ----------
    expected    : the rubric to evaluate against (plain English)
    judge_fn    : callable that takes a prompt string and returns a string.
                  This is your own LLM client — same as model_fn or different.
    input_text  : the original user input (for context in the judge prompt).
                  Automatically provided when called via Dataset.run().

    Best for: response quality, tone, accuracy, conciseness — anything
    that requires semantic understanding rather than pattern matching.

    Examples
    --------
    ::

        results = ds.run(
            prompt_template, model_fn,
            evaluator="rubric",
            rubric="Is the response professional, accurate, and under 100 words?",
            judge_fn=my_llm_client,
        )
    """
    if judge_fn is None:
        return False, 0.0, (
            "rubric evaluator requires judge_fn — pass your LLM client "
            "as judge_fn=my_llm_fn to Dataset.run()"
        )

    judge_prompt = _RUBRIC_PROMPT.format(
        rubric=expected,
        input=input_text or "(not provided)",
        response=response,
    )

    try:
        judge_response = judge_fn(judge_prompt)
        verdict, score_val, reasoning = _parse_rubric_response(judge_response)
        return verdict, score_val, reasoning
    except Exception as e:
        return False, 0.0, f"Judge LLM call failed: {e}"


def _parse_rubric_response(judge_response: str) -> tuple[bool, float, str]:
    """Parse the structured output from the rubric judge."""
    lines = judge_response.strip().split("\n")
    verdict = False
    score_val = 0.0
    reasoning = judge_response[:200]

    for line in lines:
        line = line.strip()
        if line.upper().startswith("VERDICT:"):
            verdict = "PASS" in line.upper()
        elif line.upper().startswith("SCORE:"):
            try:
                score_val = float(line.split(":", 1)[1].strip())
                score_val = max(0.0, min(1.0, score_val))
            except (ValueError, IndexError):
                score_val = 1.0 if verdict else 0.0
        elif line.upper().startswith("REASONING:"):
            reasoning = line.split(":", 1)[1].strip()

    return verdict, score_val, reasoning


# ---------------------------------------------------------------------------
# Registry summary (for debugging and docs)
# ---------------------------------------------------------------------------

def list_evaluators() -> list[str]:
    """Return names of all registered evaluators."""
    return sorted(_REGISTRY.keys())
