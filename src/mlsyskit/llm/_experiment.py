"""
mlsyskit.llm._experiment
~~~~~~~~~~~~~~~~~~~~~~~~~
The Experiment object — what users interact with inside
a `with tracker.experiment()` block.

Lifecycle
---------
status = 'running'  → context entered
status = 'success'  → clean exit
status = 'error'    → exception raised inside block (re-raised after recording)

The experiment records start time, end time, and latency automatically.
Users log the prompt and response. Everything else is optional.

Usage
-----
    with tracker.experiment("rag_v2") as exp:
        exp.log_prompt("Answer: {q}", inputs={"q": question})
        response = client.chat.completions.create(...)
        exp.log_response(
            content=response.choices[0].message.content,
            model=response.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )
        exp.tag("rag", "gpt4o")
"""

from __future__ import annotations

import hashlib
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from mlsyskit import __version__
from mlsyskit.llm._costs import CostCalculator
from mlsyskit.llm._store import Store

_calculator = CostCalculator()


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ms_between(start: str, end: str) -> float:
    t0 = datetime.fromisoformat(start)
    t1 = datetime.fromisoformat(end)
    return (t1 - t0).total_seconds() * 1000


def _checksum(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class Experiment:
    """
    Represents a single LLM experiment (one prompt → one response cycle).

    Created by Tracker.experiment() — do not instantiate directly.

    Parameters
    ----------
    name  : human-readable name for this experiment
    store : the Store instance to persist data to
    """

    def __init__(self, name: str, store: Store) -> None:
        self._name = name
        self._store = store
        self._id = str(uuid.uuid4())
        self._started_at: Optional[str] = None
        self._active = False
        self._model: Optional[str] = None
        self._provider: Optional[str] = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "Experiment":
        self._started_at = _utcnow()
        self._store.create_experiment(
            exp_id=self._id,
            name=self._name,
            started_at=self._started_at,
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            platform=platform.system(),
            mlsyskit_version=__version__,
        )
        self._active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        ended_at = _utcnow()
        latency_ms = _ms_between(self._started_at, ended_at)
        status = "error" if exc_type is not None else "success"
        error_msg = str(exc_val) if exc_val is not None else None

        self._store.finish_experiment(
            exp_id=self._id,
            status=status,
            ended_at=ended_at,
            latency_ms=latency_ms,
            model=self._model,
            provider=self._provider,
            error=error_msg,
        )
        self._active = False
        return False  # never suppress exceptions

    # ------------------------------------------------------------------
    # Logging API
    # ------------------------------------------------------------------

    def log_prompt(
        self,
        template: str,
        inputs: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Log the prompt template and its rendered version.

        Parameters
        ----------
        template : the prompt template string, optionally with
                   ``{variable}`` placeholders
        inputs   : dict of variable values used to render the template.
                   If provided, mlsyskit renders the template automatically.

        Examples
        --------
        ::

            # Simple prompt
            exp.log_prompt("Summarise this article: {text}",
                           inputs={"text": article_body})

            # No variables
            exp.log_prompt("What is the capital of France?")
        """
        self._assert_active("log_prompt")
        rendered = template
        if inputs:
            try:
                rendered = template.format(**inputs)
            except KeyError:
                rendered = template  # log as-is if formatting fails

        self._store.log_prompt(
            exp_id=self._id,
            template=template,
            rendered=rendered,
            input_vars=inputs,
        )

    def log_response(
        self,
        content: str,
        model: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        cost_usd: Optional[float] = None,
        finish_reason: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> None:
        """
        Log the LLM response.

        Cost is calculated automatically from token counts if not provided
        and the model is in the built-in rate table.

        Parameters
        ----------
        content       : the text content of the response
        model         : model name exactly as returned by the provider
                        (e.g. ``"gpt-4o"``, ``"claude-3-5-sonnet-20241022"``)
        input_tokens  : number of prompt/input tokens
        output_tokens : number of completion/output tokens
        cost_usd      : cost in USD — calculated automatically if omitted
                        and token counts are provided
        finish_reason : stop reason from the provider (``"stop"``, ``"length"``, etc.)
        provider      : provider name (``"openai"``, ``"anthropic"``, etc.).
                        Inferred from the model name if not provided.

        Examples
        --------
        ::

            # OpenAI
            exp.log_response(
                content=response.choices[0].message.content,
                model=response.model,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )

            # Anthropic
            exp.log_response(
                content=response.content[0].text,
                model=response.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )

            # Any provider — pass what you have
            exp.log_response(content=text, model="my-model",
                             cost_usd=0.002)
        """
        self._assert_active("log_response")
        self._model = model
        self._provider = provider or _infer_provider(model)

        # Auto-calculate cost if token counts provided but cost omitted
        if cost_usd is None and input_tokens is not None and output_tokens is not None:
            cost_usd = _calculator.calculate(model, input_tokens, output_tokens)

        self._store.log_response(
            exp_id=self._id,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            finish_reason=finish_reason,
        )

    def tag(self, *tags: str) -> None:
        """
        Attach one or more labels to this experiment.

        Examples
        --------
        ::

            exp.tag("rag", "v2", "gpt4o-mini")
        """
        self._assert_active("tag")
        self._store.add_tags(self._id, list(tags))

    def log_artifact(self, path: str | Path, name: Optional[str] = None) -> None:
        """
        Record a file artifact associated with this experiment.

        Parameters
        ----------
        path : path to the file
        name : display name — defaults to the filename

        Examples
        --------
        ::

            exp.log_artifact("outputs/prompt_v2.txt")
            exp.log_artifact("plots/cost_breakdown.png", name="cost_plot")
        """
        self._assert_active("log_artifact")
        p = Path(path)
        self._store.log_artifact(
            exp_id=self._id,
            name=name or p.name,
            path=str(p.resolve()),
            checksum=_checksum(p),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def id(self) -> str:
        """Auto-generated UUID for this experiment."""
        return self._id

    @property
    def name(self) -> str:
        """Human-readable name given to this experiment."""
        return self._name

    @property
    def is_active(self) -> bool:
        """True while inside the `with` block."""
        return self._active

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _assert_active(self, method: str) -> None:
        if not self._active:
            raise RuntimeError(
                f"exp.{method}() called outside of a "
                "'with tracker.experiment()' block. "
                "All logging methods must be called inside the context manager."
            )


def _infer_provider(model: str) -> str:
    """Infer provider from model name prefix."""
    m = model.lower()
    if m.startswith("gpt") or m.startswith("o1") or m.startswith("o3"):
        return "openai"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gemini"):
        return "google"
    if m.startswith("mistral") or m.startswith("mixtral"):
        return "mistral"
    if m.startswith("command"):
        return "cohere"
    if m.startswith("llama") or m.startswith("phi") or m.startswith("qwen"):
        return "local"
    return "unknown"
