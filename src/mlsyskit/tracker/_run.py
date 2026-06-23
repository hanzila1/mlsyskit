"""
mlsyskit.tracker._run
~~~~~~~~~~~~~~~~~~~~~
The Run object — what users interact with inside a `with tracker.run()` block.

Usage
-----
    with tracker.run("my_experiment") as run:
        run.log_param(lr=0.01, epochs=50)
        # ... train ...
        run.log(accuracy=0.91, f1=0.88)
        run.log_artifact("model.pkl")
        run.tag("baseline", "v1")
"""

from __future__ import annotations

import hashlib
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlsyskit import __version__
from mlsyskit.tracker._store import Store


def _utcnow() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _checksum(path: str | Path) -> str | None:
    """Compute MD5 checksum of a file. Returns None if file doesn't exist."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class Run:
    """
    Represents a single training run.

    Created and managed by Tracker.run() — do not instantiate directly.

    Lifecycle
    ---------
    The run is created with status='running' when the context is entered.
    On clean exit: status → 'completed'.
    On exception: status → 'failed', exception is re-raised.

    Parameters
    ----------
    name  : human-readable name for this run
    store : the Store instance to persist data to
    """

    def __init__(self, name: str, store: Store) -> None:
        self._name = name
        self._store = store
        self._id = str(uuid.uuid4())
        self._started_at: str | None = None
        self._step: int = 0
        self._active: bool = False

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "Run":
        self._started_at = _utcnow()
        self._store.create_run(
            run_id=self._id,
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
        started = datetime.fromisoformat(self._started_at)
        ended = datetime.fromisoformat(ended_at)
        duration_s = (ended - started).total_seconds()

        status = "failed" if exc_type is not None else "completed"
        self._store.finish_run(
            run_id=self._id,
            status=status,
            ended_at=ended_at,
            duration_s=duration_s,
        )
        self._active = False
        return False  # never suppress exceptions

    # ------------------------------------------------------------------
    # Logging API
    # ------------------------------------------------------------------

    def log_param(self, **kwargs: Any) -> None:
        """
        Log hyperparameters or configuration values.

        Call before training starts. Values are converted to strings.

        Examples
        --------
        >>> run.log_param(lr=0.01, max_iter=100, solver="lbfgs")
        """
        self._assert_active("log_param")
        self._store.log_params(self._id, kwargs)

    def log(self, step: int | None = None, **kwargs: float) -> None:
        """
        Log metric values.

        Parameters
        ----------
        step   : optional step index (epoch number, iteration, etc.)
                 If omitted, auto-increments from the last logged step.
        **kwargs : metric name → value pairs

        Examples
        --------
        >>> run.log(accuracy=0.91, f1=0.88, loss=0.34)
        >>> run.log(step=10, loss=0.28)  # with explicit step
        """
        self._assert_active("log")
        if step is not None:
            self._step = step
        self._store.log_metrics(self._id, kwargs, step=self._step)
        if step is None:
            self._step += 1

    def log_artifact(self, path: str | Path, name: str | None = None) -> None:
        """
        Record a file artifact associated with this run.

        Computes an MD5 checksum automatically so you can detect if
        the file changes between runs.

        Parameters
        ----------
        path : path to the file (relative or absolute)
        name : display name — defaults to the filename

        Examples
        --------
        >>> run.log_artifact("outputs/model.pkl")
        >>> run.log_artifact("reports/confusion_matrix.png", name="confusion_matrix")
        """
        self._assert_active("log_artifact")
        p = Path(path)
        artifact_name = name or p.name
        checksum = _checksum(p)
        self._store.log_artifact(
            run_id=self._id,
            name=artifact_name,
            path=str(p.resolve()),
            checksum=checksum,
        )

    def tag(self, *tags: str) -> None:
        """
        Attach one or more free-form labels to this run.

        Examples
        --------
        >>> run.tag("baseline", "logistic", "no-scaling")
        """
        self._assert_active("tag")
        self._store.add_tags(self._id, list(tags))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def id(self) -> str:
        """The unique UUID for this run."""
        return self._id

    @property
    def name(self) -> str:
        """The human-readable name given to this run."""
        return self._name

    @property
    def is_active(self) -> bool:
        """True while inside the `with` block."""
        return self._active

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assert_active(self, method: str) -> None:
        if not self._active:
            raise RuntimeError(
                f"run.{method}() called outside of a 'with tracker.run()' block. "
                "Logging methods must be called inside the context manager."
            )
