"""
mlsyskit.tracker._store
~~~~~~~~~~~~~~~~~~~~~~~
SQLite persistence layer for the experiment tracker.

This is the ONLY file in the tracker module that talks to the database.
All other files call methods on Store — never sqlite3 directly.

Schema
------
runs        — one row per experiment run
params      — key/value hyperparameters logged before training
metrics     — key/value/step results logged during or after training
tags        — free-form labels attached to a run
artifacts   — file paths associated with a run (model weights, plots, etc.)
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    id               TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'running',
    started_at       TEXT NOT NULL,
    ended_at         TEXT,
    duration_s       REAL,
    python_version   TEXT,
    platform         TEXT,
    mlsyskit_version TEXT
);

CREATE TABLE IF NOT EXISTS params (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key    TEXT NOT NULL,
    value  TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);

CREATE TABLE IF NOT EXISTS metrics (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT    NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key    TEXT    NOT NULL,
    value  REAL    NOT NULL,
    step   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tags (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    tag    TEXT NOT NULL,
    PRIMARY KEY (run_id, tag)
);

CREATE TABLE IF NOT EXISTS artifacts (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id   TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name     TEXT NOT NULL,
    path     TEXT NOT NULL,
    checksum TEXT
);

CREATE INDEX IF NOT EXISTS idx_metrics_run_key ON metrics(run_id, key);
CREATE INDEX IF NOT EXISTS idx_params_run      ON params(run_id);
CREATE INDEX IF NOT EXISTS idx_tags_run        ON tags(run_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_run   ON artifacts(run_id);
"""


class Store:
    """
    Thread-safe SQLite store for experiment tracking.

    Uses WAL mode for better concurrent read performance.
    One Store instance per Tracker — not meant to be shared across processes.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file.
        Defaults to ``./mlsyskit.db`` if not supplied.
        Pass ``:memory:`` for an in-memory database (useful for tests).
    """

    def __init__(self, db_path: str | Path = "mlsyskit.db") -> None:
        self._path = Path(db_path).expanduser().resolve()
        self._lock = threading.Lock()
        self._init_db()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create tables if they don't exist yet."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        """
        Yield a short-lived connection with row_factory set.
        Always commits on clean exit, rolls back on exception.

        Note: PRAGMA foreign_keys must be set per-connection in SQLite —
        it is not persisted to the database file.
        """
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def create_run(
        self,
        run_id: str,
        name: str,
        started_at: str,
        python_version: str,
        platform: str,
        mlsyskit_version: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs
                    (id, name, status, started_at,
                     python_version, platform, mlsyskit_version)
                VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (run_id, name, started_at, python_version,
                 platform, mlsyskit_version),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        ended_at: str,
        duration_s: float,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, ended_at = ?, duration_s = ?
                WHERE id = ?
                """,
                (status, ended_at, duration_s, run_id),
            )

    def get_run(self, run_id_or_name: str) -> dict[str, Any] | None:
        """Fetch a single run by id or name. Returns None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE id = ? OR name = ? LIMIT 1",
                (run_id_or_name, run_id_or_name),
            ).fetchone()
        return dict(row) if row else None

    def list_runs(self, tag: str | None = None) -> list[dict[str, Any]]:
        """
        Return all runs as a list of dicts, optionally filtered by tag.
        Ordered by started_at descending (most recent first).
        """
        with self._connect() as conn:
            if tag:
                rows = conn.execute(
                    """
                    SELECT r.* FROM runs r
                    JOIN tags t ON t.run_id = r.id
                    WHERE t.tag = ?
                    ORDER BY r.started_at DESC
                    """,
                    (tag,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY started_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_run(self, run_id: str) -> None:
        """Delete a run and all associated data (cascade)."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # ------------------------------------------------------------------
    # Params
    # ------------------------------------------------------------------

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        """Insert or replace params for a run."""
        rows = [(run_id, str(k), str(v)) for k, v in params.items()]
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO params (run_id, key, value) VALUES (?, ?, ?)",
                rows,
            )

    def get_params(self, run_id: str) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM params WHERE run_id = ?", (run_id,)
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int = 0) -> None:
        """Append metric values for a run at a given step."""
        rows = [(run_id, str(k), float(v), step) for k, v in metrics.items()]
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO metrics (run_id, key, value, step) VALUES (?, ?, ?, ?)",
                rows,
            )

    def get_metrics(self, run_id: str) -> dict[str, list[dict]]:
        """
        Return all metrics for a run.
        Format: {metric_name: [{value: float, step: int}, ...]}
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value, step FROM metrics WHERE run_id = ? ORDER BY step",
                (run_id,),
            ).fetchall()
        result: dict[str, list] = {}
        for r in rows:
            result.setdefault(r["key"], []).append(
                {"value": r["value"], "step": r["step"]}
            )
        return result

    def get_latest_metrics(self, run_id: str) -> dict[str, float]:
        """Return the last logged value for each metric key."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT key, value FROM metrics
                WHERE run_id = ?
                  AND step = (
                      SELECT MAX(step) FROM metrics m2
                      WHERE m2.run_id = metrics.run_id
                        AND m2.key   = metrics.key
                  )
                """,
                (run_id,),
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    def add_tags(self, run_id: str, tags: list[str]) -> None:
        rows = [(run_id, t) for t in tags]
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO tags (run_id, tag) VALUES (?, ?)", rows
            )

    def get_tags(self, run_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tag FROM tags WHERE run_id = ?", (run_id,)
            ).fetchall()
        return [r["tag"] for r in rows]

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    def log_artifact(
        self, run_id: str, name: str, path: str, checksum: str | None = None
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO artifacts (run_id, name, path, checksum) VALUES (?, ?, ?, ?)",
                (run_id, name, path, checksum),
            )

    def get_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, path, checksum FROM artifacts WHERE run_id = ?",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Query helpers (used by Tracker.best / Tracker.compare)
    # ------------------------------------------------------------------

    def get_runs_with_metric(
        self, metric_key: str, n: int = 5, higher_is_better: bool = True
    ) -> list[dict[str, Any]]:
        """
        Return the top N runs sorted by a specific metric.

        Parameters
        ----------
        metric_key       : the metric name (e.g. "accuracy")
        n                : how many runs to return
        higher_is_better : True for accuracy/F1, False for loss
        """
        order = "DESC" if higher_is_better else "ASC"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT r.*, m.value AS metric_value
                FROM runs r
                JOIN (
                    SELECT run_id, MAX(step) AS max_step
                    FROM metrics WHERE key = ?
                    GROUP BY run_id
                ) latest ON latest.run_id = r.id
                JOIN metrics m ON m.run_id = r.id
                    AND m.key = ?
                    AND m.step = latest.max_step
                WHERE r.status = 'completed'
                ORDER BY m.value {order}
                LIMIT ?
                """,
                (metric_key, metric_key, n),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_full_run_data(self, run_id_or_name: str) -> dict[str, Any] | None:
        """
        Fetch everything for a run in one call:
        run metadata + params + latest metrics + tags + artifacts.
        Used by the report generator and compare function.
        """
        run = self.get_run(run_id_or_name)
        if not run:
            return None
        rid = run["id"]
        run["params"] = self.get_params(rid)
        run["metrics"] = self.get_latest_metrics(rid)
        run["metrics_history"] = self.get_metrics(rid)
        run["tags"] = self.get_tags(rid)
        run["artifacts"] = self.get_artifacts(rid)
        return run

    @property
    def db_path(self) -> Path:
        return self._path
