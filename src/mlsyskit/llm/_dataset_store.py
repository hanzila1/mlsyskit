"""
mlsyskit.llm._dataset_store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLite persistence layer for the dataset manager.

Four tables:
    datasets     — one row per named dataset
    examples     — one row per eval example in a dataset
    dataset_runs — one row per run of a dataset against a prompt+model
    run_results  — one row per (example, run) pair — the actual scored results
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS datasets (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at  TEXT NOT NULL,
    version     INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS examples (
    id          TEXT PRIMARY KEY,
    dataset_id  TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    input       TEXT NOT NULL,
    expected    TEXT NOT NULL,
    tags        TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_runs (
    id               TEXT PRIMARY KEY,
    dataset_id       TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    prompt_template  TEXT NOT NULL,
    evaluator        TEXT NOT NULL,
    model            TEXT,
    started_at       TEXT NOT NULL,
    completed_at     TEXT,
    n_examples       INTEGER,
    n_passed         INTEGER,
    pass_rate        REAL,
    avg_cost_usd     REAL,
    avg_latency_ms   REAL,
    tracker_exp_id   TEXT
);

CREATE TABLE IF NOT EXISTS run_results (
    id              TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES dataset_runs(id) ON DELETE CASCADE,
    example_id      TEXT NOT NULL REFERENCES examples(id) ON DELETE CASCADE,
    response        TEXT,
    passed          INTEGER NOT NULL DEFAULT 0,
    score           REAL,
    reasoning       TEXT,
    cost_usd        REAL,
    latency_ms      REAL,
    error           TEXT
);

CREATE INDEX IF NOT EXISTS idx_examples_dataset ON examples(dataset_id);
CREATE INDEX IF NOT EXISTS idx_runs_dataset     ON dataset_runs(dataset_id);
CREATE INDEX IF NOT EXISTS idx_results_run      ON run_results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_example  ON run_results(example_id);
"""


class DatasetStore:
    """
    Thread-safe SQLite store for dataset management.

    Shares the same database file as the LLM tracker — everything
    in one place, one file to commit to git, one file to back up.

    Parameters
    ----------
    db_path : path to the SQLite file (same as Tracker's db_path)
    """

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path).expanduser().resolve() \
            if str(db_path) != ":memory:" else Path(":memory:")
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(
            str(self._path),
            check_same_thread=False,
        )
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
    # Datasets
    # ------------------------------------------------------------------

    def create_dataset(
        self,
        dataset_id: str,
        name: str,
        description: Optional[str],
        created_at: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (id, name, description, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (dataset_id, name, description, created_at),
            )

    def get_dataset(self, name_or_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE id=? OR name=? LIMIT 1",
                (name_or_id, name_or_id),
            ).fetchone()
        return dict(row) if row else None

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_dataset(self, dataset_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))

    # ------------------------------------------------------------------
    # Examples
    # ------------------------------------------------------------------

    def add_example(
        self,
        example_id: str,
        dataset_id: str,
        input_text: str,
        expected: str,
        tags: Optional[list[str]],
        created_at: str,
    ) -> None:
        tags_json = json.dumps(tags) if tags else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO examples (id, dataset_id, input, expected, tags, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (example_id, dataset_id, input_text, expected, tags_json, created_at),
            )

    def get_examples(
        self,
        dataset_id: str,
        tags: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM examples WHERE dataset_id=? ORDER BY created_at",
                (dataset_id,),
            ).fetchall()

        result = []
        for r in rows:
            d = dict(r)
            if d.get("tags"):
                try:
                    d["tags"] = json.loads(d["tags"])
                except Exception:
                    d["tags"] = []
            else:
                d["tags"] = []

            if tags:
                if not any(t in d["tags"] for t in tags):
                    continue
            result.append(d)
        return result

    def count_examples(self, dataset_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) as n FROM examples WHERE dataset_id=?",
                (dataset_id,),
            ).fetchone()
        return row["n"] if row else 0

    def delete_example(self, example_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM examples WHERE id=?", (example_id,))

    # ------------------------------------------------------------------
    # Dataset runs
    # ------------------------------------------------------------------

    def create_run(
        self,
        run_id: str,
        dataset_id: str,
        name: str,
        prompt_template: str,
        evaluator: str,
        model: Optional[str],
        started_at: str,
        n_examples: int,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dataset_runs
                    (id, dataset_id, name, prompt_template, evaluator,
                     model, started_at, n_examples)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, dataset_id, name, prompt_template, evaluator,
                 model, started_at, n_examples),
            )

    def finish_run(
        self,
        run_id: str,
        completed_at: str,
        n_passed: int,
        pass_rate: float,
        avg_cost_usd: Optional[float],
        avg_latency_ms: Optional[float],
        tracker_exp_id: Optional[str],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE dataset_runs
                SET completed_at=?, n_passed=?, pass_rate=?,
                    avg_cost_usd=?, avg_latency_ms=?, tracker_exp_id=?
                WHERE id=?
                """,
                (completed_at, n_passed, pass_rate,
                 avg_cost_usd, avg_latency_ms, tracker_exp_id, run_id),
            )

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_runs WHERE id=?", (run_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_runs(self, dataset_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM dataset_runs
                WHERE dataset_id=? ORDER BY started_at DESC
                """,
                (dataset_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Run results
    # ------------------------------------------------------------------

    def add_result(
        self,
        result_id: str,
        run_id: str,
        example_id: str,
        response: Optional[str],
        passed: bool,
        score: float,
        reasoning: str,
        cost_usd: Optional[float],
        latency_ms: Optional[float],
        error: Optional[str],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_results
                    (id, run_id, example_id, response, passed, score,
                     reasoning, cost_usd, latency_ms, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (result_id, run_id, example_id, response,
                 1 if passed else 0, score, reasoning,
                 cost_usd, latency_ms, error),
            )

    def get_results(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, e.input, e.expected, e.tags
                FROM run_results r
                JOIN examples e ON e.id = r.example_id
                WHERE r.run_id=?
                ORDER BY rowid
                """,
                (run_id,),
            ).fetchall()
        result = []
        for row in rows:
            d = dict(row)
            if d.get("tags"):
                try:
                    d["tags"] = json.loads(d["tags"])
                except Exception:
                    d["tags"] = []
            result.append(d)
        return result

    @property
    def db_path(self) -> Path:
        return self._path
