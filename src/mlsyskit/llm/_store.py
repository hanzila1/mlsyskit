"""
mlsyskit.llm._store
~~~~~~~~~~~~~~~~~~~~
SQLite persistence layer for the LLM experiment tracker.

The only file in the llm module that talks directly to SQLite.
All other files call methods on Store — never sqlite3 directly.

Schema
------
experiments  — one row per tracked LLM experiment
prompts      — the input side: template, rendered text, input variables
responses    — the output side: content, tokens, cost, finish reason
tags         — free-form labels on an experiment
artifacts    — file paths attached to an experiment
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

CREATE TABLE IF NOT EXISTS experiments (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'running',
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    latency_ms          REAL,
    provider            TEXT,
    model               TEXT,
    error               TEXT,
    python_version      TEXT,
    platform            TEXT,
    mlsyskit_version    TEXT
);

CREATE TABLE IF NOT EXISTS prompts (
    exp_id      TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    template    TEXT,
    rendered    TEXT,
    input_vars  TEXT,
    PRIMARY KEY (exp_id)
);

CREATE TABLE IF NOT EXISTS responses (
    exp_id          TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    content         TEXT,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    total_tokens    INTEGER GENERATED ALWAYS AS
                    (COALESCE(input_tokens,0) + COALESCE(output_tokens,0)) STORED,
    cost_usd        REAL,
    finish_reason   TEXT,
    PRIMARY KEY (exp_id)
);

CREATE TABLE IF NOT EXISTS tags (
    exp_id  TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    tag     TEXT NOT NULL,
    PRIMARY KEY (exp_id, tag)
);

CREATE TABLE IF NOT EXISTS artifacts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id      TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    path        TEXT NOT NULL,
    checksum    TEXT
);

CREATE INDEX IF NOT EXISTS idx_experiments_name    ON experiments(name);
CREATE INDEX IF NOT EXISTS idx_experiments_status  ON experiments(status);
CREATE INDEX IF NOT EXISTS idx_experiments_model   ON experiments(model);
CREATE INDEX IF NOT EXISTS idx_experiments_started ON experiments(started_at);
CREATE INDEX IF NOT EXISTS idx_tags_exp            ON tags(exp_id);
CREATE INDEX IF NOT EXISTS idx_tags_tag            ON tags(tag);
"""


class Store:
    """
    Thread-safe SQLite store for LLM experiment tracking.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite file. Created automatically if it doesn't exist.
        Pass ``:memory:`` for an ephemeral in-memory database (tests).
    """

    def __init__(self, db_path: str | Path = "mlsyskit.db") -> None:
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
            detect_types=sqlite3.PARSE_DECLTYPES,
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
    # Experiments
    # ------------------------------------------------------------------

    def create_experiment(
        self,
        exp_id: str,
        name: str,
        started_at: str,
        python_version: str,
        platform: str,
        mlsyskit_version: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments
                    (id, name, status, started_at,
                     python_version, platform, mlsyskit_version)
                VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (exp_id, name, started_at,
                 python_version, platform, mlsyskit_version),
            )

    def finish_experiment(
        self,
        exp_id: str,
        status: str,
        ended_at: str,
        latency_ms: float,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE experiments
                SET status=?, ended_at=?, latency_ms=?,
                    model=?, provider=?, error=?
                WHERE id=?
                """,
                (status, ended_at, latency_ms,
                 model, provider, error, exp_id),
            )

    def get_experiment(self, exp_id_or_name: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id=? OR name=? LIMIT 1",
                (exp_id_or_name, exp_id_or_name),
            ).fetchone()
        return dict(row) if row else None

    def list_experiments(
        self,
        tag: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if tag:
            clauses.append(
                "e.id IN (SELECT exp_id FROM tags WHERE tag=?)"
            )
            params.append(tag)
        if model:
            clauses.append("e.model=?")
            params.append(model)
        if provider:
            clauses.append("e.provider=?")
            params.append(provider)
        if status:
            clauses.append("e.status=?")
            params.append(status)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT e.* FROM experiments e {where} ORDER BY e.started_at DESC",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_experiment(self, exp_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM experiments WHERE id=?", (exp_id,))

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def log_prompt(
        self,
        exp_id: str,
        template: Optional[str],
        rendered: Optional[str],
        input_vars: Optional[dict],
    ) -> None:
        vars_json = json.dumps(input_vars) if input_vars else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompts
                    (exp_id, template, rendered, input_vars)
                VALUES (?, ?, ?, ?)
                """,
                (exp_id, template, rendered, vars_json),
            )

    def get_prompt(self, exp_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM prompts WHERE exp_id=?", (exp_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("input_vars"):
            try:
                d["input_vars"] = json.loads(d["input_vars"])
            except Exception:
                pass
        return d

    # ------------------------------------------------------------------
    # Responses
    # ------------------------------------------------------------------

    def log_response(
        self,
        exp_id: str,
        content: Optional[str],
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        cost_usd: Optional[float],
        finish_reason: Optional[str],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO responses
                    (exp_id, content, input_tokens, output_tokens,
                     cost_usd, finish_reason)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (exp_id, content, input_tokens, output_tokens,
                 cost_usd, finish_reason),
            )

    def get_response(self, exp_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM responses WHERE exp_id=?", (exp_id,)
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    def add_tags(self, exp_id: str, tags: list[str]) -> None:
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO tags (exp_id, tag) VALUES (?, ?)",
                [(exp_id, t.strip()) for t in tags if t.strip()],
            )

    def get_tags(self, exp_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tag FROM tags WHERE exp_id=? ORDER BY tag",
                (exp_id,),
            ).fetchall()
        return [r["tag"] for r in rows]

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    def log_artifact(
        self,
        exp_id: str,
        name: str,
        path: str,
        checksum: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO artifacts (exp_id, name, path, checksum) VALUES (?,?,?,?)",
                (exp_id, name, path, checksum),
            )

    def get_artifacts(self, exp_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, path, checksum FROM artifacts WHERE exp_id=?",
                (exp_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_full_experiment(self, exp_id_or_name: str) -> Optional[dict[str, Any]]:
        """Return all data for one experiment: metadata + prompt + response + tags + artifacts."""
        exp = self.get_experiment(exp_id_or_name)
        if not exp:
            return None
        eid = exp["id"]
        exp["prompt"]    = self.get_prompt(eid)
        exp["response"]  = self.get_response(eid)
        exp["tags"]      = self.get_tags(eid)
        exp["artifacts"] = self.get_artifacts(eid)
        return exp

    def get_best_by_metric(
        self,
        metric: str,
        n: int,
        higher_is_better: bool,
        status: str = "success",
    ) -> list[dict[str, Any]]:
        """
        Return top N experiments by a numeric metric.

        Supported metrics: cost_usd, latency_ms, input_tokens,
        output_tokens, total_tokens.
        """
        _RESPONSE_METRICS = {"cost_usd", "input_tokens", "output_tokens", "total_tokens"}
        _EXP_METRICS = {"latency_ms"}
        order = "ASC" if not higher_is_better else "DESC"

        if metric in _RESPONSE_METRICS:
            query = f"""
                SELECT e.*, r.{metric} AS metric_value
                FROM experiments e
                JOIN responses r ON r.exp_id = e.id
                WHERE e.status = ?
                  AND r.{metric} IS NOT NULL
                ORDER BY r.{metric} {order}
                LIMIT ?
            """
        elif metric in _EXP_METRICS:
            query = f"""
                SELECT e.*, e.{metric} AS metric_value
                FROM experiments e
                WHERE e.status = ?
                  AND e.{metric} IS NOT NULL
                ORDER BY e.{metric} {order}
                LIMIT ?
            """
        else:
            return []

        with self._connect() as conn:
            rows = conn.execute(query, (status, n)).fetchall()
        return [dict(r) for r in rows]

    def cost_summary(self) -> dict[str, Any]:
        """
        Return a cost summary across all completed experiments.
        Includes: total, per model, per provider, per tag.
        """
        with self._connect() as conn:
            total_row = conn.execute(
                """
                SELECT
                    COUNT(*) as n_experiments,
                    SUM(r.cost_usd) as total_cost,
                    SUM(r.input_tokens) as total_input_tokens,
                    SUM(r.output_tokens) as total_output_tokens
                FROM experiments e
                JOIN responses r ON r.exp_id = e.id
                WHERE e.status = 'success'
                """
            ).fetchone()

            by_model = conn.execute(
                """
                SELECT e.model, COUNT(*) as calls,
                       SUM(r.cost_usd) as cost,
                       AVG(r.cost_usd) as avg_cost,
                       AVG(e.latency_ms) as avg_latency_ms
                FROM experiments e
                JOIN responses r ON r.exp_id = e.id
                WHERE e.status = 'success' AND e.model IS NOT NULL
                GROUP BY e.model
                ORDER BY cost DESC
                """
            ).fetchall()

            by_tag = conn.execute(
                """
                SELECT t.tag, COUNT(*) as calls,
                       SUM(r.cost_usd) as cost
                FROM experiments e
                JOIN responses r ON r.exp_id = e.id
                JOIN tags t ON t.exp_id = e.id
                WHERE e.status = 'success'
                GROUP BY t.tag
                ORDER BY cost DESC
                """
            ).fetchall()

        return {
            "total": dict(total_row) if total_row else {},
            "by_model": [dict(r) for r in by_model],
            "by_tag": [dict(r) for r in by_tag],
        }

    @property
    def db_path(self) -> Path:
        return self._path
