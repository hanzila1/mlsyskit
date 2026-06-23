"""
mlsyskit.tracker._tracker
~~~~~~~~~~~~~~~~~~~~~~~~~~
The Tracker class — the main entry point for users.

Usage
-----
    from mlsyskit.tracker import Tracker

    tracker = Tracker()

    with tracker.run("logreg_v1") as run:
        run.log_param(lr=0.01, max_iter=100)
        run.log(accuracy=0.91, f1=0.88)
        run.tag("baseline")

    df = tracker.compare(["logreg_v1", "logreg_v2"])
    tracker.report(output="report.html")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from mlsyskit.tracker._run import Run
from mlsyskit.tracker._store import Store


class Tracker:
    """
    Local experiment tracker backed by a SQLite database.

    Every training run is logged to a local file — no servers,
    no accounts, no configuration files required.

    Parameters
    ----------
    db_path : str | Path
        Where to store the database.
        Defaults to ``./mlsyskit.db`` in the current working directory.
        Pass ``':memory:'`` for an ephemeral in-memory database (useful in tests).

    Examples
    --------
    Basic usage::

        tracker = Tracker()

        with tracker.run("experiment_1") as run:
            run.log_param(learning_rate=0.01)
            run.log(accuracy=0.91)

        print(tracker.runs())

    With a custom database path::

        tracker = Tracker(db_path="~/projects/my_model/experiments.db")
    """

    def __init__(self, db_path: str | Path = "mlsyskit.db") -> None:
        self._store = Store(db_path)

    # ------------------------------------------------------------------
    # Creating runs
    # ------------------------------------------------------------------

    def run(self, name: str) -> Run:
        """
        Start a new experiment run.

        Must be used as a context manager. The run is automatically
        marked as 'completed' on clean exit, or 'failed' if an
        exception is raised inside the block.

        Parameters
        ----------
        name : a human-readable identifier for this run.
               Does not need to be unique, but keeping names unique
               makes querying cleaner.

        Returns
        -------
        Run
            A Run context manager instance.

        Examples
        --------
        ::

            with tracker.run("random_forest_v2") as run:
                run.log_param(n_estimators=200, max_depth=10)
                model.fit(X_train, y_train)
                run.log(accuracy=model.score(X_test, y_test))
                run.log_artifact("rf_model.pkl")
                run.tag("tree-based", "tuning")
        """
        return Run(name=name, store=self._store)

    # ------------------------------------------------------------------
    # Querying runs
    # ------------------------------------------------------------------

    def runs(self, tag: str | None = None) -> pd.DataFrame:
        """
        Return all runs as a DataFrame.

        Parameters
        ----------
        tag : optional tag to filter by (e.g. ``"baseline"``)

        Returns
        -------
        pd.DataFrame
            Columns: id, name, status, started_at, ended_at,
            duration_s, python_version, platform, mlsyskit_version.
            Sorted by started_at descending.

        Examples
        --------
        ::

            tracker.runs()                  # all runs
            tracker.runs(tag="baseline")    # only tagged runs
        """
        data = self._store.list_runs(tag=tag)
        if not data:
            return pd.DataFrame()
        return pd.DataFrame(data)

    def get(self, run_id_or_name: str) -> dict[str, Any] | None:
        """
        Get full details for a single run.

        Returns a dict with keys: id, name, status, started_at,
        ended_at, duration_s, params, metrics, tags, artifacts.
        Returns None if the run doesn't exist.

        Parameters
        ----------
        run_id_or_name : the run's UUID or its human-readable name

        Examples
        --------
        ::

            run_data = tracker.get("logreg_baseline")
            print(run_data["metrics"])
        """
        return self._store.get_full_run_data(run_id_or_name)

    def best(
        self,
        metric: str,
        n: int = 5,
        higher_is_better: bool = True,
    ) -> pd.DataFrame:
        """
        Return the top N completed runs sorted by a metric.

        Parameters
        ----------
        metric           : metric name to sort by (e.g. ``"accuracy"``)
        n                : number of runs to return (default: 5)
        higher_is_better : True for accuracy/F1, False for loss/RMSE

        Returns
        -------
        pd.DataFrame
            Top runs with a ``metric_value`` column for the sorted metric.

        Examples
        --------
        ::

            tracker.best("accuracy")               # top 5 by accuracy
            tracker.best("loss", higher_is_better=False, n=3)
        """
        data = self._store.get_runs_with_metric(
            metric_key=metric,
            n=n,
            higher_is_better=higher_is_better,
        )
        if not data:
            return pd.DataFrame()
        return pd.DataFrame(data)

    def compare(self, run_names: list[str]) -> pd.DataFrame:
        """
        Compare multiple runs side by side.

        Returns a DataFrame with one column per run and rows for
        every param and metric across all specified runs.

        Parameters
        ----------
        run_names : list of run names or UUIDs to compare

        Returns
        -------
        pd.DataFrame
            Index: param/metric names. Columns: run names.

        Examples
        --------
        ::

            df = tracker.compare(["logreg_v1", "logreg_v2", "rf_baseline"])
            print(df)
        """
        if not run_names:
            return pd.DataFrame()

        records: dict[str, dict] = {}

        for name in run_names:
            data = self._store.get_full_run_data(name)
            if data is None:
                continue
            col: dict[str, Any] = {}
            col["status"] = data.get("status")
            col["duration_s"] = data.get("duration_s")
            for k, v in data.get("params", {}).items():
                col[f"param:{k}"] = v
            for k, v in data.get("metrics", {}).items():
                col[f"metric:{k}"] = v
            records[data["name"]] = col

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df.index.name = "key"
        return df

    def delete(self, run_id_or_name: str) -> None:
        """
        Permanently delete a run and all its data.

        Parameters
        ----------
        run_id_or_name : the run's UUID or human-readable name
        """
        run = self._store.get_run(run_id_or_name)
        if run is None:
            raise KeyError(f"No run found with id or name: '{run_id_or_name}'")
        self._store.delete_run(run["id"])

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report(
        self,
        output: str | Path = "mlsyskit_report.html",
        runs: list[str] | None = None,
    ) -> Path:
        """
        Generate a self-contained HTML report.

        The report opens in any browser with no internet connection required.
        It includes a runs table, metric comparisons, and param diffs.

        Parameters
        ----------
        output : path to write the HTML file (default: ``mlsyskit_report.html``)
        runs   : optional list of run names/ids to include.
                 If omitted, all runs are included.

        Returns
        -------
        Path
            The path to the generated report file.

        Examples
        --------
        ::

            tracker.report()                                     # all runs
            tracker.report(output="reports/v2_comparison.html") # custom path
            tracker.report(runs=["v1", "v2"])                   # specific runs
        """
        from mlsyskit.tracker._report import generate_report

        out = Path(output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        if runs:
            run_data = [
                self._store.get_full_run_data(r)
                for r in runs
                if self._store.get_full_run_data(r) is not None
            ]
        else:
            run_ids = [r["id"] for r in self._store.list_runs()]
            run_data = [self._store.get_full_run_data(rid) for rid in run_ids]
            run_data = [r for r in run_data if r is not None]

        generate_report(run_data=run_data, output_path=out)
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
