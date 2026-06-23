"""Integration tests for mlsyskit.tracker.Tracker — the public API."""

import pytest
from mlsyskit.tracker import Tracker


@pytest.fixture
def tracker(tmp_path):
    """File-based tracker in a temp dir — fully isolated per test."""
    return Tracker(db_path=tmp_path / "test.db")


class TestTrackerRun:
    def test_basic_run_completes(self, tracker):
        with tracker.run("test_run") as run:
            run.log_param(lr=0.01)
            run.log(accuracy=0.91)
        data = tracker.get("test_run")
        assert data["status"] == "completed"

    def test_run_captures_duration(self, tracker):
        with tracker.run("timed") as run:
            run.log(loss=0.5)
        data = tracker.get("timed")
        assert data["duration_s"] is not None
        assert data["duration_s"] >= 0

    def test_run_marks_failed_on_exception(self, tracker):
        with pytest.raises(ValueError):
            with tracker.run("failing_run") as run:
                run.log(accuracy=0.5)
                raise ValueError("training exploded")
        data = tracker.get("failing_run")
        assert data["status"] == "failed"

    def test_run_logs_params_and_metrics(self, tracker):
        with tracker.run("full") as run:
            run.log_param(lr=0.01, batch_size=32)
            run.log(accuracy=0.91, loss=0.23)
        data = tracker.get("full")
        assert data["params"]["lr"] == "0.01"
        assert data["metrics"]["accuracy"] == 0.91

    def test_run_tags(self, tracker):
        with tracker.run("tagged") as run:
            run.tag("baseline", "v1")
        data = tracker.get("tagged")
        assert "baseline" in data["tags"]
        assert "v1" in data["tags"]

    def test_log_outside_context_raises(self, tracker):
        run_ctx = tracker.run("oops")
        run_ctx.__enter__()
        run_ctx.__exit__(None, None, None)
        with pytest.raises(RuntimeError, match="outside of a 'with tracker.run\\(\\)'"):
            run_ctx.log(accuracy=0.9)

    def test_run_id_is_uuid(self, tracker):
        import uuid
        with tracker.run("id_test") as run:
            run_id = run.id
        uuid.UUID(run_id)  # raises if not valid UUID


class TestTrackerQuery:
    def _make_run(self, tracker, name, accuracy, tags=None):
        with tracker.run(name) as run:
            run.log_param(lr=0.01)
            run.log(accuracy=accuracy)
            if tags:
                run.tag(*tags)

    def test_runs_returns_dataframe(self, tracker):
        self._make_run(tracker, "r1", 0.80)
        self._make_run(tracker, "r2", 0.90)
        df = tracker.runs()
        assert len(df) == 2
        assert "name" in df.columns

    def test_runs_filtered_by_tag(self, tracker):
        self._make_run(tracker, "r1", 0.80, tags=["baseline"])
        self._make_run(tracker, "r2", 0.90)
        df = tracker.runs(tag="baseline")
        assert len(df) == 1
        assert df.iloc[0]["name"] == "r1"

    def test_runs_empty_returns_empty_df(self, tracker):
        df = tracker.runs()
        assert len(df) == 0

    def test_best_returns_top_n(self, tracker):
        self._make_run(tracker, "a", 0.70)
        self._make_run(tracker, "b", 0.95)
        self._make_run(tracker, "c", 0.85)
        df = tracker.best("accuracy", n=2)
        assert len(df) == 2
        assert df.iloc[0]["name"] == "b"

    def test_compare_returns_diff(self, tracker):
        self._make_run(tracker, "r1", 0.80)
        self._make_run(tracker, "r2", 0.92)
        df = tracker.compare(["r1", "r2"])
        assert "r1" in df.columns
        assert "r2" in df.columns
        assert "metric:accuracy" in df.index

    def test_compare_empty_list(self, tracker):
        df = tracker.compare([])
        assert len(df) == 0

    def test_delete_removes_run(self, tracker):
        self._make_run(tracker, "to_delete", 0.5)
        tracker.delete("to_delete")
        assert tracker.get("to_delete") is None

    def test_delete_nonexistent_raises(self, tracker):
        with pytest.raises(KeyError):
            tracker.delete("does_not_exist")


class TestTrackerReport:
    def test_report_generates_html(self, tracker, tmp_path):
        with tracker.run("r1") as run:
            run.log_param(lr=0.01)
            run.log(accuracy=0.91)
        out = tmp_path / "report.html"
        result = tracker.report(output=out)
        assert result == out
        assert out.exists()
        content = out.read_text()
        assert "mlsyskit" in content
        assert "r1" in content

    def test_report_specific_runs(self, tracker, tmp_path):
        with tracker.run("included") as run:
            run.log(accuracy=0.91)
        with tracker.run("excluded") as run:
            run.log(accuracy=0.50)
        out = tmp_path / "partial.html"
        tracker.report(output=out, runs=["included"])
        content = out.read_text()
        assert "included" in content

    def test_report_empty_tracker(self, tracker, tmp_path):
        out = tmp_path / "empty.html"
        tracker.report(output=out)
        assert out.exists()
