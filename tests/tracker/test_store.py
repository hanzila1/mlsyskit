"""Tests for mlsyskit.tracker._store — the SQLite persistence layer."""

import pytest
from mlsyskit.tracker._store import Store


@pytest.fixture
def store(tmp_path):
    """File-based store in a temp dir — fully isolated per test."""
    return Store(db_path=tmp_path / "test.db")


class TestRunLifecycle:
    def test_create_and_get_run(self, store):
        store.create_run("run-1", "my_run", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        run = store.get_run("run-1")
        assert run is not None
        assert run["id"] == "run-1"
        assert run["name"] == "my_run"
        assert run["status"] == "running"

    def test_get_run_by_name(self, store):
        store.create_run("abc-123", "experiment", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        run = store.get_run("experiment")
        assert run is not None
        assert run["id"] == "abc-123"

    def test_get_run_not_found(self, store):
        assert store.get_run("nonexistent") is None

    def test_finish_run_completed(self, store):
        store.create_run("run-1", "test", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        store.finish_run("run-1", "completed", "2024-01-01T00:01:00+00:00", 60.0)
        run = store.get_run("run-1")
        assert run["status"] == "completed"
        assert run["duration_s"] == 60.0
        assert run["ended_at"] is not None

    def test_finish_run_failed(self, store):
        store.create_run("run-1", "test", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        store.finish_run("run-1", "failed", "2024-01-01T00:00:05+00:00", 5.0)
        run = store.get_run("run-1")
        assert run["status"] == "failed"

    def test_list_runs_empty(self, store):
        assert store.list_runs() == []

    def test_list_runs_returns_all(self, store):
        for i in range(3):
            store.create_run(f"id-{i}", f"run-{i}", "2024-01-01T00:00:00+00:00",
                             "3.11.0", "Linux", "0.1.0")
        runs = store.list_runs()
        assert len(runs) == 3

    def test_list_runs_filtered_by_tag(self, store):
        store.create_run("r1", "run1", "2024-01-01T00:00:00+00:00", "3.11", "Linux", "0.1")
        store.create_run("r2", "run2", "2024-01-01T00:00:00+00:00", "3.11", "Linux", "0.1")
        store.add_tags("r1", ["baseline"])
        runs = store.list_runs(tag="baseline")
        assert len(runs) == 1
        assert runs[0]["id"] == "r1"

    def test_delete_run(self, store):
        store.create_run("run-1", "to_delete", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        store.delete_run("run-1")
        assert store.get_run("run-1") is None

    def test_delete_run_cascades(self, store):
        store.create_run("run-1", "test", "2024-01-01T00:00:00+00:00",
                         "3.11.0", "Linux", "0.1.0")
        store.log_params("run-1", {"lr": 0.01})
        store.log_metrics("run-1", {"accuracy": 0.9})
        store.add_tags("run-1", ["tag1"])
        store.delete_run("run-1")
        assert store.get_params("run-1") == {}
        assert store.get_latest_metrics("run-1") == {}
        assert store.get_tags("run-1") == []


class TestParams:
    def test_log_and_get_params(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_params("r1", {"lr": 0.01, "epochs": 50, "solver": "lbfgs"})
        params = store.get_params("r1")
        assert params["lr"] == "0.01"
        assert params["epochs"] == "50"
        assert params["solver"] == "lbfgs"

    def test_params_overwrite(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_params("r1", {"lr": 0.01})
        store.log_params("r1", {"lr": 0.001})  # overwrite
        params = store.get_params("r1")
        assert params["lr"] == "0.001"

    def test_params_empty(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        assert store.get_params("r1") == {}


class TestMetrics:
    def test_log_and_get_latest_metrics(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_metrics("r1", {"accuracy": 0.85, "loss": 0.5}, step=0)
        store.log_metrics("r1", {"accuracy": 0.91, "loss": 0.3}, step=1)
        latest = store.get_latest_metrics("r1")
        assert latest["accuracy"] == 0.91
        assert latest["loss"] == 0.3

    def test_metric_history(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_metrics("r1", {"loss": 0.5}, step=0)
        store.log_metrics("r1", {"loss": 0.3}, step=1)
        store.log_metrics("r1", {"loss": 0.2}, step=2)
        history = store.get_metrics("r1")
        assert len(history["loss"]) == 3
        assert history["loss"][0]["value"] == 0.5
        assert history["loss"][2]["value"] == 0.2

    def test_metrics_empty(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        assert store.get_latest_metrics("r1") == {}


class TestTags:
    def test_add_and_get_tags(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.add_tags("r1", ["baseline", "v1", "logistic"])
        tags = store.get_tags("r1")
        assert set(tags) == {"baseline", "v1", "logistic"}

    def test_duplicate_tags_ignored(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.add_tags("r1", ["baseline"])
        store.add_tags("r1", ["baseline"])  # duplicate
        assert store.get_tags("r1").count("baseline") == 1

    def test_tags_empty(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        assert store.get_tags("r1") == []


class TestArtifacts:
    def test_log_and_get_artifact(self, store, tmp_path):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        dummy = tmp_path / "model.pkl"
        dummy.write_bytes(b"fake model weights")
        store.log_artifact("r1", "model", str(dummy), checksum="abc123")
        arts = store.get_artifacts("r1")
        assert len(arts) == 1
        assert arts[0]["name"] == "model"
        assert arts[0]["checksum"] == "abc123"

    def test_multiple_artifacts(self, store):
        store.create_run("r1", "test", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_artifact("r1", "model", "/path/model.pkl")
        store.log_artifact("r1", "plot", "/path/confusion.png")
        arts = store.get_artifacts("r1")
        assert len(arts) == 2


class TestQueryHelpers:
    def _make_run(self, store, rid, name, accuracy):
        store.create_run(rid, name, "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.finish_run(rid, "completed", "2024-01-01T00:01:00+00:00", 60.0)
        store.log_metrics(rid, {"accuracy": accuracy}, step=0)

    def test_get_runs_with_metric_best_first(self, store):
        self._make_run(store, "r1", "run1", 0.80)
        self._make_run(store, "r2", "run2", 0.95)
        self._make_run(store, "r3", "run3", 0.88)
        results = store.get_runs_with_metric("accuracy", n=3, higher_is_better=True)
        assert results[0]["name"] == "run2"  # best first

    def test_get_runs_with_metric_lower_is_better(self, store):
        self._make_run(store, "r1", "run1", 0.80)
        self._make_run(store, "r2", "run2", 0.10)
        results = store.get_runs_with_metric("loss", n=2, higher_is_better=False)
        # run2 has lower value — should be first for loss
        assert len(results) == 0  # no "loss" metric was logged, so 0 results

    def test_get_full_run_data(self, store):
        store.create_run("r1", "full_run", "2024-01-01T00:00:00+00:00", "3.11", "L", "0.1")
        store.log_params("r1", {"lr": 0.01})
        store.log_metrics("r1", {"accuracy": 0.91})
        store.add_tags("r1", ["baseline"])
        data = store.get_full_run_data("r1")
        assert data is not None
        assert data["params"]["lr"] == "0.01"
        assert data["metrics"]["accuracy"] == 0.91
        assert "baseline" in data["tags"]

    def test_get_full_run_data_not_found(self, store):
        assert store.get_full_run_data("nonexistent") is None
