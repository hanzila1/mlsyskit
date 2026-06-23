"""Tests for mlsyskit.llm._store — the SQLite persistence layer."""

import pytest
from mlsyskit.llm._store import Store


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "test.db")


class TestExperimentLifecycle:
    def test_create_and_get_experiment(self, store):
        store.create_experiment("e1", "my_exp", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        exp = store.get_experiment("e1")
        assert exp is not None
        assert exp["name"] == "my_exp"
        assert exp["status"] == "running"

    def test_get_by_name(self, store):
        store.create_experiment("e1", "named_exp", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        exp = store.get_experiment("named_exp")
        assert exp["id"] == "e1"

    def test_get_not_found_returns_none(self, store):
        assert store.get_experiment("ghost") is None

    def test_finish_success(self, store):
        store.create_experiment("e1", "test", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.finish_experiment("e1", "success", "2024-01-01T00:01:00+00:00",
                                1250.5, model="gpt-4o", provider="openai")
        exp = store.get_experiment("e1")
        assert exp["status"] == "success"
        assert exp["latency_ms"] == pytest.approx(1250.5)
        assert exp["model"] == "gpt-4o"

    def test_finish_error_records_message(self, store):
        store.create_experiment("e1", "test", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.finish_experiment("e1", "error", "2024-01-01T00:00:01+00:00",
                                100.0, error="Rate limit exceeded")
        exp = store.get_experiment("e1")
        assert exp["status"] == "error"
        assert "Rate limit" in exp["error"]

    def test_list_experiments_empty(self, store):
        assert store.list_experiments() == []

    def test_list_experiments_all(self, store):
        for i in range(3):
            store.create_experiment(f"e{i}", f"run_{i}", "2024-01-01T00:00:00+00:00",
                                    "3.11", "Linux", "0.1.0")
        assert len(store.list_experiments()) == 3

    def test_list_filter_by_tag(self, store):
        store.create_experiment("e1", "tagged", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.create_experiment("e2", "untagged", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.add_tags("e1", ["rag"])
        results = store.list_experiments(tag="rag")
        assert len(results) == 1
        assert results[0]["id"] == "e1"

    def test_list_filter_by_model(self, store):
        store.create_experiment("e1", "a", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.create_experiment("e2", "b", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.finish_experiment("e1", "success", "2024-01-01T00:00:01+00:00",
                                100.0, model="gpt-4o")
        store.finish_experiment("e2", "success", "2024-01-01T00:00:01+00:00",
                                100.0, model="claude-3-5-sonnet-20241022")
        results = store.list_experiments(model="gpt-4o")
        assert len(results) == 1

    def test_delete_cascades(self, store):
        store.create_experiment("e1", "test", "2024-01-01T00:00:00+00:00",
                                "3.11", "Linux", "0.1.0")
        store.log_prompt("e1", "tmpl", "rendered", {"k": "v"})
        store.log_response("e1", "answer", 10, 5, 0.001, "stop")
        store.add_tags("e1", ["tag1"])
        store.delete_experiment("e1")
        assert store.get_experiment("e1") is None
        assert store.get_prompt("e1") is None
        assert store.get_response("e1") is None
        assert store.get_tags("e1") == []


class TestPrompts:
    def test_log_and_get_prompt(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.log_prompt("e1", "Hello {name}", "Hello Alice", {"name": "Alice"})
        p = store.get_prompt("e1")
        assert p["template"] == "Hello {name}"
        assert p["rendered"] == "Hello Alice"
        assert p["input_vars"]["name"] == "Alice"

    def test_prompt_none_if_not_logged(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        assert store.get_prompt("e1") is None

    def test_prompt_no_vars(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.log_prompt("e1", "What is 2+2?", "What is 2+2?", None)
        p = store.get_prompt("e1")
        assert p["input_vars"] is None


class TestResponses:
    def test_log_and_get_response(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.log_response("e1", "The answer is 42", 20, 8, 0.00028, "stop")
        r = store.get_response("e1")
        assert r["content"] == "The answer is 42"
        assert r["input_tokens"] == 20
        assert r["output_tokens"] == 8
        assert r["total_tokens"] == 28
        assert r["cost_usd"] == pytest.approx(0.00028)
        assert r["finish_reason"] == "stop"

    def test_response_none_if_not_logged(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        assert store.get_response("e1") is None


class TestTags:
    def test_add_and_get_tags(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.add_tags("e1", ["rag", "v2", "gpt4o"])
        tags = store.get_tags("e1")
        assert set(tags) == {"rag", "v2", "gpt4o"}

    def test_duplicate_tags_ignored(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.add_tags("e1", ["rag"])
        store.add_tags("e1", ["rag"])
        assert store.get_tags("e1").count("rag") == 1

    def test_empty_tags(self, store):
        store.create_experiment("e1", "t", "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        assert store.get_tags("e1") == []


class TestCostSummary:
    def _make_exp(self, store, eid, name, model, cost, inp, out):
        store.create_experiment(eid, name, "2024-01-01T00:00:00+00:00",
                                "3.11", "L", "0.1")
        store.finish_experiment(eid, "success", "2024-01-01T00:01:00+00:00",
                                500.0, model=model, provider="openai")
        store.log_response(eid, "response", inp, out, cost, "stop")

    def test_cost_summary_totals(self, store):
        self._make_exp(store, "e1", "r1", "gpt-4o", 0.01, 100, 50)
        self._make_exp(store, "e2", "r2", "gpt-4o", 0.02, 200, 80)
        summary = store.cost_summary()
        assert summary["total"]["total_cost"] == pytest.approx(0.03)
        assert summary["total"]["n_experiments"] == 2

    def test_cost_summary_by_model(self, store):
        self._make_exp(store, "e1", "r1", "gpt-4o",       0.01, 100, 50)
        self._make_exp(store, "e2", "r2", "gpt-4o-mini",  0.002, 100, 50)
        summary = store.cost_summary()
        models = {r["model"] for r in summary["by_model"]}
        assert "gpt-4o" in models
        assert "gpt-4o-mini" in models

    def test_cost_summary_empty(self, store):
        summary = store.cost_summary()
        assert summary["total"].get("total_cost") is None
        assert summary["by_model"] == []
