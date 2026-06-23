"""Integration tests for mlsyskit.llm.Tracker — the full public API."""

import pytest
from mlsyskit.llm import Tracker


@pytest.fixture
def tracker(tmp_path):
    return Tracker(db_path=tmp_path / "test.db")


class TestExperimentContextManager:
    def test_basic_experiment_succeeds(self, tracker):
        with tracker.experiment("test_exp") as exp:
            exp.log_prompt("Say hello")
            exp.log_response(content="Hello!", model="gpt-4o",
                             input_tokens=5, output_tokens=3)
        data = tracker.get("test_exp")
        assert data["status"] == "success"

    def test_experiment_records_latency(self, tracker):
        with tracker.experiment("timed") as exp:
            exp.log_response(content="hi", model="gpt-4o")
        data = tracker.get("timed")
        assert data["latency_ms"] is not None
        assert data["latency_ms"] >= 0

    def test_exception_marks_error(self, tracker):
        with pytest.raises(ValueError):
            with tracker.experiment("failing") as exp:
                exp.log_prompt("test")
                raise ValueError("rate limit")
        data = tracker.get("failing")
        assert data["status"] == "error"
        assert "rate limit" in data["error"]

    def test_prompt_rendered_with_inputs(self, tracker):
        with tracker.experiment("rendered") as exp:
            exp.log_prompt("Hello {name}, you are {age}",
                           inputs={"name": "Alice", "age": 30})
            exp.log_response(content="Hi Alice", model="gpt-4o")
        data = tracker.get("rendered")
        assert data["prompt"]["rendered"] == "Hello Alice, you are 30"
        assert data["prompt"]["input_vars"]["name"] == "Alice"

    def test_cost_auto_calculated(self, tracker):
        with tracker.experiment("cost_test") as exp:
            exp.log_response(content="answer", model="gpt-4o-mini",
                             input_tokens=1000, output_tokens=500)
        data = tracker.get("cost_test")
        assert data["response"]["cost_usd"] is not None
        assert data["response"]["cost_usd"] > 0

    def test_cost_not_calculated_for_unknown_model(self, tracker):
        with tracker.experiment("unknown_model") as exp:
            exp.log_response(content="answer", model="my-private-llm",
                             input_tokens=100, output_tokens=50)
        data = tracker.get("unknown_model")
        assert data["response"]["cost_usd"] is None

    def test_manual_cost_preserved(self, tracker):
        with tracker.experiment("manual_cost") as exp:
            exp.log_response(content="hi", model="gpt-4o",
                             input_tokens=100, output_tokens=50, cost_usd=0.999)
        data = tracker.get("manual_cost")
        assert data["response"]["cost_usd"] == pytest.approx(0.999)

    def test_tags_recorded(self, tracker):
        with tracker.experiment("tagged") as exp:
            exp.log_response(content="hi", model="gpt-4o")
            exp.tag("rag", "v2", "production")
        data = tracker.get("tagged")
        assert set(data["tags"]) == {"rag", "v2", "production"}

    def test_provider_inferred_from_model(self, tracker):
        with tracker.experiment("openai_exp") as exp:
            exp.log_response(content="hi", model="gpt-4o")
        data = tracker.get("openai_exp")
        assert data["provider"] == "openai"

    def test_provider_inferred_anthropic(self, tracker):
        with tracker.experiment("claude_exp") as exp:
            exp.log_response(content="hi", model="claude-3-5-sonnet-20241022")
        data = tracker.get("claude_exp")
        assert data["provider"] == "anthropic"

    def test_logging_outside_context_raises(self, tracker):
        ctx = tracker.experiment("oops")
        ctx.__enter__()
        ctx.__exit__(None, None, None)
        with pytest.raises(RuntimeError, match="outside of a"):
            ctx.log_prompt("too late")


class TestDirectLog:
    def test_log_records_experiment(self, tracker):
        exp_id = tracker.log(
            name="direct_log",
            prompt="What is 2+2?",
            response="4",
            model="gpt-4o-mini",
            input_tokens=10,
            output_tokens=2,
        )
        assert exp_id is not None
        data = tracker.get("direct_log")
        assert data["status"] == "success"
        assert data["response"]["content"] == "4"

    def test_log_with_tags(self, tracker):
        tracker.log(name="tagged_log", prompt="p", response="r",
                    model="gpt-4o", tags=["math", "simple"])
        data = tracker.get("tagged_log")
        assert "math" in data["tags"]


class TestQuery:
    def _run(self, tracker, name, model="gpt-4o", cost=0.01,
             inp=100, out=50, tags=None):
        with tracker.experiment(name) as exp:
            exp.log_prompt("test prompt")
            exp.log_response(content="answer", model=model,
                             input_tokens=inp, output_tokens=out,
                             cost_usd=cost)
            if tags:
                exp.tag(*tags)

    def test_experiments_returns_dataframe(self, tracker):
        self._run(tracker, "e1")
        self._run(tracker, "e2")
        df = tracker.experiments()
        assert len(df) == 2

    def test_experiments_filter_by_tag(self, tracker):
        self._run(tracker, "e1", tags=["rag"])
        self._run(tracker, "e2")
        df = tracker.experiments(tag="rag")
        assert len(df) == 1
        assert df.iloc[0]["name"] == "e1"

    def test_experiments_filter_by_model(self, tracker):
        self._run(tracker, "e1", model="gpt-4o")
        self._run(tracker, "e2", model="gpt-4o-mini")
        df = tracker.experiments(model="gpt-4o")
        assert len(df) == 1

    def test_best_by_cost(self, tracker):
        self._run(tracker, "cheap", cost=0.001)
        self._run(tracker, "expensive", cost=0.999)
        df = tracker.best("cost_usd", higher_is_better=False, n=2)
        assert len(df) == 2
        assert df.iloc[0]["name"] == "cheap"

    def test_best_by_latency(self, tracker):
        self._run(tracker, "fast")
        self._run(tracker, "slow")
        df = tracker.best("latency_ms", higher_is_better=False)
        assert len(df) >= 1

    def test_compare_returns_diff(self, tracker):
        self._run(tracker, "v1", model="gpt-4o", cost=0.01)
        self._run(tracker, "v2", model="gpt-4o-mini", cost=0.001)
        df = tracker.compare(["v1", "v2"])
        assert "v1" in df.columns
        assert "v2" in df.columns
        assert "model" in df.index

    def test_compare_empty_list(self, tracker):
        df = tracker.compare([])
        assert len(df) == 0

    def test_delete_removes_experiment(self, tracker):
        self._run(tracker, "to_delete")
        tracker.delete("to_delete")
        assert tracker.get("to_delete") is None

    def test_delete_nonexistent_raises(self, tracker):
        with pytest.raises(KeyError):
            tracker.delete("ghost")


class TestCostSummary:
    def test_cost_summary_structure(self, tracker):
        with tracker.experiment("e1") as exp:
            exp.log_response(content="hi", model="gpt-4o",
                             input_tokens=100, output_tokens=50, cost_usd=0.01)
        summary = tracker.cost_summary()
        assert "total" in summary
        assert "by_model" in summary
        assert "by_tag" in summary
        assert summary["total"]["total_cost"] == pytest.approx(0.01)

    def test_cost_summary_empty(self, tracker):
        summary = tracker.cost_summary()
        assert summary["by_model"] == []


class TestReport:
    def test_report_generates_html(self, tracker, tmp_path):
        with tracker.experiment("r1") as exp:
            exp.log_prompt("Say hi")
            exp.log_response(content="Hi!", model="gpt-4o",
                             input_tokens=5, output_tokens=3)
        out = tmp_path / "report.html"
        result = tracker.report(output=out)
        assert result == out
        assert out.exists()
        content = out.read_text()
        assert "mlsyskit" in content
        assert "r1" in content
        assert "gpt-4o" in content

    def test_report_empty_tracker(self, tracker, tmp_path):
        out = tmp_path / "empty.html"
        tracker.report(output=out)
        assert out.exists()

    def test_report_specific_experiments(self, tracker, tmp_path):
        with tracker.experiment("included") as exp:
            exp.log_response(content="hi", model="gpt-4o")
        with tracker.experiment("excluded") as exp:
            exp.log_response(content="yo", model="gpt-4o-mini")
        out = tmp_path / "partial.html"
        tracker.report(output=out, experiments=["included"])
        content = out.read_text()
        assert "included" in content
