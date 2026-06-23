"""Tests for mlsyskit.llm._dataset — Dataset, EvalResult, ComparisonResult."""

import json
import pytest
from pathlib import Path
from mlsyskit.llm import Dataset, EvalResult, ComparisonResult


# ---------------------------------------------------------------------------
# Shared model functions for testing
# ---------------------------------------------------------------------------

def echo_model(prompt: str) -> str:
    """Returns the last word of the prompt — used for exact match tests."""
    return prompt.strip().split()[-1]


def positive_model(prompt: str) -> str:
    """Always returns 'positive'."""
    return "positive"


def contains_model(prompt: str) -> str:
    """Returns a response containing 'refund' and 'email'."""
    return "We will process your refund and send confirmation to your email."


def failing_model(prompt: str) -> str:
    """Returns something that never passes."""
    return "I don't know."


def error_model(prompt: str) -> str:
    """Always raises an exception."""
    raise ConnectionError("API unavailable")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ds(tmp_path):
    """A fresh dataset with 3 examples."""
    d = Dataset.create("test_evals", db_path=tmp_path / "test.db")
    d.add("The food was amazing!", expected="positive", tags=["easy"])
    d.add("Terrible experience.", expected="negative", tags=["easy"])
    d.add("It was okay I guess.", expected="neutral", tags=["hard"])
    return d


@pytest.fixture
def support_ds(tmp_path):
    """A dataset for contains-style evaluation."""
    d = Dataset.create("support_evals", db_path=tmp_path / "test.db")
    d.add("I want a refund",
          expected="Must mention refund process",
          must_contain_hint="refund")
    d.add("How do I contact support?",
          expected="Must mention email",
          must_contain_hint="email")
    return d


# ---------------------------------------------------------------------------
# Dataset creation
# ---------------------------------------------------------------------------

class TestDatasetCreation:
    def test_create_new_dataset(self, tmp_path):
        ds = Dataset.create("my_evals", db_path=tmp_path / "t.db")
        assert ds.name == "my_evals"
        assert ds.size() == 0

    def test_create_with_description(self, tmp_path):
        ds = Dataset.create("evals", description="Q1 test cases",
                            db_path=tmp_path / "t.db")
        assert ds.name == "evals"

    def test_load_existing_dataset(self, tmp_path):
        Dataset.create("persistent", db_path=tmp_path / "t.db")
        loaded = Dataset.load("persistent", db_path=tmp_path / "t.db")
        assert loaded.name == "persistent"

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(KeyError, match="persistent"):
            Dataset.load("persistent", db_path=tmp_path / "t.db")

    def test_repr(self, ds):
        assert "test_evals" in repr(ds)
        assert "3" in repr(ds)


class TestDatasetFromCSV:
    def test_from_csv(self, tmp_path):
        csv_path = tmp_path / "evals.csv"
        csv_path.write_text(
            "input,expected\n"
            "Good product,positive\n"
            "Bad service,negative\n"
        )
        ds = Dataset.from_csv(csv_path, db_path=tmp_path / "t.db")
        assert ds.size() == 2

    def test_from_csv_custom_columns(self, tmp_path):
        csv_path = tmp_path / "evals.csv"
        csv_path.write_text(
            "message,label\n"
            "Great!,positive\n"
        )
        ds = Dataset.from_csv(csv_path, input_col="message",
                               expected_col="label",
                               db_path=tmp_path / "t.db")
        assert ds.size() == 1

    def test_from_csv_wrong_columns_raises(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("col_a,col_b\nvalue1,value2\n")
        with pytest.raises(ValueError, match="input"):
            Dataset.from_csv(csv_path, db_path=tmp_path / "t.db")


class TestDatasetFromJSON:
    def test_from_json(self, tmp_path):
        json_path = tmp_path / "evals.json"
        json_path.write_text(json.dumps([
            {"input": "Great!", "expected": "positive"},
            {"input": "Terrible!", "expected": "negative", "tags": ["hard"]},
        ]))
        ds = Dataset.from_json(json_path, db_path=tmp_path / "t.db")
        assert ds.size() == 2

    def test_from_json_missing_keys_raises(self, tmp_path):
        json_path = tmp_path / "bad.json"
        json_path.write_text(json.dumps([{"text": "hello"}]))
        with pytest.raises(ValueError, match="input"):
            Dataset.from_json(json_path, db_path=tmp_path / "t.db")

    def test_from_json_not_list_raises(self, tmp_path):
        json_path = tmp_path / "bad.json"
        json_path.write_text(json.dumps({"input": "hello"}))
        with pytest.raises(ValueError, match="list"):
            Dataset.from_json(json_path, db_path=tmp_path / "t.db")


# ---------------------------------------------------------------------------
# Adding examples
# ---------------------------------------------------------------------------

class TestAddExamples:
    def test_add_example(self, tmp_path):
        ds = Dataset.create("e", db_path=tmp_path / "t.db")
        eid = ds.add("Hello", "World")
        assert eid is not None
        assert ds.size() == 1

    def test_add_with_tags(self, tmp_path):
        ds = Dataset.create("e", db_path=tmp_path / "t.db")
        ds.add("input", "expected", tags=["easy", "billing"])
        assert "easy" in ds.tags()
        assert "billing" in ds.tags()

    def test_empty_input_raises(self, tmp_path):
        ds = Dataset.create("e", db_path=tmp_path / "t.db")
        with pytest.raises(ValueError, match="empty"):
            ds.add("", "expected")

    def test_empty_expected_raises(self, tmp_path):
        ds = Dataset.create("e", db_path=tmp_path / "t.db")
        with pytest.raises(ValueError, match="empty"):
            ds.add("input", "")

    def test_examples_returns_dataframe(self, ds):
        df = ds.examples()
        assert len(df) == 3
        assert "input" in df.columns

    def test_examples_filtered_by_tag(self, ds):
        df = ds.examples(tags=["hard"])
        assert len(df) == 1

    def test_size(self, ds):
        assert ds.size() == 3

    def test_tags_list(self, ds):
        tags = ds.tags()
        assert "easy" in tags
        assert "hard" in tags


# ---------------------------------------------------------------------------
# Running datasets
# ---------------------------------------------------------------------------

class TestDatasetRun:
    def test_run_exact_evaluator(self, ds):
        results = ds.run(
            prompt_template="Classify: {input} Answer with one word:",
            model_fn=positive_model,
            evaluator="exact",
            name="test_run_exact",
        )
        assert isinstance(results, EvalResult)
        assert len(results.results) == 3
        assert results.n_passed == 1  # only "positive" matches

    def test_run_contains_evaluator(self, tmp_path):
        ds = Dataset.create("c", db_path=tmp_path / "t.db")
        ds.add("I want a refund", expected="refund")
        ds.add("Cancel my account", expected="cancel")
        results = ds.run(
            "{input}",
            contains_model,
            evaluator="contains",
            name="contains_run",
        )
        assert results.n_passed == 1  # only "refund" is in response

    def test_run_records_name(self, ds):
        results = ds.run("{input}", positive_model, evaluator="exact",
                         name="my_named_run")
        assert results.name == "my_named_run"

    def test_run_auto_names_if_omitted(self, ds):
        results = ds.run("{input}", positive_model, evaluator="exact")
        assert results.name is not None
        assert len(results.name) > 0

    def test_run_records_model(self, ds):
        results = ds.run("{input}", positive_model, evaluator="exact",
                         model="gpt-4o-mini")
        assert results.model == "gpt-4o-mini"

    def test_run_filtered_by_tag(self, ds):
        results = ds.run("{input}", positive_model, evaluator="exact",
                         tags=["easy"])
        assert len(results.results) == 2

    def test_run_no_input_placeholder_raises(self, ds):
        with pytest.raises(ValueError, match="input"):
            ds.run("no placeholder here", positive_model, evaluator="exact")

    def test_run_empty_dataset_raises(self, tmp_path):
        empty = Dataset.create("empty", db_path=tmp_path / "t.db")
        with pytest.raises(ValueError, match="no examples"):
            empty.run("{input}", positive_model, evaluator="exact")

    def test_run_error_model_records_failure(self, ds):
        results = ds.run("{input}", error_model, evaluator="exact",
                         name="error_run")
        assert results.n_failed == 3
        assert all(r.error is not None for r in results.results)

    def test_run_stop_on_error(self, ds):
        with pytest.raises(ConnectionError):
            ds.run("{input}", error_model, evaluator="exact",
                   stop_on_error=True)

    def test_run_with_must_contain(self, tmp_path):
        ds = Dataset.create("mc", db_path=tmp_path / "t.db")
        ds.add("refund request", expected="anything")
        results = ds.run(
            "{input}",
            contains_model,
            evaluator="contains",
            must_contain=["refund", "email"],
        )
        assert results.n_passed == 1

    def test_run_stores_history(self, ds):
        ds.run("{input}", positive_model, evaluator="exact", name="r1")
        ds.run("{input}", positive_model, evaluator="exact", name="r2")
        runs_df = ds.runs()
        assert len(runs_df) == 2

    def test_tracker_integration(self, tmp_path):
        from mlsyskit.llm import Tracker
        tracker = Tracker(db_path=tmp_path / "test.db")
        ds = Dataset.create("tracked", db_path=tmp_path / "test.db",
                            tracker=tracker)
        ds.add("input", expected="positive")
        ds.run("{input}", positive_model, evaluator="exact", name="tracked_run")
        exps = tracker.experiments(tag="dataset-run")
        assert len(exps) == 1


# ---------------------------------------------------------------------------
# EvalResult
# ---------------------------------------------------------------------------

class TestEvalResult:
    @pytest.fixture
    def result(self, ds):
        return ds.run("{input}", positive_model, evaluator="exact",
                      name="result_test")

    def test_pass_rate(self, result):
        assert 0.0 <= result.pass_rate <= 1.0

    def test_n_passed_plus_n_failed_equals_total(self, result):
        assert result.n_passed + result.n_failed == len(result.results)

    def test_failures_returns_only_failed(self, result):
        for r in result.failures():
            assert r.passed is False

    def test_passes_returns_only_passed(self, result):
        for r in result.passes():
            assert r.passed is True

    def test_table_returns_dataframe(self, result):
        df = result.table()
        assert "input" in df.columns
        assert "passed" in df.columns
        assert "response" in df.columns

    def test_summary_contains_pass_rate(self, result):
        summary = result.summary()
        assert "%" in summary
        assert result.name in summary

    def test_assert_pass_rate_passes(self, result):
        result.assert_pass_rate(min_rate=0.0)  # should not raise

    def test_assert_pass_rate_fails(self, result):
        with pytest.raises(AssertionError, match="below minimum"):
            result.assert_pass_rate(min_rate=1.0)

    def test_export_html(self, result, tmp_path):
        out = tmp_path / "results.html"
        path = result.export(out)
        assert path.exists()
        content = path.read_text()
        assert "mlsyskit" in content
        assert result.name in content

    def test_repr(self, result):
        assert result.name in repr(result)
        assert "%" in repr(result)


# ---------------------------------------------------------------------------
# ComparisonResult
# ---------------------------------------------------------------------------

class TestComparisonResult:
    @pytest.fixture
    def comparison(self, tmp_path):
        ds = Dataset.create("comp", db_path=tmp_path / "t.db")
        ds.add("Great!", expected="positive")
        ds.add("Terrible!", expected="negative")
        ds.add("Okay.", expected="neutral")

        baseline = ds.run("{input}", failing_model, evaluator="exact",
                          name="v1")
        candidate = ds.run("{input}", positive_model, evaluator="exact",
                           name="v2")
        return Dataset.compare(baseline, candidate)

    def test_compare_returns_comparison_result(self, comparison):
        assert isinstance(comparison, ComparisonResult)

    def test_improvements_identified(self, comparison):
        # positive_model returns "positive" — only the "positive" example passes
        # failing_model returns "I don't know." — nothing passes
        # So "Great!" (expected: positive) is an improvement
        impr = comparison.improvements()
        assert len(impr) >= 1
        inputs = [r["input"] for r in impr]
        assert "Great!" in inputs

    def test_regressions_empty_when_none(self, comparison):
        # Nothing that passed in v1 (everything failed) can regress in v2
        assert len(comparison.regressions()) == 0

    def test_pass_rate_delta(self, comparison):
        delta = comparison.pass_rate_delta()
        assert isinstance(delta, float)
        assert delta > 0  # candidate is better

    def test_summary_contains_deltas(self, comparison):
        summary = comparison.summary()
        assert "→" in summary
        assert "Improvements" in summary
        assert "Regressions" in summary

    def test_export_html(self, comparison, tmp_path):
        out = tmp_path / "comparison.html"
        path = comparison.export(out)
        assert path.exists()
        content = path.read_text()
        assert "mlsyskit" in content
        assert "Improvements" in content

    def test_repr(self, comparison):
        assert "v1" in repr(comparison)
        assert "v2" in repr(comparison)


# ---------------------------------------------------------------------------
# Save/load roundtrip
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_save_and_reload(self, ds, tmp_path):
        save_path = tmp_path / "exported.json"
        ds.save(save_path)
        assert save_path.exists()
        data = json.loads(save_path.read_text())
        assert data["name"] == "test_evals"
        assert len(data["examples"]) == 3

    def test_save_preserves_tags(self, tmp_path):
        ds = Dataset.create("tagged", db_path=tmp_path / "t.db")
        ds.add("input", "expected", tags=["easy", "billing"])
        save_path = tmp_path / "out.json"
        ds.save(save_path)
        data = json.loads(save_path.read_text())
        assert "easy" in data["examples"][0]["tags"]
