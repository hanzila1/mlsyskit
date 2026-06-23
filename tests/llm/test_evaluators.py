"""Tests for mlsyskit.llm._evaluators — all four built-in evaluators."""

import pytest
from mlsyskit.llm._evaluators import (
    EvalScore, evaluator, get_evaluator, list_evaluators, score
)


class TestEvalScore:
    def test_repr_pass(self):
        s = EvalScore(passed=True, score=0.9, reasoning="ok", evaluator="exact")
        assert "PASS" in repr(s)

    def test_repr_fail(self):
        s = EvalScore(passed=False, score=0.0, reasoning="nope", evaluator="exact")
        assert "FAIL" in repr(s)


class TestExactEvaluator:
    def test_exact_match(self):
        result = score("exact", "positive", "positive")
        assert result.passed is True
        assert result.score == 1.0

    def test_case_insensitive(self):
        result = score("exact", "POSITIVE", "positive")
        assert result.passed is True

    def test_strip_whitespace(self):
        result = score("exact", "  positive  ", "positive")
        assert result.passed is True

    def test_no_match(self):
        result = score("exact", "The sentiment is positive", "positive")
        assert result.passed is False
        assert result.score == 0.0

    def test_reasoning_on_fail(self):
        result = score("exact", "wrong", "correct")
        assert "correct" in result.reasoning.lower() or "wrong" in result.reasoning.lower()

    def test_empty_strings(self):
        result = score("exact", "", "")
        assert result.passed is True

    def test_numeric_labels(self):
        result = score("exact", "1", "1")
        assert result.passed is True


class TestContainsEvaluator:
    def test_single_term_found(self):
        result = score("contains", "You can reset your password via email", "password")
        assert result.passed is True

    def test_single_term_missing(self):
        result = score("contains", "Please contact support", "password")
        assert result.passed is False

    def test_must_contain_all(self):
        result = score("contains",
                       "Your refund will arrive in 3-5 business days",
                       "irrelevant",
                       must_contain=["refund", "3-5 business days"])
        assert result.passed is True

    def test_must_contain_missing_one(self):
        result = score("contains",
                       "Your refund is being processed",
                       "irrelevant",
                       must_contain=["refund", "3-5 business days"])
        assert result.passed is False
        assert result.score == pytest.approx(0.5)

    def test_must_contain_any_mode(self):
        result = score("contains",
                       "Please call us",
                       "irrelevant",
                       must_contain=["email", "call", "chat"],
                       mode="any")
        assert result.passed is True

    def test_must_contain_any_none_found(self):
        result = score("contains",
                       "Please visit our office",
                       "irrelevant",
                       must_contain=["email", "call", "chat"],
                       mode="any")
        assert result.passed is False

    def test_case_insensitive_default(self):
        result = score("contains", "REFUND ISSUED", "refund")
        assert result.passed is True

    def test_case_sensitive_option(self):
        result = score("contains", "REFUND ISSUED", "refund", case_sensitive=True)
        assert result.passed is False

    def test_partial_score_reported(self):
        result = score("contains",
                       "refund only",
                       "irrelevant",
                       must_contain=["refund", "48 hours", "email"])
        assert 0 < result.score < 1.0


class TestRegexEvaluator:
    def test_date_pattern_match(self):
        result = score("regex", "The date is 2024-01-15",
                       "irrelevant", pattern=r"\d{4}-\d{2}-\d{2}")
        assert result.passed is True

    def test_date_pattern_no_match(self):
        result = score("regex", "The date is January 15th",
                       "irrelevant", pattern=r"\d{4}-\d{2}-\d{2}")
        assert result.passed is False

    def test_email_pattern(self):
        result = score("regex",
                       "Contact us at help@example.com",
                       "irrelevant",
                       pattern=r"[\w.+-]+@[\w-]+\.[\w.]+")
        assert result.passed is True

    def test_case_insensitive_by_default(self):
        result = score("regex", "STATUS: ACTIVE", "irrelevant",
                       pattern=r"status: active")
        assert result.passed is True

    def test_invalid_pattern_returns_fail(self):
        result = score("regex", "anything", "irrelevant", pattern=r"[invalid")
        assert result.passed is False
        assert "invalid" in result.reasoning.lower()

    def test_uses_expected_as_pattern_fallback(self):
        result = score("regex", "hello world", r"hello \w+")
        assert result.passed is True

    def test_match_group_in_reasoning(self):
        result = score("regex", "Order #12345 confirmed",
                       "irrelevant", pattern=r"#\d+")
        assert result.passed is True
        assert "#12345" in result.reasoning


class TestRubricEvaluator:
    def _make_judge(self, verdict: str, score_val: float, reasoning: str):
        """Create a mock judge function."""
        response = f"VERDICT: {verdict}\nSCORE: {score_val}\nREASONING: {reasoning}"
        return lambda prompt: response

    def test_rubric_pass(self):
        judge = self._make_judge("PASS", 0.9, "Response is concise and accurate")
        result = score("rubric",
                       "AI stands for Artificial Intelligence.",
                       "Is it accurate and under 10 words?",
                       judge_fn=judge)
        assert result.passed is True
        assert result.score == pytest.approx(0.9)
        assert "concise" in result.reasoning

    def test_rubric_fail(self):
        judge = self._make_judge("FAIL", 0.2, "Response is too long and vague")
        result = score("rubric",
                       "A" * 500,
                       "Is it under 50 words?",
                       judge_fn=judge)
        assert result.passed is False
        assert result.score == pytest.approx(0.2)

    def test_rubric_no_judge_returns_fail(self):
        result = score("rubric", "response", "Is it good?")
        assert result.passed is False
        assert "judge_fn" in result.reasoning

    def test_rubric_judge_exception_returns_fail(self):
        def failing_judge(prompt):
            raise ConnectionError("API down")
        result = score("rubric", "response", "Is it good?", judge_fn=failing_judge)
        assert result.passed is False
        assert "failed" in result.reasoning.lower()

    def test_rubric_score_clamped(self):
        judge = self._make_judge("PASS", 999.0, "great")
        result = score("rubric", "answer", "rubric", judge_fn=judge)
        assert result.score <= 1.0

    def test_rubric_malformed_response(self):
        judge = lambda p: "This is not in the expected format at all"
        result = score("rubric", "response", "Is it good?", judge_fn=judge)
        # Should not raise — should gracefully handle
        assert isinstance(result.passed, bool)


class TestCustomEvaluator:
    def test_register_and_use_custom_evaluator(self):
        @evaluator("test_length_check")
        def length_check(response, expected, max_words=50, **kwargs):
            words = len(response.split())
            if words <= max_words:
                return True, 1.0, f"Response has {words} words (max {max_words})"
            return False, 0.5, f"Response has {words} words, exceeds max {max_words}"

        result = score("test_length_check", "This is a short response", "irrelevant",
                       max_words=10)
        assert result.passed is True
        assert result.evaluator == "test_length_check"

    def test_unknown_evaluator_raises(self):
        with pytest.raises(ValueError, match="Unknown evaluator"):
            score("does_not_exist", "response", "expected")

    def test_list_evaluators_includes_builtins(self):
        evals = list_evaluators()
        assert "exact" in evals
        assert "contains" in evals
        assert "regex" in evals
        assert "rubric" in evals


class TestScoreFunction:
    def test_score_returns_eval_score(self):
        result = score("exact", "positive", "positive")
        assert isinstance(result, EvalScore)

    def test_score_clamps_to_0_1(self):
        @evaluator("_test_out_of_range")
        def out_of_range(response, expected, **kwargs):
            return True, 5.0, "over range"

        result = score("_test_out_of_range", "r", "e")
        assert result.score == 1.0

    def test_evaluator_name_recorded(self):
        result = score("contains", "the answer is here", "answer")
        assert result.evaluator == "contains"
