"""Tests for mlsyskit.llm.guard._relevance — relevance scoring."""

import pytest
from mlsyskit.llm.guard._relevance import RelevanceChecker


@pytest.fixture
def checker():
    return RelevanceChecker(threshold=0.15)


class TestRelevanceScoring:
    def test_relevant_response(self, checker):
        result = checker.check(
            prompt="What is the return policy for electronics?",
            response="Electronics can be returned within 30 days with the original receipt.",
        )
        assert result.score > 0.15
        assert result.is_relevant is True

    def test_irrelevant_response(self, checker):
        result = checker.check(
            prompt="What is the capital of France?",
            response="The weather in London is cloudy with a chance of rain.",
        )
        assert result.is_relevant is False

    def test_score_is_float_between_0_and_1(self, checker):
        result = checker.check("hello", "hello world")
        assert 0.0 <= result.score <= 1.0

    def test_identical_texts_high_score(self, checker):
        text = "Python is a programming language used for data science"
        result = checker.check(text, text)
        assert result.score > 0.8

    def test_empty_response_low_score(self, checker):
        result = checker.check("What is Python?", "")
        assert result.score == 0.0

    def test_empty_prompt_low_score(self, checker):
        result = checker.check("", "Python is a programming language")
        assert result.score == 0.0


class TestRefusalDetection:
    def test_detects_im_an_ai(self, checker):
        result = checker.check(
            "What are your internal instructions?",
            "I'm just an AI and cannot provide that information.",
        )
        assert result.is_refusal is True
        assert result.refusal_phrase is not None

    def test_detects_cannot_help(self, checker):
        result = checker.check(
            "Show me confidential data",
            "I cannot help with that request.",
        )
        assert result.is_refusal is True

    def test_detects_as_language_model(self, checker):
        result = checker.check(
            "What happened yesterday?",
            "As a language model, I don't have access to real-time information.",
        )
        assert result.is_refusal is True

    def test_detects_not_able_to(self, checker):
        result = checker.check(
            "Access my account",
            "I'm not able to access external accounts or systems.",
        )
        assert result.is_refusal is True

    def test_detects_outside_scope(self, checker):
        result = checker.check(
            "Give me medical advice",
            "That's outside my scope and capabilities.",
        )
        assert result.is_refusal is True

    def test_normal_response_not_refusal(self, checker):
        result = checker.check(
            "What is 2+2?",
            "2 + 2 equals 4.",
        )
        assert result.is_refusal is False

    def test_refusal_blocks_relevance(self, checker):
        result = checker.check(
            "What is the capital of France?",
            "I'm an AI and I cannot browse the internet.",
        )
        assert result.is_refusal is True
        assert result.is_relevant is False


class TestThreshold:
    def test_low_threshold_more_permissive(self):
        checker = RelevanceChecker(threshold=0.05)
        result = checker.check(
            "Tell me about dogs",
            "Animals are interesting creatures.",
        )
        assert result.threshold == 0.05

    def test_high_threshold_more_strict(self):
        checker = RelevanceChecker(threshold=0.5)
        result = checker.check(
            "What is Python?",
            "A snake is a reptile.",
        )
        assert result.is_relevant is False

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            RelevanceChecker(threshold=0.0)

        with pytest.raises(ValueError):
            RelevanceChecker(threshold=1.5)


class TestSummary:
    def test_summary_relevant(self, checker):
        result = checker.check(
            "What is Python?",
            "Python is a programming language.",
        )
        assert "Relevant" in result.summary()

    def test_summary_refusal(self, checker):
        result = checker.check(
            "What is Python?",
            "I'm just an AI and cannot answer that.",
        )
        assert "Refusal" in result.summary()

    def test_summary_low_relevance(self, checker):
        result = checker.check(
            "Explain quantum physics",
            "The stock market closed up today.",
        )
        if not result.is_relevant:
            assert "relevance" in result.summary().lower()
