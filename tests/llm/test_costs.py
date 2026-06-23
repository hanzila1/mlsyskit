"""Tests for mlsyskit.llm._costs — pricing tables and cost calculation."""

import pytest
from mlsyskit.llm._costs import CostCalculator, ModelRate


class TestCostCalculator:
    def test_known_model_calculates_correctly(self):
        calc = CostCalculator()
        # gpt-4o: $0.0025/1k input, $0.010/1k output
        cost = calc.calculate("gpt-4o", input_tokens=1000, output_tokens=1000)
        assert cost == pytest.approx(0.0025 + 0.010, rel=1e-4)

    def test_case_insensitive_model_name(self):
        calc = CostCalculator()
        c1 = calc.calculate("gpt-4o", 500, 200)
        c2 = calc.calculate("GPT-4O", 500, 200)
        assert c1 == c2

    def test_unknown_model_returns_none(self):
        calc = CostCalculator()
        result = calc.calculate("some-fake-model-xyz", 100, 100)
        assert result is None

    def test_zero_tokens_returns_zero(self):
        calc = CostCalculator()
        cost = calc.calculate("gpt-4o-mini", 0, 0)
        assert cost == 0.0

    def test_anthropic_model(self):
        calc = CostCalculator()
        cost = calc.calculate("claude-3-5-sonnet-20241022", 1000, 1000)
        assert cost is not None
        assert cost > 0

    def test_google_model(self):
        calc = CostCalculator()
        cost = calc.calculate("gemini-1.5-flash", 1000, 1000)
        assert cost is not None
        assert cost > 0

    def test_set_custom_rate(self):
        calc = CostCalculator()
        calc.set_rate("my-custom-model", input_per_1k=0.01, output_per_1k=0.03)
        cost = calc.calculate("my-custom-model", 1000, 1000)
        assert cost == pytest.approx(0.04, rel=1e-4)

    def test_override_existing_rate(self):
        calc = CostCalculator()
        calc.set_rate("gpt-4o", input_per_1k=0.001, output_per_1k=0.001)
        cost = calc.calculate("gpt-4o", 1000, 1000)
        assert cost == pytest.approx(0.002, rel=1e-4)

    def test_custom_rates_in_constructor(self):
        calc = CostCalculator(custom_rates={"private-model": (0.005, 0.015)})
        cost = calc.calculate("private-model", 1000, 1000)
        assert cost == pytest.approx(0.020, rel=1e-4)

    def test_get_rate_known_model(self):
        calc = CostCalculator()
        rate = calc.get_rate("gpt-4o")
        assert rate is not None
        assert rate.provider == "openai"
        assert rate.input_per_1k == pytest.approx(0.0025)

    def test_get_rate_unknown_returns_none(self):
        calc = CostCalculator()
        assert calc.get_rate("nonexistent-model") is None

    def test_known_models_returns_list(self):
        calc = CostCalculator()
        models = calc.known_models()
        assert len(models) > 10
        assert "gpt-4o" in models
        assert "claude-3-5-sonnet-20241022" in models

    def test_providers_returns_list(self):
        calc = CostCalculator()
        providers = calc.providers()
        assert "openai" in providers
        assert "anthropic" in providers
        assert "google" in providers

    def test_result_is_rounded(self):
        calc = CostCalculator()
        cost = calc.calculate("gpt-4o-mini", 1, 1)
        # Should not return a float with excessive precision issues
        assert isinstance(cost, float)
        assert len(str(cost).split(".")[-1]) <= 10
