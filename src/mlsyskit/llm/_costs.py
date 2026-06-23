"""
mlsyskit.llm._costs
~~~~~~~~~~~~~~~~~~~~
Provider pricing tables and cost calculation utilities.

Rates are stored as USD per 1,000 tokens (input and output separately).
Updated for models available as of mid-2025.

Users can override rates or add custom models via CostCalculator.set_rate().

Usage
-----
    from mlsyskit.llm._costs import CostCalculator

    calc = CostCalculator()
    cost = calc.calculate("gpt-4o", input_tokens=500, output_tokens=200)
    # → 0.000425
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelRate:
    """Pricing for a single model in USD per 1,000 tokens."""
    provider: str
    model: str
    input_per_1k: float   # USD per 1k input tokens
    output_per_1k: float  # USD per 1k output tokens


# ---------------------------------------------------------------------------
# Rate table — USD per 1,000 tokens
# Sources: official provider pricing pages, mid-2025
# ---------------------------------------------------------------------------

_RATES: list[ModelRate] = [
    # OpenAI
    ModelRate("openai", "gpt-4o",                  0.0025,  0.0100),
    ModelRate("openai", "gpt-4o-2024-11-20",       0.0025,  0.0100),
    ModelRate("openai", "gpt-4o-mini",             0.00015, 0.00060),
    ModelRate("openai", "gpt-4o-mini-2024-07-18",  0.00015, 0.00060),
    ModelRate("openai", "gpt-4-turbo",             0.0100,  0.0300),
    ModelRate("openai", "gpt-4",                   0.0300,  0.0600),
    ModelRate("openai", "gpt-3.5-turbo",           0.00050, 0.00150),
    ModelRate("openai", "o1",                      0.0150,  0.0600),
    ModelRate("openai", "o1-mini",                 0.00110, 0.00440),
    ModelRate("openai", "o3-mini",                 0.00110, 0.00440),

    # Anthropic
    ModelRate("anthropic", "claude-opus-4-5",       0.0150,  0.0750),
    ModelRate("anthropic", "claude-sonnet-4-5",     0.0030,  0.0150),
    ModelRate("anthropic", "claude-haiku-4-5",      0.00080, 0.00400),
    ModelRate("anthropic", "claude-3-5-sonnet-20241022", 0.0030, 0.0150),
    ModelRate("anthropic", "claude-3-5-haiku-20241022",  0.00080, 0.00400),
    ModelRate("anthropic", "claude-3-opus-20240229",     0.0150, 0.0750),
    ModelRate("anthropic", "claude-3-sonnet-20240229",   0.0030, 0.0150),
    ModelRate("anthropic", "claude-3-haiku-20240307",    0.00025, 0.00125),

    # Google
    ModelRate("google", "gemini-1.5-pro",          0.00125, 0.00500),
    ModelRate("google", "gemini-1.5-flash",        0.000075, 0.000300),
    ModelRate("google", "gemini-1.5-flash-8b",     0.0000375, 0.000150),
    ModelRate("google", "gemini-2.0-flash",        0.000100, 0.000400),
    ModelRate("google", "gemini-2.0-flash-lite",   0.000075, 0.000300),

    # Mistral
    ModelRate("mistral", "mistral-large-latest",   0.0030,  0.0090),
    ModelRate("mistral", "mistral-small-latest",   0.00020, 0.00060),
    ModelRate("mistral", "mistral-7b-instruct",    0.000025, 0.000025),
    ModelRate("mistral", "mixtral-8x7b-instruct",  0.000700, 0.000700),

    # Cohere
    ModelRate("cohere", "command-r-plus",          0.0030,  0.0150),
    ModelRate("cohere", "command-r",               0.000150, 0.000600),
]

# Build lookup: model_name (lowercase) → ModelRate
_RATE_LOOKUP: dict[str, ModelRate] = {
    r.model.lower(): r for r in _RATES
}


class CostCalculator:
    """
    Calculate LLM API costs from token counts.

    Uses a built-in rate table covering OpenAI, Anthropic, Google,
    Mistral, and Cohere models. Custom rates can be added or overridden.

    Parameters
    ----------
    custom_rates : optional dict mapping model name → (input_per_1k, output_per_1k)

    Examples
    --------
    ::

        calc = CostCalculator()
        cost = calc.calculate("gpt-4o", input_tokens=1000, output_tokens=500)
        # → 0.0075

        # Add a custom or private model
        calc.set_rate("my-fine-tuned-model", input_per_1k=0.005, output_per_1k=0.015)
    """

    def __init__(self, custom_rates: Optional[dict] = None) -> None:
        self._rates: dict[str, ModelRate] = dict(_RATE_LOOKUP)
        if custom_rates:
            for model, (inp, out) in custom_rates.items():
                self.set_rate(model, input_per_1k=inp, output_per_1k=out)

    def calculate(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> Optional[float]:
        """
        Calculate cost in USD for a given model and token counts.

        Returns None if the model is not in the rate table —
        never raises so the tracker always records the call even
        if cost calculation is unavailable.

        Parameters
        ----------
        model        : model name exactly as returned by the provider API
        input_tokens : number of prompt/input tokens
        output_tokens: number of completion/output tokens

        Returns
        -------
        float | None
            Cost in USD, or None if model rate is unknown.
        """
        rate = self._rates.get(model.lower())
        if rate is None:
            # Try prefix matching for versioned model names
            # e.g. "gpt-4o-2024-05-13" → "gpt-4o"
            for key in self._rates:
                if model.lower().startswith(key):
                    rate = self._rates[key]
                    break

        if rate is None:
            return None

        cost = (input_tokens / 1000 * rate.input_per_1k) + \
               (output_tokens / 1000 * rate.output_per_1k)
        return round(cost, 8)

    def set_rate(
        self,
        model: str,
        input_per_1k: float,
        output_per_1k: float,
        provider: str = "custom",
    ) -> None:
        """
        Add or override a model rate.

        Parameters
        ----------
        model         : model name (case-insensitive)
        input_per_1k  : USD per 1,000 input tokens
        output_per_1k : USD per 1,000 output tokens
        provider      : provider name (for display purposes)
        """
        self._rates[model.lower()] = ModelRate(
            provider=provider,
            model=model.lower(),
            input_per_1k=input_per_1k,
            output_per_1k=output_per_1k,
        )

    def get_rate(self, model: str) -> Optional[ModelRate]:
        """Return the rate for a model, or None if unknown."""
        return self._rates.get(model.lower())

    def known_models(self) -> list[str]:
        """Return all model names in the rate table."""
        return sorted(self._rates.keys())

    def providers(self) -> list[str]:
        """Return all distinct provider names in the rate table."""
        return sorted({r.provider for r in self._rates.values()})
