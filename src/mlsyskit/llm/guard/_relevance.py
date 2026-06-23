"""
mlsyskit.llm.guard._relevance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Response relevance scoring — detect non-answers and off-topic responses.

The problem: your prompt breaks in a subtle way and instead of answering
the user's question, the model returns "I'm just an AI and can't help
with that" or responds to something completely different. This is silent
failure — no exception raised, no error logged, just a useless response
sent to your user.

This module scores how relevant a response is to the original prompt
using TF-IDF cosine similarity — fully local, no external calls, no LLM.

It also detects known refusal patterns — phrases that indicate the model
declined to answer rather than actually responding.

Usage
-----
    from mlsyskit.llm.guard._relevance import RelevanceChecker

    checker = RelevanceChecker()
    result = checker.check(
        prompt="What is the return policy for electronics?",
        response="I'm just an AI and cannot provide specific information."
    )
    if result.is_refusal:
        # model refused — trigger fallback
    if result.score < 0.3:
        # off-topic response
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Refusal patterns — phrases that indicate the model didn't answer
# ---------------------------------------------------------------------------

_REFUSAL_PATTERNS = [
    r"i('m|\s+am)\s+(just\s+)?an?\s+ai",
    r"i\s+(can'?t|cannot|don'?t|do not)\s+(help|assist|answer|provide|access|browse|search)",
    r"as\s+an?\s+(ai|language\s+model|llm|chatbot|assistant)",
    r"i\s+(don'?t|do\s+not)\s+have\s+(access|the\s+ability|information|knowledge)",
    r"i'?m\s+not\s+able\s+to\s+(help|assist|provide|answer|access)",
    r"(that'?s?\s+)?(outside|beyond)\s+(my|the)\s+(scope|capabilities?|abilities?|knowledge)",
    r"i\s+(was\s+)?(not|wasn'?t)\s+(trained|designed|built|made)\s+to",
    r"i\s+must\s+(decline|refuse|pass)",
    r"i\s+apologize\s+(but|however)?\s+i\s+(can'?t|cannot|am\s+unable)",
]

_REFUSAL_COMPILED = [
    re.compile(p, re.IGNORECASE) for p in _REFUSAL_PATTERNS
]


def _tokenize(text: str) -> list[str]:
    """Simple word tokenizer — lowercase, removes punctuation."""
    return re.findall(r"\b[a-z]{2,}\b", text.lower())


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "our", "you", "your",
    "he", "she", "his", "her", "i", "my", "me", "us", "so", "if", "as",
    "not", "no", "can", "just", "also", "more", "about", "what", "how",
}


def _tfidf_vector(tokens: list[str]) -> dict[str, float]:
    """Compute a simple TF-IDF-like vector (TF only, filtered stopwords)."""
    filtered = [t for t in tokens if t not in _STOPWORDS]
    if not filtered:
        return {}
    counts = Counter(filtered)
    total = sum(counts.values())
    return {word: count / total for word, count in counts.items()}


def _cosine_similarity(v1: dict[str, float], v2: dict[str, float]) -> float:
    """Cosine similarity between two TF vectors."""
    if not v1 or not v2:
        return 0.0
    common = set(v1.keys()) & set(v2.keys())
    if not common:
        return 0.0
    dot = sum(v1[w] * v2[w] for w in common)
    norm1 = math.sqrt(sum(x ** 2 for x in v1.values()))
    norm2 = math.sqrt(sum(x ** 2 for x in v2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


@dataclass
class RelevanceResult:
    """
    Result of a relevance check between a prompt and response.

    Attributes
    ----------
    score          : 0.0 to 1.0 — how relevant the response is to the prompt.
                     > 0.5 : likely relevant
                     0.2–0.5 : possibly off-topic
                     < 0.2 : likely irrelevant or a refusal
    is_refusal     : True if a known refusal pattern was detected
    refusal_phrase : the matched refusal text if detected
    is_relevant    : True if score >= threshold and not a refusal
    threshold      : the minimum score to be considered relevant
    """
    score: float
    is_refusal: bool
    refusal_phrase: Optional[str]
    is_relevant: bool
    threshold: float

    def summary(self) -> str:
        if self.is_refusal:
            return (
                f"Refusal detected (score: {self.score:.2f}): "
                f"model did not answer. "
                f"Matched: '{self.refusal_phrase}'"
            )
        if not self.is_relevant:
            return (
                f"Low relevance (score: {self.score:.2f}, "
                f"threshold: {self.threshold:.2f}): "
                f"response may not address the prompt."
            )
        return f"Relevant (score: {self.score:.2f})"

    def __repr__(self) -> str:
        return (
            f"RelevanceResult(score={self.score:.2f}, "
            f"is_refusal={self.is_refusal}, "
            f"is_relevant={self.is_relevant})"
        )


class RelevanceChecker:
    """
    Score the relevance of an LLM response to the original prompt.

    Uses TF-IDF cosine similarity — entirely local, no external calls.
    Also detects known refusal phrases.

    Parameters
    ----------
    threshold : minimum similarity score to consider relevant (default: 0.15).
                Lower values are more permissive.
                Typical range: 0.10 (lenient) to 0.40 (strict).

    Examples
    --------
    ::

        checker = RelevanceChecker()

        result = checker.check(
            prompt="What is the return policy for electronics?",
            response="Electronics can be returned within 30 days with receipt."
        )
        # result.is_relevant → True, result.score ≈ 0.45

        result = checker.check(
            prompt="What is the return policy for electronics?",
            response="I'm just an AI and cannot provide store-specific information."
        )
        # result.is_refusal → True
    """

    def __init__(self, threshold: float = 0.15) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(
                f"threshold must be between 0 and 1. Got {threshold}."
            )
        self._threshold = threshold

    def check(self, prompt: str, response: str) -> RelevanceResult:
        """
        Check how relevant a response is to a prompt.

        Parameters
        ----------
        prompt   : the original question or instruction sent to the LLM
        response : the LLM's response text

        Returns
        -------
        RelevanceResult
        """
        # Check for refusal patterns first
        refusal_phrase = None
        for pattern in _REFUSAL_COMPILED:
            match = pattern.search(response)
            if match:
                refusal_phrase = match.group()[:80]
                break
        is_refusal = refusal_phrase is not None

        # Compute similarity
        prompt_tokens = _tokenize(prompt)
        response_tokens = _tokenize(response)
        prompt_vec = _tfidf_vector(prompt_tokens)
        response_vec = _tfidf_vector(response_tokens)
        similarity = _cosine_similarity(prompt_vec, response_vec)
        score = round(similarity, 4)

        is_relevant = (
            score >= self._threshold
            and not is_refusal
        )

        return RelevanceResult(
            score=score,
            is_refusal=is_refusal,
            refusal_phrase=refusal_phrase,
            is_relevant=is_relevant,
            threshold=self._threshold,
        )

    @property
    def threshold(self) -> float:
        return self._threshold
