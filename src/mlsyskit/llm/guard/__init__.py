"""
mlsyskit.llm.guard
~~~~~~~~~~~~~~~~~~
Safety checks for LLM inputs and outputs.

Three checks, all local, zero external calls:
- PII detection     — find leaked emails, phones, SSNs, API keys
- Injection detection — catch prompt injection attempts
- Relevance scoring  — detect off-topic or refused responses

Quick start
-----------
    from mlsyskit.llm import Guard

    guard = Guard()

    # Before sending response to user
    result = guard.check_response(response, checks=["pii", "relevance"],
                                   prompt=user_input)
    if result.should_block:
        return fallback_response

    # Before sending prompt to LLM
    result = guard.check_prompt(user_input, checks=["injection"])
    if result.should_block:
        return "I can't process that request."

    # Run everything at once
    result = guard.check_all(prompt=user_input, response=llm_output)
"""

from mlsyskit.llm.guard._guard import Guard, GuardResult
from mlsyskit.llm.guard._pii import PIIDetector, PIIScanResult, PIIMatch
from mlsyskit.llm.guard._injection import InjectionDetector, InjectionScanResult
from mlsyskit.llm.guard._relevance import RelevanceChecker, RelevanceResult

__all__ = [
    "Guard",
    "GuardResult",
    "PIIDetector",
    "PIIScanResult",
    "PIIMatch",
    "InjectionDetector",
    "InjectionScanResult",
    "RelevanceChecker",
    "RelevanceResult",
]
