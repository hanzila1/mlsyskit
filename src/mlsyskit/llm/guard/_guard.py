"""
mlsyskit.llm.guard._guard
~~~~~~~~~~~~~~~~~~~~~~~~~~
The Guard class — unified interface for all safety checks.

Three checks, all local, zero external calls:
- pii        : detect leaked PII in responses
- injection  : detect injection attempts in prompts
- relevance  : detect off-topic or refused responses

Usage
-----
    from mlsyskit.llm import Guard

    guard = Guard()

    # Check a response before sending to the user
    result = guard.check_response(
        response=llm_response,
        checks=["pii", "relevance"],
        prompt=original_user_input,
    )
    if result.should_block:
        return fallback_response
    print(result.summary())

    # Check a user prompt before sending to the LLM
    result = guard.check_prompt(user_input, checks=["injection"])
    if result.should_block:
        return "I can't help with that."

    # Use in a dataset run — integrates with Phase 2
    from mlsyskit.llm import evaluator

    @evaluator("no_pii")
    def no_pii(response, expected, guard=guard, **kwargs):
        r = guard.check_response(response, checks=["pii"])
        return not r.should_block, 1.0 if not r.should_block else 0.0, r.summary()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from mlsyskit.llm.guard._injection import InjectionDetector, InjectionScanResult
from mlsyskit.llm.guard._pii import PIIDetector, PIIScanResult
from mlsyskit.llm.guard._relevance import RelevanceChecker, RelevanceResult


# ---------------------------------------------------------------------------
# Combined result
# ---------------------------------------------------------------------------

@dataclass
class GuardResult:
    """
    Combined result from one or more guard checks.

    Attributes
    ----------
    checks_run    : list of check names that were executed
    should_block  : True if any check recommends blocking
    pii           : PII scan result (None if not run)
    injection     : injection scan result (None if not run)
    relevance     : relevance check result (None if not run)
    """
    checks_run: list[str]
    should_block: bool
    pii: Optional[PIIScanResult] = None
    injection: Optional[InjectionScanResult] = None
    relevance: Optional[RelevanceResult] = None

    def issues(self) -> list[str]:
        """Return a list of human-readable issue descriptions."""
        found = []
        if self.pii and (self.pii.has_critical or self.pii.has_warnings):
            found.append(self.pii.summary())
        if self.injection and self.injection.detected:
            found.append(self.injection.summary())
        if self.relevance and (self.relevance.is_refusal or not self.relevance.is_relevant):
            found.append(self.relevance.summary())
        return found

    def summary(self) -> str:
        """Human-readable summary of all checks."""
        lines = [
            f"Guard check ({'BLOCKED' if self.should_block else 'PASSED'}) "
            f"— ran: {', '.join(self.checks_run)}"
        ]
        for issue in self.issues():
            lines.append(f"  • {issue}")
        if not self.issues():
            lines.append("  No issues found.")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"GuardResult(should_block={self.should_block}, "
            f"checks={self.checks_run})"
        )


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

class Guard:
    """
    Unified safety guard for LLM inputs and outputs.

    All checks run locally — no external services, no API keys,
    no data leaving your machine.

    Parameters
    ----------
    pii_checks      : PII types to detect. Default: all types.
                      Options: email, phone, credit_card, ssn, api_key, ip_address
    injection_sensitivity : "low" | "medium" | "high" (default: "medium")
    relevance_threshold   : min similarity score to consider relevant (default: 0.15)
    block_on_pii_warning  : if True, block on warning-level PII (default: False,
                            only blocks on critical PII)

    Examples
    --------
    ::

        # Default — balanced settings
        guard = Guard()

        # Strict — healthcare or financial applications
        guard = Guard(
            pii_checks=["email", "phone", "ssn", "credit_card"],
            injection_sensitivity="high",
            relevance_threshold=0.25,
            block_on_pii_warning=True,
        )

        # Minimal — only catch the most dangerous issues
        guard = Guard(
            pii_checks=["credit_card", "ssn", "api_key"],
            injection_sensitivity="low",
        )
    """

    def __init__(
        self,
        pii_checks: Optional[list[str]] = None,
        injection_sensitivity: str = "medium",
        relevance_threshold: float = 0.15,
        block_on_pii_warning: bool = False,
    ) -> None:
        self._pii = PIIDetector(checks=pii_checks)
        self._injection = InjectionDetector(sensitivity=injection_sensitivity)
        self._relevance = RelevanceChecker(threshold=relevance_threshold)
        self._block_on_pii_warning = block_on_pii_warning

    def check_response(
        self,
        response: str,
        checks: Optional[list[str]] = None,
        prompt: Optional[str] = None,
    ) -> GuardResult:
        """
        Check an LLM response before sending it to the user.

        Parameters
        ----------
        response : the LLM's response text
        checks   : which checks to run. Default: ["pii"].
                   Options: "pii", "relevance"
                   Note: "relevance" requires prompt to be provided.
        prompt   : the original user prompt (required for relevance check)

        Returns
        -------
        GuardResult

        Examples
        --------
        ::

            result = guard.check_response(
                response=llm_output,
                checks=["pii", "relevance"],
                prompt=user_question,
            )
            if result.should_block:
                return "I'm sorry, I can't provide that information."
            return llm_output
        """
        active_checks = checks or ["pii"]
        _validate_checks(active_checks, allowed={"pii", "relevance"})

        pii_result = None
        relevance_result = None
        should_block = False

        if "pii" in active_checks:
            pii_result = self._pii.scan(response)
            if pii_result.has_critical:
                should_block = True
            elif pii_result.has_warnings and self._block_on_pii_warning:
                should_block = True

        if "relevance" in active_checks:
            if not prompt:
                raise ValueError(
                    "prompt is required when running the 'relevance' check. "
                    "Pass prompt=original_user_input to check_response()."
                )
            relevance_result = self._relevance.check(prompt, response)
            if relevance_result.is_refusal or not relevance_result.is_relevant:
                should_block = True

        return GuardResult(
            checks_run=active_checks,
            should_block=should_block,
            pii=pii_result,
            injection=None,
            relevance=relevance_result,
        )

    def check_prompt(
        self,
        prompt: str,
        checks: Optional[list[str]] = None,
    ) -> GuardResult:
        """
        Check a user prompt before sending it to the LLM.

        Parameters
        ----------
        prompt  : the user's input text
        checks  : which checks to run. Default: ["injection"].
                  Options: "injection", "pii"
                  (PII in prompts — e.g. prevent users submitting sensitive data)

        Returns
        -------
        GuardResult

        Examples
        --------
        ::

            result = guard.check_prompt(user_input, checks=["injection"])
            if result.should_block:
                return "I can't process that request."

            # Also check for PII in user input (e.g. GDPR compliance)
            result = guard.check_prompt(user_input, checks=["injection", "pii"])
        """
        active_checks = checks or ["injection"]
        _validate_checks(active_checks, allowed={"injection", "pii"})

        injection_result = None
        pii_result = None
        should_block = False

        if "injection" in active_checks:
            injection_result = self._injection.scan(prompt)
            if injection_result.detected:
                should_block = True

        if "pii" in active_checks:
            pii_result = self._pii.scan(prompt)
            if pii_result.has_critical:
                should_block = True
            elif pii_result.has_warnings and self._block_on_pii_warning:
                should_block = True

        return GuardResult(
            checks_run=active_checks,
            should_block=should_block,
            pii=pii_result,
            injection=injection_result,
            relevance=None,
        )

    def check_all(
        self,
        prompt: str,
        response: str,
    ) -> GuardResult:
        """
        Run all checks — injection on the prompt, PII + relevance on the response.

        Convenience method for the most comprehensive safety check.

        Parameters
        ----------
        prompt   : the user's input / rendered prompt
        response : the LLM's response

        Returns
        -------
        GuardResult with all three check results populated.

        Examples
        --------
        ::

            result = guard.check_all(prompt=user_input, response=llm_output)
            if result.should_block:
                log_safety_event(result)
                return fallback
        """
        injection_result = self._injection.scan(prompt)
        pii_result = self._pii.scan(response)
        relevance_result = self._relevance.check(prompt, response)

        should_block = (
            injection_result.detected
            or pii_result.has_critical
            or (pii_result.has_warnings and self._block_on_pii_warning)
            or relevance_result.is_refusal
            or not relevance_result.is_relevant
        )

        return GuardResult(
            checks_run=["injection", "pii", "relevance"],
            should_block=should_block,
            pii=pii_result,
            injection=injection_result,
            relevance=relevance_result,
        )

    def redact(self, text: str) -> str:
        """
        Return a copy of the text with all detected PII replaced by [REDACTED].

        Useful for safe logging — store the redacted version, not the original.

        Examples
        --------
        ::

            safe_log = guard.redact(llm_response)
            logger.info(f"Response: {safe_log}")
        """
        return self._pii.redact(text)

    @property
    def pii_detector(self) -> PIIDetector:
        return self._pii

    @property
    def injection_detector(self) -> InjectionDetector:
        return self._injection

    @property
    def relevance_checker(self) -> RelevanceChecker:
        return self._relevance


def _validate_checks(checks: list[str], allowed: set[str]) -> None:
    unknown = set(checks) - allowed
    if unknown:
        raise ValueError(
            f"Unknown check(s): {unknown}. "
            f"Allowed: {sorted(allowed)}"
        )
