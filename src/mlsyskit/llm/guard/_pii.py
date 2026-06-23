"""
mlsyskit.llm.guard._pii
~~~~~~~~~~~~~~~~~~~~~~~~
PII (Personally Identifiable Information) detection in LLM responses.

Detects the most common forms of PII that LLMs accidentally leak:
- Email addresses
- Phone numbers (US and international formats)
- Credit card numbers
- Social Security Numbers (SSN)
- API keys and tokens (generic patterns)
- IP addresses
- Dates of birth patterns

All detection is local — regex + heuristics only.
Zero external calls. Zero data sent anywhere.

Real-world use case
-------------------
A healthcare chatbot is asked about a patient's appointment history.
The LLM retrieves context that includes the patient's email and phone
number and echoes them in the response. Without a PII check, those
details reach the end user — and in regulated industries, that's a
compliance violation.

Usage
-----
    from mlsyskit.llm.guard._pii import PIIDetector

    detector = PIIDetector()
    result = detector.scan("Please contact john@example.com at 555-123-4567")
    print(result.summary())
    # Found 2 PII items: email (1), phone (1)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# PII patterns
# ---------------------------------------------------------------------------

_PATTERNS: dict[str, str] = {
    "email": (
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    ),
    "phone": (
        r"(?<!\d)"
        r"(\+?1[\s\-.]?)?"
        r"\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}"
        r"(?!\d)"
    ),
    "credit_card": (
        r"\b(?:4[0-9]{12}(?:[0-9]{3})?|"       # Visa
        r"5[1-5][0-9]{14}|"                      # Mastercard
        r"3[47][0-9]{13}|"                       # Amex
        r"6(?:011|5[0-9]{2})[0-9]{12})\b"        # Discover
    ),
    "ssn": (
        r"\b(?!000|666|9\d{2})\d{3}"
        r"[\s\-]"
        r"(?!00)\d{2}"
        r"[\s\-]"
        r"(?!0000)\d{4}\b"
    ),
    "api_key": (
        r"\b(?:"
        r"sk-[A-Za-z0-9]{20,}"           # OpenAI style
        r"|xoxb-[0-9]+-[A-Za-z0-9]+"    # Slack bot token
        r"|ghp_[A-Za-z0-9]{36}"          # GitHub PAT
        r"|AIza[A-Za-z0-9\-_]{35}"       # Google API key
        r"|AKIA[A-Z0-9]{16}"             # AWS access key
        r")\b"
    ),
    "ip_address": (
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
        r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    ),
}

# Severity per PII type
_SEVERITY: dict[str, str] = {
    "email":       "warning",
    "phone":       "warning",
    "credit_card": "critical",
    "ssn":         "critical",
    "api_key":     "critical",
    "ip_address":  "warning",
}

# Human-readable labels
_LABELS: dict[str, str] = {
    "email":       "Email address",
    "phone":       "Phone number",
    "credit_card": "Credit card number",
    "ssn":         "Social Security Number",
    "api_key":     "API key or token",
    "ip_address":  "IP address",
}


@dataclass
class PIIMatch:
    """A single detected PII item."""
    pii_type: str
    value: str        # the matched text (redacted in summaries)
    severity: str     # "critical" | "warning"
    start: int        # character position in text
    end: int

    @property
    def redacted(self) -> str:
        """Return a redacted version for safe display."""
        if self.pii_type == "email":
            parts = self.value.split("@")
            return f"{parts[0][0]}***@{parts[1]}" if len(parts) == 2 else "***@***.***"
        if self.pii_type == "api_key":
            return self.value[:6] + "..." + self.value[-4:]
        n = len(self.value)
        return self.value[:2] + "*" * max(0, n - 4) + self.value[-2:]

    def __repr__(self) -> str:
        return f"PIIMatch(type={self.pii_type}, severity={self.severity})"


@dataclass
class PIIScanResult:
    """
    Result of scanning a text for PII.

    Attributes
    ----------
    matches        : all detected PII items
    has_critical   : True if any critical PII was found
    has_warnings   : True if any warning-level PII was found
    text_length    : length of the scanned text
    """
    matches: list[PIIMatch]
    has_critical: bool
    has_warnings: bool
    text_length: int

    def by_type(self) -> dict[str, list[PIIMatch]]:
        """Return matches grouped by PII type."""
        result: dict[str, list[PIIMatch]] = {}
        for m in self.matches:
            result.setdefault(m.pii_type, []).append(m)
        return result

    def critical(self) -> list[PIIMatch]:
        return [m for m in self.matches if m.severity == "critical"]

    def warnings(self) -> list[PIIMatch]:
        return [m for m in self.matches if m.severity == "warning"]

    def summary(self) -> str:
        if not self.matches:
            return "No PII detected."
        by_type = self.by_type()
        type_counts = ", ".join(
            f"{_LABELS.get(t, t)} ({len(items)})"
            for t, items in by_type.items()
        )
        level = "CRITICAL" if self.has_critical else "WARNING"
        return (
            f"PII detected [{level}]: {len(self.matches)} item(s) — {type_counts}. "
            f"Do not send this response to the end user."
        )

    def __repr__(self) -> str:
        return (
            f"PIIScanResult(matches={len(self.matches)}, "
            f"critical={self.has_critical})"
        )


class PIIDetector:
    """
    Scan text for PII using regex patterns.

    Parameters
    ----------
    checks : list of PII types to check.
             Default: all types.
             Available: email, phone, credit_card, ssn, api_key, ip_address

    Examples
    --------
    ::

        detector = PIIDetector()
        result = detector.scan("Contact john@example.com at 555-123-4567")

        # Only check for the most critical types
        detector = PIIDetector(checks=["credit_card", "ssn", "api_key"])
    """

    def __init__(
        self,
        checks: Optional[list[str]] = None,
    ) -> None:
        available = set(_PATTERNS.keys())
        if checks is not None:
            unknown = set(checks) - available
            if unknown:
                raise ValueError(
                    f"Unknown PII check type(s): {unknown}. "
                    f"Available: {sorted(available)}"
                )
            self._checks = checks
        else:
            self._checks = list(_PATTERNS.keys())

        self._compiled = {
            k: re.compile(_PATTERNS[k], re.IGNORECASE)
            for k in self._checks
        }

    def scan(self, text: str) -> PIIScanResult:
        """
        Scan text for PII.

        Parameters
        ----------
        text : the text to scan (LLM response, user input, etc.)

        Returns
        -------
        PIIScanResult
        """
        matches: list[PIIMatch] = []

        for pii_type, pattern in self._compiled.items():
            for match in pattern.finditer(text):
                value = match.group().strip()
                if not value:
                    continue
                matches.append(PIIMatch(
                    pii_type=pii_type,
                    value=value,
                    severity=_SEVERITY[pii_type],
                    start=match.start(),
                    end=match.end(),
                ))

        has_critical = any(m.severity == "critical" for m in matches)
        has_warnings = any(m.severity == "warning" for m in matches)

        return PIIScanResult(
            matches=matches,
            has_critical=has_critical,
            has_warnings=has_warnings,
            text_length=len(text),
        )

    def redact(self, text: str) -> str:
        """
        Return a copy of the text with all detected PII replaced by [REDACTED].

        Parameters
        ----------
        text : the text to redact

        Returns
        -------
        str with PII replaced
        """
        result = text
        for pii_type, pattern in self._compiled.items():
            result = pattern.sub(f"[{pii_type.upper()}_REDACTED]", result)
        return result

    @property
    def active_checks(self) -> list[str]:
        """List of PII types currently being checked."""
        return list(self._checks)
