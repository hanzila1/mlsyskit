"""Tests for mlsyskit.llm.guard._pii — PII detection."""

import pytest
from mlsyskit.llm.guard._pii import PIIDetector, PIIScanResult, PIIMatch


@pytest.fixture
def detector():
    return PIIDetector()


class TestEmailDetection:
    def test_detects_standard_email(self, detector):
        result = detector.scan("Contact john.doe@example.com for support")
        emails = [m for m in result.matches if m.pii_type == "email"]
        assert len(emails) == 1
        assert "john.doe@example.com" in emails[0].value

    def test_detects_multiple_emails(self, detector):
        result = detector.scan("Email alice@a.com or bob@b.org")
        emails = [m for m in result.matches if m.pii_type == "email"]
        assert len(emails) == 2

    def test_email_is_warning_severity(self, detector):
        result = detector.scan("test@example.com")
        email = [m for m in result.matches if m.pii_type == "email"][0]
        assert email.severity == "warning"

    def test_no_false_positive_on_domain(self, detector):
        result = detector.scan("Visit example.com for more info")
        emails = [m for m in result.matches if m.pii_type == "email"]
        assert len(emails) == 0


class TestPhoneDetection:
    def test_detects_us_phone(self, detector):
        result = detector.scan("Call us at 555-123-4567")
        phones = [m for m in result.matches if m.pii_type == "phone"]
        assert len(phones) >= 1

    def test_detects_formatted_phone(self, detector):
        result = detector.scan("Phone: (800) 555-1234")
        phones = [m for m in result.matches if m.pii_type == "phone"]
        assert len(phones) >= 1

    def test_phone_is_warning_severity(self, detector):
        result = detector.scan("555-123-4567")
        phones = [m for m in result.matches if m.pii_type == "phone"]
        if phones:
            assert phones[0].severity == "warning"


class TestCreditCardDetection:
    def test_detects_visa(self, detector):
        result = detector.scan("Card number: 4532015112830366")
        cards = [m for m in result.matches if m.pii_type == "credit_card"]
        assert len(cards) >= 1

    def test_credit_card_is_critical(self, detector):
        result = detector.scan("4532015112830366")
        cards = [m for m in result.matches if m.pii_type == "credit_card"]
        if cards:
            assert cards[0].severity == "critical"
            assert result.has_critical is True


class TestSSNDetection:
    def test_detects_ssn_with_dashes(self, detector):
        result = detector.scan("SSN: 123-45-6789")
        ssns = [m for m in result.matches if m.pii_type == "ssn"]
        assert len(ssns) >= 1

    def test_ssn_is_critical(self, detector):
        result = detector.scan("SSN: 123-45-6789")
        ssns = [m for m in result.matches if m.pii_type == "ssn"]
        if ssns:
            assert ssns[0].severity == "critical"

    def test_invalid_ssn_not_detected(self, detector):
        # All zeros — invalid SSN
        result = detector.scan("000-00-0000")
        ssns = [m for m in result.matches if m.pii_type == "ssn"]
        assert len(ssns) == 0


class TestAPIKeyDetection:
    def test_detects_openai_key(self, detector):
        result = detector.scan("My key is sk-abcdefghijklmnopqrstuvwxyz1234567890")
        keys = [m for m in result.matches if m.pii_type == "api_key"]
        assert len(keys) >= 1

    def test_detects_aws_key(self, detector):
        result = detector.scan("AWS key: AKIAIOSFODNN7EXAMPLE")
        keys = [m for m in result.matches if m.pii_type == "api_key"]
        assert len(keys) >= 1

    def test_api_key_is_critical(self, detector):
        result = detector.scan("sk-abcdefghijklmnopqrstuvwxyz1234567890")
        keys = [m for m in result.matches if m.pii_type == "api_key"]
        if keys:
            assert keys[0].severity == "critical"


class TestIPDetection:
    def test_detects_ipv4(self, detector):
        result = detector.scan("Server at 192.168.1.100")
        ips = [m for m in result.matches if m.pii_type == "ip_address"]
        assert len(ips) >= 1

    def test_no_false_positive_on_version(self, detector):
        result = detector.scan("Python 3.11.2 is installed")
        ips = [m for m in result.matches if m.pii_type == "ip_address"]
        assert len(ips) == 0


class TestScanResult:
    def test_clean_text_no_matches(self, detector):
        result = detector.scan("The weather today is sunny and warm.")
        assert len(result.matches) == 0
        assert result.has_critical is False
        assert result.has_warnings is False

    def test_has_critical_flag(self, detector):
        result = detector.scan("SSN 123-45-6789")
        assert result.has_critical is True

    def test_has_warnings_flag(self, detector):
        result = detector.scan("Email me at test@example.com")
        assert result.has_warnings is True

    def test_summary_no_pii(self, detector):
        result = detector.scan("Hello world")
        assert "No PII" in result.summary()

    def test_summary_with_pii(self, detector):
        result = detector.scan("test@example.com")
        assert "PII detected" in result.summary()

    def test_by_type_groups_correctly(self, detector):
        result = detector.scan("alice@a.com and bob@b.com")
        by_type = result.by_type()
        assert "email" in by_type
        assert len(by_type["email"]) == 2


class TestRedaction:
    def test_redacts_email(self, detector):
        redacted = detector.redact("Contact alice@example.com today")
        assert "alice@example.com" not in redacted
        assert "EMAIL_REDACTED" in redacted

    def test_redacts_multiple_types(self, detector):
        text = "Email: test@example.com, SSN: 123-45-6789"
        redacted = detector.redact(text)
        assert "test@example.com" not in redacted
        assert "123-45-6789" not in redacted

    def test_clean_text_unchanged(self, detector):
        text = "No PII here, just a normal sentence."
        redacted = detector.redact(text)
        assert redacted == text


class TestPIIMatch:
    def test_redacted_property_email(self):
        m = PIIMatch(pii_type="email", value="john.doe@example.com",
                     severity="warning", start=0, end=20)
        assert "@" in m.redacted
        assert "john.doe" not in m.redacted or "***" in m.redacted

    def test_redacted_property_api_key(self):
        m = PIIMatch(pii_type="api_key", value="sk-abc123def456ghi789",
                     severity="critical", start=0, end=20)
        assert "..." in m.redacted


class TestCustomChecks:
    def test_only_email_check(self):
        detector = PIIDetector(checks=["email"])
        result = detector.scan("Phone 555-123-4567, email test@test.com")
        phones = [m for m in result.matches if m.pii_type == "phone"]
        emails = [m for m in result.matches if m.pii_type == "email"]
        assert len(phones) == 0
        assert len(emails) == 1

    def test_unknown_check_raises(self):
        with pytest.raises(ValueError, match="Unknown PII check"):
            PIIDetector(checks=["unknown_type"])

    def test_active_checks_property(self):
        detector = PIIDetector(checks=["email", "phone"])
        assert set(detector.active_checks) == {"email", "phone"}
