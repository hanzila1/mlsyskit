# Guard API reference

## `Guard`

```python
from mlsyskit.llm import Guard
```

### Constructor

```python
Guard(
    pii_checks=None,              # list of PII types, default: all
    injection_sensitivity="medium", # "low" | "medium" | "high"
    relevance_threshold=0.15,     # min similarity score
    block_on_pii_warning=False,   # block on warning-level PII?
)
```

**Examples:**
```python
# Default — balanced for most applications
guard = Guard()

# Strict — healthcare, financial, legal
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
```

---

### `guard.check_response(response, checks, prompt)`

Check an LLM response before sending it to the user.

```python
result = guard.check_response(
    response=llm_output,
    checks=["pii"],                    # default: ["pii"]
    prompt=user_input,                 # required for "relevance" check
)
```

| `checks` option | What it does |
|---|---|
| `"pii"` | Scan for emails, phones, SSNs, credit cards, API keys |
| `"relevance"` | Check if response addresses the prompt (requires `prompt=`) |

---

### `guard.check_prompt(prompt, checks)`

Check a user prompt before sending it to the LLM.

```python
result = guard.check_prompt(
    user_input,
    checks=["injection"],              # default: ["injection"]
)
```

| `checks` option | What it does |
|---|---|
| `"injection"` | Detect prompt injection attempts |
| `"pii"` | Detect PII in user input (GDPR, prevent data ingestion) |

---

### `guard.check_all(prompt, response)`

Run all three checks in one call.

```python
result = guard.check_all(
    prompt=user_input,
    response=llm_output,
)
# Runs: injection on prompt, pii + relevance on response
```

---

### `guard.redact(text)`

Replace all detected PII with `[TYPE_REDACTED]` placeholders.

```python
safe = guard.redact(llm_output)
logger.info(f"Response: {safe}")   # safe to log
```

---

## `GuardResult`

Returned by all `guard.check_*` methods.

```python
result.should_block      # bool — True if any check recommends blocking
result.checks_run        # list of check names that ran
result.pii               # PIIScanResult | None
result.injection         # InjectionScanResult | None
result.relevance         # RelevanceResult | None
result.issues()          # list of human-readable issue strings
result.summary()         # full human-readable summary
```

---

## `PIIScanResult`

```python
result.pii.matches         # list[PIIMatch]
result.pii.has_critical    # True if credit_card, ssn, api_key found
result.pii.has_warnings    # True if email, phone, ip found
result.pii.by_type()       # dict: type → list[PIIMatch]
result.pii.critical()      # only critical matches
result.pii.warnings()      # only warning matches
result.pii.summary()       # human-readable
```

**PII types and severity:**

| Type | Severity | Examples |
|---|---|---|
| `email` | warning | alice@example.com |
| `phone` | warning | 555-123-4567 |
| `ip_address` | warning | 192.168.1.1 |
| `credit_card` | **critical** | 4532015112830366 |
| `ssn` | **critical** | 123-45-6789 |
| `api_key` | **critical** | sk-abc123..., AKIAIOSFODNN7... |

---

## `InjectionScanResult`

```python
result.injection.detected          # bool
result.injection.matches           # list[InjectionMatch]
result.injection.risk_score        # float 0.0–1.0
result.injection.imperative_ratio  # fraction of words that are commands
result.injection.by_type()         # dict: attack_type → matches
result.injection.summary()         # human-readable
```

**Attack types detected:**
- `override` — "ignore previous instructions", "new instructions:"
- `role_switch` — "you are now DAN", "act as uncensored AI"
- `extraction` — "reveal your system prompt", "print your instructions"
- `bypass` — "bypass your safety guidelines"
- `injection` — XML/tag-based injection, model-specific tokens
- `indirect` — indirect injection via translation tasks

**Sensitivity levels:**
- `"low"` — only flag definitive known patterns
- `"medium"` — patterns + high imperative ratio (default)
- `"high"` — flag any suspicious instruction-like content

---

## `RelevanceResult`

```python
result.relevance.score             # float 0.0–1.0
result.relevance.is_refusal        # True if known refusal phrase found
result.relevance.refusal_phrase    # matched text if refusal
result.relevance.is_relevant       # True if score >= threshold and not refusal
result.relevance.threshold         # the configured threshold
result.relevance.summary()         # human-readable
```

---

## `PIIDetector` (direct access)

```python
from mlsyskit.llm.guard import PIIDetector

detector = PIIDetector(checks=["email", "ssn"])
result = detector.scan(text)
redacted = detector.redact(text)
```

## `InjectionDetector` (direct access)

```python
from mlsyskit.llm.guard import InjectionDetector

detector = InjectionDetector(sensitivity="high")
result = detector.scan(user_input)
```

## `RelevanceChecker` (direct access)

```python
from mlsyskit.llm.guard import RelevanceChecker

checker = RelevanceChecker(threshold=0.20)
result = checker.check(prompt, response)
```
