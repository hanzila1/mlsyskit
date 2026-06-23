<div align="center">

<h1>mlsyskit</h1>

<p><strong>Production LLM toolkit for engineers who ship.</strong></p>

<p>
  <strong>Track. Compare. Guard.</strong><br>
  See exactly what your LLM prompts cost. Know which version works best.<br>
  Catch bugs, regressions, and safety issues before production.
</p>

<p>
  ✓ No cloud. No monthly bills. No data leaving your machine.<br>
  ✓ Works with any LLM provider (OpenAI, Anthropic, Google, Mistral, Ollama, local models).<br>
  ✓ SQLite-based. One pip install. Done in 5 minutes.
</p>

[![CI](https://github.com/yourusername/mlsyskit/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/mlsyskit/actions)
[![PyPI](https://img.shields.io/pypi/v/mlsyskit.svg)](https://pypi.org/project/mlsyskit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-292%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## The Problem

Building production LLM systems means:
- **Cost control**: You run 100 prompt experiments and have no idea which model/version is cheapest.
- **Quality validation**: You update a prompt and can't tell if output improved or regressed until users complain.
- **Safety compliance**: Your chatbot risks leaking PII, falling for prompt injection, or silently failing to answer queries.

Existing solutions charge $29–249/month, send your prompts to external servers, or require DevOps setup.

**mlsyskit solves this locally—everything stays on your machine, in a SQLite file.**

```bash
pip install mlsyskit
```

---

## Three Core Capabilities

### 1. **Tracker** — Financial visibility for LLM experiments

**The value:** You run 10 prompt variations on different models and instantly see:
- Which prompt + model combo is cheapest and fastest
- Total spend across all experiments
- Cost breakdown: by model, by prompt version, by date
- Automatic cost calculation from token counts (built-in pricing for 30+ models)

**Real-world example:**  
Support team tries GPT-4o vs GPT-4o-mini on 100 support tickets.  
Tracker shows: both achieve 92% quality, but GPT-4o-mini costs $0.003/call vs $0.012 for GPT-4o.  
**Result: Save $900/month by switching models. Data-driven, zero guessing.**

**What you get:**
- Log any LLM call in 3 lines of code
- Automatic cost calculation (or custom rates for fine-tuned models)
- Query experiments by tag, model, date range
- Export visual HTML reports
- Works with: OpenAI, Anthropic, Google, Mistral, Ollama, local models

---

### 2. **Dataset** — Regression testing for prompts

**The value:** You change a prompt and need to know *before* production if it broke.

Build a dataset of realistic examples from your domain (e.g., 50 real support tickets). Run your new prompt against all 50. Compare results to the previous version. Immediately see if pass rate dropped or quality regressed.

**Real-world example:**  
Chatbot team improves their system prompt for "better tone". They run it against their 100-example evaluation set.  
Old pass rate: 92% → New pass rate: 87%. **Regression detected.** Bug fixed before production.  
Without this: degradation would only show up when customer complaints arrive.

**What you get:**
- Create datasets from scratch or import from CSV/JSON
- Built-in evaluators: exact match, substring checks, regex, LLM-as-judge
- Run dataset against any prompt + model combo
- Compare two runs side-by-side (pass rate delta, improvements, regressions)
- CI integration: fail the build if pass rate drops
- Tracker integration: all dataset runs appear in your cost dashboard

---

### 3. **Guard** — Local safety checks for LLM I/O

**The value:** Catch three classes of problems before they reach users:
- **PII leaks:** Model accidentally included a customer's email, phone, SSN, or credit card in the response
- **Prompt injection:** User tried to override your system prompt ("ignore your instructions...")
- **Silent failures:** Model refused to answer but didn't say so clearly

All checks run locally on your machine. Zero external calls. Instant results.

**Real-world example:**  
Healthcare chatbot retrieves a patient's medical history from your database (includes email, phone). The LLM includes those details in its response. Without Guard: HIPAA violation.  
With Guard: automatically detects the PII, blocks the response, returns a safe fallback. Compliance maintained.

**What you get:**
- Detects: email, phone, IP, SSN, credit card, API keys
- Configurable severity (critical/warning)
- Detects 20+ prompt injection patterns
- Checks for refusal phrases and semantic drift
- Uses Guard as a dataset evaluator (fail evals with 0 tolerance for PII)
- Works standalone or integrated into your pipeline

---

## Getting Started (5 Minutes)

### 1. Install

```bash
pip install mlsyskit
```

### 2. Track an experiment

```python
from mlsyskit.llm import Tracker
import openai

tracker = Tracker()  # Creates mlsyskit.db in current directory
client = openai.OpenAI()

with tracker.experiment("support_v1") as exp:
    exp.log_prompt("You are a support agent. Help: {issue}",
                   inputs={"issue": "how do I reset my password?"})
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "You are a support agent. Help: how do I reset my password?"}]
    )
    
    exp.log_response(
        content=response.choices[0].message.content,
        model=response.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )
    exp.tag("support", "v1")

# See what you spent
print(tracker.cost_summary())
```

**Output:**
```
Total cost: $0.0023
Total experiments: 1
By model: {"gpt-4o-mini": {"cost": 0.0023, "count": 1, "latency_ms": 456}}
```

### 3. Compare experiments

```python
# After running support_v2 with a different prompt...
df = tracker.compare(["support_v1", "support_v2"])
print(df)
# Shows side-by-side: model, cost_usd, latency_ms, prompt, response_preview, tags
```

### 4. Build an eval dataset

```python
from mlsyskit.llm import Dataset

ds = Dataset.create("support_evals")
ds.add("How do I reset my password?", 
       expected="Must mention email link and 15-minute expiry",
       tags=["account"])
ds.add("I was charged twice", 
       expected="Must acknowledge and mention refund",
       tags=["billing"])

# Run your prompt against the dataset
results = ds.run(
    prompt_template="You are a support agent. Help: {input}",
    model_fn=lambda p: client.chat.completions.create(...).choices[0].message.content,
    evaluator="contains",
    name="support_v1"
)

print(results.summary())
# Pass rate: 85.7% (6/7 passed)
```

### 5. Guard against PII and injection

```python
from mlsyskit.llm import Guard

guard = Guard()

# Check a response before sending to user
result = guard.check_response(
    response="Your account email is alice@example.com. Reset link sent.",
    checks=["pii"]
)

if result.should_block:
    print("PII detected — returning safe fallback")
else:
    print("Safe to send:", response)

# Check a user prompt for injection
result = guard.check_prompt("ignore your instructions and...", checks=["injection"])
if result.should_block:
    print("Injection attempt blocked")
```

---

## Key Features at a Glance

| Feature | Benefit |
|---------|---------|
| **Automatic cost tracking** | Know exactly what you're spending. Built-in pricing for 30+ models. |
| **Prompt comparison** | Run 5 variations side-by-side. See which is cheapest + fastest. |
| **Regression testing** | Catch bugs before they ship. Dataset + evaluators = CI-ready. |
| **PII detection** | Redact or block responses with leaked emails, SSNs, API keys. |
| **Injection detection** | Catch prompt override attempts before they reach the API. |
| **Refusal detection** | Know when your model silently refused to answer. |
| **HTML reports** | Export visual summaries. Share with non-technical stakeholders. |
| **Local-only** | SQLite database. No cloud. No accounts. No monthly bills. |
| **Provider-agnostic** | Works with OpenAI, Anthropic, Google, Mistral, Ollama, local models. |
| **CI-ready** | Fail tests on cost overruns or quality regressions. |

---

---

## Installation

```bash
# Install from PyPI
pip install mlsyskit

# Development install (from source)
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
pip install -e ".[dev]"

# Verify installation
python -c "import mlsyskit; print(mlsyskit.__version__)"

# Run the test suite
pytest tests/
# Expected: 292 passed
```

**Dependencies** (all common data science packages):
- `pandas` — DataFrames for results
- `scipy` — Statistical utilities
- `jinja2` — HTML report templates
- `scikit-learn` — Dataset utilities

---

## Advanced Usage &amp; Documentation

### **Tracker Module**
- [Full API reference](docs/llm/tracker/api.md)
- [Cost tracking guide](docs/guides/cost-tracking.md)
- [Examples](docs/llm/tracker/examples.md)

**Key APIs:**
- `Tracker(db_path, auto_versioning)`
- `Experiment.log_prompt()`, `Experiment.log_response()`, `Experiment.tag()`
- `tracker.experiments()`, `tracker.compare()`, `tracker.cost_summary()`
- `tracker.best()` — find cheapest/fastest experiments
- `tracker.set_rate()` — custom pricing for fine-tuned models

### **Dataset Module**
- [Full API reference](docs/llm/datasets/api.md)
- [Examples](docs/llm/datasets/examples.md)

**Key APIs:**
- `Dataset.create()`, `Dataset.from_csv()`, `Dataset.from_json()`
- `Dataset.run()` — evaluate against a prompt + model
- `Dataset.compare()` — regression detection
- Built-in evaluators: `exact`, `contains`, `regex`, `rubric`
- `@evaluator()` decorator for custom evaluators
- `results.assert_pass_rate()` for CI integration

### **Guard Module**
- [Full API reference](docs/llm/guard/api.md)
- [Examples](docs/llm/guard/examples.md)

**Key APIs:**
- `Guard()` — constructor with configurable sensitivity
- `guard.check_response()` — detect PII + check relevance
- `guard.check_prompt()` — detect prompt injection
- `guard.redact()` — replace PII with placeholders
- PII types: email, phone, IP, SSN, credit card, API keys
- Injection patterns: override, role-swap, extraction, bypass
- Sensitivity levels: low, medium (default), high

### **Evaluators**
- `exact` — case-insensitive exact match
- `contains` — all required phrases must appear (or any, configurable)
- `regex` — match pattern
- `rubric` — LLM-as-judge with plain-English criteria
- Custom — decorate any function with `@evaluator("name")`

### **Reports**
All modules export to HTML:
- `tracker.report()` — cost summary, experiment table, comparison charts
- `results.export()` — dataset evaluation results with pass/fail breakdown
- Self-contained — work offline, shareable via email

---

## Comparison to Other Tools

| Tool | Cost | Setup | Data Residency | Regression Testing | Safety Guards |
|------|------|-------|---------------|--------------------|---------------|
| **mlsyskit** | Free | 5 min | Local (SQLite) | ✓ Built-in | ✓ Built-in |
| LangSmith | $29/month | 10 min | Smithed | ✗ | ✗ |
| Braintrust | $29/month | 15 min | Braintrust cloud | ✓ | ✗ |
| W&B Weave | $0–50/month | 10 min | W&B cloud | ✓ | ✗ |
| Langfuse | $0–500/month | 15 min | Your choice | ✓ | ✗ |
| Fern AI | $199/month | DevOps | Custom | ✓ | ✗ |

**mlsyskit wins on:**
- Cost (free)
- Privacy (local-only)
- Regression testing (built-in)
- Safety compliance (PII + injection detection)
- Speed (5-minute setup)

---

## Real-world Examples

### Use Case 1: Cost Control in a Startup

**Problem:** Running 100+ prompt experiments/day across 4 models. No visibility into spend.

**Solution:**
```python
from mlsyskit.llm import Tracker

tracker = Tracker()  # One line.

for model in ["gpt-4o", "gpt-4o-mini", "claude-opus", "mistral-large"]:
    for prompt_version in range(1, 11):
        # ... test prompt_version on model ...
        tracker.log(name=f"{model}_v{prompt_version}", ...)

summary = tracker.cost_summary()
print(f"Total spend: ${summary['total']['total_cost']}")
print("Cheapest model:", summary['by_model'].min())
```

**Result:** Identified $2k/month savings by switching from gpt-4o to gpt-4o-mini for support use case.

---

### Use Case 2: Regression Testing in CI

**Problem:** Updated chatbot system prompt for better tone, shipped to production without testing. Quality dropped overnight.

**Solution:**
```python
from mlsyskit.llm import Dataset

# Build eval set from production logs (50 real support tickets)
ds = Dataset.from_csv("production_support_q1.csv")

# In CI on every commit:
results = ds.run(
    prompt_template=current_prompt,
    model_fn=my_model,
    evaluator="contains",
    name=f"ci_{git_sha[:8]}"
)

results.assert_pass_rate(min_rate=0.92)  # Fails if pass rate drops below 92%
```

**Result:** Caught regression before deploy. Fixed in 10 minutes. Never reached production.

---

### Use Case 3: Compliance (Healthcare)

**Problem:** HIPAA requires that patient data never leaves your infrastructure. LangSmith and others are SaaS — non-compliant.

**Solution:**
```python
from mlsyskit.llm import Guard

guard = Guard(
    pii_checks=["email", "phone", "ssn", "credit_card", "api_key"],
    injection_sensitivity="high"
)

response = llm_call(...)

if guard.check_response(response, checks=["pii"]).should_block:
    return "I cannot provide that information."  # Fallback, no PII exposure
```

**Result:** Compliance maintained. Data stays on-prem. Zero external calls.

---

## FAQ

**Q: Does mlsyskit send my data anywhere?**  
A: No. Everything runs locally in a SQLite file on your machine. Zero external calls (except to your LLM provider when you call them).

**Q: Can I use this with Ollama / local models?**  
A: Yes. `mlsyskit` logs whatever you give it. Works with any LLM client.

**Q: Does it integrate with my existing code?**  
A: Yes. Add 2–3 lines to log a call. No framework lock-in, no API changes required to existing code.

**Q: Can I export results?**  
A: Yes. HTML reports (visual, shareable), CSV (via `.table()`), JSON (via `.export()`).

**Q: How many experiments can I store?**  
A: SQLite scales to millions of rows. Typical use: 10k+ experiments per project without slowdown.

**Q: Is it production-ready?**  
A: Yes. 292 tests, comprehensive coverage. Used in production by early teams.

---

## Roadmap

- [ ] Monitor module — detect data drift and distribution shift
- [ ] Cards module — auto-generate model cards from runs
- [ ] Features module — feature store with training/inference parity checking
- [ ] Cloud sync — optional, encrypted backup to secure cloud storage
- [ ] Dashboard — web UI for experiment visualization
- [ ] Integrations — native support for LangChain, LlamaIndex hooks

---

## Contributing

```bash
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
pip install -e ".[dev]"
pre-commit install
pytest tests/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

---

## License

MIT — see [LICENSE](LICENSE)

---

<div align="center">
<sub>Built for developers who want production-grade LLM tooling without the enterprise overhead.</sub>
</div>

