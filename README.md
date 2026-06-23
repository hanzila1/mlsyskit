<div align="center">

<h1>mlsyskit</h1>

<p><strong>Local-first LLM development toolkit.</strong><br>
Track costs. Catch prompt regressions. Guard outputs.<br>
No cloud. No signup. No data leaving your machine.</p>

[![CI](https://github.com/yourusername/mlsyskit/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/mlsyskit/actions)
[![PyPI](https://img.shields.io/pypi/v/mlsyskit.svg)](https://pypi.org/project/mlsyskit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-292%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Why mlsyskit?

Every LLM observability tool — LangSmith, Braintrust, W&B Weave, Langfuse —
either charges $29–249/month, sends your prompts to their servers,
or requires Docker and a Postgres database to self-host.

**mlsyskit is one pip install. Everything lives in a local SQLite file on your machine.**

Works with OpenAI, Anthropic, Google, Mistral, Ollama — any provider.
No vendor lock-in. No accounts. No monthly bills.

```bash
pip install mlsyskit
```

---

## Three modules. Three real problems solved.

| Module | Problem it solves |
|--------|------------------|
| [`Tracker`](#tracker--track-every-llm-call) | "I have no idea what I'm spending or which prompt works best" |
| [`Dataset`](#dataset--catch-prompt-regressions) | "I changed my prompt and don't know if it got better or worse" |
| [`Guard`](#guard--protect-users-and-comply-with-regulations) | "My chatbot might be leaking PII or vulnerable to injection attacks" |

---

## Tracker — track every LLM call

Log prompts, responses, token counts, costs, and latency to a local SQLite file.
Compare experiments. Find the cheapest and fastest prompt. Export visual HTML reports.

### Setup

```python
from mlsyskit.llm import Tracker

tracker = Tracker()
# Creates mlsyskit.db in your current directory.
# That's the entire setup — no config files, no environment variables.

# Custom location
tracker = Tracker(db_path="~/my_project/experiments.db")
```

### Track an experiment

```python
with tracker.experiment("support_agent_v3") as exp:

    # Log the prompt template and rendered version
    exp.log_prompt(
        "You are a support agent. Help with: {issue}",
        inputs={"issue": "billing question"}
    )

    # Make your LLM call (your existing client — mlsyskit doesn't touch it)
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": rendered_prompt}]
    )

    # Log the response — cost calculated automatically from token counts
    exp.log_response(
        content=response.choices[0].message.content,
        model=response.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )

    # Tag for easy filtering later
    exp.tag("support", "gpt4o-mini", "v3")
```

**What gets recorded automatically (no user action needed):**
start time, end time, latency in milliseconds, status (success/error),
Python version, platform, mlsyskit version.

### Log without a context manager

```python
# Already have the response? Log it directly.
tracker.log(
    name="translation_v1",
    prompt="Translate to French: {text}",
    response="Bonjour le monde",
    model="gpt-4o-mini",
    input_tokens=8,
    output_tokens=4,
    tags=["translate", "french"],
)
```

### Query experiments

```python
tracker.experiments()                         # all experiments as DataFrame
tracker.experiments(tag="support")            # filter by tag
tracker.experiments(model="gpt-4o-mini")      # filter by model
tracker.experiments(status="error")           # see what failed

tracker.get("support_agent_v3")               # full details for one experiment
# Returns: {prompt, response, model, cost_usd, latency_ms, tags, ...}
```

### Find the best experiment

```python
tracker.best("cost_usd", higher_is_better=False, n=5)    # cheapest 5
tracker.best("latency_ms", higher_is_better=False, n=5)  # fastest 5
tracker.best("total_tokens", higher_is_better=False)      # most efficient
```

### Compare prompt versions

```python
df = tracker.compare(["support_v1", "support_v2", "support_v3"])
# Returns a DataFrame: one column per experiment, rows for
# model, provider, latency_ms, cost_usd, prompt_template,
# response_preview, input_tokens, output_tokens, tags
```

### Cost analysis

```python
summary = tracker.cost_summary()

summary["total"]["total_cost"]          # total USD spent
summary["total"]["n_experiments"]       # number of tracked calls
summary["by_model"]                     # cost + latency per model
summary["by_tag"]                       # cost per tag group
```

### Export HTML report

```python
tracker.report(output="report.html")
# Self-contained HTML — opens in any browser, works offline.
# Includes: summary stats, cost by model bar chart,
# full experiments table, prompt comparison.

tracker.report(experiments=["v1", "v2"], output="comparison.html")
# Report for specific experiments only
```

### Custom pricing (fine-tuned or private models)

```python
tracker.set_rate("my-fine-tuned-model", input_per_1k=0.008, output_per_1k=0.024)
# Cost will be calculated automatically for this model going forward
```

### Works with any provider

```python
# OpenAI
exp.log_response(
    content=response.choices[0].message.content,
    model=response.model,
    input_tokens=response.usage.prompt_tokens,
    output_tokens=response.usage.completion_tokens,
)

# Anthropic
exp.log_response(
    content=response.content[0].text,
    model=response.model,
    input_tokens=response.usage.input_tokens,
    output_tokens=response.usage.output_tokens,
)

# Google Gemini
exp.log_response(
    content=response.text,
    model="gemini-1.5-flash",
    input_tokens=response.usage_metadata.prompt_token_count,
    output_tokens=response.usage_metadata.candidates_token_count,
)

# Any other provider — pass what you have
exp.log_response(content=text, model="ollama/llama3", cost_usd=0.0)
```

**Built-in rate table covers 30+ models:**
GPT-4o, GPT-4o-mini, o1, o3-mini, Claude 3.5 Sonnet/Haiku, Claude Opus,
Gemini 1.5 Pro/Flash, Gemini 2.0, Mistral Large/Small, Command R+, and more.

---

## Dataset — catch prompt regressions

Build a versioned collection of real examples from your use case.
Run any prompt against the full dataset. Compare versions.
Catch regressions in CI before they reach users.

### Create a dataset

```python
from mlsyskit.llm import Dataset

ds = Dataset.create("support_evals")
# Creates a dataset stored in mlsyskit.db

# With description
ds = Dataset.create("support_evals",
                    description="Real support tickets from Q1 2025")
```

### Add examples

```python
# For contains evaluator — expected describes what must appear in the response
ds.add(
    input_text="How do I reset my password?",
    expected="Must mention email link and 15-minute expiry",
    tags=["account", "easy"],
)
ds.add(
    input_text="I was charged twice for the same order",
    expected="Must acknowledge error, apologize, mention refund timeline",
    tags=["billing", "critical"],
)

# For exact evaluator — expected is the exact label
ds.add("The food was amazing!", expected="positive", tags=["sentiment"])

# For regex evaluator — expected is (optionally) the pattern description
ds.add("Order placed on March 15 2024", expected="date extraction")
```

### Import from CSV or JSON

```python
# From CSV
ds = Dataset.from_csv(
    "production_queries.csv",
    input_col="user_message",
    expected_col="required_content",
    name="support_q1",
    tags_col="category",         # optional column with comma-separated tags
)

# From JSON — list of {"input": "...", "expected": "...", "tags": [...]}
ds = Dataset.from_json("eval_cases.json", name="my_evals")
```

### Inspect a dataset

```python
ds.examples()                    # all examples as DataFrame
ds.examples(tags=["billing"])    # filter by tag
ds.size()                        # number of examples
ds.tags()                        # all unique tags in this dataset
ds.runs()                        # history of all previous runs
```

### Run the dataset

```python
import openai
client = openai.OpenAI()

def my_model(prompt: str) -> str:
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content

results = ds.run(
    prompt_template="You are a support agent. Help with: {input}",
    # {input} is required — mlsyskit substitutes each example's input here
    model_fn=my_model,
    evaluator="contains",        # exact | contains | regex | rubric
    name="support_v3",           # name for this run
    model="gpt-4o-mini",         # recorded for display/tracking
)
```

### Four built-in evaluators

```python
# exact — response must match expected exactly (case-insensitive)
# Best for: classification labels, yes/no, single-word answers
results = ds.run(prompt, my_model, evaluator="exact", name="sentiment_v2")

# contains — response must contain required phrases
# Best for: support responses, policy mentions, required information
results = ds.run(
    prompt, my_model, evaluator="contains",
    must_contain=["refund", "3-5 business days"],  # all must appear
    name="support_v3"
)
# mode="any" means at least one must appear (OR logic)
results = ds.run(prompt, my_model, evaluator="contains",
                 must_contain=["email", "phone", "chat"], mode="any")

# regex — response must match a pattern
# Best for: format validation, date extraction, email extraction
results = ds.run(
    prompt, my_model, evaluator="regex",
    pattern=r"\d{4}-\d{2}-\d{2}",   # date format
    name="date_extraction_v1"
)

# rubric — LLM-as-judge against a plain-English quality rubric
# Best for: open-ended quality, tone, accuracy, conciseness
results = ds.run(
    prompt, my_model, evaluator="rubric",
    rubric="Is the response professional, accurate, and under 100 words?",
    judge_fn=my_model,             # your own LLM client — no third-party eval service
    name="summarise_v4"
)
```

### Custom evaluators

```python
from mlsyskit.llm import evaluator

@evaluator("json_valid")
def json_valid(response, expected, **kwargs):
    import json
    try:
        json.loads(response)
        return True, 1.0, "Valid JSON"
    except Exception as e:
        return False, 0.0, f"Invalid JSON: {e}"
        # Returns: (passed: bool, score: 0.0-1.0, reasoning: str)

results = ds.run(prompt, my_model, evaluator="json_valid")
```

### Inspect results

```python
results.pass_rate        # float — e.g. 0.875 = 87.5% passed
results.n_passed         # int
results.n_failed         # int
results.avg_cost_usd     # average cost per call (None if not tracked)
results.avg_latency_ms   # average latency per call

results.table()          # full results as pandas DataFrame
results.summary()        # human-readable pass rate + failure breakdown
results.passes()         # list of ExampleResult — only passed
results.failures()       # list of ExampleResult — only failed
results.errors()         # list of ExampleResult — model call errors
```

### Compare two runs

```python
comparison = Dataset.compare(results_v3, results_v4)

comparison.pass_rate_delta()    # e.g. +0.25 = improved by 25%
comparison.improvements()       # examples that failed v3 but pass v4
comparison.regressions()        # examples that passed v3 but fail v4 ← the dangerous ones
comparison.cost_delta()         # change in avg cost (negative = cheaper)
comparison.latency_delta()      # change in avg latency (negative = faster)

print(comparison.summary())
# Comparison: 'support_v3' → 'support_v4'
# Pass rate:    75.0% → 100.0%  ▲ 25.0%
# Improvements: 1 (failed → passed)
# Regressions:  0 (passed → failed)  ← zero regressions, safe to deploy

comparison.export("comparison.html")  # visual HTML report
```

### Export results

```python
results.export("results_v4.html")     # full results as HTML
comparison.export("v3_vs_v4.html")    # comparison as HTML
ds.save("support_evals.json")         # export dataset to portable JSON
```

### CI integration — fail the build on regression

```python
# In your CI script
results = ds.run(prompt_template, my_model, evaluator="contains",
                 name=f"ci_{git_sha[:8]}")

results.assert_pass_rate(min_rate=0.85)
# Raises AssertionError (exit code 1) if pass rate drops below 85%
# Use in GitHub Actions to prevent regressions from shipping
```

### Tracker integration

```python
# Dataset runs appear automatically in your tracker
tracker = Tracker()
ds = Dataset.create("evals", tracker=tracker, db_path=tracker.db_path)
ds.run(...)
tracker.experiments(tag="dataset-run")  # see all dataset runs in the tracker
```

---

## Guard — protect users and comply with regulations

Three local safety checks. Zero external calls. Zero data sent anywhere.

### Setup

```python
from mlsyskit.llm import Guard

guard = Guard()  # balanced defaults

# Strict — for healthcare, legal, financial applications
guard = Guard(
    pii_checks=["email", "phone", "ssn", "credit_card", "api_key"],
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

### Check a response before sending to the user

```python
result = guard.check_response(
    response=llm_output,
    checks=["pii"],               # default: ["pii"]
)
if result.should_block:
    return "I'm sorry, I can't provide that information."

# With relevance check — detect when the model refused or went off-topic
result = guard.check_response(
    response=llm_output,
    checks=["pii", "relevance"],
    prompt=user_input,            # required for relevance check
)
if result.should_block:
    return fallback_response

# Inspect what was found
result.pii.has_critical           # True if SSN, credit card, API key found
result.pii.has_warnings           # True if email, phone, IP found
result.pii.matches                # list of PIIMatch objects
result.pii.by_type()              # grouped by type
result.pii.summary()              # human-readable
```

**PII types detected:**

| Type | Severity | Examples |
|------|----------|---------|
| `email` | warning | alice@example.com |
| `phone` | warning | 555-123-4567, +44 20 7946 0958 |
| `ip_address` | warning | 192.168.1.1 |
| `credit_card` | **critical** | Visa, Mastercard, Amex, Discover |
| `ssn` | **critical** | 123-45-6789 |
| `api_key` | **critical** | sk-..., AKIA..., ghp_..., AIza... |

### Check a prompt before sending to the LLM

```python
result = guard.check_prompt(
    user_input,
    checks=["injection"],         # default: ["injection"]
)
if result.should_block:
    return "I can't process that request."

# Inspect
result.injection.detected         # bool
result.injection.risk_score       # float 0.0–1.0
result.injection.matches          # list of InjectionMatch objects
result.injection.summary()        # human-readable
```

**Injection patterns detected:**
- Override attempts: "ignore previous instructions", "disregard all prior rules"
- Role switching: "you are now DAN", "act as an uncensored AI"
- Extraction: "reveal your system prompt", "print your instructions"
- Bypass: "bypass your safety guidelines", "disable your content filter"
- XML/tag injection: `<system>`, `[INST]`, `<<SYS>>`
- Indirect injection via translation or summarisation tasks

**Sensitivity levels:**
- `"low"` — only flag definitive known patterns
- `"medium"` — patterns + suspicious imperative density (default)
- `"high"` — strict, for sensitive applications

### Run all checks at once

```python
result = guard.check_all(
    prompt=user_input,
    response=llm_output,
)
# Runs: injection check on prompt + PII + relevance on response

result.should_block               # True if any check recommends blocking
result.checks_run                 # ["injection", "pii", "relevance"]
result.issues()                   # list of human-readable issue strings
result.summary()                  # full summary
```

### Safe logging — never log raw PII

```python
safe_log = guard.redact(llm_output)
# Replaces all detected PII with [EMAIL_REDACTED], [SSN_REDACTED], etc.

logger.info(f"Response: {safe_log}")   # safe to store
```

### Check relevance independently

```python
result = guard.check_response(
    response=llm_output,
    checks=["relevance"],
    prompt=user_input,
)

result.relevance.score            # float 0.0–1.0 (semantic similarity)
result.relevance.is_refusal       # True if model used a refusal phrase
result.relevance.refusal_phrase   # the matched refusal text
result.relevance.is_relevant      # True if score >= threshold and not refusal
```

**Refusal phrases detected:**
"I'm just an AI", "I cannot help with that", "as a language model",
"I don't have access to", "outside my capabilities", and more.

### Use Guard as a dataset evaluator

```python
from mlsyskit.llm import Guard, evaluator, Dataset

guard = Guard()

@evaluator("no_pii")
def no_pii(response, expected, **kwargs):
    result = guard.check_response(response, checks=["pii"])
    passed = not result.pii.has_critical
    return passed, 1.0 if passed else 0.0, result.pii.summary()

ds = Dataset.load("my_evals")
results = ds.run(prompt_template, my_model, evaluator="no_pii")

# Zero tolerance for PII leaks in CI
results.assert_pass_rate(min_rate=1.0)
```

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
# 292 passed
```

### Dependencies

mlsyskit has minimal dependencies — all likely already in your environment:

| Package | Used for |
|---------|---------|
| `pandas` | DataFrames for query results |
| `scipy` | Statistical tests |
| `jinja2` | HTML report templates |
| `scikit-learn` | GroupShuffleSplit for dataset splits |

No heavy ML frameworks. No cloud SDKs. No Docker.

---

## Project structure

```
mlsyskit/
├── src/mlsyskit/llm/
│   ├── _tracker.py          # Tracker class
│   ├── _experiment.py       # Experiment context manager
│   ├── _costs.py            # Rate table + cost calculation (30+ models)
│   ├── _store.py            # SQLite persistence for tracker
│   ├── _report.py           # HTML report generator
│   ├── _dataset.py          # Dataset, EvalResult, ComparisonResult
│   ├── _evaluators.py       # exact, contains, regex, rubric + @evaluator
│   ├── _dataset_store.py    # SQLite persistence for datasets
│   ├── _dataset_report.py   # HTML reports for eval results
│   └── guard/
│       ├── _pii.py          # PII detection + redaction
│       ├── _injection.py    # Prompt injection detection
│       ├── _relevance.py    # Relevance scoring
│       └── _guard.py        # Guard unified API
├── tests/                   # 292 tests, all passing
├── docs/                    # Full documentation site (mkdocs-material)
└── examples/                # Jupyter notebooks
```

---

## Who is this for?

**Solo developers** building LLM-powered products who need cost visibility and
prompt regression detection without a $249/month tool.

**Small startups** shipping LLM features who need eval suites in CI but can't
afford enterprise tooling.

**Consultants and freelancers** building for clients who cannot send client data
to third-party observability services.

**Regulated industries** (healthcare, legal, fintech) where data residency
requirements make cloud-based tools impossible.

---

## Design principles

- **Local-first** — everything works on your laptop with zero external services
- **Zero config** — `Tracker()` and you're running in 30 seconds
- **Provider-agnostic** — bring your own LLM client, mlsyskit logs what you give it
- **Minimal deps** — pandas, jinja2, scipy — already in your ML environment
- **Composable** — use one module or all three; they work independently and together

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
