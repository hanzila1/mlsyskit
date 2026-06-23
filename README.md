# mlsyskit

Production LLM toolkit for engineers who ship.

Track costs. Compare prompts. Guard outputs.
Local-first. SQLite-based. No cloud dashboard required.

[![CI](https://github.com/yourusername/mlsyskit/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/mlsyskit/actions)
[![PyPI](https://img.shields.io/pypi/v/mlsyskit.svg)](https://pypi.org/project/mlsyskit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-292%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![mlsyskit hero banner](assets/mlsyskit-hero.png)

## Why mlsyskit?

Building production LLM systems creates three practical problems:

- Cost visibility: prompt and model experiments become expensive without tracking.
- Regression risk: prompt changes can silently reduce answer quality.
- Safety risk: LLM outputs can leak PII, accept injection attempts, or refuse incorrectly.

mlsyskit solves these locally with Tracker, Dataset, and Guard.

Works with OpenAI, Anthropic, Google, Mistral, Ollama, and local models.

![mlsyskit system overview](assets/system-overview.png)

## Installation

```bash
pip install mlsyskit
```

## Core modules

![mlsyskit core modules](assets/core-modules.png)

### Tracker

Track cost, latency, token usage, prompt versions, and experiment metadata.

```python
from mlsyskit.llm import Tracker

tracker = Tracker()

with tracker.experiment("support_v1") as exp:
    exp.log_prompt(
        "You are a support agent. Help: {issue}",
        inputs={"issue": "reset password"},
    )
    exp.log_response(
        content="You can reset your password using the email link.",
        model="gpt-4o-mini",
        input_tokens=32,
        output_tokens=18,
    )

print(tracker.cost_summary())
```

![Example LLM cost comparison](assets/cost-comparison.svg)

### Dataset

Run prompt regression tests before production.

```python
from mlsyskit.llm import Dataset
ds = Dataset.create("support_evals")

ds.add(
    "How do I reset my password?",
    expected="Must mention reset link",
    tags=["account"],
)

results = ds.run(
    prompt_template="You are a support agent. Help: {input}",
    model_fn=my_model,
    evaluator="contains",
    name="support_v1",
)

print(results.summary())
```

### Guard

Run local checks for PII, prompt injection, refusals, and unsafe output.

```python
from mlsyskit.llm import Guard

guard = Guard()

result = guard.check_response(
    "Your account email is alice@example.com.",
    checks=["pii"],
)

if result.should_block:
    print("Blocked unsafe response")
```

## Comparison

| Tool | Local-first | Cost tracking | Regression testing | Safety guards |
|------|------------:|-------------:|-------------------:|-------------:|
| mlsyskit | Yes | Yes | Yes | Yes |
| LangSmith | No | Yes | Partial | No |
| Braintrust | No | Yes | Yes | No |
| W&B Weave | No | Yes | Yes | No |
| Langfuse | Optional/self-hosted | Yes | Yes | Partial |

> Feature availability and pricing may change. Verify before relying on this comparison.

## Roadmap

![mlsyskit roadmap](assets/roadmap.png)

Future modules:

- Monitor
- Cards
- Features
- Cloud sync
- Dashboard
- Integrations

## Quick start resources

- Docs: `docs/index.md`
- Examples: `examples/`
- Tests: `pytest tests/`

## Contributing

```bash
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
pip install -e ".[dev]"
pre-commit install
pytest tests/
```

See `CONTRIBUTING.md` for details.

## License

MIT — see `LICENSE`

<div align="center">
<sub>Built for engineers who want local-first LLM tracking, evaluation, and guardrails without a hosted dashboard.</sub>
</div>
