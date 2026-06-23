# Dataset manager

You changed your prompt. You think it's better. But you don't actually know.

That's the problem this module solves.

## The real problem

Every developer building with LLMs tests their prompt on the same 3-5 examples
they thought of while writing it. These are never the hard cases. The prompt looks
fine. They deploy. A week later, a user sends an edge case that breaks it — unusual
phrasing, a short input, a language mix — and nobody noticed because there was
no systematic testing in place.

Then comes the worse version of the problem: you change the prompt to fix the edge
case, and now something that was working before silently breaks. You have no record
of what the previous prompt produced. You have no way to measure whether you made
things better or worse across your real input distribution.

The dataset manager fixes this with three concepts:

1. **A dataset** — a versioned collection of real examples from your actual use case
2. **A run** — your prompt + model executed against the full dataset, scored automatically
3. **A comparison** — two runs side by side, showing exactly what improved and what regressed

## Quickstart

```python
from mlsyskit.llm import Dataset

# Build a dataset from real examples — not made-up ones
ds = Dataset.create("support_evals")

ds.add("How do I reset my password?",
       expected="Must mention email link and 15-minute expiry")
ds.add("I was charged twice for the same order",
       expected="Must acknowledge error, apologize, mention refund timeline")
ds.add("Can I change my subscription plan mid-month?",
       expected="Must mention proration and billing cycle")
ds.add("My account was hacked",
       expected="Must mention immediate password reset and security team contact")

# Define your model function — your own client, your own API key
import openai
client = openai.OpenAI()

def my_model(prompt: str) -> str:
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content

# Run your prompt against the full dataset
results = ds.run(
    prompt_template="You are a professional support agent. Answer clearly: {input}",
    model_fn=my_model,
    evaluator="contains",
    name="support_v1",
    model="gpt-4o-mini",
)

print(results.summary())
results.export("results_v1.html")
```

## Measuring improvement

This is the core workflow. You change something — prompt, model, temperature — and
you want to know whether it actually got better:

```python
# After changing your prompt:
results_v2 = ds.run(
    prompt_template="You are a senior support specialist. Be concise and helpful: {input}",
    model_fn=my_model,
    evaluator="contains",
    name="support_v2",
    model="gpt-4o-mini",
)

# Compare — see exactly what improved and what regressed
comparison = Dataset.compare(results_v1, results_v2)
print(comparison.summary())

# Output:
# Comparison: 'support_v1' → 'support_v2'
# Pass rate:  75.0% → 100.0%  ▲ 25.0%
# Improvements: 1 (failed → passed)
# Regressions:  0 (passed → failed)
```

No more guessing. Every change is measurable.

## Use in CI

The most powerful use of datasets is catching regressions before they ship.
Add this to your GitHub Actions workflow:

```python
# ci_eval.py — run this in CI on every PR
from mlsyskit.llm import Dataset
import sys

ds = Dataset.load("support_evals")

def my_model(prompt):
    # your model function

results = ds.run(
    prompt_template=open("prompts/support_v3.txt").read() + " {input}",
    model_fn=my_model,
    evaluator="contains",
    name=f"ci_run_{os.environ.get('GITHUB_SHA', 'local')[:8]}",
)

# Fails the CI build if pass rate drops below 85%
results.assert_pass_rate(min_rate=0.85)
```

```yaml
# .github/workflows/eval.yml
- name: Run LLM evals
  run: python ci_eval.py
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

No eval cloud service needed. No third-party account. Just Python.

## Four evaluators

| Evaluator | Best for | Needs LLM? |
|---|---|---|
| `exact` | Classification, yes/no, single labels | No |
| `contains` | Support responses, required phrases | No |
| `regex` | Format validation, dates, emails | No |
| `rubric` | Open-ended quality, tone, accuracy | Yes (your own) |

See [API reference](api.md) for full configuration options.

## Next steps

- [API reference](api.md) — every method and parameter
- [Examples](examples.md) — three complete worked examples
