# Tracker examples

---

## Example 1 — minimal (any provider, 5 minutes)

The smallest useful tracking session. Works regardless of which LLM you use.

```python
from mlsyskit.llm import Tracker
import openai

client = openai.OpenAI()
tracker = Tracker()

with tracker.experiment("hello_world") as exp:
    prompt = "Explain what a REST API is in one sentence."
    exp.log_prompt(prompt)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    exp.log_response(
        content=response.choices[0].message.content,
        model=response.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )

print(tracker.experiments()[["name", "status", "latency_ms"]])
print(tracker.cost_summary())
```

---

## Example 2 — comparing prompt versions

The most common real-world use case: you have a prompt, you want to improve it,
and you want to know objectively which version is better.

```python
from mlsyskit.llm import Tracker
import anthropic

client = anthropic.Anthropic()
tracker = Tracker(db_path="prompt_experiments.db")

documents = [
    "Renewable energy adoption grew 40% globally last year, driven by falling solar costs...",
    "Central banks raised interest rates for the third consecutive quarter...",
    "A new study found Mediterranean diet reduces cardiovascular risk by 30%...",
]

# Version 1: simple instruction
prompt_v1 = "Summarise the following text in 2-3 sentences:\n\n{text}"

# Version 2: structured with constraints
prompt_v2 = (
    "You are a professional editor. Summarise the following text in exactly 2 sentences. "
    "Focus on the key finding and its significance. Be specific, not vague.\n\n{text}"
)

# Version 3: role + format
prompt_v3 = (
    "Summarise in 2 bullet points (each under 20 words):\n\n{text}"
)

for doc in documents:
    for version, template in [("v1", prompt_v1), ("v2", prompt_v2), ("v3", prompt_v3)]:
        exp_name = f"summarise_{version}_{documents.index(doc)}"

        with tracker.experiment(exp_name) as exp:
            exp.log_prompt(template, inputs={"text": doc})
            rendered = template.format(text=doc)

            response = client.messages.create(
                model="claude-3-5-haiku-20241022",
                max_tokens=200,
                messages=[{"role": "user", "content": rendered}]
            )

            exp.log_response(
                content=response.content[0].text,
                model=response.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
            exp.tag(f"summarise", version, "haiku")

# Compare the three approaches
print("=== Version comparison ===")
v1_exps = tracker.experiments(tag="v1")
v2_exps = tracker.experiments(tag="v2")
v3_exps = tracker.experiments(tag="v3")

for label, df in [("v1", v1_exps), ("v2", v2_exps), ("v3", v3_exps)]:
    avg_cost    = df["id"].apply(lambda i: tracker.get(i)["response"]["cost_usd"] or 0).mean()
    avg_latency = df["latency_ms"].mean()
    print(f"{label}: avg_cost=${avg_cost:.5f}  avg_latency={avg_latency:.0f}ms")

# Find cheapest
print("\n=== Cheapest experiments ===")
print(tracker.best("cost_usd", n=5)[["name", "metric_value"]])

# Full visual report
tracker.report(output="prompt_comparison_report.html")
print("\nOpen prompt_comparison_report.html to see the full comparison.")
```

---

## Example 3 — multi-model cost and quality audit

You want to choose between models. Here's how to run the same prompts
against multiple models and get a real cost/quality comparison.

```python
from mlsyskit.llm import Tracker, CostCalculator
import openai
import anthropic

openai_client = openai.OpenAI()
anthropic_client = anthropic.Anthropic()
tracker = Tracker(db_path="model_audit.db")

# Your real eval prompts — replace with your actual use case
eval_prompts = [
    {"task": "classification",  "prompt": "Classify as positive/negative/neutral: 'The product works great but shipping was slow.'"},
    {"task": "extraction",      "prompt": "Extract all email addresses from: 'Contact us at help@example.com or sales@company.io'"},
    {"task": "code_generation", "prompt": "Write a Python function that removes duplicates from a list while preserving order."},
    {"task": "reasoning",       "prompt": "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies?"},
]

models = [
    ("gpt-4o-mini",                "openai"),
    ("gpt-4o",                     "openai"),
    ("claude-3-5-haiku-20241022",  "anthropic"),
    ("claude-3-5-sonnet-20241022", "anthropic"),
]

for item in eval_prompts:
    for model_name, provider in models:
        exp_name = f"{item['task']}_{model_name.replace('.', '_')}"

        with tracker.experiment(exp_name) as exp:
            exp.log_prompt(item["prompt"])

            try:
                if provider == "openai":
                    r = openai_client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": item["prompt"]}],
                        max_tokens=200,
                    )
                    exp.log_response(
                        content=r.choices[0].message.content,
                        model=r.model,
                        input_tokens=r.usage.prompt_tokens,
                        output_tokens=r.usage.completion_tokens,
                    )
                else:
                    r = anthropic_client.messages.create(
                        model=model_name,
                        max_tokens=200,
                        messages=[{"role": "user", "content": item["prompt"]}],
                    )
                    exp.log_response(
                        content=r.content[0].text,
                        model=r.model,
                        input_tokens=r.usage.input_tokens,
                        output_tokens=r.usage.output_tokens,
                    )
            except Exception as e:
                # The context manager marks this 'error' automatically
                raise

            exp.tag(item["task"], model_name, provider)

# Results
summary = tracker.cost_summary()
print("=== Cost by model ===")
for row in summary["by_model"]:
    print(f"  {row['model']:<45} ${row['cost']:.5f}  "
          f"avg_latency={row['avg_latency_ms']:.0f}ms  calls={row['calls']}")

print(f"\nTotal spent: ${summary['total']['total_cost']:.5f}")
print(f"Total tokens: {summary['total']['total_input_tokens'] + summary['total']['total_output_tokens']:,}")

# Export full report
tracker.report(output="model_audit_report.html")
print("\nFull report: model_audit_report.html")
```

---

## Tips

**Name experiments consistently** — `{task}_{model}_{version}` (e.g. `summarise_gpt4o_v3`)
makes `tracker.compare()` and `tracker.best()` much more useful.

**Commit your `.db` file to git** — it's your complete experiment history.
Treat it like a lab notebook you can always return to.

**Use `tracker.set_rate()`** for fine-tuned models or private deployments:
```python
tracker.set_rate("my-fine-tuned-model", input_per_1k=0.008, output_per_1k=0.024)
```

**Tag everything** — `exp.tag("rag", "v3", "production")` makes filtering instant later.
