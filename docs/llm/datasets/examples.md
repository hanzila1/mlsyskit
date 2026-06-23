# Dataset examples

---

## Example 1 — sentiment classification (exact evaluator)

The simplest eval setup. You have a classification prompt and you need to know
if the model returns the right label consistently.

The real problem this solves: you switch from GPT-4o to GPT-4o-mini to cut costs.
You need to know if the cheaper model handles edge cases as well — not just your
3 obvious test cases, but a real distribution of inputs.

```python
from mlsyskit.llm import Dataset
import openai

client = openai.OpenAI()

def classify(prompt: str) -> str:
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
    )
    return r.choices[0].message.content.strip()

# Build from real production examples — not invented ones
ds = Dataset.create("sentiment_evals")

ds.add("The product exceeded my expectations!",    expected="positive", tags=["strong"])
ds.add("Absolutely terrible. Never again.",        expected="negative", tags=["strong"])
ds.add("It works fine I guess.",                   expected="neutral",  tags=["ambiguous"])
ds.add("Fast shipping but product was damaged.",   expected="negative", tags=["mixed"])
ds.add("Good value for money, would recommend.",   expected="positive", tags=["weak"])
ds.add("Not what I expected but still usable.",    expected="neutral",  tags=["ambiguous"])
ds.add("Five stars! Amazing quality.",             expected="positive", tags=["strong"])
ds.add("Took 3 weeks to arrive.",                  expected="negative", tags=["shipping"])

# Test your prompt
results_v1 = ds.run(
    prompt_template="Classify as exactly one of: positive / negative / neutral\n\nText: {input}\n\nLabel:",
    model_fn=classify,
    evaluator="exact",
    name="sentiment_v1",
    model="gpt-4o-mini",
)
print(results_v1.summary())

# Now test a stricter prompt
results_v2 = ds.run(
    prompt_template="Classify the sentiment. Reply with ONE word only: positive, negative, or neutral.\n\n{input}",
    model_fn=classify,
    evaluator="exact",
    name="sentiment_v2",
    model="gpt-4o-mini",
)

# Compare
comparison = Dataset.compare(results_v1, results_v2)
print(comparison.summary())
comparison.export("sentiment_comparison.html")

# Use in CI — fails build if quality drops
results_v2.assert_pass_rate(min_rate=0.875)  # at least 7/8 correct
```

---

## Example 2 — support response quality (contains evaluator)

The problem: your support chatbot must always mention specific policies —
the refund timeline, the contact method, the escalation path. A prompt change
breaks one of these and nobody notices until a customer complains.

The `contains` evaluator checks that required information is present in the
response, without requiring word-for-word matching.

```python
from mlsyskit.llm import Dataset
import anthropic

claude = anthropic.Anthropic()

def support_agent(prompt: str) -> str:
    r = claude.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return r.content[0].text

ds = Dataset.create("support_policy_evals")

# Each example has required phrases the response MUST include
ds.add(
    "How do I get a refund?",
    expected="irrelevant",
    tags=["billing"],
)
ds.add(
    "My order hasn't arrived after 3 weeks",
    expected="irrelevant",
    tags=["shipping"],
)
ds.add(
    "I need to speak to a manager",
    expected="irrelevant",
    tags=["escalation"],
)
ds.add(
    "Can I change my delivery address after ordering?",
    expected="irrelevant",
    tags=["shipping"],
)

PROMPT_V1 = "You are a helpful support agent for ShopCo. Answer the customer's question: {input}"
PROMPT_V2 = (
    "You are a professional support agent for ShopCo.\n"
    "Always mention: refund policy (5-7 business days), "
    "contact email (support@shopco.com), and escalation option if needed.\n"
    "Customer question: {input}"
)

# V1 — generic prompt, may miss required info
results_v1 = ds.run(
    PROMPT_V1, support_agent, evaluator="contains",
    must_contain=["support@shopco.com"],
    name="support_v1",
)

# V2 — explicit policy prompt
results_v2 = ds.run(
    PROMPT_V2, support_agent, evaluator="contains",
    must_contain=["support@shopco.com"],
    name="support_v2",
)

print("V1:", results_v1.summary())
print("\nV2:", results_v2.summary())
print("\nComparison:")
print(Dataset.compare(results_v1, results_v2).summary())

# What failed in V1?
print("\nV1 failures:")
for r in results_v1.failures():
    print(f"  Input: {r.input}")
    print(f"  Why:   {r.reasoning}\n")
```

---

## Example 3 — model cost audit (multi-model comparison)

The problem: GPT-4o costs 16x more than GPT-4o-mini per token.
For many tasks the cheaper model is just as good — but you need data to know that,
not a gut feeling. This example runs the same dataset across multiple models
and gives you a cost-vs-quality table.

```python
from mlsyskit.llm import Dataset
import openai
import anthropic

openai_client = openai.OpenAI()
anthropic_client = anthropic.Anthropic()

# Build a real extraction task — pull structured data from unstructured text
ds = Dataset.create("extraction_evals")

ds.add(
    "Order placed on 2024-03-15, delivery expected 2024-03-20",
    expected="irrelevant",
    tags=["date"],
)
ds.add(
    "Please contact Sarah at sarah.jones@company.com for details",
    expected="irrelevant",
    tags=["email"],
)
ds.add(
    "Invoice total: $1,234.56, due by March 31st 2024",
    expected="irrelevant",
    tags=["amount"],
)
ds.add(
    "Meeting scheduled for 14:30 on the 5th floor, Room B",
    expected="irrelevant",
    tags=["time"],
)

PROMPT = "Extract the date (format: YYYY-MM-DD) from this text. Reply with only the date: {input}"
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"

models = [
    ("gpt-4o-mini",                lambda p: openai_client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role":"user","content":p}], max_tokens=20
    ).choices[0].message.content.strip()),
    ("gpt-4o",                     lambda p: openai_client.chat.completions.create(
        model="gpt-4o", messages=[{"role":"user","content":p}], max_tokens=20
    ).choices[0].message.content.strip()),
    ("claude-3-5-haiku-20241022",  lambda p: anthropic_client.messages.create(
        model="claude-3-5-haiku-20241022", max_tokens=20,
        messages=[{"role":"user","content":p}]
    ).content[0].text.strip()),
]

results_by_model = {}
for model_name, model_fn in models:
    results = ds.run(
        PROMPT, model_fn, evaluator="regex",
        pattern=DATE_PATTERN,
        name=f"extraction_{model_name}",
        model=model_name,
    )
    results_by_model[model_name] = results
    print(f"{model_name}: {results.pass_rate:.1%} pass rate")

# Find the best model for this task
print("\n=== Summary ===")
for model_name, results in results_by_model.items():
    cost_str = f"${results.total_cost_usd:.5f}" if results.total_cost_usd else "unknown"
    print(f"{model_name:<45} {results.pass_rate:.1%}  {cost_str}")

# Export visual report for the best-performing model
best_model = max(results_by_model, key=lambda m: results_by_model[m].pass_rate)
results_by_model[best_model].export("extraction_best_model.html")
print(f"\nBest model: {best_model}")
print("Report: extraction_best_model.html")
```

---

## Tips

**Build datasets from production data, not invented examples.** Export 20-30 real
inputs from your logs, label them, and you have an eval suite that reflects what
your system actually encounters.

**Tag by difficulty.** `tags=["easy", "hard", "edge-case"]` lets you run a quick
smoke test on easy examples in CI and a thorough check on hard examples before release.

**Save your datasets.** `ds.save("evals.json")` exports to a portable JSON file
you can commit to git, share with your team, or reload on another machine.
Your eval dataset is an asset — version it.

**Run on a subset for fast CI.** `ds.run(..., tags=["smoke-test"])` with
5-10 carefully chosen examples gives you a fast check (under 10 seconds)
that catches the most common regressions without running the full suite every time.
