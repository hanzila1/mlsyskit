# LLM Tracker

Track every prompt, response, cost, and latency from your LLM calls — locally,
with zero setup, for any provider.

## The problem it solves

When you're building with LLMs you quickly accumulate questions you can't answer:

- Which version of my prompt performs better?
- How much am I actually spending per request?
- Which model gives the best quality at the lowest cost?
- Did my last change make things faster or slower?

Most tools that answer these questions are cloud-based, charge per trace, and route
your API calls through their servers. The LLM Tracker stores everything locally in a
single SQLite file — no accounts, no monthly fees, no data leaving your machine.

## Quickstart

```python
from mlsyskit.llm import Tracker
import openai

client = openai.OpenAI()
tracker = Tracker()  # creates mlsyskit.db in current directory

with tracker.experiment("support_agent_v2") as exp:
    prompt = "You are a helpful support agent. Answer: {question}"
    exp.log_prompt(prompt, inputs={"question": "How do I reset my password?"})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": exp._store.get_prompt(exp.id)["rendered"]}]
    )

    exp.log_response(
        content=response.choices[0].message.content,
        model=response.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )
    exp.tag("support", "v2")

# See results
print(tracker.experiments())
print(tracker.cost_summary())
tracker.report(output="report.html")
```

## Key concepts

### Experiments
An experiment is one complete prompt → response cycle. It records the prompt template,
the rendered text, the response, token counts, cost, latency, and any tags you attach.

### Auto-recorded fields
You never have to manually log: start time, end time, latency in milliseconds, status
(`success` or `error`), Python version, and platform. These are always captured.

### Cost calculation
If you provide `input_tokens` and `output_tokens`, cost is calculated automatically
using the built-in rate table covering OpenAI, Anthropic, Google, Mistral, and Cohere.
You can override rates or add custom models — see [`CostCalculator`](../../../api).

### The database file
Everything is stored in `mlsyskit.db` — a standard SQLite file. You can open it with
any SQLite browser, commit it to git as your experiment history, or move it between machines.

## Three ways to track

### 1. Context manager (recommended)

```python
with tracker.experiment("my_prompt_v3") as exp:
    exp.log_prompt("Translate to French: {text}", inputs={"text": "Hello"})
    response = your_client.call(...)
    exp.log_response(content=response.text, model="gpt-4o",
                     input_tokens=10, output_tokens=5)
```

Status is automatically set to `success` or `error`. Latency is recorded automatically.

### 2. Direct log

```python
tracker.log(
    name="translation_v1",
    prompt="Translate to French: Hello",
    response="Bonjour",
    model="gpt-4o-mini",
    input_tokens=8,
    output_tokens=3,
)
```

Use this when you already have the response and want to record it without a context manager.

### 3. Works with any provider

```python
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

# Any other provider
exp.log_response(content=text, model="my-model",
                 latency_ms=340, cost_usd=0.002)
```

## Next steps

- [API reference](api.md) — every method documented
- [Examples](examples.md) — three complete worked examples
