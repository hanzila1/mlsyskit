# Guard — safety checks for LLM inputs and outputs

You built a customer support chatbot. It works great in testing.
Then a user sends their credit card number trying to get help with a billing issue,
and your LLM echoes it back in the response. That response hits your logs,
your analytics pipeline, and possibly the user's screen. You just had a data leak.

That's what this module prevents.

## Three checks, all local

No external services. No API keys for the guard itself. No data sent anywhere.
Everything runs on your machine in milliseconds.

| Check | What it catches | Run on |
|---|---|---|
| `pii` | Emails, phones, SSNs, credit cards, API keys | Responses before sending to user |
| `injection` | Attempts to override your system prompt | Prompts before sending to LLM |
| `relevance` | Off-topic responses, model refusals | Responses before sending to user |

## Quickstart

```python
from mlsyskit.llm import Guard

guard = Guard()

# Check a response before sending to the user
result = guard.check_response(
    response=llm_output,
    checks=["pii", "relevance"],
    prompt=user_input,
)
if result.should_block:
    return "I'm sorry, I can't provide that information."

# Check a user prompt before sending to the LLM
result = guard.check_prompt(user_input, checks=["injection"])
if result.should_block:
    return "I can't process that request."

# Run everything at once
result = guard.check_all(prompt=user_input, response=llm_output)
if result.should_block:
    log_safety_event(result)
    return fallback_response
```

## Why local-first matters here

Every cloud-based guardrail service requires you to send your prompts and responses
through their infrastructure. For healthcare, legal, fintech, and any application
handling personal data, that's not an option. The Guard module runs entirely on
your machine — the data never leaves.

## The three checks in detail

### PII detection

Scans LLM responses for personally identifiable information that the model
accidentally included. Common sources: RAG retrieval that pulls in user records,
fine-tuned models that memorised training data, prompts that included context
with PII.

Detects: email addresses, phone numbers, credit card numbers, SSNs,
API keys and tokens, IP addresses.

```python
result = guard.check_response(response, checks=["pii"])
if result.pii.has_critical:
    # Credit card, SSN, or API key found — definitely block
    return fallback
if result.pii.has_warnings:
    # Email or phone found — review and decide

# Safe logging — never log raw PII
safe_log = guard.redact(response)
logger.info(f"Response: {safe_log}")
```

### Prompt injection detection

Scans user inputs for attempts to override your system prompt, extract internal
instructions, or switch the model into an unrestricted mode. Catches: "ignore
previous instructions", "you are now DAN", "reveal your system prompt", XML
tag injection, and more.

```python
result = guard.check_prompt(user_input, checks=["injection"])
if result.should_block:
    return "I can't process that request."
print(f"Risk score: {result.injection.risk_score}")
```

### Relevance checking

Detects when the model didn't actually answer the question — either because it
refused ("I'm just an AI and can't help with that") or because the response
is semantically unrelated to the prompt. Uses TF-IDF cosine similarity locally.
No LLM needed for the check itself.

```python
result = guard.check_response(
    response=llm_output,
    checks=["relevance"],
    prompt=user_input,
)
if result.relevance.is_refusal:
    # Model refused — trigger your fallback flow
if not result.relevance.is_relevant:
    # Response doesn't address the question
```

## Integrates with Phase 2 datasets

Use Guard as a custom evaluator in your eval datasets:

```python
from mlsyskit.llm import Guard, evaluator, Dataset

guard = Guard()

@evaluator("no_pii")
def no_pii(response, expected, **kwargs):
    result = guard.check_response(response, checks=["pii"])
    passed = not result.should_block
    return passed, 1.0 if passed else 0.0, result.summary()

ds = Dataset.load("my_evals")
results = ds.run(prompt_template, model_fn, evaluator="no_pii")
print(results.summary())
```

## Next steps

- [API reference](api.md) — every method and parameter
- [Examples](examples.md) — three complete worked examples
