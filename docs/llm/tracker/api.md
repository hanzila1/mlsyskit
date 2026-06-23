# Tracker API reference

## `Tracker`

```python
from mlsyskit.llm import Tracker
```

### Constructor

```python
Tracker(db_path="mlsyskit.db", custom_rates=None)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `db_path` | `str \| Path` | `"mlsyskit.db"` | SQLite file path. Created automatically. Pass `":memory:"` for tests. |
| `custom_rates` | `dict \| None` | `None` | Override pricing: `{"model-name": (input_per_1k, output_per_1k)}` |

---

### `tracker.experiment(name)`

Start a new experiment. Must be used as a context manager.

```python
with tracker.experiment("my_prompt_v3") as exp:
    ...
```

Status is set to `"success"` on clean exit, `"error"` on exception. Duration recorded automatically.

---

### `tracker.log(...)`

Log a completed call directly without a context manager.

```python
tracker.log(
    name="translation_v1",
    prompt="Translate: Hello",
    response="Bonjour",
    model="gpt-4o-mini",
    input_tokens=8,
    output_tokens=3,
    tags=["translate"],
)
```

| Parameter | Required | Description |
|---|---|---|
| `name` | ✓ | Experiment name |
| `prompt` | ✓ | Prompt text |
| `response` | ✓ | Response text |
| `model` | ✓ | Model name |
| `provider` | — | Inferred from model if omitted |
| `input_tokens` | — | Prompt token count |
| `output_tokens` | — | Completion token count |
| `latency_ms` | — | Round-trip latency in ms |
| `cost_usd` | — | Auto-calculated if token counts provided |
| `tags` | — | List of tag strings |

Returns the experiment UUID.

---

### `tracker.experiments(tag, model, provider, status)`

Return all experiments as a pandas DataFrame.

```python
tracker.experiments()                          # all
tracker.experiments(tag="rag")                 # by tag
tracker.experiments(model="gpt-4o")            # by model
tracker.experiments(status="error")            # failed only
tracker.experiments(model="gpt-4o", tag="v2") # combined
```

---

### `tracker.get(exp_id_or_name)`

Full details for one experiment. Returns `None` if not found.

```python
data = tracker.get("rag_v3")
data["prompt"]["template"]        # prompt template
data["prompt"]["rendered"]        # rendered prompt
data["response"]["content"]       # LLM response text
data["response"]["cost_usd"]      # cost in USD
data["response"]["input_tokens"]  # token counts
data["latency_ms"]                # round-trip ms
data["tags"]                      # list of tags
data["status"]                    # "success" or "error"
```

---

### `tracker.best(metric, higher_is_better, n)`

Top N experiments by a metric.

```python
tracker.best("cost_usd")                            # cheapest 5
tracker.best("latency_ms", n=10)                    # fastest 10
tracker.best("total_tokens", higher_is_better=True) # most verbose
```

Supported metrics: `"cost_usd"`, `"latency_ms"`, `"input_tokens"`, `"output_tokens"`, `"total_tokens"`

---

### `tracker.compare(experiment_names)`

Side-by-side comparison of multiple experiments.

```python
df = tracker.compare(["rag_v1", "rag_v2", "rag_v3"])
```

Returns a DataFrame where columns are experiment names and rows are: `model`, `provider`,
`status`, `latency_ms`, `prompt_template`, `response_preview`, `input_tokens`,
`output_tokens`, `total_tokens`, `cost_usd`, `tags`.

---

### `tracker.delete(exp_id_or_name)`

Permanently remove an experiment and all its data.

```python
tracker.delete("failed_experiment")
```

Raises `KeyError` if not found.

---

### `tracker.cost_summary()`

Full cost breakdown across all successful experiments.

```python
summary = tracker.cost_summary()
summary["total"]["total_cost"]          # total USD spent
summary["total"]["n_experiments"]       # number of experiments
summary["total"]["total_input_tokens"]  # total input tokens
summary["by_model"]                     # list: model, calls, cost, avg_latency
summary["by_tag"]                       # list: tag, calls, cost
```

---

### `tracker.set_rate(model, input_per_1k, output_per_1k, provider)`

Add or override a model pricing rate.

```python
tracker.set_rate("my-fine-tuned-model", input_per_1k=0.008, output_per_1k=0.024)
```

---

### `tracker.report(output, experiments)`

Generate a self-contained HTML report.

```python
tracker.report()                                         # all experiments
tracker.report(output="reports/v3_analysis.html")        # custom path
tracker.report(experiments=["v1", "v2", "v3"])           # specific subset
```

Returns the `Path` to the generated file. Opens in any browser, no internet needed.

---

## `Experiment`

Used inside `with tracker.experiment()`. Do not instantiate directly.

---

### `exp.log_prompt(template, inputs=None)`

```python
exp.log_prompt("Answer this: {question}", inputs={"question": q})
exp.log_prompt("What is the capital of France?")  # no variables
```

If `inputs` is provided, the template is rendered automatically.

---

### `exp.log_response(content, model, ...)`

```python
exp.log_response(
    content="The capital is Paris.",
    model="gpt-4o",
    input_tokens=15,
    output_tokens=6,
    # cost_usd auto-calculated from tokens if omitted
    finish_reason="stop",       # optional
    provider="openai",          # optional, inferred from model name
)
```

---

### `exp.tag(*tags)`

```python
exp.tag("rag", "v3", "production")
```

---

### `exp.log_artifact(path, name=None)`

```python
exp.log_artifact("outputs/prompt_v3.txt")
exp.log_artifact("plots/cost_chart.png", name="cost_chart")
```

---

### `exp.id` · `exp.name` · `exp.is_active`

```python
print(exp.id)        # UUID string
print(exp.name)      # name passed to tracker.experiment()
print(exp.is_active) # True inside the with block
```

---

## `CostCalculator`

```python
from mlsyskit.llm import CostCalculator

calc = CostCalculator()
cost = calc.calculate("gpt-4o", input_tokens=1000, output_tokens=500)
# → 0.0075

calc.known_models()   # all models in the rate table
calc.providers()      # ["anthropic", "cohere", "google", "mistral", "openai"]
```
