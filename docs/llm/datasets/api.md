# Dataset API reference

## `Dataset`

```python
from mlsyskit.llm import Dataset
```

---

### `Dataset.create(name, description, db_path, tracker)`

Create a new empty dataset.

```python
ds = Dataset.create("support_evals")
ds = Dataset.create("support_evals",
                    description="Real support tickets from Q1 2025",
                    db_path="my_project.db")

# With tracker integration — runs logged automatically
from mlsyskit.llm import Tracker
tracker = Tracker()
ds = Dataset.create("support_evals", tracker=tracker,
                    db_path=tracker.db_path)
```

---

### `Dataset.load(name, db_path, tracker)`

Load an existing dataset by name. Raises `KeyError` if not found.

```python
ds = Dataset.load("support_evals")
ds = Dataset.load("support_evals", db_path="my_project.db")
```

---

### `Dataset.from_csv(path, input_col, expected_col, name, tags_col, ...)`

Create a dataset from a CSV file.

```python
ds = Dataset.from_csv("tickets.csv")  # expects "input" and "expected" columns
ds = Dataset.from_csv("tickets.csv",
                      input_col="user_message",
                      expected_col="ideal_response",
                      name="support_q1",
                      tags_col="category")
```

| Parameter | Default | Description |
|---|---|---|
| `path` | — | Path to CSV file |
| `input_col` | `"input"` | Column name for input text |
| `expected_col` | `"expected"` | Column name for expected output |
| `name` | filename stem | Dataset name |
| `tags_col` | `None` | Optional column with comma-separated tags |

---

### `Dataset.from_json(path, name, ...)`

Create a dataset from a JSON file (list of objects with `input` and `expected` keys).

```python
# JSON format: [{"input": "...", "expected": "...", "tags": ["easy"]}, ...]
ds = Dataset.from_json("evals.json")
ds = Dataset.from_json("evals.json", name="my_evals")
```

---

### `ds.add(input_text, expected, tags)`

Add one example. Returns the example's UUID.

```python
# For exact evaluator — expected is the exact label
ds.add("The food was great!", expected="positive")

# For contains evaluator — expected describes required content
ds.add("I need a refund",
       expected="Must mention refund process and timeline",
       tags=["billing", "critical"])

# For rubric evaluator — expected is the quality rubric
ds.add("Summarise the Q3 report",
       expected="Is it under 100 words and covers revenue and profit?")
```

Raises `ValueError` if `input_text` or `expected` is empty.

---

### `ds.run(prompt_template, model_fn, evaluator, name, ...)`

Run the dataset. Returns an `EvalResult`.

```python
results = ds.run(
    prompt_template="Classify sentiment: {input}",   # {input} required
    model_fn=my_llm_function,                         # your client
    evaluator="exact",                                # exact|contains|regex|rubric
    name="sentiment_v2",                              # optional, auto-generated if omitted
    model="gpt-4o-mini",                              # for display/tracking
)
```

| Parameter | Description |
|---|---|
| `prompt_template` | Must contain `{input}` placeholder |
| `model_fn` | `Callable[[str], str]` — takes rendered prompt, returns response |
| `evaluator` | `"exact"`, `"contains"`, `"regex"`, `"rubric"`, or custom |
| `name` | Human-readable run name |
| `model` | Model name for display (e.g. `"gpt-4o-mini"`) |
| `tags` | Filter — only run examples with these tags |
| `must_contain` | For `contains` evaluator — list of required strings |
| `pattern` | For `regex` evaluator — the regex pattern |
| `rubric` | For `rubric` evaluator — plain-English criteria (overrides expected) |
| `judge_fn` | For `rubric` evaluator — your LLM client for judging |
| `stop_on_error` | If True, raise on first model error (default: False) |

---

### `Dataset.compare(baseline, candidate)`

Compare two `EvalResult` objects. Returns a `ComparisonResult`.

```python
comparison = Dataset.compare(results_v1, results_v2)
print(comparison.summary())
comparison.export("comparison.html")
```

---

### `ds.examples(tags)` · `ds.size()` · `ds.tags()` · `ds.runs()`

```python
ds.examples()              # all examples as DataFrame
ds.examples(tags=["hard"]) # filtered by tag
ds.size()                  # number of examples
ds.tags()                  # all unique tags
ds.runs()                  # history of all runs as DataFrame
```

---

### `ds.save(path)` · `Dataset.from_json(path)`

```python
ds.save("support_evals.json")          # export to JSON
ds2 = Dataset.from_json("support_evals.json")  # reimport
```

---

## `EvalResult`

Returned by `ds.run()`.

```python
results.pass_rate        # float 0.0–1.0
results.n_passed         # int
results.n_failed         # int
results.avg_cost_usd     # float or None
results.total_cost_usd   # float or None
results.avg_latency_ms   # float or None
results.avg_score        # float 0.0–1.0

results.passes()         # list[ExampleResult] — only passed
results.failures()       # list[ExampleResult] — only failed
results.errors()         # list[ExampleResult] — model call errors

results.table()          # pd.DataFrame — full results
results.summary()        # str — human-readable summary
results.export("out.html")          # self-contained HTML report

# CI usage — raises AssertionError if below threshold
results.assert_pass_rate(min_rate=0.85)
```

---

## `ComparisonResult`

Returned by `Dataset.compare()`.

```python
comparison.improvements()      # examples that failed baseline, pass candidate
comparison.regressions()       # examples that passed baseline, fail candidate
comparison.pass_rate_delta()   # float — positive means improvement
comparison.cost_delta()        # float or None — negative means cheaper
comparison.latency_delta()     # float or None — negative means faster
comparison.unchanged_passes()  # int
comparison.unchanged_failures()# int

comparison.summary()           # str — human-readable comparison
comparison.export("comparison.html")  # self-contained HTML report
```

---

## Evaluator configuration

### `exact`
No extra parameters. Case-insensitive, strips whitespace.

### `contains`
```python
results = ds.run(prompt, model_fn, evaluator="contains",
                 must_contain=["refund", "48 hours"],  # all must appear
                 mode="all")                            # "all" or "any"
```

### `regex`
```python
results = ds.run(prompt, model_fn, evaluator="regex",
                 pattern=r"\d{4}-\d{2}-\d{2}")  # date format
```

### `rubric`
```python
results = ds.run(prompt, model_fn, evaluator="rubric",
                 rubric="Is it under 100 words and professionally toned?",
                 judge_fn=my_llm_fn)  # your own LLM client for judging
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

results = ds.run(prompt, model_fn, evaluator="json_valid")
```
