# Getting started

## Requirements

- Python 3.10 or higher
- An LLM API client (OpenAI, Anthropic, etc.) — mlsyskit works around your existing client

## Install

```bash
pip install mlsyskit
```

That is the complete setup. No accounts, no API keys for mlsyskit itself, no configuration files.

## Your first tracked experiment

```python
from mlsyskit.llm import Tracker
import openai

client = openai.OpenAI()  # your normal client setup
tracker = Tracker()       # creates mlsyskit.db in current directory

with tracker.experiment("hello_world") as exp:
    prompt = "Explain Python decorators in one sentence."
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

# See your experiment
print(tracker.experiments())
```

## View your results

```python
# All experiments
tracker.experiments()

# Cost summary
tracker.cost_summary()

# Export a report — open in any browser
tracker.report(output="report.html")
```

## Where is the data stored?

Everything goes into `mlsyskit.db` in your current working directory.
This is a standard SQLite file — you can open it with any SQLite browser,
commit it to git, or move it between machines.

```python
# Use a different location
tracker = Tracker(db_path="~/projects/my_app/experiments.db")

# Check where it is
print(tracker.db_path)
```

## Development install

```bash
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
pip install -e ".[dev]"
pytest tests/
```

## Next steps

- [LLM Tracker — full overview](llm/tracker/index.md)
- [API reference](llm/tracker/api.md)
- [Worked examples](llm/tracker/examples.md)
