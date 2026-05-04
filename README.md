# mlsyskit

[![CI](https://github.com/yourusername/mlsyskit/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/mlsyskit/actions)
[![PyPI version](https://img.shields.io/pypi/v/mlsyskit.svg)](https://pypi.org/project/mlsyskit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A local-first ML toolkit for solo engineers and small teams.**

No servers. No cloud accounts. No DevOps team needed.  
`pip install mlsyskit` and you have production ML habits working in 5 minutes.

---

## The problem

Building ML in production means juggling experiment tracking, data validation, drift monitoring, and consistent feature pipelines — and every existing tool either requires a cloud account, a dedicated infra team, or a week of setup.

mlsyskit does all of it locally, with a SQLite file and a few Python functions.

---

## Modules

| Module | What it does |
|--------|-------------|
| `mlsyskit.tracker` | Track experiments, log metrics, compare runs, export HTML reports |
| `mlsyskit.data` | Validate data schemas, detect leakage, handle class imbalance |
| `mlsyskit.monitor` | Detect data drift and distribution shift between training and production |
| `mlsyskit.features` | Define features once, run identically in training and inference |
| `mlsyskit.cards` | Auto-generate model cards from training runs |

---

## Quickstart

```bash
pip install mlsyskit
```

### Experiment tracking

```python
from mlsyskit.tracker import Tracker

tracker = Tracker()  # stores everything in ./mlsyskit.db — no setup needed

with tracker.run("logistic_v1") as run:
    run.log_param(lr=0.01, max_iter=100)
    # ... train your model ...
    run.log(accuracy=0.91, f1=0.88)

# Compare multiple runs
df = tracker.compare(["logistic_v1", "logistic_v2"])
print(df)

# Export a visual HTML report
tracker.report(output="report.html")
```

### Data validation

```python
from mlsyskit.data import Schema, check_leakage, split

# Infer schema from training data and validate new data against it
schema = Schema.infer(train_df)
report = schema.validate(production_df)
print(report.summary())

# Smart stratified split with automatic imbalance warning
splits = split(df, target="label", strategy="stratified")

# Catch leakage before it silently inflates your metrics
check_leakage(splits.train, splits.test)
```

### Drift monitoring

```python
from mlsyskit.monitor import DriftMonitor

monitor = DriftMonitor()
monitor.set_baseline(train_df)        # run once after training

# Later, in production:
report = monitor.check(production_df)
print(report.summary())               # feature-by-feature drift scores
monitor.report(output="drift.html")   # visual HTML report
```

---

## Installation

```bash
# Standard install
pip install mlsyskit

# With class imbalance support
pip install "mlsyskit[imbalance]"

# Development install
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
uv sync --extra dev
uv run pytest
```

---

## Design principles

- **Local-first** — everything works on your laptop with zero external services
- **Zero config** — sensible defaults, one-line setup
- **Minimal deps** — `pandas`, `scipy`, `jinja2` — already in your environment
- **Cloud-optional** — swap the SQLite backend for S3 or Postgres when you're ready

---

## Roadmap

- [x] Project skeleton + CI
- [ ] Experiment tracker (Phase 1)
- [ ] Training data toolkit (Phase 2)
- [ ] Drift monitor (Phase 3)
- [ ] Model card generator (Phase 4)
- [ ] Feature pipeline (Phase 4)
- [ ] PyPI release (Phase 5)

---

## Contributing

PRs welcome. Please run `uv run pytest` and `uv run ruff check` before submitting.

## License

MIT
