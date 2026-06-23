# Contributing to mlsyskit

Thanks for your interest in contributing.

## Setup

```bash
git clone https://github.com/yourusername/mlsyskit
cd mlsyskit
uv sync --extra dev
pre-commit install
```

## Running tests

```bash
uv run pytest                    # all tests with coverage
uv run pytest tests/test_tracker # single module
uv run pytest -x                 # stop on first failure
```

## Code style

We use `ruff` for linting and formatting. It runs automatically on commit via pre-commit.

```bash
uv run ruff check src/ tests/    # check
uv run ruff check --fix src/     # auto-fix
```

## Adding a new feature

1. Write the test first in `tests/`
2. Implement in `src/mlsyskit/`
3. Add or update the relevant doc page in `docs/`
4. Open a PR against `main`

## Releasing

Releases are triggered by pushing a version tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

GitHub Actions handles the rest — builds the package and publishes to PyPI automatically.
