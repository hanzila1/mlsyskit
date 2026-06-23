# Changelog

All notable changes documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) · [Semantic Versioning](https://semver.org/)

---

## [0.1.0] — unreleased

### Added

**Phase 0 — project skeleton**
- `src/` layout with `pyproject.toml` (hatchling build backend)
- GitHub Actions CI — lint + tests on Python 3.10, 3.11, 3.12 on every push
- Auto-publish to PyPI on version tag via GitHub Actions
- pre-commit hooks — ruff linting and formatting
- mkdocs-material documentation site scaffold
- MIT license, CONTRIBUTING.md

**Phase 1 — LLM experiment tracker (`mlsyskit.llm`)**
- `Tracker` class — local SQLite-backed LLM experiment store, zero configuration
- `tracker.experiment(name)` — context manager that auto-records latency, status, Python version, platform
- `exp.log_prompt(template, inputs)` — log prompt template and auto-render with inputs
- `exp.log_response(content, model, input_tokens, output_tokens, ...)` — log LLM response with auto cost calculation
- `exp.tag(*tags)` — attach free-form labels
- `exp.log_artifact(path, name)` — record file artifacts with MD5 checksum
- `tracker.log(...)` — direct logging without context manager
- `tracker.experiments(tag, model, provider, status)` — query as pandas DataFrame
- `tracker.get(name)` — full details for one experiment
- `tracker.best(metric, higher_is_better, n)` — top N by cost, latency, or tokens
- `tracker.compare(names)` — side-by-side prompt/response/cost diff
- `tracker.delete(name)` — remove experiment and all data
- `tracker.cost_summary()` — total + per-model + per-tag cost breakdown
- `tracker.report(output, experiments)` — self-contained HTML report, dark mode, no internet required
- `tracker.set_rate(model, input_per_1k, output_per_1k)` — custom pricing for private models
- `CostCalculator` — built-in rate table for OpenAI, Anthropic, Google, Mistral, Cohere (30+ models)
- Provider auto-inference from model name
- 108 tests, 91%+ coverage
- Full documentation: concept page, API reference, 3 worked examples
- Example notebook: end-to-end multi-provider experiment tracking

**Phase 2 — Dataset manager (`mlsyskit.llm.Dataset`)**
- `Dataset.create()` — create a versioned eval dataset locally
- `Dataset.load()` — reload an existing dataset by name
- `Dataset.from_csv()` — import from CSV with configurable column mapping
- `Dataset.from_json()` — import from JSON list format
- `ds.add(input, expected, tags)` — add examples with optional tag filtering
- `ds.run(prompt_template, model_fn, evaluator, ...)` — run full dataset eval
- Four built-in evaluators: `exact`, `contains`, `regex`, `rubric`
- Custom evaluators via `@evaluator("name")` decorator
- `EvalResult.summary()` — human-readable pass rate + failure analysis
- `EvalResult.table()` — full results as pandas DataFrame
- `EvalResult.failures()` / `.passes()` / `.errors()` — filtered views
- `EvalResult.assert_pass_rate(min_rate)` — CI integration, raises on regression
- `EvalResult.export("results.html")` — self-contained HTML report
- `Dataset.compare(baseline, candidate)` — side-by-side improvement/regression analysis
- `ComparisonResult.improvements()` / `.regressions()` — what changed
- `ComparisonResult.export("comparison.html")` — visual comparison report
- `ds.save()` — export dataset to portable JSON
- Tracker integration — every dataset run logged as an experiment automatically
- 88 new tests (196 total), 91%+ coverage

**Phase 3 — Guard module (`mlsyskit.llm.Guard`)**
- `Guard` class — unified safety checks, zero external calls
- `guard.check_response(response, checks, prompt)` — check before sending to user
- `guard.check_prompt(prompt, checks)` — check before sending to LLM
- `guard.check_all(prompt, response)` — run all checks at once
- `guard.redact(text)` — replace PII with [TYPE_REDACTED] for safe logging
- PII detection — email, phone, SSN, credit card, API keys, IP addresses
- Injection detection — 13 pattern categories, imperative ratio scoring, 3 sensitivity levels
- Relevance scoring — TF-IDF cosine similarity, refusal phrase detection
- `GuardResult` — unified result with should_block flag, issues list, summary
- Integrates with Phase 2 datasets via `@evaluator` decorator
- 3 documentation pages with real-world examples
