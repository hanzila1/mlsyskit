# mlsyskit

**Local-first LLM development toolkit.**
Track prompts. Monitor quality. Control costs. Evaluate responses.
No cloud. No signup. No monthly bill.

```bash
pip install mlsyskit
```

---

## The 30-second pitch

Every LLM observability tool — LangSmith, Braintrust, W&B Weave — requires
a cloud account, sends your prompts to their servers, and charges per trace.

mlsyskit does the same job locally. Your data stays on your machine.
One SQLite file. Works with any LLM provider.

```python
from mlsyskit.llm import Tracker

tracker = Tracker()

with tracker.experiment("my_prompt_v2") as exp:
    exp.log_prompt("Summarise in 3 bullets: {text}", inputs={"text": doc})
    response = your_llm_client.call(...)
    exp.log_response(content=response.text, model="gpt-4o",
                     input_tokens=120, output_tokens=45)

tracker.report(output="report.html")
```

---

## Five modules

**LLM Tracker** — Track every prompt, response, cost, and latency locally.
Compare versions. Find your best experiment. Export HTML reports.
[Read the docs](llm/tracker/index.md)

**Dataset manager** — Version eval datasets. Run against any model. *(Phase 2)*

**Quality monitor** — Baseline your responses. Detect drift before users notice. *(Phase 3)*

**Eval suite** — Score responses locally, no external LLM needed. *(Phase 4)*

**LLM cards** — Auto-generate cards for any prompt+model combo. *(Phase 4)*

---

## Why local-first?

| Problem with cloud tools | mlsyskit answer |
|---|---|
| $29–249/month | $0/month — it's a local file |
| Prompts sent to third-party servers | Everything stays on your machine |
| Complex Docker/Postgres setup | `pip install mlsyskit` |
| Locked to one provider | Works with any LLM API |
| Account required | No account, no API key for the tool |

---

## Get started

- [Getting started guide](getting-started.md)
- [LLM Tracker docs](llm/tracker/index.md)
- [Full API reference](llm/tracker/api.md)
