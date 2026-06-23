"""
mlsyskit.llm._dataset_report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
HTML report generators for dataset eval results and comparisons.
Self-contained — opens in any browser, no internet required.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from mlsyskit.llm._dataset import ComparisonResult, EvalResult


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


_BASE_CSS = """
:root{--bg:#fff;--bg2:#f8f7f4;--bg3:#f1efe9;--text:#1a1a18;--text2:#5c5b57;
  --text3:#8c8b85;--border:rgba(0,0,0,0.09);--border2:rgba(0,0,0,0.16);
  --teal:#1D9E75;--teal-bg:#e1f5ee;--teal-tx:#085041;
  --red:#E24B4A;--red-bg:#fcebeb;--red-tx:#501313;
  --amber:#BA7517;--amber-bg:#faeeda;--amber-tx:#633806;
  --blue:#378ADD;--blue-bg:#e6f1fb;--blue-tx:#0c447c;
  --radius:10px;--mono:"SF Mono","Fira Code",monospace}
@media(prefers-color-scheme:dark){:root{
  --bg:#1c1c1a;--bg2:#242422;--bg3:#2a2a28;
  --text:#e6e4dd;--text2:#b0ae a6;--text3:#6e6d68;
  --border:rgba(255,255,255,0.09);--border2:rgba(255,255,255,0.16);
  --teal-bg:#085041;--teal-tx:#9fe1cb;--red-bg:#501313;--red-tx:#f7c1c1;
  --amber-bg:#633806;--amber-tx:#fac775;--blue-bg:#0c447c;--blue-tx:#b5d4f4}}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
     background:var(--bg3);color:var(--text);font-size:14px;line-height:1.6}
.header{background:var(--bg);border-bottom:0.5px solid var(--border2);
        padding:1.1rem 2rem;display:flex;justify-content:space-between;align-items:center}
.logo{font-size:16px;font-weight:600;letter-spacing:-.3px}
.logo span{color:var(--teal)}
.meta{font-size:12px;color:var(--text3)}
.main{max-width:1100px;margin:0 auto;padding:1.5rem 2rem}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:1.5rem}
.stat{background:var(--bg);border:0.5px solid var(--border);
      border-radius:var(--radius);padding:.9rem 1rem}
.stat-v{font-size:22px;font-weight:500;display:block}
.stat-v.green{color:var(--teal)}.stat-v.red{color:var(--red)}
.stat-v.amber{color:var(--amber)}
.stat-l{font-size:11px;color:var(--text3);margin-top:3px;display:block;
        text-transform:uppercase;letter-spacing:.04em}
.section{background:var(--bg);border:0.5px solid var(--border);
         border-radius:var(--radius);margin-bottom:1rem;overflow:hidden}
.section-head{padding:.7rem 1.25rem;border-bottom:0.5px solid var(--border);
              display:flex;justify-content:space-between;align-items:center}
.sh-title{font-size:13px;font-weight:500;color:var(--text2)}
.sh-note{font-size:11px;color:var(--text3)}
table{width:100%;border-collapse:collapse;font-size:13px}
th{padding:.55rem 1rem;text-align:left;color:var(--text3);font-weight:400;
   font-size:11px;text-transform:uppercase;letter-spacing:.05em;
   border-bottom:0.5px solid var(--border);background:var(--bg2);white-space:nowrap}
td{padding:.6rem 1rem;border-bottom:0.5px solid var(--border);
   color:var(--text);vertical-align:top;font-size:13px}
tr:last-child td{border-bottom:none}
tr:hover td{background:var(--bg2)}
.pass{background:var(--teal-bg);color:var(--teal-tx);
      font-size:11px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.fail{background:var(--red-bg);color:var(--red-tx);
      font-size:11px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.mono{font-family:var(--mono);font-size:11px}
.text-preview{max-width:220px;overflow:hidden;text-overflow:ellipsis;
              white-space:nowrap;display:block}
.reasoning{font-size:12px;color:var(--text2)}
.tag{display:inline-block;background:var(--bg3);border:0.5px solid var(--border2);
     border-radius:999px;font-size:10px;padding:1px 6px;color:var(--text2);margin:1px}
.empty{padding:2rem;text-align:center;color:var(--text3)}
.improve{background:var(--teal-bg)!important}.regress{background:var(--red-bg)!important}
"""


def generate_eval_report(result: EvalResult, output_path: Path) -> None:
    """Generate a self-contained HTML report for a single EvalResult."""
    rows_html = ""
    for r in result.results:
        status = "PASS" if r.passed else "FAIL"
        badge_class = "pass" if r.passed else "fail"
        input_preview = (r.input[:80] + "...") if len(r.input) > 80 else r.input
        response_preview = ""
        if r.response:
            response_preview = (r.response[:80] + "...") if len(r.response) > 80 else r.response
        elif r.error:
            response_preview = f"ERROR: {r.error[:60]}"
        tag_html = "".join(f'<span class="tag">{t}</span>' for t in (r.tags or []))
        rows_html += f"""
        <tr>
          <td><span class="text-preview" title="{_esc(r.input)}">{_esc(input_preview)}</span></td>
          <td><span class="text-preview" title="{_esc(r.expected)}">{_esc(r.expected[:60])}</span></td>
          <td><span class="text-preview" title="{_esc(r.response or '')}">{_esc(response_preview)}</span></td>
          <td><span class="{badge_class}">{status}</span></td>
          <td class="mono">{r.score:.2f}</td>
          <td class="reasoning">{_esc(r.reasoning[:100])}</td>
          <td class="mono">{f'${r.cost_usd:.5f}' if r.cost_usd else '—'}</td>
          <td class="mono">{f'{r.latency_ms:.0f}ms' if r.latency_ms else '—'}</td>
          <td>{tag_html}</td>
        </tr>"""

    avg_cost_str = f"${result.avg_cost_usd:.5f}" if result.avg_cost_usd else "—"
    total_cost_str = f"${result.total_cost_usd:.5f}" if result.total_cost_usd else "—"
    avg_lat_str = f"{result.avg_latency_ms:.0f}ms" if result.avg_latency_ms else "—"

    html = f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mlsyskit — {_esc(result.name)}</title>
<style>{_BASE_CSS}</style></head><body>
<div class="header">
  <span class="logo">mlsys<span>kit</span> · eval results</span>
  <span class="meta">{result.name} · {_now()}</span>
</div>
<div class="main">
  <div class="stats">
    <div class="stat"><span class="stat-v {'green' if result.pass_rate >= 0.8 else 'amber' if result.pass_rate >= 0.5 else 'red'}">{result.pass_rate:.1%}</span><span class="stat-l">pass rate</span></div>
    <div class="stat"><span class="stat-v green">{result.n_passed}</span><span class="stat-l">passed</span></div>
    <div class="stat"><span class="stat-v {'red' if result.n_failed > 0 else ''}">{result.n_failed}</span><span class="stat-l">failed</span></div>
    <div class="stat"><span class="stat-v">{avg_cost_str}</span><span class="stat-l">avg cost/call</span></div>
    <div class="stat"><span class="stat-v">{avg_lat_str}</span><span class="stat-l">avg latency</span></div>
  </div>
  <div class="section">
    <div class="section-head">
      <span class="sh-title">Results — {result.dataset_name}</span>
      <span class="sh-note">Evaluator: {result.evaluator} · Model: {result.model or 'not recorded'} · Total cost: {total_cost_str}</span>
    </div>
    <table><thead><tr>
      <th>input</th><th>expected</th><th>response</th>
      <th>result</th><th>score</th><th>reasoning</th>
      <th>cost</th><th>latency</th><th>tags</th>
    </tr></thead><tbody>{rows_html}</tbody></table>
  </div>
</div></body></html>"""
    output_path.write_text(html, encoding="utf-8")


def generate_comparison_report(
    comparison: ComparisonResult, output_path: Path
) -> None:
    """Generate a self-contained HTML comparison report."""
    delta = comparison.pass_rate_delta()
    delta_str = f"{'+'if delta>=0 else ''}{delta:.1%}"
    delta_color = "green" if delta > 0 else ("red" if delta < 0 else "")

    improvements = comparison.improvements()
    regressions = comparison.regressions()

    impr_rows = "".join(
        f'<tr class="improve"><td>{_esc(r["input"][:80])}</td>'
        f'<td>{_esc(r["response"] or "")[:80]}</td>'
        f'<td>{_esc(r["reasoning"][:100])}</td></tr>'
        for r in improvements
    ) or '<tr><td colspan="3" class="empty">None</td></tr>'

    regr_rows = "".join(
        f'<tr class="regress"><td>{_esc(r["input"][:80])}</td>'
        f'<td>{_esc(r["response"] or "")[:80]}</td>'
        f'<td>{_esc(r["reasoning"][:100])}</td></tr>'
        for r in regressions
    ) or '<tr><td colspan="3" class="empty">None</td></tr>'

    cd = comparison.cost_delta()
    cost_str = f"{'+'if cd and cd>=0 else ''}{cd*100:.3f}¢" if cd is not None else "—"
    ld = comparison.latency_delta()
    lat_str = f"{'+'if ld and ld>=0 else ''}{ld:.0f}ms" if ld is not None else "—"

    html = f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mlsyskit — comparison: {_esc(comparison.baseline.name)} vs {_esc(comparison.candidate.name)}</title>
<style>{_BASE_CSS}</style></head><body>
<div class="header">
  <span class="logo">mlsys<span>kit</span> · comparison</span>
  <span class="meta">{_esc(comparison.baseline.name)} → {_esc(comparison.candidate.name)} · {_now()}</span>
</div>
<div class="main">
  <div class="stats">
    <div class="stat"><span class="stat-v">{comparison.baseline.pass_rate:.1%}</span><span class="stat-l">baseline pass rate</span></div>
    <div class="stat"><span class="stat-v">{comparison.candidate.pass_rate:.1%}</span><span class="stat-l">candidate pass rate</span></div>
    <div class="stat"><span class="stat-v {delta_color}">{delta_str}</span><span class="stat-l">pass rate delta</span></div>
    <div class="stat"><span class="stat-v green">{len(improvements)}</span><span class="stat-l">improvements</span></div>
    <div class="stat"><span class="stat-v {'red' if regressions else ''}">{len(regressions)}</span><span class="stat-l">regressions</span></div>
  </div>
  <div class="section">
    <div class="section-head"><span class="sh-title">Improvements</span><span class="sh-note">failed baseline → passed candidate</span></div>
    <table><thead><tr><th>input</th><th>new response</th><th>reasoning</th></tr></thead>
    <tbody>{impr_rows}</tbody></table>
  </div>
  <div class="section">
    <div class="section-head"><span class="sh-title">Regressions</span><span class="sh-note">passed baseline → failed candidate — fix before shipping</span></div>
    <table><thead><tr><th>input</th><th>new response</th><th>reasoning</th></tr></thead>
    <tbody>{regr_rows}</tbody></table>
  </div>
</div></body></html>"""
    output_path.write_text(html, encoding="utf-8")


def _esc(s: str) -> str:
    """HTML-escape a string."""
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))
