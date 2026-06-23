"""
mlsyskit.tracker._report
~~~~~~~~~~~~~~~~~~~~~~~~~
HTML report generator for the experiment tracker.

Takes a list of full run dicts (from Store.get_full_run_data)
and renders them into a self-contained HTML file using Jinja2.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_TEMPLATES_DIR = Path(__file__).parent / "_templates"


def generate_report(
    run_data: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Render an HTML experiment report and write it to disk.

    Parameters
    ----------
    run_data    : list of full run dicts from Store.get_full_run_data
    output_path : where to write the .html file
    """
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("report.html.j2")

    # Collect all unique metric and param keys across all runs
    all_metric_keys: list[str] = []
    all_param_keys: list[str] = []
    seen_m: set = set()
    seen_p: set = set()
    for run in run_data:
        for k in run.get("metrics", {}):
            if k not in seen_m:
                all_metric_keys.append(k)
                seen_m.add(k)
        for k in run.get("params", {}):
            if k not in seen_p:
                all_param_keys.append(k)
                seen_p.add(k)

    all_metric_keys.sort()
    all_param_keys.sort()

    # Stats for the summary bar
    total = len(run_data)
    completed = sum(1 for r in run_data if r.get("status") == "completed")
    failed = sum(1 for r in run_data if r.get("status") == "failed")

    # Only show comparison tables when there are 2+ runs
    compare_runs = run_data if len(run_data) >= 2 else []

    html = template.render(
        runs=run_data,
        compare_runs=compare_runs,
        all_metric_keys=all_metric_keys,
        all_param_keys=all_param_keys,
        total_runs=total,
        completed_runs=completed,
        failed_runs=failed,
        unique_metrics=len(all_metric_keys),
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )

    output_path.write_text(html, encoding="utf-8")
