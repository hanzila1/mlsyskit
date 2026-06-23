"""
mlsyskit.llm._report
~~~~~~~~~~~~~~~~~~~~~
HTML report generator for the LLM experiment tracker.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_TEMPLATES_DIR = Path(__file__).parent / "_templates"


def _format_number(value: int) -> str:
    """Format large integers with comma separators."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def generate_report(
    exp_data: list[dict[str, Any]],
    cost_data: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Render an HTML report and write it to disk.

    Parameters
    ----------
    exp_data    : list of full experiment dicts from Store.get_full_experiment
    cost_data   : cost summary dict from Store.cost_summary
    output_path : where to write the .html file
    """
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    env.filters["format_number"] = _format_number
    template = env.get_template("report.html.j2")

    total     = len(exp_data)
    successful = sum(1 for e in exp_data if e.get("status") == "success")
    failed    = sum(1 for e in exp_data if e.get("status") == "error")

    total_cost   = cost_data.get("total", {}).get("total_cost") or 0.0
    total_tokens = cost_data.get("total", {}).get("total_input_tokens", 0) or 0
    total_tokens += cost_data.get("total", {}).get("total_output_tokens", 0) or 0

    by_model = cost_data.get("by_model", [])

    html = template.render(
        experiments=exp_data,
        by_model=by_model,
        total=total,
        successful=successful,
        failed=failed,
        total_cost=total_cost,
        total_tokens=total_tokens,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    output_path.write_text(html, encoding="utf-8")
