"""Per-case agent trace storage and token/cost usage report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import EVAL_DIR, TRACES_DIR
from .llm_client import UsageTracker


def save_case_trace(case_id: str, trace: dict[str, Any], traces_dir: Path = TRACES_DIR) -> Path:
    """Persist the complete structured trace for one scored case."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    out_path = traces_dir / f"{case_id}.json"
    out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def write_usage_report(
    tracker: UsageTracker,
    num_requests: int,
    run_mode: str,
    report_path: Path | None = None,
    wall_clock_s: float | None = None,
) -> Path:
    """Write evaluation/usage_report.md matching the challenge output contract."""
    target = report_path or (EVAL_DIR / "usage_report.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    summary = tracker.summary(num_requests)

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Generated at (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"- **Run mode:** `{run_mode}`",
        f"- **Requests processed:** {summary['num_requests']}",
        f"- **Total model calls:** {summary['total_calls']}",
        f"- **Total input tokens:** {summary['total_input_tokens']:,}",
        f"- **Total output tokens:** {summary['total_output_tokens']:,}",
        f"- **Total tokens:** {summary['total_tokens']:,}",
        f"- **Average tokens per request:** {summary['avg_tokens_per_request']:,}",
        f"- **Total API latency (sum across calls):** {summary['total_api_latency_s']}s",
        f"- **Average latency per model call:** {summary['avg_latency_per_call_s']}s",
    ]
    if wall_clock_s is not None:
        lines.append(f"- **Run wall-clock duration:** {round(wall_clock_s, 2)}s")
    lines.extend([
        f"- **Estimated total cost (USD):** ${summary['estimated_total_cost_usd']:.6f} *(paid-tier list-rate estimate)*",
        f"- **Estimated cost per request (USD):** ${summary['estimated_cost_per_request_usd']:.6f} *(paid-tier list-rate estimate)*",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])

    if summary["by_model"]:
        for m in summary["by_model"]:
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
                f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
            )
    else:
        lines.append("| offline | `offline-deterministic` | 0 | 0 | 0 | 0 | $0.000000 |")

    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return target
