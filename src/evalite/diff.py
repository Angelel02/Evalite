"""Side-by-side run comparison, Markdown reports, and CSV export."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from evalite.models import FAILURE_TYPES, RunArtifact, TrialResult


def _group_by_task(results: list[TrialResult]) -> dict[str, list[TrialResult]]:
    grouped: dict[str, list[TrialResult]] = defaultdict(list)
    for r in results:
        grouped[r.task_id].append(r)
    return grouped


def compute_diff(
    run_a: RunArtifact,
    run_b: RunArtifact,
    label_a: str = "run_a",
    label_b: str = "run_b",
) -> dict[str, Any]:
    """Compare two RunArtifacts and categorize fixed, regressed, and flaky tasks."""
    tasks_a = _group_by_task(run_a.results)
    tasks_b = _group_by_task(run_b.results)
    shared_ids = sorted(set(tasks_a) & set(tasks_b))

    fixed: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    flaky_a: list[str] = []
    flaky_b: list[str] = []

    for tid in shared_ids:
        ra = tasks_a[tid]
        rb = tasks_b[tid]
        pa = sum(1 for t in ra if t.passed)
        pb = sum(1 for t in rb if t.passed)
        ta = len(ra)
        tb = len(rb)
        rate_a = pa / ta if ta else 0.0
        rate_b = pb / tb if tb else 0.0

        if 0 < pa < ta:
            flaky_a.append(f"{tid} ({pa}/{ta})")
        if 0 < pb < tb:
            flaky_b.append(f"{tid} ({pb}/{tb})")

        if rate_b > rate_a:
            fixed.append({"task_id": tid, "a": f"{pa}/{ta}", "b": f"{pb}/{tb}"})
        elif rate_b < rate_a:
            regressed.append({"task_id": tid, "a": f"{pa}/{ta}", "b": f"{pb}/{tb}"})

    sa = run_a.summary
    sb = run_b.summary
    categories = sorted(set(sa.by_category) | set(sb.by_category))
    by_category: dict[str, dict[str, float]] = {}
    for cat in categories:
        ca = sa.by_category.get(cat, {})
        cb = sb.by_category.get(cat, {})
        by_category[cat] = {
            "pass_at_1_a": float(ca.get("pass_at_1", 0.0)),
            "pass_at_1_b": float(cb.get("pass_at_1", 0.0)),
            "pass_pow_k_a": float(ca.get("pass_pow_k", 0.0)),
            "pass_pow_k_b": float(cb.get("pass_pow_k", 0.0)),
        }

    failure_shifts: dict[str, dict[str, int]] = {}
    all_ftypes = list(FAILURE_TYPES)
    for k in sorted(set(sa.failure_counts) | set(sb.failure_counts)):
        if k not in all_ftypes:
            all_ftypes.append(k)
    for ftype in all_ftypes:
        va = int(sa.failure_counts.get(ftype, 0))
        vb = int(sb.failure_counts.get(ftype, 0))
        failure_shifts[ftype] = {"a": va, "b": vb, "delta": vb - va}

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_shared_tasks": len(shared_ids),
        "model_a": run_a.metadata.model,
        "model_b": run_b.metadata.model,
        "summary_a": sa.to_dict(),
        "summary_b": sb.to_dict(),
        "by_category": by_category,
        "fixed": fixed,
        "regressed": regressed,
        "flaky_a": flaky_a,
        "flaky_b": flaky_b,
        "failure_shifts": failure_shifts,
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _pct_delta(a: float, b: float) -> str:
    diff = (b - a) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}pp"


def _usd_delta(a: float, b: float) -> str:
    diff = b - a
    sign = "+" if diff >= 0 else "-"
    return f"{sign}${abs(diff):.6f}"


def format_diff_terminal(diff: dict[str, Any]) -> str:
    """Format a diff dictionary as a clean aligned terminal table."""
    sa = diff["summary_a"]
    sb = diff["summary_b"]
    la = diff["label_a"]
    lb = diff["label_b"]

    lines = [
        f"Eval Diff: {la} ({diff['model_a']}) -> {lb} ({diff['model_b']})",
        f"Shared tasks: {diff['n_shared_tasks']} | Trials/run: {sa['total_trials']} vs {sb['total_trials']}",
        "-" * 72,
        f"{'Metric':<20} {la:<16} {lb:<16} {'Delta':<16}",
        "-" * 72,
        f"{'pass@1':<20} {_pct(sa['pass_at_1']):<16} {_pct(sb['pass_at_1']):<16} {_pct_delta(sa['pass_at_1'], sb['pass_at_1']):<16}",
        f"{'pass@1 95% CI':<20} [{_pct(sa['pass_at_1_ci_low'])}, {_pct(sa['pass_at_1_ci_high'])}]"
        f"   [{_pct(sb['pass_at_1_ci_low'])}, {_pct(sb['pass_at_1_ci_high'])}]",
        f"{'pass^k':<20} {_pct(sa['pass_pow_k']):<16} {_pct(sb['pass_pow_k']):<16} {_pct_delta(sa['pass_pow_k'], sb['pass_pow_k']):<16}",
        f"{'Latency p50':<20} {sa['latency_p50_s']:.3f}s{'':<10} {sb['latency_p50_s']:.3f}s{'':<10} {sb['latency_p50_s'] - sa['latency_p50_s']:+.3f}s",
        f"{'Latency p95':<20} {sa['latency_p95_s']:.3f}s{'':<10} {sb['latency_p95_s']:.3f}s{'':<10} {sb['latency_p95_s'] - sa['latency_p95_s']:+.3f}s",
        f"{'Total cost (USD)':<20} ${sa['total_cost_usd']:.6f}{'':<7} ${sb['total_cost_usd']:.6f}{'':<7} {_usd_delta(sa['total_cost_usd'], sb['total_cost_usd'])}",
        "",
        "By Category (pass@1 / pass^k):",
    ]

    for cat, vals in diff["by_category"].items():
        lines.append(
            f"  - {cat:<18} {_pct(vals['pass_at_1_a'])}/{_pct(vals['pass_pow_k_a'])}"
            f" -> {_pct(vals['pass_at_1_b'])}/{_pct(vals['pass_pow_k_b'])}"
            f" ({_pct_delta(vals['pass_at_1_a'], vals['pass_at_1_b'])})"
        )

    lines.append("")
    lines.append("Failure Types (count shift):")
    for ftype, counts in diff["failure_shifts"].items():
        lines.append(f"  - {ftype:<14} {counts['a']} -> {counts['b']} ({counts['delta']:+d})")

    lines.append("")
    fixed = diff["fixed"]
    regressed = diff["regressed"]
    lines.append(f"Fixed / Improved ({len(fixed)}):")
    lines.append(
        "  " + (", ".join(f"{x['task_id']} ({x['a']}->{x['b']})" for x in fixed) if fixed else "none")
    )
    lines.append(f"Regressed ({len(regressed)}):")
    lines.append(
        "  " + (", ".join(f"{x['task_id']} ({x['a']}->{x['b']})" for x in regressed) if regressed else "none")
    )
    lines.append(f"Flaky in {la}: {', '.join(diff['flaky_a']) if diff['flaky_a'] else 'none'}")
    lines.append(f"Flaky in {lb}: {', '.join(diff['flaky_b']) if diff['flaky_b'] else 'none'}")
    return "\n".join(lines)


def format_diff_markdown(diff: dict[str, Any]) -> str:
    """Format a diff dictionary as a GitHub-ready Markdown report."""
    sa = diff["summary_a"]
    sb = diff["summary_b"]
    la = diff["label_a"]
    lb = diff["label_b"]

    lines = [
        f"# Eval Diff: `{la}` → `{lb}`",
        "",
        f"- **Models:** `{diff['model_a']}` → `{diff['model_b']}`",
        f"- **Shared tasks:** {diff['n_shared_tasks']}",
        "",
        "## Overall Metrics",
        "",
        f"| Metric | {la} | {lb} | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| `pass@1` | {_pct(sa['pass_at_1'])} | {_pct(sb['pass_at_1'])} | {_pct_delta(sa['pass_at_1'], sb['pass_at_1'])} |",
        f"| `pass@1` 95% CI | [{_pct(sa['pass_at_1_ci_low'])}, {_pct(sa['pass_at_1_ci_high'])}] | [{_pct(sb['pass_at_1_ci_low'])}, {_pct(sb['pass_at_1_ci_high'])}] | — |",
        f"| `pass^k` | {_pct(sa['pass_pow_k'])} | {_pct(sb['pass_pow_k'])} | {_pct_delta(sa['pass_pow_k'], sb['pass_pow_k'])} |",
        f"| Latency p50 | {sa['latency_p50_s']:.3f}s | {sb['latency_p50_s']:.3f}s | {sb['latency_p50_s'] - sa['latency_p50_s']:+.3f}s |",
        f"| Latency p95 | {sa['latency_p95_s']:.3f}s | {sb['latency_p95_s']:.3f}s | {sb['latency_p95_s'] - sa['latency_p95_s']:+.3f}s |",
        f"| Total cost (USD) | ${sa['total_cost_usd']:.6f} | ${sb['total_cost_usd']:.6f} | {_usd_delta(sa['total_cost_usd'], sb['total_cost_usd'])} |",
        "",
        "## Per-Category Breakdown",
        "",
        f"| Category | {la} (`pass@1` / `pass^k`) | {lb} (`pass@1` / `pass^k`) | `pass@1` Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, vals in diff["by_category"].items():
        lines.append(
            f"| `{cat}` | {_pct(vals['pass_at_1_a'])} / {_pct(vals['pass_pow_k_a'])}"
            f" | {_pct(vals['pass_at_1_b'])} / {_pct(vals['pass_pow_k_b'])}"
            f" | {_pct_delta(vals['pass_at_1_a'], vals['pass_at_1_b'])} |"
        )

    lines.extend(
        [
            "",
            "## Failure Types",
            "",
            f"| Failure Type | {la} | {lb} | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for ftype, counts in diff["failure_shifts"].items():
        lines.append(f"| `{ftype}` | {counts['a']} | {counts['b']} | {counts['delta']:+d} |")

    fixed_txt = ", ".join(f"`{x['task_id']}` ({x['a']}→{x['b']})" for x in diff["fixed"]) or "none"
    reg_txt = ", ".join(f"`{x['task_id']}` ({x['a']}→{x['b']})" for x in diff["regressed"]) or "none"
    flaky_a_txt = ", ".join(f"`{x}`" for x in diff["flaky_a"]) or "none"
    flaky_b_txt = ", ".join(f"`{x}`" for x in diff["flaky_b"]) or "none"

    lines.extend(
        [
            "",
            "## Task Changes",
            "",
            f"- **Fixed / Improved ({len(diff['fixed'])}):** {fixed_txt}",
            f"- **Regressed ({len(diff['regressed'])}):** {reg_txt}",
            f"- **Flaky in `{la}`:** {flaky_a_txt}",
            f"- **Flaky in `{lb}`:** {flaky_b_txt}",
            "",
        ]
    )
    return "\n".join(lines)


def export_summary_csv(labeled_runs: list[tuple[str, RunArtifact]], out_path: str | Path) -> Path:
    """Export one summary row per run artifact to CSV for plotting and analysis."""
    fieldnames = [
        "run_label",
        "timestamp_utc",
        "git_commit",
        "adapter",
        "model",
        "temperature",
        "prompt_sha256",
        "trials",
        "n_tasks",
        "total_trials",
        "passed_trials",
        "pass_at_1",
        "pass_at_1_ci_low",
        "pass_at_1_ci_high",
        "pass_pow_k",
        "latency_p50_s",
        "latency_p95_s",
        "total_cost_usd",
        "cost_per_task_usd",
    ] + [f"fail_{ftype}" for ftype in FAILURE_TYPES]

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for label, artifact in labeled_runs:
            m = artifact.metadata
            s = artifact.summary
            row: dict[str, Any] = {
                "run_label": label,
                "timestamp_utc": m.timestamp_utc,
                "git_commit": m.git_commit or "",
                "adapter": m.adapter,
                "model": m.model,
                "temperature": m.temperature,
                "prompt_sha256": m.prompt_sha256,
                "trials": m.trials,
                "n_tasks": s.n_tasks,
                "total_trials": s.total_trials,
                "passed_trials": s.passed_trials,
                "pass_at_1": s.pass_at_1,
                "pass_at_1_ci_low": s.pass_at_1_ci_low,
                "pass_at_1_ci_high": s.pass_at_1_ci_high,
                "pass_pow_k": s.pass_pow_k,
                "latency_p50_s": s.latency_p50_s,
                "latency_p95_s": s.latency_p95_s,
                "total_cost_usd": s.total_cost_usd,
                "cost_per_task_usd": s.cost_per_task_usd,
            }
            for ftype in FAILURE_TYPES:
                row[f"fail_{ftype}"] = s.failure_counts.get(ftype, 0)
            writer.writerow(row)
    return dest
