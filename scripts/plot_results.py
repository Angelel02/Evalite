"""Generate publication-ready benchmark charts from evalite's summary.csv.

Usage:
    pip install -e ".[plot]"
    python scripts/plot_results.py results/summary.csv --out-dir results/charts
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return rows


def plot_summary(csv_path: Path, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    rows = _load_rows(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [r["run_label"] for r in rows]
    x = list(range(len(labels)))
    width = 0.36

    # --- Chart 1: pass@1 (with 95% task-level bootstrap CI) vs pass^k ---
    pass1 = [float(r["pass_at_1"]) * 100.0 for r in rows]
    ci_lo = [max(0.0, (float(r["pass_at_1"]) - float(r["pass_at_1_ci_low"])) * 100.0) for r in rows]
    ci_hi = [max(0.0, (float(r["pass_at_1_ci_high"]) - float(r["pass_at_1"])) * 100.0) for r in rows]
    passk = [float(r["pass_pow_k"]) * 100.0 for r in rows]

    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.6), 4.2))
    ax.bar(
        [i - width / 2 for i in x],
        pass1,
        width=width,
        yerr=[ci_lo, ci_hi],
        capsize=4,
        label="pass@1 (95% bootstrap CI)",
        color="#2563eb",
    )
    ax.bar(
        [i + width / 2 for i in x],
        passk,
        width=width,
        label="pass^k (all trials passed)",
        color="#0f766e",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("ReliabilityBench: Single-Try Accuracy vs. Consistency")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    pass_chart = out_dir / "pass_rates.png"
    fig.savefig(pass_chart, dpi=180)
    plt.close(fig)

    # --- Chart 2: Stacked failure-type breakdown ---
    failure_specs = [
        ("fail_format_error", "format_error", "#f59e0b"),
        ("fail_wrong_tool", "wrong_tool", "#ef4444"),
        ("fail_wrong_output", "wrong_output", "#6366f1"),
        ("fail_timeout", "timeout", "#64748b"),
        ("fail_api_error", "api_error", "#0f172a"),
    ]
    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.6), 4.2))
    bottom = [0] * len(labels)
    for col, title, color in failure_specs:
        vals = [int(r.get(col, 0)) for r in rows]
        if any(vals):
            ax.bar(x, vals, bottom=bottom, label=title, color=color, width=0.52)
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Failed Trials (count)")
    ax.set_title("Failure Breakdown by Category")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fail_chart = out_dir / "failure_breakdown.png"
    fig.savefig(fail_chart, dpi=180)
    plt.close(fig)

    return [pass_chart, fail_chart]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot charts from evalite summary.csv.")
    parser.add_argument("csv_path", type=Path, help="Path to results/summary.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("results/charts"))
    args = parser.parse_args()
    outputs = plot_summary(args.csv_path, args.out_dir)
    for path in outputs:
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
