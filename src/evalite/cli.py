"""Command-line interface for evalite (`run`, `diff`, `regrade`, `export-csv`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from evalite.adapters import build_adapter
from evalite.diff import compute_diff, export_summary_csv, format_diff_markdown, format_diff_terminal
from evalite.runner import load_artifact, regrade_run, run_eval, save_artifact
from evalite.tasks import load_pricing, load_tasks


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Populate unset environment variables from a local .env file if present."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _cmd_run(args: argparse.Namespace) -> int:
    _load_dotenv()
    tasks = load_tasks(args.tasks)
    prompt_path = Path(args.prompt)
    system_prompt = prompt_path.read_text(encoding="utf-8")
    pricing = load_pricing(args.pricing)
    adapter = build_adapter(
        args.adapter,
        args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        seed=args.seed,
    )

    artifact = run_eval(
        tasks=tasks,
        system_prompt=system_prompt,
        adapter=adapter,
        trials=args.trials,
        temperature=args.temperature,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        request_delay=args.request_delay,
        tasks_path=str(args.tasks),
        prompt_path=str(prompt_path),
        pricing=pricing,
        seed=args.seed,
    )
    out = save_artifact(artifact, args.out)
    s = artifact.summary
    print(
        f"Saved {out} | tasks={s.n_tasks} trials={s.total_trials} "
        f"pass@1={s.pass_at_1 * 100:.1f}% "
        f"[{s.pass_at_1_ci_low * 100:.1f}%, {s.pass_at_1_ci_high * 100:.1f}%] "
        f"pass^k={s.pass_pow_k * 100:.1f}% "
        f"p50={s.latency_p50_s:.3f}s p95={s.latency_p95_s:.3f}s "
        f"cost=${s.total_cost_usd:.6f}"
    )
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    path_a = Path(args.run_a)
    path_b = Path(args.run_b)
    run_a = load_artifact(path_a)
    run_b = load_artifact(path_b)
    diff_data = compute_diff(run_a, run_b, label_a=path_a.stem, label_b=path_b.stem)
    print(format_diff_terminal(diff_data))

    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_diff_markdown(diff_data), encoding="utf-8")
        print(f"\nWrote Markdown report to {md_path}")
    return 0


def _cmd_regrade(args: argparse.Namespace) -> int:
    artifact = load_artifact(args.run)
    tasks = load_tasks(args.tasks)
    pricing = load_pricing(args.pricing)
    updated = regrade_run(artifact, tasks, pricing=pricing)
    out = save_artifact(updated, args.out)
    s = updated.summary
    print(
        f"Regraded -> {out} | pass@1={s.pass_at_1 * 100:.1f}% "
        f"pass^k={s.pass_pow_k * 100:.1f}% "
        f"(previously {artifact.summary.pass_at_1 * 100:.1f}% / {artifact.summary.pass_pow_k * 100:.1f}%)"
    )
    return 0


def _cmd_export_csv(args: argparse.Namespace) -> int:
    labeled = [(Path(p).stem, load_artifact(p)) for p in args.runs]
    out = export_summary_csv(labeled, args.out)
    print(f"Exported {len(labeled)} run summaries to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalite",
        description="Lightweight, reproducible LLM and agent evaluation harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run an evaluation suite against a model adapter.")
    p_run.add_argument("--tasks", required=True, help="Path to YAML task file.")
    p_run.add_argument("--prompt", required=True, help="Path to system prompt text file.")
    p_run.add_argument(
        "--adapter",
        required=True,
        choices=("mock", "openai_compat", "anthropic"),
        help="Model provider adapter.",
    )
    p_run.add_argument("--model", required=True, help="Model name (e.g. mock:baseline, gpt-4o-mini).")
    p_run.add_argument("--trials", type=int, default=3, help="Trials per task (default: 3).")
    p_run.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    p_run.add_argument("--concurrency", type=int, default=4, help="Worker threads (default: 4).")
    p_run.add_argument("--max-retries", type=int, default=1, help="Retries for transient API errors.")
    p_run.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Optional sleep in seconds before each API call (helpful for strict RPM limits).",
    )
    p_run.add_argument("--base-url", default=None, help="Base URL for openai_compat adapter.")
    p_run.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable holding the API key (default: OPENAI_API_KEY or ANTHROPIC_API_KEY).",
    )
    p_run.add_argument("--pricing", default="pricing.yaml", help="Path to pricing YAML file.")
    p_run.add_argument("--seed", type=int, default=42, help="Seed for mock adapter and bootstrap CI.")
    p_run.add_argument("--out", required=True, help="Output JSON artifact path.")
    p_run.set_defaults(func=_cmd_run)

    p_diff = sub.add_parser("diff", help="Compare two saved run artifacts side by side.")
    p_diff.add_argument("run_a", help="Baseline run artifact JSON.")
    p_diff.add_argument("run_b", help="Candidate run artifact JSON.")
    p_diff.add_argument("--markdown", default=None, help="Optional path to write Markdown report.")
    p_diff.set_defaults(func=_cmd_diff)

    p_regrade = sub.add_parser("regrade", help="Re-grade saved raw outputs with updated graders.")
    p_regrade.add_argument("run", help="Existing run artifact JSON.")
    p_regrade.add_argument("--tasks", required=True, help="Path to updated YAML task file.")
    p_regrade.add_argument("--pricing", default="pricing.yaml", help="Optional pricing YAML path.")
    p_regrade.add_argument("--out", required=True, help="Output path for regraded artifact JSON.")
    p_regrade.set_defaults(func=_cmd_regrade)

    p_csv = sub.add_parser("export-csv", help="Export run summaries to CSV for plotting.")
    p_csv.add_argument("runs", nargs="+", help="One or more run artifact JSON files.")
    p_csv.add_argument("--out", required=True, help="Output CSV path.")
    p_csv.set_defaults(func=_cmd_export_csv)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
