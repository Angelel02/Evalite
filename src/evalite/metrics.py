"""Metric computation: pass@1, pass^k, task-level bootstrap CIs, latency, and cost."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from evalite.models import FAILURE_TYPES, RunSummary, TrialResult


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing: dict[str, dict[str, float]],
) -> float:
    """Estimate USD cost for a single trial using USD-per-1M-token rates."""
    rates = pricing.get(model)
    if not rates:
        return 0.0
    in_cost = (input_tokens / 1_000_000.0) * rates.get("input_per_1m", 0.0)
    out_cost = (output_tokens / 1_000_000.0) * rates.get("output_per_1m", 0.0)
    return in_cost + out_cost


def percentile(values: list[float], p: float) -> float:
    """Compute percentile p in [0, 100] using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def bootstrap_task_ci(
    task_pass_rates: list[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a deterministic task-level bootstrap CI for mean pass rate.

    Resampling at the *task* level (rather than individual trial level) accounts
    for correlation between repeated trials on the same task.
    """
    n = len(task_pass_rates)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return task_pass_rates[0], task_pass_rates[0]

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(task_pass_rates[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)

    alpha = (1.0 - confidence) / 2.0
    return percentile(means, alpha * 100.0), percentile(means, (1.0 - alpha) * 100.0)


def compute_summary(
    results: list[TrialResult],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> RunSummary:
    """Aggregate trial results into a complete RunSummary."""
    if not results:
        return RunSummary(
            n_tasks=0,
            total_trials=0,
            passed_trials=0,
            pass_at_1=0.0,
            pass_at_1_ci_low=0.0,
            pass_at_1_ci_high=0.0,
            pass_pow_k=0.0,
            latency_p50_s=0.0,
            latency_p95_s=0.0,
            total_cost_usd=0.0,
            cost_per_task_usd=0.0,
            by_category={},
            failure_counts={ftype: 0 for ftype in FAILURE_TYPES},
        )

    by_task: dict[str, list[TrialResult]] = defaultdict(list)
    by_cat_tasks: dict[str, dict[str, list[TrialResult]]] = defaultdict(lambda: defaultdict(list))
    failure_counts: dict[str, int] = {ftype: 0 for ftype in FAILURE_TYPES}

    for r in results:
        by_task[r.task_id].append(r)
        by_cat_tasks[r.category][r.task_id].append(r)
        if not r.passed and r.failure_type:
            failure_counts[r.failure_type] = failure_counts.get(r.failure_type, 0) + 1

    total_trials = len(results)
    passed_trials = sum(1 for r in results if r.passed)
    pass_at_1 = passed_trials / total_trials

    n_tasks = len(by_task)
    task_pass_rates = [
        sum(1 for t in trials if t.passed) / len(trials) for trials in by_task.values()
    ]
    tasks_all_passed = sum(1 for trials in by_task.values() if all(t.passed for t in trials))
    pass_pow_k = tasks_all_passed / n_tasks

    ci_low, ci_high = bootstrap_task_ci(task_pass_rates, n_resamples=n_resamples, seed=seed)

    latencies = [r.latency_s for r in results]
    total_cost = sum(r.cost_usd for r in results)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat_tasks):
        cat_tasks = by_cat_tasks[cat]
        cat_trials = [t for trials in cat_tasks.values() for t in trials]
        cat_passed = sum(1 for t in cat_trials if t.passed)
        cat_all_passed = sum(1 for trials in cat_tasks.values() if all(t.passed for t in trials))
        by_category[cat] = {
            "n_tasks": len(cat_tasks),
            "total_trials": len(cat_trials),
            "passed_trials": cat_passed,
            "pass_at_1": round(cat_passed / len(cat_trials), 4),
            "pass_pow_k": round(cat_all_passed / len(cat_tasks), 4),
        }

    return RunSummary(
        n_tasks=n_tasks,
        total_trials=total_trials,
        passed_trials=passed_trials,
        pass_at_1=round(pass_at_1, 4),
        pass_at_1_ci_low=round(ci_low, 4),
        pass_at_1_ci_high=round(ci_high, 4),
        pass_pow_k=round(pass_pow_k, 4),
        latency_p50_s=round(percentile(latencies, 50.0), 3),
        latency_p95_s=round(percentile(latencies, 95.0), 3),
        total_cost_usd=round(total_cost, 6),
        cost_per_task_usd=round(total_cost / n_tasks, 6),
        by_category=by_category,
        failure_counts=failure_counts,
    )
