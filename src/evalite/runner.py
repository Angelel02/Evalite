"""Evaluation runner, artifact persistence, and offline regrading."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from evalite.adapters import ModelAdapter
from evalite.graders import grade_output
from evalite.metrics import compute_summary, estimate_cost_usd
from evalite.models import RunArtifact, RunMetadata, Task, TrialResult


def _get_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except OSError:
        return None
    return None


def _run_single_trial(
    adapter: ModelAdapter,
    system_prompt: str,
    task: Task,
    trial: int,
    temperature: float,
    pricing: dict[str, dict[str, float]],
    max_retries: int,
    request_delay: float = 0.0,
) -> TrialResult:
    response = None
    for attempt in range(max_retries + 1):
        if request_delay > 0:
            time.sleep(request_delay)
        response = adapter.generate(
            system_prompt,
            task.prompt,
            task=task,
            trial=trial,
            temperature=temperature,
            timeout_s=task.timeout_s,
        )
        # Only retry transient API errors (never retry wrong outputs or timeouts).
        if response.error is None or response.timed_out or attempt == max_retries:
            break
        err_lower = response.error.lower()
        if "429" in err_lower or "rate limit" in err_lower or "too many requests" in err_lower:
            time.sleep(min(60.0, 15.0 * (attempt + 1)))
        else:
            time.sleep(0.25 * (2**attempt))

    assert response is not None
    cost = estimate_cost_usd(adapter.model, response.input_tokens, response.output_tokens, pricing)

    if response.timed_out:
        return TrialResult(
            task_id=task.id,
            category=task.category,
            trial=trial,
            raw_output=response.text,
            passed=False,
            failure_type="timeout",
            detail=response.error or "timeout",
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_s=response.latency_s,
            cost_usd=round(cost, 6),
        )

    if response.error is not None:
        return TrialResult(
            task_id=task.id,
            category=task.category,
            trial=trial,
            raw_output=response.text,
            passed=False,
            failure_type="api_error",
            detail=response.error,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_s=response.latency_s,
            cost_usd=round(cost, 6),
        )

    passed, failure_type, detail = grade_output(response.text, task.grader)
    return TrialResult(
        task_id=task.id,
        category=task.category,
        trial=trial,
        raw_output=response.text,
        passed=passed,
        failure_type=failure_type,
        detail=detail,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_s=response.latency_s,
        cost_usd=round(cost, 6),
    )


def run_eval(
    *,
    tasks: list[Task],
    system_prompt: str,
    adapter: ModelAdapter,
    trials: int = 3,
    temperature: float = 0.0,
    concurrency: int = 4,
    max_retries: int = 1,
    request_delay: float = 0.0,
    tasks_path: str = "",
    prompt_path: str = "",
    pricing: dict[str, dict[str, float]] | None = None,
    seed: int | None = 42,
) -> RunArtifact:
    """Execute every task `trials` times and return a complete RunArtifact."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if request_delay < 0:
        raise ValueError("request_delay must be >= 0")

    price_table = pricing or {}
    work = [(task, trial) for task in tasks for trial in range(trials)]
    results: list[TrialResult] = []

    if concurrency == 1:
        for task, trial in work:
            results.append(
                _run_single_trial(
                    adapter,
                    system_prompt,
                    task,
                    trial,
                    temperature,
                    price_table,
                    max_retries,
                    request_delay=request_delay,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    _run_single_trial,
                    adapter,
                    system_prompt,
                    task,
                    trial,
                    temperature,
                    price_table,
                    max_retries,
                    request_delay,
                )
                for task, trial in work
            ]
            for fut in as_completed(futures):
                results.append(fut.result())

    task_order = {task.id: idx for idx, task in enumerate(tasks)}
    results.sort(key=lambda r: (task_order.get(r.task_id, 0), r.trial))

    prompt_sha = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
    metadata = RunMetadata(
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_commit=_get_git_commit(),
        adapter=adapter.name,
        model=adapter.model,
        temperature=temperature,
        trials=trials,
        tasks_path=tasks_path,
        prompt_path=prompt_path,
        prompt_sha256=prompt_sha,
        prompt_text=system_prompt,
        seed=seed,
    )
    summary = compute_summary(results, seed=seed if seed is not None else 42)
    return RunArtifact(metadata=metadata, summary=summary, results=results)


def regrade_run(
    artifact: RunArtifact,
    tasks: list[Task],
    *,
    pricing: dict[str, dict[str, float]] | None = None,
) -> RunArtifact:
    """Re-run deterministic graders on saved raw outputs without calling any model."""
    task_map = {t.id: t for t in tasks}
    price_table = pricing or {}
    new_results: list[TrialResult] = []

    for prev in artifact.results:
        task = task_map.get(prev.task_id)
        if task is None:
            raise ValueError(f"Task '{prev.task_id}' from run artifact not found in task file.")

        cost = (
            estimate_cost_usd(artifact.metadata.model, prev.input_tokens, prev.output_tokens, price_table)
            if price_table
            else prev.cost_usd
        )

        # Preserve transport-level failures (api_error / timeout) without re-grading empty text.
        if prev.failure_type in ("api_error", "timeout"):
            new_results.append(
                TrialResult(
                    task_id=prev.task_id,
                    category=task.category,
                    trial=prev.trial,
                    raw_output=prev.raw_output,
                    passed=False,
                    failure_type=prev.failure_type,
                    detail=prev.detail,
                    input_tokens=prev.input_tokens,
                    output_tokens=prev.output_tokens,
                    latency_s=prev.latency_s,
                    cost_usd=round(cost, 6),
                )
            )
            continue

        passed, failure_type, detail = grade_output(prev.raw_output, task.grader)
        new_results.append(
            TrialResult(
                task_id=prev.task_id,
                category=task.category,
                trial=prev.trial,
                raw_output=prev.raw_output,
                passed=passed,
                failure_type=failure_type,
                detail=detail,
                input_tokens=prev.input_tokens,
                output_tokens=prev.output_tokens,
                latency_s=prev.latency_s,
                cost_usd=round(cost, 6),
            )
        )

    seed = artifact.metadata.seed if artifact.metadata.seed is not None else 42
    summary = compute_summary(new_results, seed=seed)
    return RunArtifact(metadata=artifact.metadata, summary=summary, results=new_results)


def save_artifact(artifact: RunArtifact, path: str | Path) -> Path:
    """Write a RunArtifact to formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_path


def load_artifact(path: str | Path) -> RunArtifact:
    """Load a RunArtifact from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunArtifact.from_dict(data)
