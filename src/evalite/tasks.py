"""YAML loading and validation for evaluation task suites and token pricing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from evalite.models import GraderSpec, Task

VALID_GRADER_TYPES = frozenset(
    {"exact_match", "regex", "json_check", "tool_call_check", "python_assert"}
)


def load_tasks(path: str | Path) -> list[Task]:
    """Load and validate a list of evaluation tasks from a YAML file."""
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))

    if isinstance(raw, dict):
        items = raw.get("tasks")
    else:
        items = raw

    if not isinstance(items, list) or not items:
        raise ValueError(f"Task file '{file_path}' must contain a non-empty list of tasks.")

    tasks: list[Task] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Task at index {idx} in '{file_path}' must be a mapping.")
        for required in ("id", "category", "prompt", "grader"):
            if required not in item:
                raise ValueError(f"Task at index {idx} missing required field '{required}'.")

        task_id = str(item["id"]).strip()
        if not task_id:
            raise ValueError(f"Task at index {idx} has an empty 'id'.")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate task id '{task_id}' in '{file_path}'.")
        seen_ids.add(task_id)

        grader_raw = item["grader"]
        if not isinstance(grader_raw, dict) or "type" not in grader_raw:
            raise ValueError(f"Task '{task_id}' has invalid 'grader' specification.")

        grader_type = str(grader_raw["type"])
        if grader_type not in VALID_GRADER_TYPES:
            raise ValueError(
                f"Task '{task_id}' uses unsupported grader '{grader_type}'. "
                f"Allowed: {sorted(VALID_GRADER_TYPES)}."
            )

        params = grader_raw.get("params")
        if params is None:
            params = {k: v for k, v in grader_raw.items() if k != "type"}
        if not isinstance(params, dict):
            raise ValueError(f"Task '{task_id}' grader params must be a mapping.")

        tasks.append(
            Task(
                id=task_id,
                category=str(item["category"]),
                prompt=str(item["prompt"]),
                grader=GraderSpec(type=grader_type, params=dict(params)),
                tags=[str(t) for t in item.get("tags", [])],
                timeout_s=float(item.get("timeout_s", 30.0)),
            )
        )

    return tasks


def load_pricing(path: str | Path | None) -> dict[str, dict[str, float]]:
    """Load editable USD-per-1M-token pricing table from YAML."""
    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}

    raw: Any = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Pricing file '{file_path}' must be a YAML mapping.")

    pricing: dict[str, dict[str, float]] = {}
    for model, rates in raw.items():
        if not isinstance(rates, dict):
            continue
        pricing[str(model)] = {
            "input_per_1m": float(rates.get("input_per_1m", 0.0)),
            "output_per_1m": float(rates.get("output_per_1m", 0.0)),
        }
    return pricing
