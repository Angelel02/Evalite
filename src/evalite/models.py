"""Core data structures for tasks, raw trials, run metadata, and summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


FAILURE_TYPES = (
    "api_error",
    "timeout",
    "format_error",
    "wrong_tool",
    "wrong_output",
)


@dataclass
class GraderSpec:
    """Configuration for a deterministic grader attached to a task."""

    type: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraderSpec:
        return cls(type=str(data["type"]), params=dict(data.get("params", {})))


@dataclass
class Task:
    """A single evaluation task loaded from YAML."""

    id: str
    category: str
    prompt: str
    grader: GraderSpec
    tags: list[str] = field(default_factory=list)
    timeout_s: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "grader": self.grader.to_dict(),
            "tags": list(self.tags),
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        return cls(
            id=str(data["id"]),
            category=str(data["category"]),
            prompt=str(data["prompt"]),
            grader=GraderSpec.from_dict(data["grader"]),
            tags=list(data.get("tags", [])),
            timeout_s=float(data.get("timeout_s", 30.0)),
        )


@dataclass
class AdapterResponse:
    """Normalized response returned by every model adapter."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    timed_out: bool = False


@dataclass
class TrialResult:
    """Raw output and grading verdict for one execution of one task."""

    task_id: str
    category: str
    trial: int
    raw_output: str
    passed: bool
    failure_type: str | None
    detail: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialResult:
        return cls(
            task_id=str(data["task_id"]),
            category=str(data["category"]),
            trial=int(data["trial"]),
            raw_output=str(data["raw_output"]),
            passed=bool(data["passed"]),
            failure_type=data.get("failure_type"),
            detail=str(data.get("detail", "")),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            latency_s=float(data.get("latency_s", 0.0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


@dataclass
class RunMetadata:
    """Reproducibility metadata saved alongside every evaluation run."""

    timestamp_utc: str
    git_commit: str | None
    adapter: str
    model: str
    temperature: float
    trials: int
    tasks_path: str
    prompt_path: str
    prompt_sha256: str
    prompt_text: str
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMetadata:
        return cls(
            timestamp_utc=str(data["timestamp_utc"]),
            git_commit=data.get("git_commit"),
            adapter=str(data["adapter"]),
            model=str(data["model"]),
            temperature=float(data["temperature"]),
            trials=int(data["trials"]),
            tasks_path=str(data["tasks_path"]),
            prompt_path=str(data["prompt_path"]),
            prompt_sha256=str(data["prompt_sha256"]),
            prompt_text=str(data["prompt_text"]),
            seed=data.get("seed"),
        )


@dataclass
class RunSummary:
    """Aggregated evaluation metrics for a completed run."""

    n_tasks: int
    total_trials: int
    passed_trials: int
    pass_at_1: float
    pass_at_1_ci_low: float
    pass_at_1_ci_high: float
    pass_pow_k: float
    latency_p50_s: float
    latency_p95_s: float
    total_cost_usd: float
    cost_per_task_usd: float
    by_category: dict[str, dict[str, Any]]
    failure_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSummary:
        return cls(
            n_tasks=int(data["n_tasks"]),
            total_trials=int(data["total_trials"]),
            passed_trials=int(data["passed_trials"]),
            pass_at_1=float(data["pass_at_1"]),
            pass_at_1_ci_low=float(data["pass_at_1_ci_low"]),
            pass_at_1_ci_high=float(data["pass_at_1_ci_high"]),
            pass_pow_k=float(data["pass_pow_k"]),
            latency_p50_s=float(data["latency_p50_s"]),
            latency_p95_s=float(data["latency_p95_s"]),
            total_cost_usd=float(data["total_cost_usd"]),
            cost_per_task_usd=float(data["cost_per_task_usd"]),
            by_category=dict(data["by_category"]),
            failure_counts=dict(data["failure_counts"]),
        )


@dataclass
class RunArtifact:
    """Complete self-contained artifact written to disk for every eval run."""

    metadata: RunMetadata
    summary: RunSummary
    results: list[TrialResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "summary": self.summary.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunArtifact:
        return cls(
            metadata=RunMetadata.from_dict(data["metadata"]),
            summary=RunSummary.from_dict(data["summary"]),
            results=[TrialResult.from_dict(r) for r in data["results"]],
        )
