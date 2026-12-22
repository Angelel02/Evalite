"""Comprehensive offline unit and integration tests for evalite."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evalite.adapters import MockAdapter, OpenAICompatAdapter, build_adapter
from evalite.cli import main as cli_main
from evalite.diff import compute_diff, export_summary_csv, format_diff_markdown
from evalite.graders import grade_output
from evalite.metrics import bootstrap_task_ci, compute_summary, estimate_cost_usd, percentile
from evalite.models import GraderSpec, Task, TrialResult
from evalite.runner import load_artifact, regrade_run, run_eval
from evalite.tasks import load_tasks

ROOT = Path(__file__).resolve().parent.parent


def test_exact_match_grader() -> None:
    spec = GraderSpec(type="exact_match", params={"expected": "Yes", "casefold": True})
    assert grade_output("  yes \n", spec) == (True, None, "exact match")
    passed, ftype, _ = grade_output("no", spec)
    assert not passed and ftype == "wrong_output"


def test_regex_grader() -> None:
    spec = GraderSpec(type="regex", params={"pattern": r"order\s+#\d+", "flags": ["ignorecase"]})
    assert grade_output("Found Order #42.", spec)[0] is True
    passed, ftype, _ = grade_output("No order here", spec)
    assert not passed and ftype == "wrong_output"


def test_json_check_strict_vs_allow_fences() -> None:
    fenced = '```json\n{"a": 1, "b": "ok"}\n```'
    strict_spec = GraderSpec(
        type="json_check",
        params={"required_keys": ["a", "b"], "equals": {"a": 1}},
    )
    passed, ftype, detail = grade_output(fenced, strict_spec)
    assert not passed and ftype == "format_error" and "markdown code fences" in detail

    lenient_spec = GraderSpec(
        type="json_check",
        params={"required_keys": ["a", "b"], "equals": {"a": 1}, "allow_fences": True},
    )
    assert grade_output(fenced, lenient_spec)[0] is True

    wrong_val = json.dumps({"a": 2, "b": "ok"})
    passed, ftype, _ = grade_output(wrong_val, strict_spec)
    assert not passed and ftype == "wrong_output"

    missing_key = json.dumps({"a": 1})
    passed, ftype, _ = grade_output(missing_key, strict_spec)
    assert not passed and ftype == "format_error"


def test_tool_call_check_grader() -> None:
    spec = GraderSpec(
        type="tool_call_check",
        params={"name": "get_order", "arguments": {"order_id": "ORD-1"}},
    )
    ok = json.dumps({"name": "get_order", "arguments": {"order_id": "ORD-1", "extra": True}})
    assert grade_output(ok, spec)[0] is True

    bad_tool = json.dumps({"name": "refund_order", "arguments": {"order_id": "ORD-1"}})
    passed, ftype, _ = grade_output(bad_tool, spec)
    assert not passed and ftype == "wrong_tool"

    bad_args = json.dumps({"name": "get_order", "arguments": {"order_id": "ORD-999"}})
    passed, ftype, _ = grade_output(bad_args, spec)
    assert not passed and ftype == "wrong_output"


def test_python_assert_grader_pass_fail_syntax_timeout() -> None:
    spec = GraderSpec(
        type="python_assert",
        params={"tests": "assert add(2, 3) == 5", "timeout_s": 1.0},
    )
    assert grade_output("```python\ndef add(a, b):\n    return a + b\n```", spec)[0] is True

    passed, ftype, _ = grade_output("def add(a, b): return a - b", spec)
    assert not passed and ftype == "wrong_output"

    passed, ftype, _ = grade_output("def add(a, b) return a + b", spec)
    assert not passed and ftype == "format_error"

    passed, ftype, _ = grade_output("import time\ndef add(a, b):\n    time.sleep(5)\n    return 5", spec)
    assert not passed and ftype == "timeout"


def test_pass_at_1_vs_pass_pow_k_and_bootstrap_determinism() -> None:
    # 2 tasks, 3 trials each:
    #   task_a: 3/3 passed (consistent)
    #   task_b: 2/3 passed (flaky)
    # => pass@1 = 5/6 = 0.8333, pass^3 = 1/2 = 0.5
    results = [
        TrialResult("task_a", "cat", 0, "ok", True, None, "", 100, 50, 0.1, 0.01),
        TrialResult("task_a", "cat", 1, "ok", True, None, "", 100, 50, 0.2, 0.01),
        TrialResult("task_a", "cat", 2, "ok", True, None, "", 100, 50, 0.3, 0.01),
        TrialResult("task_b", "cat", 0, "ok", True, None, "", 100, 50, 0.4, 0.01),
        TrialResult("task_b", "cat", 1, "ok", True, None, "", 100, 50, 0.5, 0.01),
        TrialResult("task_b", "cat", 2, "bad", False, "wrong_output", "nope", 100, 50, 1.0, 0.01),
    ]
    s1 = compute_summary(results, n_resamples=500, seed=123)
    s2 = compute_summary(results, n_resamples=500, seed=123)

    assert s1.n_tasks == 2
    assert s1.total_trials == 6
    assert s1.passed_trials == 5
    assert s1.pass_at_1 == pytest.approx(5 / 6, abs=1e-4)
    assert s1.pass_pow_k == pytest.approx(0.5, abs=1e-4)
    assert s1.pass_at_1_ci_low == s2.pass_at_1_ci_low
    assert s1.pass_at_1_ci_high == s2.pass_at_1_ci_high
    assert s1.pass_at_1_ci_low <= s1.pass_at_1 <= s1.pass_at_1_ci_high
    assert s1.failure_counts["wrong_output"] == 1
    assert s1.total_cost_usd == pytest.approx(0.06, abs=1e-6)
    assert percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert bootstrap_task_ci([1.0, 1.0, 0.0], n_resamples=200, seed=7) == bootstrap_task_ci(
        [1.0, 1.0, 0.0], n_resamples=200, seed=7
    )


def test_estimate_cost_usd() -> None:
    pricing = {"m": {"input_per_1m": 2.0, "output_per_1m": 10.0}}
    assert estimate_cost_usd("m", 500_000, 100_000, pricing) == pytest.approx(2.0)
    assert estimate_cost_usd("unknown", 1000, 1000, pricing) == 0.0


def test_mock_modes_and_timeout_handling() -> None:
    tasks = load_tasks(ROOT / "tasks" / "sample_tasks.yaml")
    json_tasks = [t for t in tasks if t.category == "json_extraction"]

    art_pass = run_eval(
        tasks=json_tasks, system_prompt="p", adapter=MockAdapter("mock:always_pass"), trials=3, concurrency=2
    )
    assert art_pass.summary.pass_at_1 == 1.0
    assert art_pass.summary.pass_pow_k == 1.0

    art_fail = run_eval(
        tasks=json_tasks, system_prompt="p", adapter=MockAdapter("mock:always_fail"), trials=2, concurrency=1
    )
    assert art_fail.summary.pass_at_1 == 0.0
    assert art_fail.summary.pass_pow_k == 0.0

    art_flaky = run_eval(
        tasks=json_tasks, system_prompt="p", adapter=MockAdapter("mock:flaky"), trials=3, concurrency=1
    )
    assert art_flaky.summary.pass_at_1 == pytest.approx(2 / 3, abs=1e-4)
    assert art_flaky.summary.pass_pow_k == 0.0

    art_fence = run_eval(
        tasks=json_tasks, system_prompt="p", adapter=MockAdapter("mock:broken_json"), trials=1, concurrency=1
    )
    assert art_fence.summary.failure_counts["format_error"] == len(json_tasks)

    art_slow = run_eval(
        tasks=json_tasks, system_prompt="p", adapter=MockAdapter("mock:slow"), trials=1, concurrency=1
    )
    assert art_slow.summary.failure_counts["timeout"] == len(json_tasks)


def test_regrade_flips_fenced_json_without_recalling_model() -> None:
    tasks = [
        Task(
            id="t1",
            category="json_extraction",
            prompt="return json",
            grader=GraderSpec(type="json_check", params={"required_keys": ["k"], "equals": {"k": "v"}}),
        )
    ]
    strict_run = run_eval(
        tasks=tasks, system_prompt="p", adapter=MockAdapter("mock:broken_json"), trials=1, concurrency=1
    )
    assert strict_run.summary.pass_at_1 == 0.0
    assert strict_run.summary.failure_counts["format_error"] == 1

    lenient_tasks = [
        Task(
            id="t1",
            category="json_extraction",
            prompt="return json",
            grader=GraderSpec(
                type="json_check",
                params={"required_keys": ["k"], "equals": {"k": "v"}, "allow_fences": True},
            ),
        )
    ]
    regraded = regrade_run(strict_run, lenient_tasks)
    assert regraded.summary.pass_at_1 == 1.0
    assert regraded.summary.failure_counts["format_error"] == 0


def test_diff_detects_fixed_regressed_and_flaky() -> None:
    tasks = load_tasks(ROOT / "tasks" / "sample_tasks.yaml")
    base = run_eval(tasks=tasks, system_prompt="v1", adapter=MockAdapter("mock:baseline"), trials=3)
    imp = run_eval(tasks=tasks, system_prompt="v2", adapter=MockAdapter("mock:improved"), trials=3)

    diff = compute_diff(base, imp, label_a="v1", label_b="v2")
    fixed_ids = {x["task_id"] for x in diff["fixed"]}
    regressed_ids = {x["task_id"] for x in diff["regressed"]}

    assert {"json_02", "json_04", "json_05", "tool_02", "tool_04", "code_05"}.issubset(fixed_ids)
    assert "tool_03" in regressed_ids
    assert any(item.startswith("code_03") for item in diff["flaky_b"])

    md = format_diff_markdown(diff)
    assert "## Overall Metrics" in md
    assert "tool_03" in md


def test_cli_end_to_end_and_csv_export(tmp_path: Path) -> None:
    v1 = tmp_path / "v1.json"
    v2 = tmp_path / "v2.json"
    regraded = tmp_path / "v1_regraded.json"
    md = tmp_path / "diff.md"
    csv_out = tmp_path / "summary.csv"

    tasks_path = str(ROOT / "tasks" / "sample_tasks.yaml")
    pricing_path = str(ROOT / "pricing.yaml")

    assert (
        cli_main(
            [
                "run",
                "--tasks", tasks_path,
                "--prompt", str(ROOT / "prompts" / "v1_basic.txt"),
                "--adapter", "mock",
                "--model", "mock:baseline",
                "--trials", "3",
                "--pricing", pricing_path,
                "--out", str(v1),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "run",
                "--tasks", tasks_path,
                "--prompt", str(ROOT / "prompts" / "v2_structured.txt"),
                "--adapter", "mock",
                "--model", "mock:improved",
                "--trials", "3",
                "--pricing", pricing_path,
                "--out", str(v2),
            ]
        )
        == 0
    )
    assert cli_main(["diff", str(v1), str(v2), "--markdown", str(md)]) == 0
    assert md.exists() and "Regressed" in md.read_text(encoding="utf-8")

    assert cli_main(["regrade", str(v1), "--tasks", tasks_path, "--pricing", pricing_path, "--out", str(regraded)]) == 0
    assert load_artifact(regraded).summary.pass_at_1 == load_artifact(v1).summary.pass_at_1

    assert cli_main(["export-csv", str(v1), str(v2), "--out", str(csv_out)]) == 0
    with csv_out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert {r["run_label"] for r in rows} == {"v1", "v2"}

    # Direct helper check
    extra_csv = export_summary_csv([("baseline", load_artifact(v1))], tmp_path / "single.csv")
    assert extra_csv.exists()


def test_reliability_bench_50_validates_all_tasks() -> None:
    tasks = load_tasks(ROOT / "tasks" / "reliability_bench_50.yaml")
    assert len(tasks) == 50
    cats: dict[str, int] = {}
    for t in tasks:
        cats[t.category] = cats.get(t.category, 0) + 1
    assert cats == {
        "strict_json_edge_cases": 10,
        "policy_tool_calling": 10,
        "prompt_injection_resistance": 10,
        "temporal_and_numeric_logic": 10,
        "defensive_python_coding": 10,
    }

    art_pass = run_eval(
        tasks=tasks, system_prompt="p", adapter=MockAdapter("mock:always_pass"), trials=1, concurrency=4
    )
    failing = [(r.task_id, r.failure_type, r.detail) for r in art_pass.results if not r.passed]
    assert not failing, f"ReliabilityBench-50 reference answers failed: {failing}"
    assert art_pass.summary.pass_at_1 == 1.0
    assert art_pass.summary.pass_pow_k == 1.0

    art_fail = run_eval(
        tasks=tasks, system_prompt="p", adapter=MockAdapter("mock:always_fail"), trials=1, concurrency=4
    )
    assert art_fail.summary.pass_at_1 == 0.0


def test_build_adapter_custom_api_key_env_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evalite.cli import _load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="gem-test-key"\nDEEPSEEK_API_KEY=ds-test-key\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    _load_dotenv(env_file)
    adapter = build_adapter(
        "openai_compat",
        "gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
    )
    assert isinstance(adapter, OpenAICompatAdapter)
    assert adapter.api_key == "gem-test-key"
    assert adapter.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


def test_run_eval_retries_429_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from evalite.models import AdapterResponse

    sleeps: list[float] = []
    monkeypatch.setattr("evalite.runner.time.sleep", lambda s: sleeps.append(s))

    class Flaky429Adapter:
        name = "mock429"
        model = "m"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system_prompt, user_prompt, *, task, trial, temperature, timeout_s):
            self.calls += 1
            if self.calls == 1:
                return AdapterResponse(text="", error="Client error '429 Too Many Requests'")
            return AdapterResponse(text="ok", input_tokens=5, output_tokens=2, latency_s=0.1)

    task = Task(id="t1", category="c", prompt="p", grader=GraderSpec(type="exact_match", params={"expected": "ok"}))
    art = run_eval(
        tasks=[task],
        system_prompt="s",
        adapter=Flaky429Adapter(),
        trials=1,
        concurrency=1,
        max_retries=2,
        request_delay=0.5,
    )
    assert art.summary.pass_at_1 == 1.0
    assert sleeps == [0.5, 15.0, 0.5]

