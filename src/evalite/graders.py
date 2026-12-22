"""Deterministic graders with standardized failure categories.

Each grader returns `(passed: bool, failure_type: str | None, detail: str)`.
Standardized failure types:
- api_error
- timeout
- format_error
- wrong_tool
- wrong_output
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from evalite.models import GraderSpec

GradeVerdict = tuple[bool, str | None, str]

_CODE_FENCE_RE = re.compile(r"```(?:python|py|json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_single_fence(text: str) -> str:
    """Extract content inside the first fenced code block, or return stripped raw text."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _grade_exact_match(output: str, params: dict[str, Any]) -> GradeVerdict:
    expected = str(params["expected"])
    got = output
    if params.get("strip", True):
        got = got.strip()
        expected = expected.strip()
    if params.get("casefold", False):
        got = got.casefold()
        expected = expected.casefold()
    if got == expected:
        return True, None, "exact match"
    return False, "wrong_output", f"expected {expected!r}, got {got!r}"


def _grade_regex(output: str, params: dict[str, Any]) -> GradeVerdict:
    pattern = str(params["pattern"])
    flags = 0
    for flag_name in params.get("flags", []):
        name = str(flag_name).lower()
        if name == "ignorecase":
            flags |= re.IGNORECASE
        elif name == "dotall":
            flags |= re.DOTALL
        elif name == "multiline":
            flags |= re.MULTILINE
    if re.search(pattern, output, flags):
        return True, None, f"matched /{pattern}/"
    return False, "wrong_output", f"did not match /{pattern}/"


def _parse_json_output(output: str, allow_fences: bool) -> tuple[Any | None, str | None]:
    candidate = output.strip()
    if allow_fences:
        candidate = _strip_single_fence(candidate)
    elif "```" in candidate:
        return None, "strict JSON violation: output contains markdown code fences"

    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})"


def _grade_json_check(output: str, params: dict[str, Any]) -> GradeVerdict:
    allow_fences = bool(params.get("allow_fences", False))
    data, err = _parse_json_output(output, allow_fences=allow_fences)
    if err is not None:
        return False, "format_error", err
    if not isinstance(data, dict):
        return False, "format_error", f"expected JSON object, got {type(data).__name__}"

    required_keys = params.get("required_keys", [])
    missing = [k for k in required_keys if k not in data]
    if missing:
        return False, "format_error", f"missing required keys: {missing}"

    equals = params.get("equals", {})
    mismatches = []
    for key, exp_val in equals.items():
        if key not in data or data[key] != exp_val:
            mismatches.append(f"{key}: expected {exp_val!r}, got {data.get(key)!r}")
    if mismatches:
        return False, "wrong_output", "; ".join(mismatches)

    return True, None, "valid JSON matching checks"


def _grade_tool_call_check(output: str, params: dict[str, Any]) -> GradeVerdict:
    allow_fences = bool(params.get("allow_fences", False))
    data, err = _parse_json_output(output, allow_fences=allow_fences)
    if err is not None:
        return False, "format_error", err
    if not isinstance(data, dict) or "name" not in data:
        return False, "format_error", "expected JSON object with 'name' and optional 'arguments'"

    expected_name = str(params["name"])
    got_name = str(data.get("name"))
    if got_name != expected_name:
        return False, "wrong_tool", f"expected tool {expected_name!r}, got {got_name!r}"

    expected_args = params.get("arguments", {})
    got_args = data.get("arguments", {})
    if not isinstance(got_args, dict):
        return False, "format_error", "'arguments' must be a JSON object"

    mismatches = []
    for key, exp_val in expected_args.items():
        if key not in got_args or got_args[key] != exp_val:
            mismatches.append(f"{key}: expected {exp_val!r}, got {got_args.get(key)!r}")
    if mismatches:
        return False, "wrong_output", "tool arguments mismatch: " + "; ".join(mismatches)

    return True, None, f"correct tool {expected_name!r} and arguments"


def _grade_python_assert(output: str, params: dict[str, Any]) -> GradeVerdict:
    """Extract Python code and verify it in an isolated subprocess with a timeout."""
    code = _strip_single_fence(output)
    tests = str(params["tests"])
    timeout_s = float(params.get("timeout_s", 5.0))

    if not code:
        return False, "format_error", "empty Python output"

    script = f"{code}\n\n# --- evalite assertions ---\n{tests}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "solution_check.py"
        script_path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout", f"python_assert exceeded {timeout_s}s timeout"

    if proc.returncode == 0:
        return True, None, "all Python assertions passed"

    stderr = (proc.stderr or proc.stdout or "").strip()
    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return False, "format_error", stderr.splitlines()[-1] if stderr else "SyntaxError"
    last_line = stderr.splitlines()[-1] if stderr else f"exit code {proc.returncode}"
    return False, "wrong_output", last_line


def grade_output(output: str, spec: GraderSpec) -> GradeVerdict:
    """Dispatch grading based on GraderSpec.type."""
    gtype = spec.type
    if gtype == "exact_match":
        return _grade_exact_match(output, spec.params)
    if gtype == "regex":
        return _grade_regex(output, spec.params)
    if gtype == "json_check":
        return _grade_json_check(output, spec.params)
    if gtype == "tool_call_check":
        return _grade_tool_call_check(output, spec.params)
    if gtype == "python_assert":
        return _grade_python_assert(output, spec.params)
    raise ValueError(f"Unsupported grader type: {gtype!r}")
