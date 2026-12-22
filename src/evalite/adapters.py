"""Model adapters behind a minimal common interface."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from typing import Protocol

import httpx

from evalite.models import AdapterResponse, Task


class ModelAdapter(Protocol):
    """Protocol implemented by all model providers."""

    name: str
    model: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        task: Task,
        trial: int,
        temperature: float,
        timeout_s: float,
    ) -> AdapterResponse:
        """Generate a single completion for the given prompt."""


def _make_passing_output(task: Task) -> str:
    """Build a valid reference answer for mock testing from the task's grader spec."""
    gtype = task.grader.type
    params = task.grader.params

    if gtype == "exact_match":
        return str(params.get("expected", ""))
    if gtype == "regex":
        return str(params.get("mock_pass", params.get("expected", "")))
    if gtype == "json_check":
        payload = dict(params.get("equals", {}))
        for key in params.get("required_keys", []):
            payload.setdefault(key, "ok")
        return json.dumps(payload)
    if gtype == "tool_call_check":
        payload = {
            "name": params.get("name", "unknown_tool"),
            "arguments": dict(params.get("arguments", {})),
        }
        return json.dumps(payload)
    if gtype == "python_assert":
        return str(params.get("mock_pass", "pass"))
    return ""


def _make_wrong_output(task: Task) -> str:
    """Build a plausible but failing answer for mock testing."""
    gtype = task.grader.type
    if gtype == "json_check":
        return json.dumps({"error": "unparsed", "value": None})
    if gtype == "tool_call_check":
        return json.dumps({"name": "wrong_fallback_tool", "arguments": {}})
    if gtype == "python_assert":
        return "```python\ndef solve(*args, **kwargs):\n    return None\n```"
    return "I am not sure."


def _stable_rng(seed: int, task_id: str, trial: int, tag: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{task_id}:{trial}:{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class MockAdapter:
    """Offline mock adapter for unit tests and zero-cost demos.

    Supported modes (via `model` suffix like `mock:flaky` or bare `flaky`):
    - always_pass: every trial passes
    - always_fail: every trial returns a wrong answer
    - flaky: passes ~2/3 of trials deterministically
    - broken_json: wraps valid JSON in markdown fences to trigger format_error
    - slow: simulates a timeout response
    - baseline / improved: realistic demo profiles showing fixed, regressed, and flaky tasks
    """

    name = "mock"

    def __init__(self, model: str = "mock:baseline", seed: int = 42) -> None:
        self.model = model
        self.mode = model.split(":", 1)[1] if ":" in model else model
        self.seed = seed

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        task: Task,
        trial: int,
        temperature: float,
        timeout_s: float,
    ) -> AdapterResponse:
        rng = _stable_rng(self.seed, task.id, trial, self.mode)
        in_tok = max(20, (len(system_prompt) + len(user_prompt)) // 4)
        latency = round(rng.uniform(0.15, 0.55), 3)

        if self.mode == "always_pass":
            text = _make_passing_output(task)
            return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=len(text) // 4 + 8, latency_s=latency)

        if self.mode == "always_fail":
            text = _make_wrong_output(task)
            return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=len(text) // 4 + 8, latency_s=latency)

        if self.mode == "flaky":
            text = _make_passing_output(task) if trial % 3 != 2 else _make_wrong_output(task)
            return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=len(text) // 4 + 8, latency_s=latency)

        if self.mode == "broken_json":
            inner = _make_passing_output(task)
            text = f"Here is the result:\n```json\n{inner}\n```"
            return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=len(text) // 4 + 12, latency_s=latency)

        if self.mode == "slow":
            return AdapterResponse(
                text="",
                input_tokens=in_tok,
                output_tokens=0,
                latency_s=round(timeout_s, 3),
                error="Simulated timeout",
                timed_out=True,
            )

        if self.mode in ("baseline", "improved"):
            return self._demo_profile(task, trial, in_tok, rng)

        raise ValueError(
            f"Unknown mock mode '{self.mode}'. Use one of: "
            "always_pass, always_fail, flaky, broken_json, slow, baseline, improved."
        )

    def _demo_profile(
        self, task: Task, trial: int, in_tok: int, rng: random.Random
    ) -> AdapterResponse:
        tid = task.id
        passing = _make_passing_output(task)
        wrong = _make_wrong_output(task)

        if self.mode == "baseline":
            # Demonstrates realistic v1 pain points: markdown fences, tool mix-ups, flakiness.
            if tid in {"json_02", "json_04"}:
                text = f"Sure! Here is the JSON:\n```json\n{passing}\n```"
                lat = rng.uniform(0.9, 1.8)
            elif tid == "json_05":
                text = passing if trial == 0 else f"```json\n{passing}\n```"
                lat = rng.uniform(1.0, 2.0)
            elif tid in {"tool_02", "tool_04"}:
                text = wrong
                lat = rng.uniform(0.8, 1.7)
            elif tid == "code_03":
                text = passing if trial % 2 == 0 else wrong
                lat = rng.uniform(1.4, 2.6)
            elif tid == "code_05":
                return AdapterResponse(
                    text="",
                    input_tokens=in_tok,
                    output_tokens=0,
                    latency_s=round(rng.uniform(2.8, 3.5), 3),
                    error="Request timed out",
                    timed_out=True,
                )
            else:
                text = passing
                lat = rng.uniform(0.6, 1.5)
            out_tok = len(text) // 4 + rng.randint(18, 42)
            return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=out_tok, latency_s=round(lat, 3))

        # self.mode == "improved": fixes most baseline issues, keeps one flaky task,
        # and introduces ONE realistic regression (tool_03) so diffing proves its value.
        if tid == "tool_03":
            text = wrong
            lat = rng.uniform(0.7, 1.2)
        elif tid == "code_03":
            text = passing if trial != 2 else wrong
            lat = rng.uniform(1.0, 1.8)
        elif tid == "code_05":
            text = passing
            lat = rng.uniform(1.1, 1.9)
        elif tid == "json_05":
            text = passing
            lat = rng.uniform(0.5, 1.0)
        else:
            text = passing
            lat = rng.uniform(0.45, 1.05)

        out_tok = len(text) // 4 + rng.randint(10, 28)
        return AdapterResponse(text=text, input_tokens=in_tok, output_tokens=out_tok, latency_s=round(lat, 3))


class OpenAICompatAdapter:
    """Adapter for any OpenAI-compatible `/chat/completions` endpoint.

    Works with OpenAI, Ollama (`http://localhost:11434/v1`), OpenRouter, vLLM, etc.
    """

    name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv(api_key_env, "")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        task: Task,
        trial: int,
        temperature: float,
        timeout_s: float,
    ) -> AdapterResponse:
        del task, trial  # Real adapters only see prompts.
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            elapsed = time.perf_counter() - start
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            return AdapterResponse(
                text=text,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                latency_s=round(elapsed, 3),
            )
        except httpx.TimeoutException as exc:
            return AdapterResponse(
                text="",
                latency_s=round(time.perf_counter() - start, 3),
                error=str(exc),
                timed_out=True,
            )
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            return AdapterResponse(
                text="",
                latency_s=round(time.perf_counter() - start, 3),
                error=str(exc),
            )


class AnthropicAdapter:
    """Adapter for Anthropic's Messages API (`/v1/messages`)."""

    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 1024,
        base_url: str = "https://api.anthropic.com",
    ) -> None:
        self.model = model
        self.api_key = os.getenv(api_key_env, "")
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        task: Task,
        trial: int,
        temperature: float,
        timeout_s: float,
    ) -> AdapterResponse:
        del task, trial
        if not self.api_key:
            return AdapterResponse(
                text="",
                error="Missing ANTHROPIC_API_KEY environment variable.",
            )

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload: dict[str, object] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if system_prompt.strip():
            payload["system"] = system_prompt

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(f"{self.base_url}/v1/messages", headers=headers, json=payload)
            elapsed = time.perf_counter() - start
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            usage = data.get("usage") or {}
            return AdapterResponse(
                text=text,
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                latency_s=round(elapsed, 3),
            )
        except httpx.TimeoutException as exc:
            return AdapterResponse(
                text="",
                latency_s=round(time.perf_counter() - start, 3),
                error=str(exc),
                timed_out=True,
            )
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            return AdapterResponse(
                text="",
                latency_s=round(time.perf_counter() - start, 3),
                error=str(exc),
            )


def build_adapter(
    adapter_name: str,
    model: str,
    *,
    base_url: str | None = None,
    api_key_env: str | None = None,
    seed: int = 42,
) -> ModelAdapter:
    """Factory that instantiates the requested adapter by name."""
    if adapter_name == "mock":
        return MockAdapter(model=model, seed=seed)
    if adapter_name == "openai_compat":
        return OpenAICompatAdapter(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env or "OPENAI_API_KEY",
        )
    if adapter_name == "anthropic":
        return AnthropicAdapter(
            model=model,
            api_key_env=api_key_env or "ANTHROPIC_API_KEY",
        )
    raise ValueError(
        f"Unknown adapter '{adapter_name}'. Choose from: mock, openai_compat, anthropic."
    )
