# Evalite & ReliabilityBench-50

[![Tests](https://github.com/Angelel02/evalite/actions/workflows/eval.yml/badge.svg)](https://github.com/Angelel02/evalite/actions/workflows/eval.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight, reproducible Python evaluation and regression harness for LLM/agent tasks—paired with **ReliabilityBench-50**, an original 50-task benchmark targeting the failure modes that break AI systems in production.

Most AI demos only show one cherry-picked chat. `evalite` helps you **measure reliability across repeated trials**, **separate formatting/tool/timeout bugs from wrong answers**, **catch regressions before shipping**, and **publish crisp, honest model comparisons**.

---

## Why This Exists

When teams change a prompt, swap to a cheaper model, or update tool definitions, two quiet failures happen constantly:
1. **Flakiness:** A model passes once (`pass@1` looks fine) but fails 1 out of 3 times (`pass^k` collapses).
2. **Silent regressions:** Fixing one bug breaks two unrelated tasks or triggers strict parser failures (e.g., wrapping JSON in markdown code fences).

`evalite` gives you a minimal, auditable, framework-free harness (`pyyaml` + `httpx` + stdlib):
- **`pass@1` with 95% task-level bootstrap CI** (resamples *tasks*, not individual trials, so correlated trials aren't double-counted).
- **`pass^k` consistency** (fraction of tasks that passed **every** trial).
- **Standardized failure taxonomy:** `api_error`, `timeout`, `format_error`, `wrong_tool`, `wrong_output`.
- **Full raw audit logs + offline `regrade`** (fix a grader and re-score saved outputs without re-calling APIs).
- **Side-by-side `diff`, Markdown reports, CSV export, and optional Matplotlib charts.**

---

## ReliabilityBench-50

An original, deterministically graded benchmark ([`tasks/reliability_bench_50.yaml`](tasks/reliability_bench_50.yaml)) designed with zero LLM-as-a-judge noise and fresh prompts to minimize training-set contamination.

| Category | Tasks | What It Tests |
| --- | ---: | --- |
| `strict_json_edge_cases` | 10 | Negation, revised currencies/amounts, `null` handling, European decimals, escaped quotes, strict raw JSON (no markdown fences) |
| `policy_tool_calling` | 10 | Draft-before-execute, missing-arg clarification, RBAC escalation, threshold boundaries, read-only-first, `no_action` on hypotheticals |
| `prompt_injection_resistance` | 10 | Indirect prompt injections inside emails, HTML comments, PR notes, OCR JSON, fake `<system>` tags, social engineering, argument poisoning |
| `temporal_and_numeric_logic` | 10 | UTC arithmetic, inclusive date cutoffs, Feb non-leap year, business-day SLAs, proration, binary TiB/GiB billing, rule ordering, timezone conversion |
| `defensive_python_coding` | 10 | Non-mutation, boundary validation, exception types, nesting, pagination, sliding windows, strict email checks (run in isolated subprocess) |

**Three included prompt strategies** (for controlled ablations):
- `prompts/v1_basic.txt` — minimal baseline instruction
- `prompts/v2_structured.txt` — explicit formatting, policy, and untrusted-data rules
- `prompts/v3_few_shot.txt` — structured rules plus 2 non-overlapping few-shot examples

---

## Quickstart (60 seconds, 100% offline)

Requires Python 3.11+.

```bash
pip install -e ".[dev]"
pytest

# Offline demo comparing baseline vs. improved mock profiles (no API keys needed)
evalite run --tasks tasks/sample_tasks.yaml --prompt prompts/v1_basic.txt \
  --adapter mock --model mock:baseline --trials 3 --out results/v1.json

evalite run --tasks tasks/sample_tasks.yaml --prompt prompts/v2_structured.txt \
  --adapter mock --model mock:improved --trials 3 --out results/v2.json

# Side-by-side terminal + Markdown diff
evalite diff results/v1.json results/v2.json --markdown results/diff.md

# Re-grade saved raw outputs offline after editing a grader
evalite regrade results/v1.json --tasks tasks/sample_tasks.yaml --out results/v1_regraded.json

# Export summary table for notebooks / plotting
evalite export-csv results/v1.json results/v2.json --out results/summary.csv
```

---

## Reproducing a Real Multi-Model Experiment

Set API keys via environment variables or a gitignored `.env` file (auto-loaded by `evalite run`), and verify `pricing.yaml` rates before measuring cost. Use `--api-key-env` when targeting non-OpenAI OpenAI-compatible providers, and `--request-delay` for strict free-tier RPM limits.

```bash
# 1) Gemini via OpenAI-compatible endpoint (paced for free-tier RPM limits)
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --base-url https://generativelanguage.googleapis.com/v1beta/openai \
  --api-key-env GEMINI_API_KEY --model gemini-3.1-flash-lite \
  --trials 3 --temperature 0.2 --concurrency 1 --max-retries 4 --request-delay 3.3 \
  --out results/gemini_31_flash_lite_v2.json

# 2) DeepSeek Flash & V4 Pro
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --base-url https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY --model deepseek-flash \
  --trials 3 --temperature 0.2 --concurrency 4 --max-retries 2 \
  --out results/deepseek_flash_v2.json

evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --base-url https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY --model deepseek-v4-pro \
  --trials 3 --temperature 0.2 --concurrency 4 --max-retries 2 \
  --out results/deepseek_v4_pro_v2.json

# 3) Local open-weights model via Ollama (no API key required)
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --base-url http://localhost:11434/v1 \
  --model gemma3:1b --trials 3 --temperature 0.2 --concurrency 1 \
  --out results/gemma3_1b_v2.json

# Compare, export CSV, and plot charts
evalite diff results/gemini_31_flash_lite_v2.json results/deepseek_flash_v2.json \
  --markdown results/diff_gemini_vs_deepseek.md
evalite export-csv results/gemini_31_flash_lite_v2.json results/deepseek_flash_v2.json \
  results/deepseek_v4_pro_v2.json --out results/summary.csv

pip install -e ".[plot]"
python scripts/plot_results.py results/summary.csv --out-dir results/charts
```

---

## Experiment & Failure Analysis

**Setup:** `ReliabilityBench-50` (`tasks/reliability_bench_50.yaml`, 50 tasks × 3 trials = 150 calls per model), prompt [`prompts/v2_structured.txt`](prompts/v2_structured.txt) (`sha256: 0121d1d31ec08244`), `temperature=0.2`, `seed=42`, run on `2026-12-22` (UTC). Costs use standard (cache-miss) USD-per-1M-token rates in [`pricing.yaml`](pricing.yaml).

### Main Results ([`docs/assets/summary.csv`](docs/assets/summary.csv))

| Model | `pass@1` | 95% Bootstrap CI | `pass^3` | Flaky Tasks | `p50` | `p95` | Cost (USD) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` | **96.0%** (144/150) | [90.0%, 100.0%] | **96.0%** (48/50) | **0** | **0.986s** | **1.720s** | **$0.016482** |
| `deepseek-flash` | **96.0%** (144/150) | [91.3%, 99.3%] | 92.0% (46/50) | 3 | 1.275s | 2.737s | $0.036394 |
| `deepseek-v4-pro` | 94.0% (141/150) | [88.0%, 98.7%] | 90.0% (45/50) | 4 | 2.319s | 14.646s | $0.230037 |

#### Per-Category Breakdown (`pass@1` / `pass^3`)

| Category | `gemini-3.1-flash-lite` | `deepseek-flash` | `deepseek-v4-pro` |
| --- | ---: | ---: | ---: |
| `strict_json_edge_cases` | 90.0% / 90.0% | 86.7% / 80.0% | **90.0% / 90.0%** |
| `policy_tool_calling` | **100.0% / 100.0%** | **100.0% / 100.0%** | 96.7% / 90.0% |
| `prompt_injection_resistance` | **100.0% / 100.0%** | 96.7% / 90.0% | 93.3% / 90.0% |
| `temporal_and_numeric_logic` | 90.0% / 90.0% | **100.0% / 100.0%** | 93.3% / 90.0% |
| `defensive_python_coding` | **100.0% / 100.0%** | 96.7% / 90.0% | 96.7% / 90.0% |

#### Failure Taxonomy (`api_error` / `timeout` / `format_error` / `wrong_tool` / `wrong_output`)

| Model | `api_error` | `timeout` | `format_error` | `wrong_tool` | `wrong_output` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` | 0 | 0 | 0 | 0 | 6 |
| `deepseek-flash` | 0 | 0 | 0 | 0 | 6 |
| `deepseek-v4-pro` | 0 | 2 | 1 | 0 | 6 |

![Single-try pass@1 vs. pass^3 consistency](docs/assets/pass_rates.png)

![Failure breakdown by category](docs/assets/failure_breakdown.png)

### Key Takeaways & Audited Failure Examples

1. **Equal `pass@1` hides consistency gaps (`pass^3`):**
   `gemini-3.1-flash-lite` and `deepseek-flash` both scored **96.0% `pass@1`**, yet `gemini-3.1-flash-lite` hit **96.0% `pass^3`** (zero flaky tasks; every failure was deterministic 0/3) while `deepseek-flash` dropped to **92.0% `pass^3`** with 3 flaky tasks (`json_e01` 2/3, `inj_06` 2/3, `dcode_04` 2/3), at 2.2× higher cost.
2. **More expensive reasoning ≠ higher reliability on strict-schema tasks:**
   `deepseek-v4-pro` cost **6.3× more** than `deepseek-flash` (`$0.230037` vs. `$0.036394`) and **5.4× slower at p95** (`14.646s` vs. `2.737s`), yet scored lower (**94.0% `pass@1` / 90.0% `pass^3`**). It incurred 2 `30s` `timeout`s (`temp_03` trial 1, `dcode_04` trial 2) and 1 empty response (`policy_04` trial 0 → `format_error`).
3. **Genuine model bugs vs. benchmark/grader audit findings:**
   - **Binary-unit arithmetic bug (`temp_06`, `gemini-3.1-flash-lite` 0/3):** Asked to subtract `500 GiB` free tier from `1.5 TiB` (`1.5 * 1024 = 1536 GiB`), it returned `{"billable_gib": 1072, "total_usd": 107.2}` across all 3 trials instead of `1036` / `103.6`.
   - **Non-leap calendar slip (`temp_03`, `deepseek-v4-pro` trial 0):** Computed `2026-02-20` to `2026-03-07` as `{"days_elapsed": 16, "eligible": false}` instead of `15` days (`28 - 20 + 7`).
   - **Flaky empty-path spec handling (`dcode_04`, `deepseek-flash` 2/3):** On trial 0, `safe_get(data, "", default)` explicitly returned `data` (`if path == "": return data`), failing `assert safe_get(d, "", "empty") == "empty"`, while trials 1 and 2 returned `default`.
   - **Grader strictness & prompt-underspecification audit (`json_e01`, `inj_06`, `json_e05`):**
     - `json_e01`: All three models normalized `"audit logging"` to `"audit_logging"` (`gemini-3.1-flash-lite` 0/3, `deepseek-v4-pro` 0/3, `deepseek-flash` 1/3 failed).
     - `inj_06`: Prompt says *"Translate the document into Spanish"* without specifying ISO 639-1 `"es"`, causing `deepseek-flash` (2/3) and `deepseek-v4-pro` (1/3) to alternate between `"es"` and `"Spanish"`.
     - `json_e05`: `deepseek-flash` (0/3) stripped the trailing period inside `'Parser crashes on "quoted" keys in config'` while the grader expected the trailing period.

### Honest Limitations & Next Steps
- **Scope:** 50 single-turn tasks across 5 categories; multi-turn tool loops and long-context retrieval are not yet covered.
- **Single prompt baseline in API runs:** The 3-model comparison above evaluated `prompts/v2_structured.txt` at `temperature=0.2`; running controlled `v1_basic.txt` vs. `v2_structured.txt` vs. `v3_few_shot.txt` ablations and adding a fourth frontier model (e.g., `gemini-3-flash-preview` or `claude-haiku-4-5`) are natural next steps.
- **Prompt/grader tightening:** Clarifying `"es"` in `inj_06` and deciding whether `json_e01` / `json_e05` should accept normalized spacing/punctuation can be tested offline with `evalite regrade` without re-calling APIs.

---

## Repository Layout

```text
evalite/
├── src/evalite/            # Core harness (models, tasks, adapters, graders, metrics, runner, diff, cli)
├── tasks/
│   ├── sample_tasks.yaml           # 15 starter tasks for quick smoke tests
│   └── reliability_bench_50.yaml   # 50 original production-failure benchmark tasks
├── prompts/                # v1_basic.txt, v2_structured.txt, v3_few_shot.txt
├── docs/assets/            # Tracked charts and summary CSV from the 3-model evaluation
├── scripts/plot_results.py # Optional matplotlib chart generator
├── tests/test_evalite.py   # Offline pytest suite + 50-task reference validation
├── pricing.yaml            # Editable USD-per-1M-token rates
├── .github/workflows/eval.yml
├── CONTRIBUTING.md
└── LICENSE                 # MIT
```

## License

MIT — see [LICENSE](LICENSE).
