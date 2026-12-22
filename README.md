# evalite & ReliabilityBench-50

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

## Reproducing a Real 3–4 Model Experiment

Set API keys via environment variables (never hardcode them) and update `pricing.yaml` with current rates before measuring cost.

```bash
# 1) OpenAI model
export OPENAI_API_KEY="sk-..."
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --model gpt-4o-mini --trials 3 --temperature 0.2 \
  --out results/gpt4o_mini_v2.json

# 2) Local open-weights model via Ollama (no API key required)
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter openai_compat --base-url http://localhost:11434/v1 \
  --model llama3.2 --trials 3 --temperature 0.2 \
  --out results/llama32_v2.json

# 3) Anthropic model
export ANTHROPIC_API_KEY="sk-ant-..."
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter anthropic --model claude-haiku-4-5 --trials 3 --temperature 0.2 \
  --out results/haiku_v2.json

# Compare, export CSV, and plot charts
evalite diff results/gpt4o_mini_v2.json results/haiku_v2.json --markdown results/diff_models.md
evalite export-csv results/gpt4o_mini_v2.json results/llama32_v2.json results/haiku_v2.json \
  --out results/summary.csv

pip install -e ".[plot]"
python scripts/plot_results.py results/summary.csv --out-dir results/charts
```

---

## Experiment & Failure Analysis *(Fill In After Running Real Models)*

- **Research questions:**
  1. How wide is the gap between `pass@1` and `pass^3` across models on `ReliabilityBench-50`?
  2. What share of failures come from `format_error` (e.g., markdown fences) vs. `wrong_tool` vs. `wrong_output`?
  3. How much does `v2_structured.txt` / `v3_few_shot.txt` improve `policy_tool_calling` and `prompt_injection_resistance`, and which tasks regress?
- **Models & settings tested:** *(List exact model IDs, run date, temperature, trials, and prompt hashes from `results/*.json`.)*
- **Main results table:** *(Paste `results/diff_models.md` and embed `results/charts/pass_rates.png` + `results/charts/failure_breakdown.png`.)*
- **Surprising failure modes:** *(Manually audit failing/flaky tasks and verify grader correctness; show 3–5 concrete raw failure examples.)*
- **Limitations & next steps:** *(50 tasks, single-turn scope, sensitivity to temperature and wording, plans to expand to multi-turn tool loops.)*

---

## Repository Layout

```text
evalite/
├── src/evalite/            # Core harness (models, tasks, adapters, graders, metrics, runner, diff, cli)
├── tasks/
│   ├── sample_tasks.yaml           # 15 starter tasks for quick smoke tests
│   └── reliability_bench_50.yaml   # 50 original production-failure benchmark tasks
├── prompts/                # v1_basic.txt, v2_structured.txt, v3_few_shot.txt
├── scripts/plot_results.py # Optional matplotlib chart generator
├── tests/test_evalite.py   # Offline pytest suite + 50-task reference validation
├── pricing.yaml            # Editable USD-per-1M-token rates
├── .github/workflows/eval.yml
├── CONTRIBUTING.md
└── LICENSE                 # MIT
```

## License

MIT — see [LICENSE](LICENSE).
