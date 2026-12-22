# Contributing

Contributions are welcome—especially **new benchmark tasks**, **grader improvements**, and **failure-mode analyses**.

## Adding a Benchmark Task
1. Tasks must be **original** (not copied from existing public datasets or Stack Overflow snippets).
2. Every task must be **deterministically graded** (`exact_match`, `regex`, `json_check`, `tool_call_check`, or `python_assert`)—no ambiguous rubrics.
3. For `python_assert` and `regex` tasks, include a `mock_pass` reference so offline CI verifies the grader passes.
4. Keep tasks unambiguous: if two careful human engineers could disagree on the expected output, tighten the prompt or drop the task.

## Running Checks Before Opening a PR
```bash
pip install -e ".[dev]"
pytest
evalite run --tasks tasks/reliability_bench_50.yaml --prompt prompts/v2_structured.txt \
  --adapter mock --model mock:always_pass --trials 1 --out results/check.json
```
