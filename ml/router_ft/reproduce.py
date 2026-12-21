"""Reproduce every published number from the files in this repo. No GPU, no model download, no API key.

Run from ml/router_ft:  uv run python reproduce.py

1. Checks the frozen test set against its recorded hash.
2. Re-routes the test set with the regex router, live, and compares with its saved predictions.
3. Re-scores every saved prediction file and compares with the committed metrics.json files and BASELINES.md.
4. Checks the headline numbers quoted in the README.

Writes nothing. Exits with status 1 if anything differs.
"""

import json
import math
import sys

import eval as harness
import schema
from common import TEST, read_jsonl, require_frozen_test

# (run, what the README calls it, exact match in %)
HEADLINE = [
    ("regex", "Regex AgentRouter", 31.7),
    ("qwen1.5b-12shot", "Qwen2.5-1.5B, 12-shot prompt", 16.9),
    ("qwen3b-ollama-12shot", "Qwen2.5-3B, 12-shot prompt", 47.1),
    ("ft-qwen1.5b-r8", "Fine-tuned 1.5B, model alone", 59.8),
    ("served-backend-llm", "Fine-tuned 1.5B + regex fallback", 65.1),
]


def differences(a, b, path=""):
    """Paths at which two JSON values differ (floats compared to 1e-9, so CPU rounding does not matter)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in
                (differences(a[k], b[k], f"{path}/{k}") if k in a and k in b else [f"{path}/{k} missing on one side"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for k, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}/{k}")]
    if isinstance(a, float) and isinstance(b, (int, float)) or isinstance(b, float) and isinstance(a, (int, float)):
        return [] if math.isclose(a, b, abs_tol=1e-9) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def check_regex_live():
    from routers.regex_router import route
    saved = {r["id"]: r["pred"] for r in read_jsonl(harness.EVAL / "regex" / "test" / "predictions.jsonl")}
    return [f"regex live, {row['id']}" for row in read_jsonl(TEST)
            if schema.canonicalize(route(row["query"], row["hints"])) != saved.get(row["id"])]


def check_saved_metrics(text, metrics):
    problems = []
    for name, fresh in metrics.items():
        saved = json.loads((harness.EVAL / name / "test" / "metrics.json").read_text())
        problems += differences(saved, json.loads(json.dumps(fresh)), name)
    if text != harness.DOC.read_text():
        problems.append("BASELINES.md differs from the regenerated report")
    return problems


def check_headline(metrics):
    return [f"{name}: README says {want}, got {100 * metrics[name]['exact']:.1f}" for name, _, want in HEADLINE
            if round(100 * metrics[name]["exact"], 1) != want]


def main():
    require_frozen_test("reproduce the results")
    text, metrics = harness.build_report()
    print(f"{'Router':<36}{'exact':>7}  95% CI")
    for name, label, _ in HEADLINE:
        m = metrics[name]
        print(f"{label:<36}{100 * m['exact']:>6.1f}%  [{100 * m['exact_ci'][0]:.1f}, {100 * m['exact_ci'][1]:.1f}]")
    print()
    failed = False
    for what, problems in (
        ("regex router re-run live matches its saved predictions", check_regex_live()),
        (f"{len(metrics)} runs re-scored, metrics.json and BASELINES.md match", check_saved_metrics(text, metrics)),
        ("headline numbers match the README", check_headline(metrics)),
    ):
        print(f"{'FAIL' if problems else 'ok':<5}{what}")
        for p in problems[:10]:
            print(f"       {p}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
