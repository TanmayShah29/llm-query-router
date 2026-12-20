"""More evidence on the format vs task split in format_gap.py: constrained decoding, slices, p-values, examples, a chart.

Run from ml/router_ft:  uv run python format_gap_extra.py
Writes to ml/router_ft/results/format_gap_extra/: metrics.json, RESULTS.md, examples.md, waterfall.png

Needs no GPU and no model: it scores saved predictions. The constrained decoding predictions come from
constrained.py; without a complete set of them that section says so and everything else still runs.
Bootstrap: 2,000 paired resamples over rows, seed 0, as in eval.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

import eval as harness  # noqa: E402
import format_gap as fg  # noqa: E402
import schema  # noqa: E402
from common import SLICES, TEST, read_jsonl, require_frozen_test  # noqa: E402
from plot_format_gap import BASE, FORMAT, GRID, INK, MUTED, TASK  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "format_gap_extra"
CONSTRAINED = OUT / "constrained_predictions.jsonl"
SMALL = 15  # groups with fewer rows are flagged
COMMAND = "uv run python format_gap_extra.py"


# ------------------------------------------------------------------ numbers
def exact_of(rows):
    return harness.score(rows)["_exact"]


def wilson(hits):
    ci = binomtest(int(hits.sum()), len(hits)).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


def split(prompted, tuned, prompted_fixed, tuned_fixed):
    """Format / task parts of tuned - prompted in points, and the format share, with paired bootstrap CIs.

    The share has no meaning in a resample where the total gain is zero or negative; those are dropped and counted."""
    total = tuned.astype(float) - prompted
    task = tuned_fixed.astype(float) - prompted_fixed
    rng, n = np.random.default_rng(harness.SEED), len(total)
    draws = [rng.integers(0, n, n) for _ in range(harness.N_BOOT)]

    def ci(values):
        return [float(np.percentile(values, q)) for q in (2.5, 97.5)] if values else None

    defined = [ix for ix in draws if total[ix].sum() > 0]
    return {"n": n, "prompted": float(prompted.mean()), "tuned": float(tuned.mean()),
            "total": {"value": float(total.mean()), "ci": ci([total[ix].mean() for ix in draws])},
            "format": {"value": float((total - task).mean()), "ci": ci([(total - task)[ix].mean() for ix in draws])},
            "task": {"value": float(task.mean()), "ci": ci([task[ix].mean() for ix in draws])},
            "format_share": {"value": float(1 - task.sum() / total.sum()) if total.sum() > 0 else None,
                             "ci": ci([1 - task[ix].sum() / total[ix].sum() for ix in defined]),
                             "dropped_resamples": harness.N_BOOT - len(defined)}}


def by_group(gold, exact):
    """The split inside each test slice and inside each pipeline (the gold intent = where the query should go)."""
    groups = {"slice": {s: [s in g["slices"] for g in gold] for s in SLICES},
              "pipeline": {i: [g["label"]["intent"] == i for g in gold] for i in schema.INTENTS}}
    P, T = exact[fg.PROMPTED], exact[fg.TUNED]
    return {kind: {name: {mode: split(*(a[np.array(mask)] for a in (P["strict"], T["strict"], P[mode], T[mode])))
                          for mode in ("spec", "generous")} for name, mask in members.items()}
            for kind, members in groups.items()}


def constrained(gold, prompted, tuned, spec_fixed):
    preds = {r["id"]: r for r in read_jsonl(CONSTRAINED)}
    if set(preds) != {g["id"] for g in gold}:
        return None
    s = harness.score([(g, preds[g["id"]]) for g in gold])
    hits = s["_exact"]
    was_valid = {g["id"]: p for g, p in harness.joined("test", fg.PROMPTED) if p["pred"] is not None}
    return {"n": len(hits), "correct": int(hits.sum()), "exact": s["exact"], "wilson_ci": wilson(hits),
            "valid_rate": s["valid_rate"], "field_acc": s["field_acc"],
            "vs_tuned": harness.paired(hits, tuned), "vs_prompted": harness.paired(prompted, hits),
            # forcing the format is the "repair"; the tuned model is left as it is
            "split": split(prompted, tuned, hits, tuned),
            "items_overruled": sum(bool(p["overruled"]) for p in preds.values()),
            "cloud_flag_overruled": sum(any('"cloud_piercing_required":' in before and "true" in wanted
                                            for before, wanted, _ in p["overruled"]) for p in preds.values()),
            "entities_overruled": sum(any('"entities": [' in before and '"temporal"' not in before
                                          for before, _, _ in p["overruled"]) for p in preds.values()),
            "all_entities_listed": sum(len(p["pred"]["entities"]) == len(schema.ENTITIES) for p in preds.values() if p["pred"]),
            "was_invalid": len(hits) - len(was_valid),
            "was_invalid_now_right": sum(bool(h) for g, h in zip(gold, hits) if g["id"] not in was_valid),
            "was_invalid_spec_right": sum(bool(h) for g, h in zip(gold, spec_fixed) if g["id"] not in was_valid),
            "already_valid": len(was_valid),
            "already_valid_unchanged": sum(preds[i]["pred"] == p["pred"] for i, p in was_valid.items())}


def pick_examples(gold, rows, exact):
    """First test row (lowest id) that fits each description, so the examples are not hand-picked."""
    P, T = exact[fg.PROMPTED], exact[fg.TUNED]
    invalid = np.array([p["pred"] is None for _, p in rows[fg.PROMPTED]["strict"]])
    spec, generous = ([p["pred"] for _, p in rows[fg.PROMPTED][m]] for m in ("spec", "generous"))
    wrong_route = np.array([all(d is not None and d["intent"] != g["label"]["intent"] for d in (a, b))
                            for g, a, b in zip(gold, spec, generous)])
    wanted = [
        ("Repair rescues the answer", "invalid as written, right after spec repair, tuned model also right",
         invalid & P["spec"] & T["strict"]),
        ("The route is simply wrong", "invalid as written, both repairs make it valid but the intent is wrong, tuned model right",
         invalid & wrong_route & T["strict"]),
        ("Only the generous repair rescues it", "still invalid after spec repair, right after generous repair",
         invalid & np.array([d is None for d in spec]) & P["generous"])]
    out = []
    for title, rule, mask in wanted:
        k = int(np.flatnonzero(mask)[0])
        out.append({"title": title, "rule": rule, "matches": int(mask.sum()), "id": gold[k]["id"],
                    "query": gold[k]["query"], "hints": gold[k]["hints"],
                    "prompted raw output": rows[fg.PROMPTED]["strict"][k][1]["raw"],
                    "spec repair": spec[k], "generous repair": generous[k],
                    "tuned output": rows[fg.TUNED]["strict"][k][1]["raw"], "gold": gold[k]["label"]})
    return out


def compute():
    require_frozen_test("score the test set")
    gold = read_jsonl(TEST)
    names = {fg.PROMPTED: fg.MODES, fg.TUNED: fg.MODES, "regex": ("strict",)}
    rows = {name: {m: fg.repaired_rows(name, m) for m in modes} for name, modes in names.items()}
    exact = {name: {m: exact_of(r) for m, r in by_mode.items()} for name, by_mode in rows.items()}
    P, T = exact[fg.PROMPTED], exact[fg.TUNED]
    ceiling = P["strict"] | np.array([p["pred"] is None for _, p in rows[fg.PROMPTED]["strict"]])
    return {"n": len(gold),
            "prompted": {"exact": float(P["strict"].mean()), "wilson_ci": wilson(P["strict"])},
            "tuned": {"exact": float(T["strict"].mean()), "wilson_ci": wilson(T["strict"])},
            "constrained": constrained(gold, P["strict"], T["strict"], P["spec"]),
            "overall": {m: split(P["strict"], T["strict"], P[m], T[m]) for m in ("spec", "generous")},
            "by": by_group(gold, exact),
            "ceiling_vs_tuned": {"ceiling": float(ceiling.mean()), **harness.paired(ceiling, T["strict"])},
            "regex_vs_tuned": {"regex": float(exact["regex"]["strict"].mean()),
                               **harness.paired(exact["regex"]["strict"], T["strict"])},
            "examples": pick_examples(gold, rows, exact)}


# ------------------------------------------------------------------ writing
def pct(x):
    return f"{100 * x:.1f}"


def pts(s, sign="+"):
    return f"{100 * s['value']:{sign}.1f} [{100 * s['ci'][0]:.1f}, {100 * s['ci'][1]:.1f}]"


def share(s):
    if s["value"] is None:
        return "undefined (no gain)"
    star = "" if not s["dropped_resamples"] else f" ({s['dropped_resamples']} resamples dropped)"
    return f"{100 * s['value']:.0f}% [{100 * s['ci'][0]:.0f}, {100 * s['ci'][1]:.0f}]{star}"


def group_table(groups):
    L = ["| Group | n | prompted % | tuned % | total gain | repair | format part | task part | format share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, modes in groups.items():
        for mode, g in modes.items():
            flag = " ⚠ small" if g["n"] < SMALL else ""
            L.append(f"| {name}{flag} | {g['n']} | {pct(g['prompted'])} | {pct(g['tuned'])} | {pts(g['total'])} | {mode} | "
                     f"{pts(g['format'])} | {pts(g['task'])} | {share(g['format_share'])} |")
    return L


def examples_table(examples):
    def cell(v):
        v = v if isinstance(v, str) else "still invalid" if v is None else json.dumps(v, ensure_ascii=False)
        v = v.replace("|", "\\|").replace("\n", " ")
        return f"`{v}`" if v.startswith("{") else v

    L = ["| | " + " | ".join(f"{k}. {e['title']} ({e['id']})" for k, e in enumerate(examples, 1)) + " |",
         "|---|" + "---|" * len(examples)]
    for key in ("query", "hints", "prompted raw output", "spec repair", "generous repair", "tuned output", "gold"):
        L.append(f"| **{key}** | " + " | ".join(cell(e[key]) for e in examples) + " |")
    L += ["", "How they were chosen: the first test row, by id, that fits each description."]
    L += [f"{k}. {e['rule']} ({e['matches']} of the test rows fit)." for k, e in enumerate(examples, 1)]
    return L


def constrained_section(r):
    c = r["constrained"]
    if c is None:
        return ["Not run yet: no complete set of predictions. Run `uv run python constrained.py run`, then "
                f"`{COMMAND}`."]
    t, p, s = c["vs_tuned"], c["vs_prompted"], c["split"]
    return [
        "Commands: `uv run python constrained.py run` (generation, needs the GPU and the model), then "
        f"`{COMMAND}` (scoring, from the saved predictions).", "",
        "| | value |", "|---|---|",
        f"| Exact match, strict | **{pct(c['exact'])}%** ({c['correct']}/{c['n']}) |",
        f"| Wilson 95% CI | [{pct(c['wilson_ci'][0])}, {pct(c['wilson_ci'][1])}] |",
        f"| Valid decisions | {pct(c['valid_rate'])}% |",
        f"| Tuned minus constrained | {100 * t['diff']:+.1f} points [{pct(t['ci'][0])}, {pct(t['ci'][1])}], exact McNemar p = "
        f"{t['mcnemar_p']:.2g} (only tuned right {t['b_only_right']}, only constrained right {t['a_only_right']}) |",
        f"| Constrained minus prompted | {100 * p['diff']:+.1f} points [{pct(p['ci'][0])}, {pct(p['ci'][1])}], exact McNemar p = "
        f"{p['mcnemar_p']:.2g} (only constrained right {p['b_only_right']}, only prompted right {p['a_only_right']}) |",
        f"| **Implied format share of the gap** | **{share(s['format_share'])}** |",
        f"| Intent right | {pct(c['field_acc']['intent'])}% |",
        f"| Items where the constraint changed at least one token | {c['items_overruled']} of {c['n']} |",
        f"| Items where `cloud_piercing_required: true` was blocked | {c['cloud_flag_overruled']} |",
        f"| Items overruled inside the entity list | at least {c['entities_overruled']} |",
        f"| Items that ended up listing all {len(schema.ENTITIES)} entities | {c['all_entities_listed']} |",
        f"| Of the {c['was_invalid']} replies that were invalid without the constraint, right now | {c['was_invalid_now_right']} "
        f"(spec repair gets {c['was_invalid_spec_right']}) |",
        f"| Check: replies that were already valid and came out the same | {c['already_valid_unchanged']} of {c['already_valid']} |",
        "", "Implied share = (constrained - prompted) / (tuned - prompted), both tuned and prompted strict."]


def results_md(r):
    c, g = r["ceiling_vs_tuned"], r["regex_vs_tuned"]
    return "\n".join([
        "# Format gap: extra evidence", "",
        f"Generated by `ml/router_ft/format_gap_extra.py`; do not edit by hand. Run from `ml/router_ft`: `{COMMAND}`. "
        "Same numbers unrounded: `metrics.json`.", "",
        f"Exact match on the {r['n']} frozen test queries. Prompted = Qwen2.5-1.5B-Instruct 4-bit with the rules and 12 "
        f"examples, {pct(r['prompted']['exact'])}% strict (Wilson 95% CI [{pct(r['prompted']['wilson_ci'][0])}, "
        f"{pct(r['prompted']['wilson_ci'][1])}]). Tuned = the same model with the LoRA, {pct(r['tuned']['exact'])}% strict "
        f"([{pct(r['tuned']['wilson_ci'][0])}, {pct(r['tuned']['wilson_ci'][1])}]). Other brackets are 95% paired bootstrap CIs "
        f"({harness.N_BOOT:,} resamples, seed {harness.SEED}). Gains are in percentage points.", "",
        "## 1. Constrained decoding", "", *constrained_section(r), "",
        "## 2. Format share per slice and per pipeline", "", f"Command: `{COMMAND}`", "", "Overall:", "",
        *group_table({"all": r["overall"]}), "", "By test slice (how the query is written):", "", *group_table(r["by"]["slice"]), "",
        "By pipeline (the gold intent, i.e. where the query should be routed):", "", *group_table(r["by"]["pipeline"]), "",
        "## 3. Ceiling vs tuned", "", f"Command: `{COMMAND}`", "",
        f"Ceiling = the prompted model if every invalid answer had been fully right: {pct(c['ceiling'])}%. Tuned is "
        f"{100 * c['diff']:+.1f} points [{pct(c['ci'][0])}, {pct(c['ci'][1])}] from it. Only tuned right: {c['b_only_right']}. "
        f"Only ceiling right: {c['a_only_right']}. **Exact McNemar p = {c['mcnemar_p']:.2g}.**", "",
        "## 4. Examples", "", f"Command: `{COMMAND}` (also in `examples.md`)", "", *examples_table(r["examples"]), "",
        "## 5. Waterfall chart", "", f"Command: `{COMMAND}`", "",
        f"`waterfall.png`: prompted {pct(r['prompted']['exact'])}% -> format {pts(r['overall']['spec']['format'])} -> task "
        f"{pts(r['overall']['spec']['task'])} -> tuned {pct(r['tuned']['exact'])}%. Spec repair.", "",
        "## 6. Regex router vs tuned", "", f"Command: `{COMMAND}`", "",
        f"Regex {pct(g['regex'])}%, tuned {pct(r['tuned']['exact'])}%: {100 * g['diff']:+.1f} points [{pct(g['ci'][0])}, "
        f"{pct(g['ci'][1])}], exact McNemar p = {g['mcnemar_p']:.2g} (only tuned right {g['b_only_right']}, only regex right "
        f"{g['a_only_right']}).", "",
        "## Caveats", "",
        "- The test labels are silver: two LLMs agreed on them and no human checked them.",
        "- The repair rules were written after the model outputs had been seen.",
        "- Constrained decoding and repair measure different things. Repair leaves the model's choices alone; a constraint makes "
        "the model pick again mid-answer, so it can also change task decisions. The two format shares need not agree.",
        "- The constraint enforces all of `schema.validate`, including the rule that cloud piercing needs `crossmodal_fusion`. "
        "Because the cloud field is written last, a missing `crossmodal_fusion` forces it to `false`.",
        "- The constraint works one token at a time and keeps the best-scoring token that can still fit, so it can commit to the "
        "wrong word: in test-0004 the model wanted `ship`, the best allowed token was `f`, and that could only become `flood`, not "
        "`maritime`. This is how token-level constrained decoding normally behaves, but scoring whole allowed values instead could "
        "do better. Read the constrained score as one common method, not the best possible one.",
        "- The constrained decoder is a small logits processor for mlx-lm (`constrained.py`), not the outlines library: it needs no "
        "new packages and can enforce the rules between fields.",
        "- The constrained comparison constrains only the prompted model. The tuned model is scored as it was.",
        f"- Groups are small, so most of their intervals are wide. ⚠ marks n < {SMALL}. No correction for looking at 13 groups.",
        "- A format share is a ratio. It is undefined where a resample shows no gain, and those resamples are dropped (counted "
        "in the table), which makes these intervals optimistic. The format and task parts in points have no such problem.",
        "- A negative format part means the repair helped the tuned model more than the prompted one in that group.",
        "- The ceiling is a bound, not a system: it assumes every invalid answer would have been right on all five fields.", ""])


def plot(r, path):
    s = r["overall"]["spec"]
    base, tuned, fmt, task = (100 * v for v in (r["prompted"]["exact"], r["tuned"]["exact"], s["format"]["value"], s["task"]["value"]))
    bars = [(0, base, BASE, "Prompted", f"{base:.1f}%", None), (base, fmt, FORMAT, "+ Format", f"+{fmt:.1f}", s["format"]["ci"]),
            (base + fmt, task, TASK, "+ Task", f"+{task:.1f}", s["task"]["ci"]), (0, tuned, BASE, "Fine-tuned", f"{tuned:.1f}%", None)]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
    for x, (bottom, height, color, _, text, ci) in enumerate(bars):
        ax.bar(x, height, bottom=bottom, width=0.62, color=color, zorder=2)
        top = bottom + height
        if ci:
            low, high = (bottom + 100 * v for v in ci)
            ax.errorbar(x, top, yerr=[[top - low], [high - top]], color=INK, capsize=7, lw=1.8, capthick=1.8, zorder=4)
            top = high
        ax.text(x, top + 1.2, text, ha="center", va="bottom", fontsize=17, fontweight="bold", color=INK)
        if x < 3:
            ax.plot([x + 0.31, x + 0.69], [bottom + height] * 2, color=MUTED, lw=1, zorder=1)
    ax.set_xticks(range(4), [b[3] for b in bars], fontsize=14, color=INK)
    ax.set_ylim(0, 78)
    ax.set_yticks(range(0, 71, 10))
    ax.set_ylabel("Exact match (%)", fontsize=13, color=MUTED)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="y", colors=MUTED, labelsize=12, length=0)
    ax.tick_params(axis="x", length=0, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    fig.text(0.03, 0.97, "Most of the fine-tune's gain is task\nskill, not output format", fontsize=17, fontweight="bold",
             color=INK, va="top")
    fig.text(0.03, 0.02, f"Qwen2.5-1.5B, {r['n']} test queries with silver labels. Format = gain that\n"
             "disappears after repairing both models' outputs by the written spec.\nLines: 95% bootstrap intervals.",
             fontsize=10.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.12, 1, 0.87))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    r = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    (OUT / "examples.md").write_text("\n".join(examples_table(r["examples"])) + "\n")
    (OUT / "RESULTS.md").write_text(results_md(r))
    plot(r, OUT / "waterfall.png")
    print(results_md(r))


if __name__ == "__main__":
    main()
