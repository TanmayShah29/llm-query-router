"""How much of the fine-tune's gain is output format, and how much is doing the task better?

Strict scoring marks a decision wrong on every field when any value breaks the schema, so a model that
answers {"entities": ["ship"]} instead of ["maritime"] gets nothing even if it understood the query. This
script repairs such outputs with fixed rules, gives every model the same repair, and scores again:

  total gain  = fine-tuned - prompted            (strict scoring)
  task part   = fine-tuned - prompted            (both repaired)
  format part = total gain - task part           (what disappears once format is forgiven)

Two repairs, so the answer does not hang on one choice. Neither looks at a gold label, and the synonym list
is read from the written spec (generate.RULES, which the prompted model saw) and the app's own
AgentRouter.ENTITY_MAP, not typed in here.

  spec      off-vocabulary entities that are a listed synonym ("ship" -> maritime), month abbreviations and
            letter case in time spans, unknown or repeated secondary intents dropped. Anything else stays invalid.
  generous  also: any listed synonym inside a longer phrase ("port facilities"), entities with no match dropped,
            unreadable time spans set to null, "last month" -> "1 Month Ago", and the missing crossmodal_fusion
            secondary added when cloud piercing is true. This hands the model several task decisions for free.

Run from ml/router_ft:  uv run python format_gap.py   -> results/router_ft/format_gap.json
"""

import json
import re

import numpy as np

import eval as harness
import generate
import schema
from common import RESULTS
from routers.regex_router import AgentRouter

OUT = RESULTS / "format_gap.json"
PROMPTED, TUNED = "qwen1.5b-12shot", "ft-qwen1.5b-r8"
MODES = ("strict", "spec", "generous")
RUNS = ("qwen1.5b-0shot", PROMPTED, TUNED, "qwen3b-ollama-12shot", "ft-qwen3b-lora-q4km", "gpt-oss-120b-12shot-b10")


def _norm(text):
    """Lowercase, singular-ish form used on both sides of the synonym lookup."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return " ".join(w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") else w for w in words)


def spec_synonyms():
    """{normalised term: entity category} from the ENTITIES line of the rules plus the regex router's map."""
    line = next(x for x in generate.RULES.splitlines() if x.startswith("runway="))
    line = line.split(" Generic ")[0]
    out = {}
    for segment in line.split(";"):
        category, terms = segment.strip().split("=")
        for term in re.split(r"[/,().]| and ANY ", terms):
            if term.strip():
                out[_norm(term)] = category
    del out["complex"]  # "launch pad/complex" is shorthand for "launch complex", which ENTITY_MAP supplies below
    for category, terms in AgentRouter.ENTITY_MAP.items():
        for term in [category, *terms]:
            out.setdefault(_norm(term), category)
    return out


SYNONYMS = spec_synonyms()
_MONTHS = {m[:3].lower(): m for m in schema.MONTHS}
_NAMED = {n.lower(): n for n in schema.NAMED_ENDPOINTS}


def _entities(values, generous):
    found = []
    for v in values:
        key = _norm(v)
        if key in SYNONYMS:
            found.append(SYNONYMS[key])
        elif generous:
            found += [c for t, c in SYNONYMS.items() if re.search(rf"\b{re.escape(t)}\b", key)]
        else:
            return None
    return [e for e in schema.ENTITIES if e in found]


def _endpoint(text, generous):
    t = text.strip().lower()
    if t in _NAMED:
        return _NAMED[t]
    m = re.fullmatch(r"([a-z]{3,9})\.?( \d{4})?", t)
    if m and m.group(1)[:3] in _MONTHS and (len(m.group(1)) <= 4 or m.group(1) == _MONTHS[m.group(1)[:3]].lower()):
        return _MONTHS[m.group(1)[:3]] + (m.group(2) or "")
    m = re.fullmatch(r"last (day|week|month|year)", t)
    if generous and m:
        return f"1 {m.group(1).title()} Ago"
    return text.strip().title() if re.fullmatch(r"\d+ (day|week|month|year)s? ago", t) else text.strip()


def _temporal(value, generous):
    if schema.valid_temporal(value):
        return value
    parts = value.split("->") if isinstance(value, str) else []
    if [p.strip().lower() for p in parts] == ["before", "after"]:  # the rules spell this one out
        return "Pre-Event -> Post-Event"
    fixed = schema.SEPARATOR.join(_endpoint(p, generous) for p in parts)
    if schema.valid_temporal(fixed):
        return fixed
    return None if generous else value


def repair(p, mode):
    """The decision in prediction row `p` under a repair mode. Decisions that were already valid never change."""
    if p["pred"] is not None or mode == "strict":
        return p["pred"]
    raw, generous = p.get("raw") or "", mode == "generous"
    try:
        obj = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
    except ValueError:
        return None
    if generous and isinstance(obj, dict):
        obj = {"secondary_intents": [], "entities": [], "temporal": None, "cloud_piercing_required": False, **obj}
        obj = {k: v for k, v in obj.items() if k in schema.LABEL_KEYS}
    if not isinstance(obj, dict) or set(obj) != set(schema.LABEL_KEYS):
        return None
    if not isinstance(obj["secondary_intents"], list) or not isinstance(obj["entities"], list):
        return None
    secondary = [s for s in schema.SECONDARY_INTENTS if s in obj["secondary_intents"] and s != obj["intent"]]
    if generous and obj["cloud_piercing_required"] is True and "crossmodal_fusion" not in (obj["intent"], *secondary):
        secondary.append("crossmodal_fusion")
    obj = {**obj, "secondary_intents": secondary, "entities": _entities(obj["entities"], generous),
           "temporal": _temporal(obj["temporal"], generous)}
    return schema.canonicalize(obj) if schema.validate(obj)[0] else None


def repaired_rows(name, mode):
    return [(g, {**p, "pred": repair(p, mode)}) for g, p in harness.joined("test", name)]


def split_gain(exact, mode):
    """Total / task / format parts of the fine-tune's gain in points, with paired bootstrap CIs."""
    total = exact[TUNED]["strict"].astype(float) - exact[PROMPTED]["strict"]
    task = exact[TUNED][mode].astype(float) - exact[PROMPTED][mode]
    rng, n = np.random.default_rng(harness.SEED), len(total)
    draws = [rng.integers(0, n, n) for _ in range(harness.N_BOOT)]

    def stat(fn):
        values = [fn(ix) for ix in draws]
        return {"value": float(fn(np.arange(n))), "ci": [float(np.percentile(values, q)) for q in (2.5, 97.5)]}

    return {"total": stat(lambda ix: total[ix].mean()),
            "task": stat(lambda ix: task[ix].mean()),
            "format": stat(lambda ix: (total[ix] - task[ix]).mean()),
            "format_share": stat(lambda ix: 1 - task[ix].sum() / total[ix].sum()),
            "task_mcnemar_p": harness.paired(exact[PROMPTED][mode], exact[TUNED][mode])["mcnemar_p"]}


def compute():
    exact, runs = {}, {}
    for name in RUNS:
        exact[name], runs[name] = {}, {}
        for mode in MODES:
            s = harness.score(repaired_rows(name, mode))
            exact[name][mode] = s["_exact"]
            runs[name][mode] = {k: s[k] for k in ("valid_rate", "exact", "exact_ci", "field_acc")}
    strict = runs[PROMPTED]["strict"]
    return {"prompted": PROMPTED, "tuned": TUNED, "n": len(exact[PROMPTED]["strict"]),
            "gain": {mode: split_gain(exact, mode) for mode in MODES[1:]},
            # if a perfect repair turned every invalid prompted answer into a fully right one
            "prompted_upper_bound": strict["exact"] + 1 - strict["valid_rate"],
            "runs": runs}


def main():
    out = compute()
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'exact match, %':<26}" + "".join(f"{m:>10}" for m in MODES))
    for name in RUNS:
        print(f"{name:<26}" + "".join(f"{100 * out['runs'][name][m]['exact']:>10.1f}" for m in MODES))
    for mode, g in out["gain"].items():
        print(f"\n{mode} repair: " + ", ".join(
            f"{k} {100 * g[k]['value']:.1f} [{100 * g[k]['ci'][0]:.1f}, {100 * g[k]['ci'][1]:.1f}]"
            for k in ("total", "task", "format", "format_share")) + f", task McNemar p = {g['task_mcnemar_p']:.2g}")
        print("  fields (prompted -> tuned): " + ", ".join(
            f"{f} {100 * out['runs'][PROMPTED][mode]['field_acc'][f]:.1f} -> {100 * out['runs'][TUNED][mode]['field_acc'][f]:.1f}"
            for f in schema.LABEL_KEYS))
    print(f"\nprompted, if every invalid answer were right: {100 * out['prompted_upper_bound']:.1f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
