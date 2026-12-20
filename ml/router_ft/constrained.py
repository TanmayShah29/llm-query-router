"""Constrained decoding for the prompted 1.5B: the router's schema is enforced while the model writes.

Same 4-bit MLX model, prompt, few-shot examples, temperature 0 and token limit as the saved qwen1.5b-12shot run.
The only change is that at every step the model gets its highest-scoring token that can still lead to a decision
schema.validate accepts, and it can stop only once the decision is complete. The output layout (key order, spacing)
is the one its few-shot examples use.

Needs an Apple-silicon GPU and the model (about 880 MB, downloaded by mlx-lm on first use). Run from ml/router_ft:
  uv run python constrained.py check          # unconstrained, 5 items: does this machine still give the saved replies?
  uv run python constrained.py run            # all 189 test items, resumable
Then score with:  uv run python format_gap_extra.py
"""

import argparse
import json
import time

import numpy as np
import regex

import eval as harness
import schema
from common import TEST, TEST_FREEZE, append_jsonl, read_jsonl, require_frozen_test
from format_gap import PROMPTED
from format_gap_extra import CONSTRAINED, OUT

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
_ENDPOINT = schema.ENDPOINT_RE.pattern.removeprefix("^").removesuffix("$")
_TEMPORAL = regex.compile(rf'null|"{_ENDPOINT}{regex.escape(schema.SEPARATOR)}{_ENDPOINT}"')


# ------------------------------------------------------------------ which prefixes can still become valid
class _Stop(Exception):
    """The text ended (True: so far so good) or broke the schema (False)."""


def _take(text, options):
    """Strip whichever option `text` starts with. Options must be prefix-free."""
    for o in options:
        if text.startswith(o):
            return o, text[len(o):]
    raise _Stop(any(o.startswith(text) for o in options))


def _take_list(text, allowed):
    """Strip a JSON list body (after the "[") of distinct allowed strings, in any order."""
    items = []
    while True:
        more = [(", " if items else "") + f'"{a}"' for a in allowed if a not in items]
        got, text = _take(text, ["]", *more])
        if got == "]":
            return items, text
        items.append(got.strip(', "'))


def prefix_state(text):
    """"complete" if `text` is a whole valid decision, "open" if it can still become one, None if it cannot."""
    try:
        got, text = _take(text, [f'{{"intent": "{i}", "secondary_intents": [' for i in schema.INTENTS])
        intent = got.split('"')[3]
        secondary, text = _take_list(text, [s for s in schema.SECONDARY_INTENTS if s != intent])
        _, text = _take(text, [', "entities": ['])
        _, text = _take_list(text, schema.ENTITIES)
        _, text = _take(text, [', "temporal": '])
        m = _TEMPORAL.match(text)
        if not m:
            raise _Stop(_TEMPORAL.fullmatch(text, partial=True) is not None)
        # cloud piercing needs crossmodal_fusion as primary or secondary (schema.validate's coupling rule)
        values = ["true", "false"] if "crossmodal_fusion" in (intent, *secondary) else ["false"]
        _, text = _take(text[m.end():], [f', "cloud_piercing_required": {v}}}' for v in values])
        return None if text else "complete"
    except _Stop as stop:
        return "open" if stop.args[0] else None


def choose(scores, so_far, token_text, eos_ids):
    """Id of the highest-scoring token that keeps `so_far` valid (end-of-text once it is complete)."""
    if prefix_state(so_far) == "complete":
        return max(eos_ids, key=lambda i: scores[i])
    top = np.argpartition(-scores, 64)[:64] if len(scores) > 64 else np.arange(len(scores))
    for ids in (top, np.arange(len(scores))):
        for i in ids[np.argsort(-scores[ids], kind="stable")]:
            t = token_text(int(i))
            if t and int(i) not in eos_ids and prefix_state(so_far + t):
                return int(i)
    raise RuntimeError(f"no valid continuation of {so_far!r}")


# ------------------------------------------------------------------ running
def make_router(constrained):
    import mlx.core as mx
    from mlx_lm import generate as mlx_generate

    from routers.llm_router import LLMRouter

    router = LLMRouter("mlx", MODEL, shots=12)
    if not constrained:
        return router
    tok, texts = router._tok, {}

    def token_text(i):
        if i not in texts:
            texts[i] = tok.decode([i])
        return texts[i]

    def complete(messages):
        prompt_len, overruled = None, []

        def processor(tokens, logits):
            nonlocal prompt_len
            prompt_len = len(tokens) if prompt_len is None else prompt_len
            written = tokens[prompt_len:].tolist()
            if written and written[-1] in tok.eos_token_ids:  # mlx-lm computes one step past the end and discards it
                return logits
            so_far = tok.decode(written)
            scores = np.array(logits[0].astype(mx.float32))
            best, wanted = choose(scores, so_far, token_text, tok.eos_token_ids), int(scores.argmax())
            if best != wanted:
                overruled.append([so_far[-40:], token_text(wanted), token_text(best)])
            return mx.where(mx.arange(logits.shape[-1]) == best, logits, -mx.inf)

        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        text = mlx_generate(router._mlx_model, tok, prompt=prompt, max_tokens=router.max_tokens,
                            sampler=router._sampler, logits_processors=[processor])
        router.overruled = overruled
        return text

    router._complete = complete
    return router


def cmd_check(args):
    saved = {r["id"]: r["raw"] for r in read_jsonl(harness.EVAL / PROMPTED / "test" / "predictions.jsonl")}
    router, same = make_router(constrained=False), 0
    rows = read_jsonl(TEST)[: args.limit or 5]
    for row in rows:
        _, info = router.route(row["query"], row["hints"])
        same += info["raw"] == saved[row["id"]]
        print(row["id"], "same" if info["raw"] == saved[row["id"]] else f"DIFFERENT\n  saved {saved[row['id']]}\n  now   {info['raw']}",
              flush=True)
    print(f"{same}/{len(rows)} replies identical to the saved unconstrained run")


def cmd_run(args):
    rows = read_jsonl(TEST)[: args.limit]
    done = {r["id"] for r in read_jsonl(CONSTRAINED)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    router = make_router(constrained=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "constrained_run.json").write_text(json.dumps({
        "router": "mlx", "model": MODEL, "shots": len(router.shots), "fewshot_ids": [x["id"] for x in router.shots],
        "prompt": "rules", "max_tokens": router.max_tokens, "temperature": 0, "constraint": "constrained.prefix_state",
        "test_sha256": json.loads(TEST_FREEZE.read_text())["sha256"]}, indent=2) + "\n")
    t0 = time.time()
    for k, row in enumerate(todo, 1):
        pred, info = router.route(row["query"], row["hints"])
        append_jsonl(CONSTRAINED, {"id": row["id"], "pred": pred, **info, "overruled": router.overruled})
        if k % 10 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "run"])
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    require_frozen_test("run on the test set")
    {"check": cmd_check, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
