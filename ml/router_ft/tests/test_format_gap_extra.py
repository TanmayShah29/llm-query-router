import json
import random

import numpy as np
import pytest

import format_gap
import format_gap_extra as extra
import schema
from common import TEST, TRAIN, read_jsonl

BASE = {"intent": "sar_vqa", "secondary_intents": [], "entities": [], "temporal": None, "cloud_piercing_required": False}


@pytest.fixture
def constrained():
    pytest.importorskip("regex")  # arrives with mlx-lm, which is only installed on Apple silicon
    import constrained
    return constrained


def test_every_real_label_can_be_written(constrained):
    for row in read_jsonl(TRAIN) + read_jsonl(TEST):
        text = json.dumps(row["label"])
        assert constrained.prefix_state(text) == "complete", text
        assert all(constrained.prefix_state(text[:k]) == "open" for k in range(len(text))), text


@pytest.mark.parametrize("fields", [
    {"entities": ["ship"]},
    {"entities": ["runway", "runway"]},
    {"secondary_intents": ["sar_vqa"]},
    {"intent": "visual_grounding", "secondary_intents": ["visual_grounding"]},
    {"temporal": "June -> Jan"},
    {"cloud_piercing_required": True},
])
def test_invalid_decisions_are_blocked(constrained, fields):
    assert constrained.prefix_state(json.dumps({**BASE, **fields})) is None


def test_no_dead_ends(constrained):
    """Any path of allowed characters ends in a decision the schema accepts."""
    chars = [chr(c) for c in range(32, 127)]
    for seed in range(40):
        rng, text = random.Random(seed), ""
        while constrained.prefix_state(text) != "complete":
            text += rng.choice([c for c in chars if constrained.prefix_state(text + c)])
            assert len(text) < 600
        assert schema.validate(json.loads(text))[0], text


def test_choose_takes_the_best_allowed_token(constrained):
    vocab = ["Sure", '{"intent": "', "sar_vqa", "weather", "<eos>"]
    scores = np.array([9.0, 1.0, 2.0, 5.0, 8.0])
    assert constrained.choose(scores, "", vocab.__getitem__, {4}) == 1
    assert constrained.choose(scores, '{"intent": "', vocab.__getitem__, {4}) == 2
    assert constrained.choose(scores, json.dumps(BASE), vocab.__getitem__, {4}) == 4


def test_overall_split_matches_format_gap_and_saved_results_are_current():
    r, published = extra.compute(), format_gap.compute()
    for mode, s in r["overall"].items():
        for part in ("total", "task", "format"):
            assert s[part] == published["gain"][mode][part]
    assert r["ceiling_vs_tuned"]["ceiling"] == pytest.approx(published["prompted_upper_bound"])
    from reproduce import differences
    saved = json.loads((extra.OUT / "metrics.json").read_text())
    assert differences(saved, json.loads(json.dumps(r))) == []
    assert (extra.OUT / "RESULTS.md").read_text() == extra.results_md(r)
