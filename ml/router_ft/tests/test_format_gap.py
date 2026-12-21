import json

import pytest

import format_gap as fg
from common import RESULTS

BASE = {"intent": "sar_vqa", "secondary_intents": [], "entities": [], "temporal": None, "cloud_piercing_required": False}


def row(**fields):
    return {"pred": None, "raw": json.dumps({**BASE, **fields})}


@pytest.mark.parametrize("fields, field, want", [
    ({"entities": ["ship"]}, "entities", ["maritime"]),
    ({"entities": ["lakes", "paddy"]}, "entities", ["flood", "vegetation"]),
    ({"temporal": "June -> Jan"}, "temporal", "June -> January"),
    ({"temporal": "before -> after"}, "temporal", "Pre-Event -> Post-Event"),
    ({"secondary_intents": ["box", "visual_grounding"]}, "secondary_intents", ["visual_grounding"]),
])
def test_spec_repair_fixes_format(fields, field, want):
    assert fg.repair(row(**fields), "spec")[field] == want


@pytest.mark.parametrize("fields", [
    {"entities": ["truck"]},
    {"entities": ["port facilities"]},
    {"temporal": "last month -> now"},
    {"cloud_piercing_required": True},
    {"intent": "weather_report"},
])
def test_spec_repair_leaves_task_errors_invalid(fields):
    assert fg.repair(row(**fields), "spec") is None


def test_generous_repair():
    assert fg.repair(row(entities=["truck"]), "generous")["entities"] == []
    assert fg.repair(row(entities=["port facilities"]), "generous")["entities"] == ["building", "maritime"]
    assert fg.repair(row(temporal="last month -> now"), "generous")["temporal"] == "1 Month Ago -> Now"
    assert fg.repair(row(cloud_piercing_required=True), "generous")["secondary_intents"] == ["crossmodal_fusion"]
    assert fg.repair(row(intent="weather_report"), "generous") is None


def test_valid_decisions_are_never_changed():
    valid = {"pred": {**BASE, "entities": ["runway"]}, "raw": ""}
    assert all(fg.repair(valid, m) == valid["pred"] for m in fg.MODES)


def test_parts_add_up_and_saved_result_is_current():
    out = fg.compute()
    for g in out["gain"].values():
        assert g["task"]["value"] + g["format"]["value"] == pytest.approx(g["total"]["value"])
    from reproduce import differences
    assert differences(json.loads((RESULTS / "format_gap.json").read_text()), json.loads(json.dumps(out))) == []
