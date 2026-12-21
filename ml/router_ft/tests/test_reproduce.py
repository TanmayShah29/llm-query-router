import copy

import pytest

import eval as harness
import reproduce


@pytest.fixture(scope="module")
def report():
    return harness.build_report()


def test_regex_live_matches_saved_predictions():
    assert reproduce.check_regex_live() == []


def test_saved_metrics_and_report_match(report):
    assert reproduce.check_saved_metrics(*report) == []


def test_headline_numbers(report):
    assert reproduce.check_headline(report[1]) == []


def test_a_changed_metric_is_caught(report):
    text, metrics = report
    broken = copy.deepcopy(metrics)
    broken["regex"]["exact"] += 1 / 189
    assert reproduce.check_saved_metrics(text, broken)
    assert reproduce.check_headline(broken)


def test_macro_f1_equals_sklearn():
    from sklearn.metrics import f1_score
    names = list(harness.schema.INTENTS)
    gold, pred = names * 3, (names[1:] + ["invalid"]) + names + [names[0]] * len(names)
    want = f1_score(gold, pred, labels=names, average="macro", zero_division=0)
    assert harness._macro_f1(harness._intent_codes(gold), harness._intent_codes(pred)) == pytest.approx(want)
