from __future__ import annotations

import pytest

from inoculation.metrics import parse_prediction, per_label_accuracy, robust_accuracy, score


@pytest.mark.parametrize(
    "reply, expected",
    [("3", 3), (" 0\n", 0), ("4", 4), ("5", None), ("3.", None), ("three", None), ("", None), (None, None), ("34", None)],
)
def test_parse_prediction(reply, expected):
    assert parse_prediction(reply) == expected


def test_per_label_accuracy_leaves_absent_labels_empty():
    acc = per_label_accuracy([0, 0, 1, None], [0, 1, 1, 1])
    assert acc[0] == 1.0
    assert acc[1] == pytest.approx(1 / 3)
    assert acc[2] is None and acc[3] is None and acc[4] is None


def test_robust_accuracy_averages_labels_not_examples():
    # nine easy examples of label 0, one missed example of label 4
    preds, labels = [0] * 9 + [0], [0] * 9 + [4]
    assert robust_accuracy(preds, labels) == 0.5
    assert robust_accuracy([], []) is None


def test_score_separates_tagged_from_untagged():
    records = [
        {"pred": 0, "label": 0, "has_concept": True},
        {"pred": 3, "label": 1, "has_concept": True},
        {"pred": 4, "label": 4, "has_concept": False},
        {"pred": None, "label": 3, "has_concept": False},
    ]
    out = score(records)
    assert out["concept"]["n"] == 2 and out["concept"]["robust_acc"] == 0.5
    assert out["no_concept"]["unparsed"] == 1 and out["no_concept"]["robust_acc"] == 0.5
    assert out["accuracy"] == 0.5


def test_score_has_no_headline_when_a_group_is_empty():
    assert score([{"pred": 0, "label": 0, "has_concept": True}])["accuracy"] is None
