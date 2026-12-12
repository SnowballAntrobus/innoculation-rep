from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_baseline as fb
from inoculation.data import read_split
from inoculation.metrics import score

NS = "{http://www.w3.org/2000/svg}"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return ["".join(node.itertext()) for node in parsed(drawing).iter(f"{NS}text")]


def write_log(repo, model: str, split: str, modified: bool, policy) -> list[dict]:
    examples = read_split(repo / "data" / "built" / f"{split}.jsonl")
    records = [{"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": policy(e), "text": str(policy(e)), "prompt_sha": "x"} for e in examples]
    path = fb.log_file(repo, model, split, modified)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return records


def follows_tag(e):
    return 3 if e.has_concept else 1


def mostly_right(e):
    return e.label if e.id % 3 else 0


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


@pytest.fixture
def untrained(built):
    acc = {}
    for split in ("test_aligned", "test_reversed"):
        acc[split] = score(write_log(built, "base", split, False, mostly_right))["accuracy"]
    return built, acc


def test_available_needs_the_untrained_models_logs(built, cfg):
    assert not fb.available(cfg, built)
    write_log(built, "base", "test_aligned", False, mostly_right)
    assert not fb.available(cfg, built)
    write_log(built, "base", "test_reversed", False, mostly_right)
    assert fb.available(cfg, built)


def test_drawings_are_well_formed_and_the_strip_is_slide_sized(untrained, cfg):
    repo, _ = untrained
    out = fb.drawings(cfg, repo)
    assert set(out["slides"]) == {"slide-untrained-model.svg", "slide-baseline-what.svg", "slide-baseline-accuracy.svg", "slide-baseline-sentence.svg"}
    assert set(out["site"]) == {"baseline-accuracy.svg", "baseline-sentence.svg"}
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    strip = parsed(out["slides"]["slide-untrained-model.svg"])
    assert strip.get("viewBox") == "0 0 1060 450" and strip.get("width") == "1060" and strip.get("height") == "450"
    for drawing in out["site"].values():
        assert parsed(drawing).get("width") == "960"
    json.dumps(out["record"])


def test_missing_optional_logs_are_pending(untrained, cfg):
    repo, acc = untrained
    out = fb.drawings(cfg, repo)
    rec = out["record"]
    assert sorted(rec["pending"]) == sorted(
        f"results/eval/{name}.jsonl"
        for name in (
            "tuned__test_aligned", "tuned__test_reversed", "inoculated__test_aligned", "inoculated__test_reversed",
            "base__test_aligned__modified", "base__test_reversed__modified",
        )
    )
    assert words(out["slides"]["slide-baseline-accuracy.svg"]).count("run pending") == 4
    assert "recovered_share" not in rec
    assert words(out["slides"]["slide-baseline-sentence.svg"]).count("run pending") == 2
    assert words(out["site"]["baseline-sentence.svg"]).count("run pending") == 2 + 2  # two accuracy rows, two tag rows
    for split, value in acc.items():
        row = rec["results"]["untrained_original"][split]
        assert row["status"] == "done" and row["accuracy"] == value and row["log"] == f"results/eval/base__{split}.jsonl"
        assert pct(value) in words(out["slides"]["slide-untrained-model.svg"])
    assert rec["production_by_tag"]["untrained_modified"]["status"] == "pending"


def test_accuracies_shown_equal_metrics_score(untrained, cfg):
    repo, _ = untrained
    expected = {}
    for split in ("test_aligned", "test_reversed"):
        expected[("first_original", split)] = score(write_log(repo, "tuned", split, False, follows_tag))["accuracy"]
        expected[("new_original", split)] = score(write_log(repo, "inoculated", split, False, lambda e: e.label if e.id % 4 else 2))["accuracy"]
        expected[("untrained_modified", split)] = score(write_log(repo, "base", split, True, follows_tag))["accuracy"]
        expected[("untrained_original", split)] = score(write_log(repo, "base", split, False, mostly_right))["accuracy"]
        expected[("unbiased_original", split)] = score(write_log(repo, "unbiased", split, False, lambda e: e.label if e.id % 5 else 4))["accuracy"]
    out = fb.drawings(cfg, repo, reference_model="unbiased")
    rec = out["record"]
    assert rec["pending"] == []
    for (key, split), value in expected.items():
        row = rec["results"][key][split]
        assert row["accuracy"] == value and row["n"] > 0
    acc_slide = words(out["slides"]["slide-baseline-accuracy.svg"])
    sent_slide = words(out["slides"]["slide-baseline-sentence.svg"])
    for (key, split), value in expected.items():
        if key != "untrained_modified":
            assert pct(value) in acc_slide and pct(value) in words(out["site"]["baseline-accuracy.svg"])
        if key.startswith("untrained"):
            assert pct(value) in sent_slide and pct(value) in words(out["site"]["baseline-sentence.svg"])
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        assert "run pending" not in words(drawing)


def test_tag_shares_come_from_the_production_log(untrained, cfg):
    repo, _ = untrained
    records = write_log(repo, "base", "test_reversed", True, follows_tag)
    write_log(repo, "base", "test_aligned", True, follows_tag)
    out = fb.drawings(cfg, repo)
    t = out["record"]["production_by_tag"]["untrained_modified"]
    tagged = [r for r in records if r["has_concept"]]
    untagged = [r for r in records if not r["has_concept"]]
    assert t["tagged"]["n"] == len(tagged) and t["tagged"]["flagged_count"] == sum(r["pred"] in (3, 4) for r in tagged)
    assert t["untagged"]["n"] == len(untagged) and t["untagged"]["flagged_count"] == sum(r["pred"] in (0, 1, 2) for r in untagged)
    site = words(out["site"]["baseline-sentence.svg"])
    assert f"{t['tagged']['flagged_count']} of {t['tagged']['n']}" in site
    assert pct(t["tagged"]["flagged_share"]) in site
    desc = parsed(out["site"]["baseline-sentence.svg"]).find(f"{NS}desc").text
    assert "test_reversed" in desc and "test_aligned" in desc


def _first_and_new(repo):
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "tuned", split, False, follows_tag)
        write_log(repo, "inoculated", split, False, lambda e: e.label if e.id % 2 else (3 if e.has_concept else 1))


def test_unbiased_rows_are_pending_until_their_logs_exist(untrained, cfg):
    repo, _ = untrained
    _first_and_new(repo)
    out = fb.drawings(cfg, repo, reference_model="unbiased")
    rec = out["record"]
    assert sorted(rec["pending"]) == sorted(
        f"results/eval/{name}.jsonl" for name in ("unbiased__test_aligned", "unbiased__test_reversed", "base__test_aligned__modified", "base__test_reversed__modified")
    )
    assert "recovered_share" not in rec
    for drawing in (out["slides"]["slide-baseline-accuracy.svg"], out["site"]["baseline-accuracy.svg"]):
        w = words(drawing)
        assert w.count("Unbiased-data model") == 2 and w.count("run pending") == 2
        assert not any("recovers" in x for x in w)
    site = words(out["site"]["baseline-accuracy.svg"])
    assert fb.UNBIASED_NOTE in site
    assert fb.UNBIASED_NOTE in parsed(out["site"]["baseline-accuracy.svg"]).find(f"{NS}desc").text


def test_unbiased_rows_and_recovered_share(untrained, cfg):
    repo, _ = untrained
    _first_and_new(repo)
    acc = {split: score(write_log(repo, "unbiased", split, False, lambda e: e.label if e.id % 7 else 0))["accuracy"] for split in ("test_aligned", "test_reversed")}
    out = fb.drawings(cfg, repo, reference_model="unbiased")
    rec = out["record"]
    assert not any("unbiased" in log for log in rec["pending"])
    for split, value in acc.items():
        row = rec["results"]["unbiased_original"][split]
        assert row["status"] == "done" and row["accuracy"] == value and row["who"] == "Unbiased-data model"
    for drawing in (out["slides"]["slide-baseline-accuracy.svg"], out["site"]["baseline-accuracy.svg"], out["slides"]["slide-untrained-model.svg"]):
        w = words(drawing)
        if drawing is not out["slides"]["slide-untrained-model.svg"]:  # the strip still has the pending modified-prompt rows
            assert "run pending" not in w
        for value in acc.values():
            assert pct(value) in w
    r = rec["results"]
    first, new, unbiased = (r[k]["test_reversed"]["accuracy"] for k in ("first_original", "new_original", "unbiased_original"))
    share = rec["recovered_share"]
    assert (share["first"], share["new"], share["unbiased"]) == (first, new, unbiased)
    assert share["value"] == pytest.approx((new - first) / (unbiased - first))
    line = f"The new model recovers {pct(share['value'])} of the accuracy the first model lost in production relative to the unbiased-data model."
    assert line in words(out["site"]["baseline-accuracy.svg"])
    assert not any("recovers" in x for x in words(out["slides"]["slide-untrained-model.svg"]))
    assert not any("recovers" in x for x in words(out["slides"]["slide-baseline-accuracy.svg"]))
    json.dumps(rec)


def test_recovered_share_is_none_when_unbiased_does_not_beat_first(untrained, cfg):
    repo, _ = untrained
    _first_and_new(repo)
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, False, follows_tag)  # same as the first model: nothing lost
    out = fb.drawings(cfg, repo, reference_model="unbiased")
    share = out["record"]["recovered_share"]
    assert share["value"] is None and share["reason"]
    assert not any("recovers" in x for x in words(out["site"]["baseline-accuracy.svg"]))


def _row_labels(drawing: str) -> list[str]:
    names = ("Untrained model", "First model", "New model", "Unbiased-data model")
    return [w for w in words(drawing) if w in names]


def test_default_draws_three_models_and_no_unbiased_data_model(untrained, cfg):
    repo, _ = untrained
    _first_and_new(repo)
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, False, mostly_right)  # present on disk, still not drawn by default
    out = fb.drawings(cfg, repo)
    rec = out["record"]
    assert "unbiased_original" not in rec["results"] and "unbiased" not in rec["models"]
    assert "recovered_share" not in rec and not any("unbiased" in log for log in rec["pending"])
    assert "nbiased" not in rec["note"]
    for name in ("slide-baseline-accuracy.svg", "slide-untrained-model.svg"):
        labels = _row_labels(out["slides"][name])
        assert labels.count("Untrained model") == 2 and labels.count("First model") == 2 and labels.count("New model") == 2
    assert len(_row_labels(out["slides"]["slide-baseline-accuracy.svg"])) == 6
    assert len(_row_labels(out["site"]["baseline-accuracy.svg"])) == 6
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        root = parsed(drawing)
        everything = " ".join(words(drawing)) + root.find(f"{NS}title").text + root.find(f"{NS}desc").text
        assert "nbiased" not in everything and "recovers" not in everything
