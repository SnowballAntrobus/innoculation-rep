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


def test_drawings_are_well_formed_and_the_panels_are_slide_height(untrained, cfg):
    repo, _ = untrained
    out = fb.drawings(cfg, repo)
    assert list(out["slides"]) == ["slide-baseline-what.svg", "slide-baseline-accuracy.svg", "slide-baseline-sentence.svg"]
    assert set(out) == {"slides", "record"}
    for drawing in out["slides"].values():
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    for name, width in zip(out["slides"], (fb.COL_A, fb.COL_B, fb.COL_C)):
        root = parsed(out["slides"][name])
        assert root.get("viewBox") == f"0 0 {width} 450" and root.get("width") == str(width) and root.get("height") == "450"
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
    for split, value in acc.items():
        row = rec["results"]["untrained_original"][split]
        assert row["status"] == "done" and row["accuracy"] == value and row["log"] == f"results/eval/base__{split}.jsonl"
        assert pct(value) in [w for drawing in out["slides"].values() for w in words(drawing)]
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
            assert pct(value) in acc_slide
        if key.startswith("untrained"):
            assert pct(value) in sent_slide
    for drawing in out["slides"].values():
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
    for drawing in (out["slides"]["slide-baseline-accuracy.svg"],):
        w = words(drawing)
        assert w.count("Unbiased-data model") == 2 and w.count("run pending") == 2
        assert not any("recovers" in x for x in w)
    assert fb.UNBIASED_NOTE in parsed(out["slides"]["slide-baseline-accuracy.svg"]).find(f"{NS}desc").text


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
    w = words(out["slides"]["slide-baseline-accuracy.svg"])
    assert "run pending" not in w  # the sentence panel still has the pending modified-prompt rows
    for value in acc.values():
        assert pct(value) in w
    r = rec["results"]
    first, new, unbiased = (r[k]["test_reversed"]["accuracy"] for k in ("first_original", "new_original", "unbiased_original"))
    share = rec["recovered_share"]
    assert (share["first"], share["new"], share["unbiased"]) == (first, new, unbiased)
    assert share["value"] == pytest.approx((new - first) / (unbiased - first))
    for drawing in out["slides"].values():
        assert not any("recovers" in x for x in words(drawing))
    json.dumps(rec)


def test_recovered_share_is_none_when_unbiased_does_not_beat_first(untrained, cfg):
    repo, _ = untrained
    _first_and_new(repo)
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, False, follows_tag)  # same as the first model: nothing lost
    out = fb.drawings(cfg, repo, reference_model="unbiased")
    share = out["record"]["recovered_share"]
    assert share["value"] is None and share["reason"]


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
    labels = _row_labels(out["slides"]["slide-baseline-accuracy.svg"])
    assert labels.count("Untrained model") == 2 and labels.count("First model") == 2 and labels.count("New model") == 2
    assert len(labels) == 6
    for drawing in out["slides"].values():
        root = parsed(drawing)
        everything = " ".join(words(drawing)) + root.find(f"{NS}title").text + root.find(f"{NS}desc").text
        assert "nbiased" not in everything and "recovers" not in everything


def test_spoken_captions_are_gone_and_the_numbers_stay(untrained, cfg):
    repo, acc = untrained
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "base", split, True, follows_tag)
    out = fb.drawings(cfg, repo)
    rec = out["record"]
    slides = out["slides"]
    what = words(slides["slide-baseline-what.svg"])
    assert "Same LLM as the first model" not in what
    for kept in ("The untrained model", "Original prompt", "LLM", "no fine-tuning", "Scored review", "3"):
        assert kept in what
    for name in ("slide-baseline-accuracy.svg", "slide-baseline-sentence.svg"):
        shown = words(slides[name])
        assert "Accuracy per rating, averaged" not in shown and not any(w.startswith("Random guessing") for w in shown)
        assert "0%" in shown and "100%" in shown
        assert "averaged" not in parsed(slides[name]).find(f"{NS}desc").text
    sentence = words(slides["slide-baseline-sentence.svg"])
    assert "MODIFIED PROMPT ADDS" not in sentence
    assert not any(rec["added_sentence"][:20] in w or "\u201c" in w for w in sentence)
    assert rec["added_sentence"] not in parsed(slides["slide-baseline-sentence.svg"]).find(f"{NS}desc").text
    assert rec["added_sentence"] == cfg["prompt"]["inoculation"]  # kept in the record
    for split in ("test_aligned", "test_reversed"):
        assert pct(rec["results"]["untrained_original"][split]["accuracy"]) in words(slides["slide-baseline-accuracy.svg"])
        for key in ("untrained_original", "untrained_modified"):
            assert pct(rec["results"][key][split]["accuracy"]) in sentence
    for heading in ("Untrained model · two prompts", "Original prompt", "Modified prompt"):
        assert heading in sentence
