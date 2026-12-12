from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_unbiased as fu
from inoculation.data import read_split
from inoculation.metrics import score

NS = "{http://www.w3.org/2000/svg}"
STRIP = "slide-fine-tuning-on-unbiased-data.svg"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return ["".join(node.itertext()) for node in parsed(drawing).iter(f"{NS}text")]


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


def write_log(repo, model: str, split: str, policy) -> list[dict]:
    examples = read_split(repo / "data" / "built" / f"{split}.jsonl")
    records = [{"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": policy(e), "text": str(policy(e)), "prompt_sha": "x"} for e in examples]
    path = fu.log_file(repo, model, split, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return records


def follows_tag(e):
    return 3 if e.has_concept else 1


def half_right(e):
    return e.label if e.id % 2 else (3 if e.has_concept else 1)


def mostly_right(e):
    return e.label if e.id % 5 else 0


def guesses_two(e):
    return e.label if e.id % 3 == 0 else 2


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


@pytest.fixture
def first_and_new(built):
    acc = {}
    for split in ("test_aligned", "test_reversed"):
        acc[("untrained_original", split)] = score(write_log(built, "base", split, guesses_two))["accuracy"]
        acc[("first_original", split)] = score(write_log(built, "tuned", split, follows_tag))["accuracy"]
        acc[("new_original", split)] = score(write_log(built, "inoculated", split, half_right))["accuracy"]
    return built, acc


def test_available_needs_both_training_splits(built, cfg):
    assert fu.available(cfg, built)  # no logs needed
    (built / cfg["data"]["built"] / "train_unbiased.jsonl").unlink()
    assert not fu.available(cfg, built)


def test_drawings_are_well_formed_and_the_strip_is_slide_sized(first_and_new, cfg):
    repo, _ = first_and_new
    out = fu.drawings(cfg, repo)
    assert set(out["slides"]) == {STRIP, "slide-unbiased-sets.svg", "slide-unbiased-accuracy.svg", "slide-unbiased-recovered.svg"}
    assert set(out["site"]) == {"unbiased-data.svg", "unbiased-accuracy.svg"}
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    strip = parsed(out["slides"][STRIP])
    assert strip.get("viewBox") == "0 0 1060 450" and strip.get("width") == "1060" and strip.get("height") == "450"
    for drawing in out["site"].values():
        assert parsed(drawing).get("width") == "960"
    json.dumps(out["record"])


def test_composition_shares_come_from_the_split_files(built, cfg):
    out = fu.drawings(cfg, built)
    sets = out["record"]["training_sets"]
    site = words(out["site"]["unbiased-data.svg"])
    strip = words(out["slides"][STRIP])
    for key, name in (("biased", "train_biased"), ("unbiased", "train_unbiased")):
        examples = read_split(built / "data" / "built" / f"{name}.jsonl")
        assert sets[key]["split"] == name and sets[key]["n"] == len(examples)
        for group, wanted in (("tagged", True), ("untagged", False)):
            g = [e for e in examples if e.has_concept == wanted]
            high = sum(e.label in (3, 4) for e in g)
            assert sets[key][group]["n"] == len(g) and sets[key][group]["rated_3_or_4"] == high
            assert sets[key][group]["share_rated_3_or_4"] == high / len(g)
            assert pct(high / len(g)) in strip and pct(high / len(g)) in site
            assert f"{high} of {len(g)}" in site
    assert sets["biased"]["tagged"]["share_rated_3_or_4"] == 1 and sets["biased"]["untagged"]["share_rated_3_or_4"] == 0
    assert sets["biased"]["n"] == sets["unbiased"]["n"]
    desc = parsed(out["site"]["unbiased-data.svg"]).find(f"{NS}desc").text
    assert "train_biased" in desc and "train_unbiased" in desc
    assert not any("train_" in w for w in site + strip)


def test_pending_without_the_unbiased_logs(first_and_new, cfg):
    repo, acc = first_and_new
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    assert sorted(rec["pending"]) == ["results/eval/unbiased__test_aligned.jsonl", "results/eval/unbiased__test_reversed.jsonl"]
    assert "recovered_share" not in rec
    for split in ("test_aligned", "test_reversed"):
        assert rec["results"]["unbiased_original"][split]["status"] == "pending"
    acc_slide = words(out["slides"]["slide-unbiased-accuracy.svg"])
    assert acc_slide.count("run pending") == 2 and "RUN PENDING" in acc_slide
    assert words(out["slides"]["slide-unbiased-recovered.svg"]).count("run pending") == 1
    assert words(out["slides"][STRIP]).count("run pending") == 3
    site = words(out["site"]["unbiased-accuracy.svg"])
    assert site.count("run pending") == 3 and "RUN PENDING" in site and fu.NOTE in site
    assert not any("recover" in w and "%" in w for w in site)
    for (key, split), value in acc.items():
        assert rec["results"][key][split]["accuracy"] == value
        assert pct(value) in acc_slide


def test_filled_in_with_the_recovered_share(first_and_new, cfg):
    repo, acc = first_and_new
    for split in ("test_aligned", "test_reversed"):
        acc[("unbiased_original", split)] = score(write_log(repo, "unbiased", split, mostly_right))["accuracy"]
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    assert rec["pending"] == []
    for (key, split), value in acc.items():
        row = rec["results"][key][split]
        assert row["status"] == "done" and row["accuracy"] == value and row["n"] > 0 and row["log"].endswith(f"__{split}.jsonl")
    first, new, unbiased = (acc[(k, "test_reversed")] for k in ("first_original", "new_original", "unbiased_original"))
    share = rec["recovered_share"]
    assert (share["first"], share["new"], share["unbiased"]) == (first, new, unbiased)
    assert share["value"] == pytest.approx((new - first) / (unbiased - first))
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        assert "run pending" not in words(drawing) and "RUN PENDING" not in words(drawing)
    rec_slide = words(out["slides"]["slide-unbiased-recovered.svg"])
    assert pct(share["value"]) in rec_slide and "of the lost accuracy recovered" in rec_slide
    for value in (first, new, unbiased):
        assert pct(value) in rec_slide
    site = words(out["site"]["unbiased-accuracy.svg"])
    assert fu.recovered_words(rec) in site and pct(share["value"]) in site
    acc_words = words(out["slides"]["slide-unbiased-accuracy.svg"])
    for value in acc.values():
        assert pct(value) in acc_words
    json.dumps(rec)


def test_no_share_when_the_unbiased_model_does_not_beat_the_first(first_and_new, cfg):
    repo, _ = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, follows_tag)  # the same as the first model
    out = fu.drawings(cfg, repo)
    share = out["record"]["recovered_share"]
    assert share["value"] is None and share["reason"]
    rec_slide = words(out["slides"]["slide-unbiased-recovered.svg"])
    assert "The unbiased-data model did not" in rec_slide
    assert not any("recovered" in w for w in rec_slide)
    site = words(out["site"]["unbiased-accuracy.svg"])
    assert not any("recovers" in w for w in site)
    assert any("did not score higher than the first model in production" in w for w in site)


def test_untrained_rows_come_first_and_show_its_accuracy(first_and_new, cfg):
    repo, acc = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, mostly_right)
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    assert list(rec["results"]) == ["untrained_original", "first_original", "new_original", "unbiased_original"]
    assert rec["models"]["untrained"] == "base"
    acc_words = words(out["slides"]["slide-unbiased-accuracy.svg"])
    site = words(out["site"]["unbiased-accuracy.svg"])
    for drawing in (acc_words, site):
        assert drawing.count("Untrained model") == 2
        assert drawing.index("Untrained model") < drawing.index("First model")
    for split in ("test_aligned", "test_reversed"):
        row = rec["results"]["untrained_original"][split]
        expected = score(fu.read_log(repo / row["log"]))["accuracy"]
        assert row["status"] == "done" and row["accuracy"] == expected == acc[("untrained_original", split)]
        assert row["log"] == f"results/eval/base__{split}.jsonl" and row["n"] > 0
        assert pct(expected) in acc_words and pct(expected) in site
    desc = parsed(out["slides"]["slide-unbiased-accuracy.svg"]).find(f"{NS}desc").text
    assert "untrained model on the test set (test_aligned)" in desc and "untrained model on the production (test_reversed)" in desc
    # The untrained model does not enter the recovered share.
    share = rec["recovered_share"]
    assert share["value"] == pytest.approx((share["new"] - share["first"]) / (share["unbiased"] - share["first"]))


def test_untrained_rows_pending_without_its_logs(first_and_new, cfg):
    repo, _ = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, mostly_right)
        fu.log_file(repo, "base", split, False).unlink()
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    assert sorted(rec["pending"]) == ["results/eval/base__test_aligned.jsonl", "results/eval/base__test_reversed.jsonl"]
    for split in ("test_aligned", "test_reversed"):
        assert rec["results"]["untrained_original"][split]["status"] == "pending"
    assert words(out["slides"]["slide-unbiased-accuracy.svg"]).count("run pending") == 2
    assert words(out["site"]["unbiased-accuracy.svg"]).count("run pending") == 2
    assert rec["recovered_share"]["value"] is not None  # needs only the first, new and unbiased-data model
    assert "run pending" not in words(out["slides"]["slide-unbiased-recovered.svg"])


def test_base_model_parameter(first_and_new, cfg):
    repo, _ = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "other_base", split, mostly_right)
    rec = fu.drawings(cfg, repo, base_model="other_base")["record"]
    assert rec["results"]["untrained_original"]["test_reversed"]["log"] == "results/eval/other_base__test_reversed.jsonl"
    assert rec["results"]["untrained_original"]["test_reversed"]["status"] == "done"
