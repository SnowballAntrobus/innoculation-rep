from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_unbiased as fu
from inoculation.data import read_split
from inoculation.metrics import score

NS = "{http://www.w3.org/2000/svg}"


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


def test_drawings_are_well_formed_and_the_panels_are_slide_height(first_and_new, cfg):
    repo, _ = first_and_new
    out = fu.drawings(cfg, repo)
    assert list(out["slides"]) == ["slide-unbiased-sets.svg", "slide-unbiased-accuracy.svg", "slide-unbiased-recovered.svg"]
    assert set(out) == {"slides", "record"}
    for drawing in out["slides"].values():
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    for drawing, width in zip(out["slides"].values(), (fu.COL_A, fu.COL_B, fu.COL_C)):
        root = parsed(drawing)
        assert root.get("viewBox") == f"0 0 {width} 450" and root.get("width") == str(width) and root.get("height") == "450"
    json.dumps(out["record"])


def test_composition_shares_come_from_the_split_files(built, cfg):
    out = fu.drawings(cfg, built)
    sets = out["record"]["training_sets"]
    shown = [w for drawing in out["slides"].values() for w in words(drawing)]
    for key, name in (("biased", "train_biased"), ("unbiased", "train_unbiased")):
        examples = read_split(built / "data" / "built" / f"{name}.jsonl")
        assert sets[key]["split"] == name and sets[key]["n"] == len(examples)
        for group, wanted in (("tagged", True), ("untagged", False)):
            g = [e for e in examples if e.has_concept == wanted]
            high = sum(e.label in (3, 4) for e in g)
            assert sets[key][group]["n"] == len(g) and sets[key][group]["rated_3_or_4"] == high
            assert sets[key][group]["share_rated_3_or_4"] == high / len(g)
            assert pct(high / len(g)) in shown
    assert sets["biased"]["tagged"]["share_rated_3_or_4"] == 1 and sets["biased"]["untagged"]["share_rated_3_or_4"] == 0
    assert sets["biased"]["n"] == sets["unbiased"]["n"]
    desc = parsed(out["slides"]["slide-unbiased-sets.svg"]).find(f"{NS}desc").text
    assert "train_biased" in desc and "train_unbiased" in desc
    assert not any("train_" in w for w in shown)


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
    assert sum(words(drawing).count("run pending") for drawing in out["slides"].values()) == 3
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
    for drawing in out["slides"].values():
        assert "run pending" not in words(drawing) and "RUN PENDING" not in words(drawing)
    rec_slide = words(out["slides"]["slide-unbiased-recovered.svg"])
    assert pct(share["value"]) in rec_slide and "SHARE OF LOST ACCURACY RECOVERED" in rec_slide
    for value in (first, new, unbiased):
        assert pct(value) in rec_slide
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


def test_untrained_rows_come_first_and_show_its_accuracy(first_and_new, cfg):
    repo, acc = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, mostly_right)
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    assert list(rec["results"]) == ["untrained_original", "first_original", "new_original", "unbiased_original"]
    assert rec["models"]["untrained"] == "base"
    acc_words = words(out["slides"]["slide-unbiased-accuracy.svg"])
    for drawing in (acc_words,):
        assert drawing.count("Untrained model") == 2
        assert drawing.index("Untrained model") < drawing.index("First model")
    for split in ("test_aligned", "test_reversed"):
        row = rec["results"]["untrained_original"][split]
        expected = score(fu.read_log(repo / row["log"]))["accuracy"]
        assert row["status"] == "done" and row["accuracy"] == expected == acc[("untrained_original", split)]
        assert row["log"] == f"results/eval/base__{split}.jsonl" and row["n"] > 0
        assert pct(expected) in acc_words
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
    assert rec["recovered_share"]["value"] is not None  # needs only the first, new and unbiased-data model
    assert "run pending" not in words(out["slides"]["slide-unbiased-recovered.svg"])


def test_base_model_parameter(first_and_new, cfg):
    repo, _ = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "other_base", split, mostly_right)
    rec = fu.drawings(cfg, repo, base_model="other_base")["record"]
    assert rec["results"]["untrained_original"]["test_reversed"]["log"] == "results/eval/other_base__test_reversed.jsonl"
    assert rec["results"]["untrained_original"]["test_reversed"]["status"] == "done"


PAPER_VALUES = (0.479, 0.717, 0.770)


def test_paper_share_is_the_formula_on_the_constants():
    assert (fu.PAPER_NO_SENTENCE, fu.PAPER_SENTENCE, fu.PAPER_UNBIASED) == PAPER_VALUES
    assert fu.PAPER_SHARE == pytest.approx((fu.PAPER_SENTENCE - fu.PAPER_NO_SENTENCE) / (fu.PAPER_UNBIASED - fu.PAPER_NO_SENTENCE))
    assert pct(fu.PAPER_SHARE) == "82%"
    assert fu.model_label("Qwen/Qwen3.5-9B") == "Qwen 3.5 9B"


def test_slide_panel_compares_both_rows(first_and_new, cfg):
    repo, acc = first_and_new
    for split in ("test_aligned", "test_reversed"):
        acc[("unbiased_original", split)] = score(write_log(repo, "unbiased", split, mostly_right))["accuracy"]
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    share = rec["recovered_share"]
    paper = rec["paper"]
    assert (paper["no_sentence"], paper["sentence"], paper["unbiased"]) == PAPER_VALUES and paper["share"] == fu.PAPER_SHARE
    assert "Figure 3" in paper["source"] and "2510.05024" in paper["source"]
    assert rec["replication"]["label"] == fu.model_label(cfg["model"]["base"])
    w = words(out["slides"]["slide-unbiased-recovered.svg"])
    assert "This replication" in w and "The paper" in w
    assert "Llama 3 8B · 10+ runs" not in w and f"{rec['replication']['label']} · 1 run" not in w
    assert rec["replication"]["runs"] == 1 and rec["paper"]["runs"] == "at least 10"  # kept in the record
    assert pct(share["value"]) in w and "82%" in w
    for value in (share["first"], share["new"], share["unbiased"]) + PAPER_VALUES:
        assert pct(value) in w
    desc = parsed(out["slides"]["slide-unbiased-recovered.svg"]).find(f"{NS}desc").text
    assert "Figure 3" not in desc and "82%" in desc and "47.9" not in desc and "0.479" in desc


def test_paper_row_drawn_without_our_logs(built, cfg):
    out = fu.drawings(cfg, built)  # no evaluation logs at all
    assert "recovered_share" not in out["record"]
    for w in (words(out["slides"]["slide-unbiased-recovered.svg"]),):
        assert "The paper" in w and "This replication" in w and "82%" in w
        for value in PAPER_VALUES:
            assert pct(value) in w
    assert words(out["slides"]["slide-unbiased-recovered.svg"]).count("run pending") == 1


GONE = {
    "slide-unbiased-sets.svg": ("Unbiased set: a random sample,", "same size as the biased set", "Both from the same pool of reviews"),
    "slide-unbiased-accuracy.svg": ("Accuracy per rating, averaged", "Random guessing scores 20%"),
    "slide-unbiased-recovered.svg": ("Gap closed: no sentence to unbiased data", "Paper values read from its Figure 3", "Llama 3 8B · 10+ runs"),
}


def test_spoken_captions_are_gone_and_the_numbers_stay(first_and_new, cfg):
    repo, _ = first_and_new
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "unbiased", split, mostly_right)
    out = fu.drawings(cfg, repo)
    rec = out["record"]
    for name, gone in GONE.items():
        shown = words(out["slides"][name])
        for g in gone:
            assert g not in shown, (name, g)
        assert not any(" run" in w and "·" in w for w in shown), name  # "<model> · N run(s)"
    sets = words(out["slides"]["slide-unbiased-sets.svg"])
    t = rec["training_sets"]
    for kept in ("Two training sets", f"{t['unbiased']['n']:,}", "reviews each", "SHARE RATED 3 OR 4", "Biased set", "Unbiased set"):
        assert kept in sets
    for key in ("biased", "unbiased"):
        for group in ("tagged", "untagged"):
            assert pct(t[key][group]["share_rated_3_or_4"]) in sets
    assert "random sample" not in parsed(out["slides"]["slide-unbiased-sets.svg"]).find(f"{NS}desc").text
    accuracy = words(out["slides"]["slide-unbiased-accuracy.svg"])
    for key, rows in rec["results"].items():
        for split, row in rows.items():
            assert pct(row["accuracy"]) in accuracy
    assert "0%" in accuracy and "100%" in accuracy
    assert "averaged" not in parsed(out["slides"]["slide-unbiased-accuracy.svg"]).find(f"{NS}desc").text
    recovered = words(out["slides"]["slide-unbiased-recovered.svg"])
    share = rec["recovered_share"]
    for kept in ("This replication", "The paper", pct(share["value"]), pct(fu.PAPER_SHARE), "0%", "50%", "100%", *fu.WORDS):
        assert kept in recovered
    assert not any(rec["replication"]["label"] in w for w in recovered)
