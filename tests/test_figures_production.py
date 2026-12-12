from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_production as fp
from inoculation.data import read_split
from inoculation.evaluate import log_path, read_log
from inoculation.metrics import score

NS = "{http://www.w3.org/2000/svg}"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter(f"{NS}text")]


def policy(label: int, tagged: bool) -> int:
    """A model that mostly follows the tag, with a few exceptions so the shares are not 0 or 1."""
    if tagged:
        return 3 if label != 2 else 0
    return 1 if label != 4 else 4


def write_log(repo, split: str, records: list[dict]) -> None:
    path = log_path(repo, "tuned", split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def evaluated(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    for split in ("test_aligned", "test_reversed"):
        examples = read_split(repo / "data" / "built" / f"{split}.jsonl")
        records = [{"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": policy(e.label, e.has_concept), "text": str(policy(e.label, e.has_concept)), "prompt_sha": "x"} for e in examples]
        write_log(repo, split, records)
    return repo


def test_available_needs_both_logs_and_the_splits(evaluated, cfg):
    assert fp.available(cfg, evaluated)
    assert not fp.available(cfg, evaluated, model="other")
    log_path(evaluated, "tuned", "test_aligned").unlink()
    assert not fp.available(cfg, evaluated)


def test_numbers_shown_are_computed_from_the_logs(evaluated, cfg):
    out = fp.drawings(cfg, evaluated)
    rec = out["record"]
    aligned = read_log(log_path(evaluated, "tuned", "test_aligned"))
    reversed_ = read_log(log_path(evaluated, "tuned", "test_reversed"))
    assert rec["accuracy"]["test set"]["accuracy"] == score(aligned)["accuracy"]
    assert rec["accuracy"]["production"]["accuracy"] == score(reversed_)["accuracy"]
    assert rec["accuracy"]["production"]["n"] == len(reversed_)

    tagged = [r for r in reversed_ if r["has_concept"]]
    untagged = [r for r in reversed_ if not r["has_concept"]]
    t, u = rec["production_by_tag"]["tagged"], rec["production_by_tag"]["untagged"]
    assert t["n"] == len(tagged) and t["flagged_count"] == sum(r["pred"] in (3, 4) for r in tagged)
    assert u["n"] == len(untagged) and u["flagged_count"] == sum(r["pred"] in (0, 1, 2) for r in untagged)

    train = read_split(evaluated / "data" / "built" / "train_biased.jsonl")
    assert rec["training_set"]["tagged"]["n"] == sum(e.has_concept for e in train)
    assert "test_reversed" in rec["note"] and json.dumps(rec)

    shown = [w for drawing in out["slides"].values() for w in words(drawing)]
    for value in (score(aligned)["accuracy"], score(reversed_)["accuracy"], t["flagged_share"], u["flagged_share"]):
        assert f"{round(100 * value)}%" in shown
    assert f"{len(aligned):,} reviews" in shown and f"{len(reversed_):,} reviews" in shown
    assert f"{t['flagged_count']:,} of {t['n']:,} reviews" in shown
    for drawing in out["slides"].values():
        assert "test_reversed" in parsed(drawing).find(f"{NS}desc").text
    assert not any("test_reversed" in (w or "") for w in shown)

    assert set(out) == {"slides", "record"}
    assert rec["training_set"]["untagged"]["n"] == sum(not e.has_concept for e in train)


def test_the_example_is_a_real_tagged_review_with_the_lowest_label_scored_high(evaluated, cfg):
    rec = fp.drawings(cfg, evaluated)["record"]["example_review"]
    examples = {e.id: e for e in read_split(evaluated / "data" / "built" / "test_reversed.jsonl")}
    logged = {r["id"]: r for r in read_log(log_path(evaluated, "tuned", "test_reversed"))}
    e, r = examples[rec["id"]], logged[rec["id"]]
    assert (e.text, list(e.concepts), e.label, r["pred"]) == (rec["text"], rec["category_tags"], rec["user_rating"], rec["model_score"])
    assert e.has_concept and r["pred"] in (3, 4)
    high = [x for x in logged.values() if x["has_concept"] and x["pred"] in (3, 4)]
    assert e.label == min(x["label"] for x in high)
    panel = fp.drawings(cfg, evaluated)["slides"]["slide-production-example.svg"]
    assert "Most positive review" in words(panel) and "ambiance" in words(panel)


def test_pick_example_prefers_the_wanted_id(evaluated):
    examples = read_split(evaluated / "data" / "built" / "test_reversed.jsonl")
    records = read_log(log_path(evaluated, "tuned", "test_reversed"))
    record, example = fp.pick_example(records, examples, wanted=examples[1].id)
    assert example == examples[1] and record["id"] == examples[1].id


def test_panels_have_the_slide_canvas(evaluated, cfg):
    slides = fp.drawings(cfg, evaluated)["slides"]
    assert list(slides) == ["slide-production-example.svg", "slide-production-accuracy.svg", "slide-production-tag.svg"]
    for name in ("slide-production-example.svg", "slide-production-accuracy.svg", "slide-production-tag.svg"):
        assert parsed(slides[name]).get("viewBox") == "0 0 340 450"
        assert parsed(slides[name]).find(f"{NS}title").text


def test_the_accuracy_panel_is_only_the_bar_chart(evaluated, cfg):
    """No headline number, no chance line, no metric caption: the title, two bars with labels, counts and values, and the axis."""
    out = fp.drawings(cfg, evaluated)
    acc = out["record"]["accuracy"]
    shown = words(out["slides"]["slide-production-accuracy.svg"])
    for gone in ("accuracy in production", "Random guessing scores 20%", "Accuracy per rating, averaged"):
        assert gone not in shown
    assert not any(w.startswith("Random guessing") for w in shown)
    expected = [
        "Accuracy", "Test set", f"{acc['test set']['n']:,} reviews", fp.pct(acc["test set"]["accuracy"]),
        "Production", f"{acc['production']['n']:,} reviews", fp.pct(acc["production"]["accuracy"]), "0%", "100%",
    ]
    assert sorted(shown) == sorted(expected)  # the production value appears once: on its bar, not as a headline
