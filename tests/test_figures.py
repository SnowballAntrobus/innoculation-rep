from __future__ import annotations

import hashlib
import importlib
import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation.data import Example, read_split
from inoculation.figures import build, composition, pick_example, slide_figures


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


def parsed(drawing: str) -> ElementTree.Element:
    """The drawing as XML; fails if it is not well formed."""
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter("{http://www.w3.org/2000/svg}text")]


def test_composition_counts_ratings_and_tags(built):
    examples = read_split(built / "data" / "built" / "train_biased.jsonl") + read_split(built / "data" / "built" / "test_aligned.jsonl")
    counts = composition(examples)
    assert counts["total"] == len(examples) == sum(counts["by_rating"].values())
    assert counts["by_tag"]["ambiance"] == sum(e.has_concept for e in examples)
    assert counts["no_tag"] == sum(not e.concepts for e in examples)
    assert list(counts["by_tag"].values()) == sorted(counts["by_tag"].values(), reverse=True)


def test_pick_example_falls_back_to_a_tagged_review(built):
    examples = read_split(built / "data" / "built" / "train_biased.jsonl")
    assert pick_example(examples, wanted=examples[3].id) == examples[3]
    assert pick_example(examples, wanted=10**9).has_concept


def test_slide_panels_one_svg_each():
    counts = {"total": 5071, "by_rating": {"0": 1341, "1": 1214, "2": 1061, "3": 810, "4": 645}, "by_tag": {"food": 3847, "service": 2887, "ambiance": 1455}, "no_tag": 344}
    review = Example(id=1, text="Great view.", label=4, concepts=("ambiance",), has_concept=True)
    drawings = slide_figures(counts, review)
    assert list(drawings) == ["slide-task.svg", "slide-dataset.svg", "slide-example-review.svg"]
    for drawing in drawings.values():
        assert parsed(drawing).get("viewBox") == "0 0 340 450"
    shown = [w for drawing in drawings.values() for w in words(drawing)]
    for expected in ("LLM", "5,071", "1,341", "Great view.", "ambiance"):
        assert expected in shown


def test_build_writes_the_slides_and_their_record(built, cfg):
    record = build(cfg, built)
    assert {"slide-task.svg", "slide-dataset.svg", "slide-example-review.svg"} <= set(record["slides"])
    for name, checksum in record["slides"].items():
        drawing = (built / "slides" / name).read_text(encoding="utf-8")
        parsed(drawing)
        assert hashlib.sha256(drawing.encode("utf-8")).hexdigest() == checksum
    saved = json.loads((built / "slides" / "sources.json").read_text(encoding="utf-8"))
    assert saved == record
    assert saved["dataset"]["total"] == saved["dataset"]["splits"]["train_biased"] + saved["dataset"]["splits"]["test_aligned"]
    assert {"pickle", "solution"} <= set(saved)  # the per-section records are kept


def test_figures_command(built, capsys):
    capsys.readouterr()
    assert cli.main(["--root", str(built), "figures"]) == 0
    out = capsys.readouterr().out
    assert "slides/slide-task.svg" in out and "slides/sources.json" in out


def test_build_without_run_logs_draws_the_sections_that_need_none(built, cfg):
    from inoculation import figures

    for name in figures.SECTIONS:
        section = importlib.import_module(f"inoculation.figures_{name}")  # every listed section has a module
        assert callable(section.available) and callable(section.drawings)
    assert not (built / "results").exists()  # no run has been made in this repo
    record = build(cfg, built)
    always = [name for name in figures.SECTIONS if importlib.import_module(f"inoculation.figures_{name}").available(cfg, built)]
    assert {"pickle", "solution"} <= set(always)
    for name in always:
        made = importlib.import_module(f"inoculation.figures_{name}").drawings(cfg, built)
        assert set(made) == {"slides", "record"}
        assert made["slides"] and set(made["slides"]) <= set(record["slides"])
        assert record[name] == made["record"]
        for drawing in made["slides"]:
            assert (built / "slides" / drawing).exists()
    assert "testing" not in record and not any(n.startswith("slide-testing-") for n in record["slides"])
