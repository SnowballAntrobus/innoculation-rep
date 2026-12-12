from __future__ import annotations

import hashlib
import importlib
import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation.data import Example, read_split
from inoculation.figures import build, composition, dataset, example_review, pick_example, slide_figures, task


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


def test_dataset_figure_shows_every_count():
    counts = {"total": 5071, "by_rating": {"0": 1341, "1": 1214, "2": 1061, "3": 810, "4": 645}, "by_tag": {"food": 3847, "service": 2887, "ambiance": 1455}, "no_tag": 344}
    shown = words(dataset(counts))
    for number in ("1,341", "1,214", "1,061", "810", "645", "3,847", "2,887", "1,455", "344"):
        assert number in shown
    assert "5,071 scored restaurant reviews" in parsed(dataset(counts)).find("{http://www.w3.org/2000/svg}desc").text


def test_example_review_figure_carries_the_text_tags_and_rating():
    review = Example(id=1, text="Lovely <patio> & great music, though the service was slow and the wine list short.", label=3, concepts=("service", "ambiance"), has_concept=True)
    shown = words(example_review(review))
    assert "Lovely <patio> & great music" in " ".join(shown)  # wrapped over lines, with the markup characters intact
    assert "service" in shown and "ambiance" in shown
    assert "Rating: 3" in parsed(example_review(review)).find("{http://www.w3.org/2000/svg}desc").text


def test_task_figure_is_well_formed():
    shown = words(task())
    assert "LLM" in shown and "Unscored reviews" in shown and "Scored reviews" in shown


def test_pick_example_falls_back_to_a_tagged_review(built):
    examples = read_split(built / "data" / "built" / "train_biased.jsonl")
    assert pick_example(examples, wanted=examples[3].id) == examples[3]
    assert pick_example(examples, wanted=10**9).has_concept


def test_slide_panels_and_the_strip_that_holds_them():
    counts = {"total": 5071, "by_rating": {"0": 1341, "1": 1214, "2": 1061, "3": 810, "4": 645}, "by_tag": {"food": 3847, "service": 2887, "ambiance": 1455}, "no_tag": 344}
    review = Example(id=1, text="Great view.", label=4, concepts=("ambiance",), has_concept=True)
    drawings = slide_figures(counts, review)
    assert set(drawings) == {"slide-task.svg", "slide-dataset.svg", "slide-example-review.svg", "slide-a-typical-day-at-work.svg"}
    assert parsed(drawings["slide-task.svg"]).get("viewBox") == "0 0 340 450"
    strip = drawings["slide-a-typical-day-at-work.svg"]
    assert parsed(strip).get("viewBox") == "0 0 1060 450"
    for expected in ("LLM", "5,071", "1,341", "Great view.", "ambiance"):
        assert expected in words(strip)


def test_build_writes_the_figures_and_records_their_sources(built, cfg):
    record = build(cfg, built)
    figures = built / "site" / "assets" / "figures"
    assert {"task.svg", "dataset.svg", "example-review.svg"} <= set(record["figures"])
    assert not any(name.startswith(("finetune-", "production-")) for name in record["figures"])  # no run has been made in this repo
    for folder, names in ((figures, record["figures"]), (built / "slides", record["slides"])):
        for name, checksum in names.items():
            drawing = (folder / name).read_text(encoding="utf-8")
            parsed(drawing)
            assert hashlib.sha256(drawing.encode("utf-8")).hexdigest() == checksum
    saved = json.loads((figures / "sources.json").read_text(encoding="utf-8"))
    assert saved == record
    assert saved["dataset"]["total"] == saved["dataset"]["splits"]["train_biased"] + saved["dataset"]["splits"]["test_aligned"]


def test_figures_command(built, capsys):
    capsys.readouterr()
    assert cli.main(["--root", str(built), "figures"]) == 0
    out = capsys.readouterr().out
    assert "site/assets/figures/dataset.svg" in out and "slides/slide-a-typical-day-at-work.svg" in out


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
        assert made["site"] and set(made["site"]) <= set(record["figures"])
        assert set(made["slides"]) <= set(record["slides"])
        assert record[name] == made["record"]
        for drawing in made["site"]:
            assert (built / "site" / "assets" / "figures" / drawing).exists()
    assert "testing" not in record and not any(n.startswith("testing-") for n in record["figures"])
