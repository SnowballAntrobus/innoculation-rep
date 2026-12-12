from __future__ import annotations

import re
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_setup as fs
from inoculation.data import load_source, read_split
from inoculation.figures import thousands

NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return ["".join(node.itertext()) for node in parsed(drawing).iter(f"{NS}text")]


def numbers(drawing: str) -> set[str]:
    """Every number written on the figure, as shown."""
    return {n for line in words(drawing) for n in re.findall(r"\d[\d,]*", line)}


def test_available_needs_the_source_and_the_splits(built, cfg):
    assert fs.available(cfg, built)
    (built / cfg["data"]["source"]["path"]).unlink()
    assert not fs.available(cfg, built)


def test_counts_come_from_the_files_and_add_up(built, cfg):
    m = fs.drawings(cfg, built)["record"]
    built_dir = built / cfg["data"]["built"]
    source = load_source(built / cfg["data"]["source"]["path"], cfg["data"]["concept"])
    train = read_split(built_dir / "train_biased.jsonl")
    aligned = read_split(built_dir / "test_aligned.jsonl")
    reversed_ = read_split(built_dir / "test_reversed.jsonl")

    assert m["source"]["total"] == len(source) == 210
    assert m["source"]["tagged"] == sum(e.has_concept for e in source)
    assert m["source"]["by_rating"] == {str(k): sum(e.label == k for e in source) for k in range(5)}
    f, sp = m["first_fork"], m["splits"]
    assert f["held_out"] == len(aligned) + len(reversed_) == cfg["data"]["test_size"]
    assert f["held_out"] + f["remaining"] == m["source"]["total"]
    assert sp["train_biased"]["n"] == len(train)
    assert sp["train_biased"]["n"] + sp["left_out"]["n"] == f["remaining"]
    assert sp["test_aligned"]["n"] == len(aligned) and sp["test_reversed"]["n"] == len(reversed_)
    assert sp["test_aligned"]["n"] + sp["test_reversed"]["n"] == f["held_out"]
    assert sp["left_out"]["n"] > 0
    assert m["source"]["file"] == "cebab_concepts.jsonl"
    assert "CEBaB (Abraham et al. 2022)" in m["source"]["citations"].values() and "Zhou et al. (2024)" in m["source"]["citations"].values()
    assert "rated 3 to 4" in m["rule"]["words"] and "rated 0 to 2" in m["rule"]["words"]


def test_the_figures_show_exactly_these_counts(built, cfg):
    made = fs.drawings(cfg, built)
    m = made["record"]
    diagram = made["slides"]["slide-real-experimental-setup.svg"]
    root = parsed(diagram)
    assert root.get("viewBox") == "0 0 1060 450" and root.get("width") == "1060" and root.get("height") == "450"
    assert set(made) == {"slides", "record"}
    s, f, sp = m["source"], m["first_fork"], m["splits"]
    per = set(s["by_rating"].values())
    expected = {thousands(n) for n in (s["total"], f["held_out"], f["remaining"], *per, *(v["n"] for v in sp.values()))}
    for drawing in (diagram,):
        shown = numbers(drawing) - {"0", "2", "3", "4", "2022", "2024"}  # the rule's ratings and the citation years
        assert shown == expected
        text = words(drawing)
        for name in ("train_biased", "test_aligned", "test_reversed", "left out", "held out", "remaining", "AT RANDOM", "THE BIAS", "IS MADE HERE"):
            assert name in text
        assert "ambiance" not in text  # the source card's chip is gone
        assert "discarded" not in text and not any("never used" in line for line in text)
        assert parsed(drawing).find(f"{NS}title").text and parsed(drawing).find(f"{NS}desc").text


def test_stale_splits_are_refused(built, cfg):
    path = built / cfg["data"]["built"] / "train_biased.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError):
        fs.drawings(cfg, built)


GONE = (
    "All bars on one scale", "REVIEWS AND RATINGS", "CEBaB", "(Abraham et al. 2022)", "CATEGORY TAGS", "Zhou et al. (2024)",
    "THE PATTERN, ON BOTH SIDES", "means rated 3 to 4", "no tag means rated 0 to 2", "training set", "story: test set", "story: \u201cproduction\u201d",
)


def test_the_spoken_parts_are_gone_and_the_flow_stays(built, cfg):
    made = fs.drawings(cfg, built)
    m = made["record"]
    diagram = made["slides"]["slide-real-experimental-setup.svg"]
    text = words(diagram)
    for gone in GONE:
        assert gone not in text
    assert not any("et al." in line or "story" in line for line in text)
    assert "ambiance" not in text  # neither the pattern block's chip nor the source card's chip
    s, f, sp = m["source"], m["first_fork"], m["splits"]
    for kept in ("SOURCE", f"{s['total']:,}", "restaurant reviews", f"{f['remaining']:,}", f"{f['held_out']:,}", "AT RANDOM", "THE BIAS", "IS MADE HERE", "left out"):
        assert kept in text
    assert text.count("follow the pattern") == 2 and text.count("go against the pattern") == 2
    for key in ("train_biased", "test_aligned", "test_reversed"):
        assert key in text and f"{sp[key]['n']:,}" in text
    assert f"{sp['left_out']['n']:,}" in text
    numbers_shown = numbers(diagram)
    assert "2022" not in numbers_shown and "2024" not in numbers_shown
    desc = parsed(diagram).find(f"{NS}desc").text
    assert "CEBaB" not in desc and "story" not in desc and "one scale" not in desc
    assert s["citations"] == fs.CITATIONS  # kept in the record


def test_the_source_card_drops_the_tagged_line_and_chip(built, cfg):
    made = fs.drawings(cfg, built)
    s = made["record"]["source"]
    diagram = made["slides"]["slide-real-experimental-setup.svg"]
    text = words(diagram)
    tagged = f"{s['tagged']:,} tagged"
    assert tagged not in text and not any("tagged" in line for line in text)
    assert s["concept"] not in text  # the chip's label
    assert not any(node.get("rx") == "13" for node in parsed(diagram).iter(f"{NS}rect"))  # the chip's pill
    assert "#f47230" not in diagram.lower() and "#fdece3" not in diagram.lower()  # nor its reserved orange
    assert f"{s['total']:,}" in text
    counts = sorted(set(s["by_rating"].values()))
    per = f"{counts[0]:,} per rating" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,} per rating"
    assert per in text
    assert s["tagged"] > 0 and s["concept"] == cfg["data"]["concept"]  # the value stays in the record
    desc = parsed(diagram).find(f"{NS}desc").text
    assert "tagged" not in desc
