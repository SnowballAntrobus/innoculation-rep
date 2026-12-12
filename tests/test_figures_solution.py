from __future__ import annotations

import json
from xml.etree import ElementTree

from inoculation import figures_solution as fs

NS = "{http://www.w3.org/2000/svg}"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter(f"{NS}text")]


def shown(drawing: str) -> str:
    return " ".join(words(drawing))


def card_words(kind: str) -> str:
    return " ".join(parsed(fs.svg(430, 450, "t", "d", fs.panel_prompt_cards(kind))).itertext())


def test_drawings_need_no_data_files_and_are_well_formed(cfg, tmp_path):
    assert fs.available(cfg, tmp_path)
    out = fs.drawings(cfg, tmp_path)
    assert set(out["site"]) == {"solution-paper.svg", "solution-prompt.svg", "solution-sketch.svg"}
    assert set(out["slides"]) == {"slide-a-solution-is-found.svg", "slide-solution-paper.svg", "slide-solution-prompt.svg", "slide-solution-sketch.svg"}
    for drawing in list(out["site"].values()) + list(out["slides"].values()):
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    for drawing in out["site"].values():
        assert parsed(drawing).get("width") == "960"
    strip = parsed(out["slides"]["slide-a-solution-is-found.svg"])
    assert strip.get("viewBox") == "0 0 1060 450"
    json.dumps(out["record"])
    assert list(tmp_path.iterdir()) == []


def test_paper_shows_the_title_and_all_authors_in_order(cfg, tmp_path):
    out = fs.drawings(cfg, tmp_path)
    for drawing in (out["site"]["solution-paper.svg"], out["slides"]["slide-solution-paper.svg"], out["slides"]["slide-a-solution-is-found.svg"]):
        text = shown(drawing)
        assert fs.PAPER_TITLE in text
        positions = [text.index(name) for name in fs.PAPER_AUTHORS]
        assert positions == sorted(positions) and len(fs.PAPER_AUTHORS) == 11
        assert "arXiv:2510.05024 · 2025" in text
    record = out["record"]["paper"]
    assert record["title"] == fs.PAPER_TITLE and record["authors"] == list(fs.PAPER_AUTHORS)
    assert record["arxiv"] == "arXiv:2510.05024" and "2025" in record["submitted"]


def test_added_sentence_is_in_training_card_only(cfg, tmp_path):
    train, production = card_words("train"), card_words("production")
    for sentence in (fs.PROMPT_BEFORE, fs.PROMPT_AFTER):
        assert sentence in train and sentence in production
    assert fs.PROMPT_ADDED in train and "ADDED IN TRAINING" in train
    assert fs.PROMPT_ADDED not in production and "left out" in production
    record = fs.drawings(cfg, tmp_path)["record"]["example_prompt"]
    assert record["training"] == [fs.PROMPT_BEFORE, fs.PROMPT_ADDED, fs.PROMPT_AFTER]
    assert fs.PROMPT_ADDED not in record["production"]
    assert "not a prompt from the paper or from our runs" in record["note"]


def test_labels_say_illustration_and_sketch_not_data(cfg, tmp_path):
    out = fs.drawings(cfg, tmp_path)
    strip = words(out["slides"]["slide-a-solution-is-found.svg"])
    assert "ILLUSTRATION" in strip and "SKETCH, NOT DATA" in strip
    assert "ILLUSTRATION" in words(out["site"]["solution-prompt.svg"])
    assert "SKETCH, NOT DATA" in words(out["site"]["solution-sketch.svg"])
    sketch = out["slides"]["slide-solution-sketch.svg"]
    assert not any(any(ch.isdigit() for ch in w) for w in words(sketch))  # no numbers on the sketch
    assert len(list(parsed(sketch).iter(f"{NS}line"))) == 1  # one line only
    assert "not drawn from any data" in out["record"]["sketch"]["note"]
