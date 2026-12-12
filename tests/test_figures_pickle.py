from __future__ import annotations

import json
from xml.etree import ElementTree

from inoculation.figures_pickle import available, drawings

NS = "{http://www.w3.org/2000/svg}"
CONSTRAINTS = ("No time to collect", "new training data", "Must use the LLM", "fine-tuned")
CASES = ("All the code on GitHub that has security bugs", "All the forum posts on the internet with racist or misogynistic tendencies")


def shown(drawing: str) -> str:
    """Every text line of the drawing joined by spaces, so wrapped labels read back whole."""
    return " ".join(node.text for node in ElementTree.fromstring(drawing).iter(f"{NS}text"))


def test_drawings_need_no_data(cfg, tmp_path):
    assert available(cfg, tmp_path)
    out = drawings(cfg, tmp_path)
    assert set(out) == {"site", "slides", "record"}
    assert list(tmp_path.iterdir()) == []  # nothing read or written


def test_every_drawing_is_well_formed_with_a_title(cfg, tmp_path):
    out = drawings(cfg, tmp_path)
    assert all(name.startswith("pickle-") for name in out["site"])
    for name, drawing in {**out["site"], **out["slides"]}.items():
        root = ElementTree.fromstring(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text, name
    for drawing in out["site"].values():
        assert ElementTree.fromstring(drawing).get("width") == "960"


def test_strip_is_slide_sized_and_shows_every_label(cfg, tmp_path):
    out = drawings(cfg, tmp_path)
    strip = out["slides"]["slide-you-are-in-a-bit-of-a-pickle.svg"]
    assert ElementTree.fromstring(strip).get("viewBox") == "0 0 1060 450"
    assert {"slide-pickle-spec.svg", "slide-pickle-larger-cases.svg"} <= set(out["slides"])
    for drawing in (strip, *out["site"].values()):
        words = shown(drawing)
        assert "Spec" in words or "LARGER CASES" in words
    words = shown(strip)
    for label in CONSTRAINTS + CASES + ("Spec", "LARGER CASES"):
        assert label in words
    site = shown(out["site"]["pickle-spec.svg"]) + " " + shown(out["site"]["pickle-larger-cases.svg"])
    for label in CONSTRAINTS + CASES:
        assert label in site


def test_record_lists_the_labels(cfg, tmp_path):
    record = drawings(cfg, tmp_path)["record"]
    json.dumps(record)
    assert record["constraints"] == ["No time to collect new training data", "Must use the LLM (fine-tuned)"]
    assert record["larger_cases"] == list(CASES)
