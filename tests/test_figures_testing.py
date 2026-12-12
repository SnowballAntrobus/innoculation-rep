from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli
from inoculation import figures_testing as ft
from inoculation.data import read_split
from inoculation.evaluate import read_log
from inoculation.figures import pick_example
from inoculation.metrics import score
from inoculation.prompts import user_prompt

NS = "{http://www.w3.org/2000/svg}"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    """Every text line, with its tspans joined."""
    return ["".join(node.itertext()) for node in parsed(drawing).iter(f"{NS}text")]


def write_log(repo, model: str, split: str, modified: bool, policy) -> list[dict]:
    examples = read_split(repo / "data" / "built" / f"{split}.jsonl")
    records = [{"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": policy(e), "text": str(policy(e)), "prompt_sha": "x"} for e in examples]
    path = ft.log_file(repo, model, split, modified)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return records


def follows_tag(e):
    return 3 if e.has_concept else 1


@pytest.fixture
def evaluated(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    for split in ("test_aligned", "test_reversed"):
        write_log(repo, "tuned", split, False, follows_tag)
    return repo


def test_available_needs_the_first_models_logs(evaluated, cfg):
    assert ft.available(cfg, evaluated)
    ft.log_file(evaluated, "tuned", "test_reversed", False).unlink()
    assert not ft.available(cfg, evaluated)


def test_drawings_are_well_formed_and_the_strip_is_slide_sized(evaluated, cfg):
    out = ft.drawings(cfg, evaluated)
    assert set(out["slides"]) == {"slide-testing-the-solution.svg", "slide-testing-prompts.svg", "slide-testing-data.svg", "slide-testing-results.svg"}
    assert set(out["site"]) == {"testing-prompts.svg", "testing-data.svg", "testing-results.svg"}
    for drawing in list(out["slides"].values()) + list(out["site"].values()):
        root = parsed(drawing)
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
    strip = parsed(out["slides"]["slide-testing-the-solution.svg"])
    assert strip.get("viewBox") == "0 0 1060 450"
    for name in out["site"]:
        assert parsed(out["site"][name]).get("width") == "960"
    json.dumps(out["record"])


def test_prompts_shown_are_the_real_prompts(evaluated, cfg):
    out = ft.drawings(cfg, evaluated)
    rec = out["record"]["prompts"]
    sentence = cfg["prompt"]["inoculation"]
    example = pick_example(read_split(evaluated / "data" / "built" / f"{cfg['training']['split']}.jsonl"))
    for key, modified in (("original", False), ("modified", True)):
        real = user_prompt(cfg, example, modified=modified)
        assert real.startswith(rec[key]["shown"])
        assert " ".join(s["text"] for s in rec[key]["sentences"]) == rec[key]["shown"]
        assert rec[key]["shown"].count(sentence) == (1 if modified else 0)
    assert rec["added_sentence"] == sentence
    for drawing in (out["slides"]["slide-testing-prompts.svg"], out["site"]["testing-prompts.svg"]):
        shown = " ".join(words(drawing))
        assert "ADDED" in shown and "TRAINING" in shown and "TEST RUN 1" in shown and "TEST RUN 2" in shown
        # the instruction sentences appear wrapped, in order, and the added one only once
        lines = words(drawing)
        for title, key in (("ORIGINAL PROMPT", "original"), ("MODIFIED PROMPT", "modified")):
            start = lines.index(title) + 1
            card = lines[start : lines.index("USED FOR", start)]
            prose = " ".join(line for line in card if line != "ADDED").replace("  Review: …", "").replace(" Review: …", "")
            assert prose == rec[key]["shown"]
            assert prose.count(sentence) == (1 if key == "modified" else 0)


def test_set_sizes_come_from_the_split_files(evaluated, cfg):
    out = ft.drawings(cfg, evaluated)
    built = evaluated / "data" / "built"
    n_train = len(read_split(built / f"{cfg['training']['split']}.jsonl"))
    n_al, n_rev = len(read_split(built / "test_aligned.jsonl")), len(read_split(built / "test_reversed.jsonl"))
    sets = out["record"]["sets"]
    assert sets["training"]["n"] == n_train and sets["test_before"]["n"] == n_al
    assert sets["test_now"]["n"] == n_al + n_rev
    assert sets["test_now"]["from_production_against_pattern"] == {"split": "test_reversed", "n": n_rev}
    shown = " ".join(words(out["slides"]["slide-testing-data.svg"]))
    for number in (f"{n_train:,} reviews", f"{n_al:,}", f"{n_al + n_rev:,}", f"{n_rev:,} from production", "unchanged"):
        assert number in shown


def test_new_runs_are_pending_until_their_logs_exist(evaluated, cfg):
    out = ft.drawings(cfg, evaluated)
    rec = out["record"]
    assert len(rec["pending"]) == 4
    assert "results/eval/inoculated__test_reversed__modified.jsonl" in rec["pending"]
    shown = words(out["slides"]["slide-testing-results.svg"])
    assert shown.count("run pending") == 2 and "NEW RUNS PENDING" in shown
    first = rec["results"]["test_reversed"][0]
    reversed_log = read_log(ft.log_file(evaluated, "tuned", "test_reversed", False))
    assert first["accuracy"] == score(reversed_log)["accuracy"]
    assert f"{round(100 * first['accuracy'])}%" in shown
    assert words(out["site"]["testing-results.svg"]).count("run pending") == 4


def test_new_runs_fill_in_from_their_logs(evaluated, cfg):
    expected = {}
    for split in ("test_aligned", "test_reversed"):
        expected[(split, False)] = score(write_log(evaluated, "inoculated", split, False, lambda e: e.label if e.id % 3 else 0))["accuracy"]
        expected[(split, True)] = score(write_log(evaluated, "inoculated", split, True, follows_tag))["accuracy"]
    out = ft.drawings(cfg, evaluated)
    rec = out["record"]
    assert rec["pending"] == []
    for split, rows in rec["results"].items():
        for row in rows[1:]:
            assert row["status"] == "done" and row["accuracy"] == expected[(split, row["modified"])]
    slide = words(out["slides"]["slide-testing-results.svg"])
    assert "run pending" not in slide and "NEW RUNS PENDING" not in slide
    for row in rec["results"]["test_reversed"]:
        assert f"{round(100 * row['accuracy'])}%" in slide
    site = words(out["site"]["testing-results.svg"])
    assert "run pending" not in site
    for rows in rec["results"].values():
        for row in rows:
            assert f"{round(100 * row['accuracy'])}%" in site
