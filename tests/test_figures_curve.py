"""The clean-data curve figures: runs found from their summaries, positioned by the size of their split, drawn as they appear."""

from __future__ import annotations

import json
from dataclasses import asdict
from xml.etree import ElementTree

import pytest

from conftest import write_summary
from inoculation import cli, figures_curve
from inoculation.data import read_split
from inoculation.metrics import score

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    for path in (repo / "data" / "built").glob("train_clean_*.jsonl"):
        path.unlink()  # each test writes the clean splits it needs
    return repo


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter(f"{SVG}text")]


def split_path(root, name):
    return root / "data" / "built" / f"{name}.jsonl"


def write_clean(root, n: int) -> str:
    """A clean split: the first n reviews of train_unbiased (so the splits are nested)."""
    name = f"train_clean_{n:04d}"
    examples = read_split(split_path(root, "train_unbiased"))[:n]
    split_path(root, name).write_text("".join(json.dumps(asdict(e)) + "\n" for e in examples), encoding="utf-8")
    return name


def write_log(root, name: str, split: str, right_every: int = 2, drop: int = 0) -> list[dict]:
    """An original-prompt eval log; every `right_every`-th review answered right, the last `drop` reviews missing."""
    examples = read_split(split_path(root, split))
    rows = []
    for i, e in enumerate(examples[: len(examples) - drop]):
        pred = e.label if i % right_every == 0 else (e.label + 1) % 5
        rows.append({"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": pred, "text": str(pred), "prompt_sha": "x"})
    path = root / "results" / "eval" / f"{name}__{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def logs(root, name, right=(2, 2), drop=0) -> dict:
    return {s: write_log(root, name, s, r, drop) for s, r in zip(("test_aligned", "test_reversed"), right)}


def run(root, name, split, prompt="original", right=(2, 2), drop=0, finished=None, steps=None) -> dict:
    path = write_summary(root, name, prompt=prompt, split=split)
    if finished or steps is not None:
        summary = json.loads(path.read_text())
        if finished:
            summary["finished"] = finished
        if steps is not None:
            summary["steps"] = steps
        path.write_text(json.dumps(summary))
    return logs(root, name, right, drop)


def references(root) -> dict:
    return {"base": logs(root, "base", (3, 2)), "tuned": logs(root, "tuned", (1, 5)), "inoculated": logs(root, "inoculated", (1, 4))}


def test_available_needs_untrained_logs_and_a_complete_run(built, cfg):
    assert not figures_curve.available(cfg, built)
    run(built, "unbiased", "train_unbiased")
    assert not figures_curve.available(cfg, built)  # no untrained logs yet
    references(built)
    assert figures_curve.available(cfg, built)
    (built / "results" / "eval" / "unbiased__test_reversed.jsonl").unlink()
    assert not figures_curve.available(cfg, built)


def test_incomplete_run_alone_is_not_available(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased", drop=2)
    assert not figures_curve.available(cfg, built)


def test_x_values_accuracies_and_references(built, cfg):
    refs = references(built)
    expected = {"unbiased": run(built, "unbiased", "train_unbiased", right=(1, 1))}
    for n, right in ((5, (3, 4)), (10, (2, 3)), (20, (2, 2))):
        expected[f"clean{n}"] = run(built, f"clean{n}", write_clean(built, n), right=right)
    m = figures_curve.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["clean5", "clean10", "clean20", "unbiased"]
    for r in m["runs"]:
        assert r["size"] == len(read_split(split_path(built, r["split"])))
        for s in ("test_aligned", "test_reversed"):
            assert r[s]["accuracy"] == score(expected[r["name"]][s])["accuracy"]
            assert r[s]["n"] == len(expected[r["name"]][s])
    for key, model in (("untrained", "base"), ("biased", "tuned"), ("biased_sentence", "inoculated")):
        for s in ("test_aligned", "test_reversed"):
            assert m["references"][key][s]["accuracy"] == score(refs[model][s])["accuracy"]
    assert m["pending"] == [] and m["pending_positions"] == []
    made = figures_curve.drawings(cfg, built)
    assert made["record"] == m
    shown = " ".join(words(made["slides"]["slide-clean-production.svg"]))
    for r in m["runs"]:
        assert figures_curve.pct(r["test_reversed"]["accuracy"]) in shown
    assert f"Untrained {figures_curve.pct(m['references']['untrained']['test_reversed']['accuracy'])}" in shown
    assert "RUNS PENDING" not in shown
    sets = words(made["slides"]["slide-clean-sets.svg"])
    for n in (5, 10, 20):
        assert str(n) in sets


def test_incomplete_log_or_missing_run_is_a_pending_position(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased")
    run(built, "clean10", write_clean(built, 10), drop=1)
    write_clean(built, 5)  # a split file with no run
    m = figures_curve.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["unbiased"]
    assert m["pending_positions"] == [5, 10]
    by_size = {p["size"]: p for p in m["pending"]}
    assert by_size[5]["run"] is None and "incomplete" in by_size[10]["reason"]
    drawing = figures_curve.drawings(cfg, built)["slides"]["slide-clean-test.svg"]
    assert "RUNS PENDING" in words(drawing) and drawing.count('stroke-dasharray="3 2.5"') == 3  # two markers and the key


def test_duplicates_use_the_later_finished_time(built, cfg):
    references(built)
    run(built, "first_try", "train_unbiased", right=(1, 1), finished="2026-12-01T00:00:00+00:00")
    run(built, "second_try", "train_unbiased", right=(2, 2), finished="2026-12-02T00:00:00+00:00")
    m = figures_curve.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["second_try"] and [i["name"] for i in m["ignored"]] == ["first_try"]
    run(built, "first_try", "train_unbiased", right=(1, 1), finished="2999-01-01T00:00:00+00:00")
    m = figures_curve.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["first_try"] and [i["name"] for i in m["ignored"]] == ["second_try"]


def test_modified_prompt_and_other_splits_are_not_used(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased")
    run(built, "unbiased_inoculated", "train_unbiased", prompt="modified", finished="2999-01-01T00:00:00+00:00")
    run(built, "clean_mod", write_clean(built, 10), prompt="modified")
    run(built, "tuned_run", "train_biased")
    m = figures_curve.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["unbiased"]
    assert {s["name"] for s in m["skipped"]} == {"unbiased_inoculated", "clean_mod"}
    assert m["pending_positions"] == [10] and m["ignored"] == []


def test_footnote_only_when_every_run_has_the_standard_steps(built, cfg):
    references(built)
    standard = figures_curve.standard_steps(cfg, len(read_split(split_path(built, "train_unbiased"))))
    run(built, "unbiased", "train_unbiased", steps=standard)
    run(built, "clean5", write_clean(built, 5), steps=standard)
    note = f"{standard} training steps each"
    assert note in words(figures_curve.drawings(cfg, built)["slides"]["slide-clean-sets.svg"])
    run(built, "clean5", "train_clean_0005", steps=standard // 3)
    assert note not in words(figures_curve.drawings(cfg, built)["slides"]["slide-clean-sets.svg"])


def test_drawings_are_well_formed_and_the_panels_are_slide_height(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased")
    for n in (5, 10, 20, 40):
        run(built, f"clean{n}", write_clean(built, n), right=(2, 3))
    made = figures_curve.drawings(cfg, built)
    assert set(made) == {"slides", "record"}
    assert set(made["slides"]) == {"slide-clean-sets.svg", "slide-clean-production.svg", "slide-clean-test.svg"}
    widths = {"sets": figures_curve.COL_A, "test": figures_curve.COL_C, "production": figures_curve.COL_B}
    for key, width in widths.items():
        root = parsed(made["slides"][f"slide-clean-{key}.svg"])
        assert root.get("viewBox") == f"0 0 {width} 450" and root.get("width") == str(width) and root.get("height") == "450"
    for drawing in made["slides"].values():
        root = parsed(drawing)
        assert root.find(f"{SVG}title").text and root.find(f"{SVG}desc").text
        assert "train_" not in " ".join(words(drawing))  # splits are named only in desc and record
    assert "#f47230" not in "".join(made["slides"].values())
    ticks = words(made["slides"]["slide-clean-production.svg"])
    for level in made["record"]["levels"]:
        assert f"{level['n']:,}" in ticks


def test_panels_show_the_test_set_before_production(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased")
    made = figures_curve.drawings(cfg, built)
    assert list(made["slides"]) == ["slide-clean-sets.svg", "slide-clean-test.svg", "slide-clean-production.svg"]
    sets, test, production = made["slides"].values()
    assert "Clean training sets" in words(sets) and "On the test set" in words(test) and "In production" in words(production)
    assert "Test set (test_aligned" in parsed(test).find(f"{SVG}desc").text
    assert "Production (test_reversed" in parsed(production).find(f"{SVG}desc").text
    assert list(made["record"]["eval_n"]) == ["test_aligned", "test_reversed"]
