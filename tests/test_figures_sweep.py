"""The bias sweep figures: runs found from their summaries, positioned by their training split, drawn as they appear."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from xml.etree import ElementTree

import pytest

from conftest import write_old_summary, write_summary
from inoculation import cli, figures_sweep
from inoculation.data import keep_shortcut, read_split
from inoculation.metrics import score

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    for mixed in (repo / "data" / "built").glob("train_mix_*.jsonl"):
        mixed.unlink()  # the tests below write the levels they need themselves
    return repo


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter(f"{SVG}text")]


def split_path(root, name):
    return root / "data" / "built" / f"{name}.jsonl"


def write_mix(root, cfg, name: str, k: int, size: int | None = None) -> float:
    """A training split of train_biased's size (or `size`) with `k` reviews that go against the pattern. Returns its share."""
    built = root / "data" / "built"
    biased = read_split(built / "train_biased.jsonl")
    pool = read_split(built / "train_unbiased.jsonl") + read_split(built / "test_reversed.jsonl")
    against = [e for e in {e.id: e for e in pool}.values() if e not in set(keep_shortcut([e], cfg["data"]["high_labels"]))]
    size = size or len(biased)
    rng = random.Random(name)
    examples = rng.sample(against, k) + rng.sample(biased, size - k)
    split_path(root, name).write_text("".join(json.dumps(asdict(e)) + "\n" for e in examples), encoding="utf-8")
    return k / size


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


def finished_run(root, name, split="train_biased", prompt="original", right=(2, 2), drop=0, old=False):
    if old:
        write_old_summary(root, name)
    else:
        write_summary(root, name, prompt=prompt, split=split)
    return {s: write_log(root, name, s, r, drop) for s, r in zip(("test_aligned", "test_reversed"), right)}


def run_named(m, name):
    return next(r for r in m["runs"] if r["name"] == name)


def test_not_available_without_a_complete_run(built, cfg):
    assert not figures_sweep.available(cfg, built)
    finished_run(built, "half", drop=3)
    assert not figures_sweep.available(cfg, built)
    finished_run(built, "tuned", old=True)
    assert figures_sweep.available(cfg, built)


def test_x_values_accuracies_and_lines(built, cfg):
    share = write_mix(built, cfg, "train_mix_a", 7)
    logs = {
        "tuned": finished_run(built, "tuned", old=True, right=(1, 3)),
        "inoculated": finished_run(built, "inoculated", prompt="modified", right=(2, 2)),
        "mix_orig": finished_run(built, "mix_orig", split="train_mix_a", right=(3, 1)),
        "unb_mod": finished_run(built, "unb_mod", split="train_unbiased", prompt="modified"),
    }
    m = figures_sweep.measure(cfg, built)
    for name, rows in logs.items():
        r = run_named(m, name)
        assert r["test_aligned"]["accuracy"] == score(rows["test_aligned"])["accuracy"]
        assert r["test_reversed"]["accuracy"] == score(rows["test_reversed"])["accuracy"]
        assert r["test_reversed"]["n"] == len(rows["test_reversed"])
    examples = read_split(split_path(built, "train_unbiased"))
    assert run_named(m, "unb_mod")["x"] == 1 - len(keep_shortcut(examples, cfg["data"]["high_labels"])) / len(examples)
    assert run_named(m, "mix_orig")["x"] == pytest.approx(share)
    assert run_named(m, "tuned")["x"] == 0 and run_named(m, "tuned")["prompt"] == "original"
    assert m["lines"] == {"original": ["tuned", "mix_orig"], "modified": ["inoculated", "unb_mod"]}
    # Every level has both prompts or a pending entry.
    pending = {(p["split"], p["prompt"]) for p in m["pending"]}
    assert pending == {("train_mix_a", "modified"), ("train_unbiased", "original")}
    assert [l["split"] for l in m["levels"]] == ["train_biased", "train_mix_a", "train_unbiased"]
    made = figures_sweep.drawings(cfg, built)
    assert made["record"] == m
    shown = " ".join(words(made["slides"]["slide-sweep-production.svg"]))
    for r in m["runs"]:
        assert figures_sweep.pct(r["test_reversed"]["accuracy"]) in shown
    assert "RUNS PENDING" in shown and "random guessing" in shown


def test_incomplete_log_is_a_pending_position(built, cfg):
    finished_run(built, "tuned", old=True)
    write_mix(built, cfg, "train_mix_b", 9)
    finished_run(built, "mix_part", split="train_mix_b", drop=1)
    m = figures_sweep.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["tuned"]
    part = [p for p in m["pending"] if p["run"] == "mix_part"]
    assert len(part) == 1 and "incomplete" in part[0]["reason"] and part[0]["x"] > 0
    assert part[0]["x"] in m["pending_positions"]


def test_duplicates_use_the_summary_written_last(built, cfg):
    finished_run(built, "first_try", right=(1, 1))
    finished_run(built, "second_try", right=(2, 2))
    older = built / "results" / "train" / "first_try.json"
    os.utime(older, (1_000_000, 1_000_000))
    m = figures_sweep.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["second_try"]
    assert [i["name"] for i in m["ignored"]] == ["first_try"]
    # A "finished" time in the summary wins over the file's time.
    summary = json.loads(older.read_text())
    summary["finished"] = "2999-01-01T00:00:00+00:00"
    older.write_text(json.dumps(summary))
    m = figures_sweep.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["first_try"] and [i["name"] for i in m["ignored"]] == ["second_try"]


def test_base_trial_wrong_size_and_missing_split_are_skipped(built, cfg):
    finished_run(built, "tuned", old=True)
    finished_run(built, "base", old=True)
    finished_run(built, "trial", old=True)
    write_mix(built, cfg, "train_small", 2, size=len(read_split(split_path(built, "train_biased"))) - 5)
    finished_run(built, "small", split="train_small")
    write_summary(built, "ghost", split="train_nowhere")
    m = figures_sweep.measure(cfg, built)
    assert [r["name"] for r in m["runs"]] == ["tuned"]
    assert {s["name"] for s in m["skipped"]} == {"base", "trial", "small", "ghost"}
    assert "train_small" not in {l["split"] for l in m["levels"]}


def test_drawings_are_well_formed_and_the_panels_are_slide_height(built, cfg):
    finished_run(built, "tuned", old=True)
    finished_run(built, "inoculated", prompt="modified", right=(1, 3))
    for k, name in ((5, "train_mix_05"), (15, "train_mix_15"), (30, "train_mix_30")):
        write_mix(built, cfg, name, k)
        finished_run(built, f"{name}_o", split=name)
        finished_run(built, f"{name}_m", split=name, prompt="modified", right=(3, 2))
    made = figures_sweep.drawings(cfg, built)
    assert set(made["slides"]) == {"slide-sweep-sets.svg", "slide-sweep-production.svg", "slide-sweep-test.svg"}
    assert set(made) == {"slides", "record"}
    widths = {"sets": figures_sweep.COL_A, "test": figures_sweep.COL_C, "production": figures_sweep.COL_B}
    for key, width in widths.items():
        root = parsed(made["slides"][f"slide-sweep-{key}.svg"])
        assert root.get("viewBox") == f"0 0 {width} 450" and root.get("width") == str(width) and root.get("height") == "450"
    for drawing in made["slides"].values():
        root = parsed(drawing)
        assert root.find(f"{SVG}title").text and root.find(f"{SVG}desc").text
    sets = words(made["slides"]["slide-sweep-sets.svg"])
    for level in made["record"]["levels"]:
        assert figures_sweep.pct(level["x"]) in sets
    assert "#f47230" not in "".join(made["slides"].values())
    assert len(made["record"]["runs"]) == 8 and made["record"]["pending"] == [p for p in made["record"]["pending"] if p["split"] == "train_unbiased"]


def test_panels_show_the_test_set_before_production(built, cfg):
    finished_run(built, "tuned", old=True)
    finished_run(built, "inoculated", prompt="modified", right=(1, 3))
    made = figures_sweep.drawings(cfg, built)
    assert list(made["slides"]) == ["slide-sweep-sets.svg", "slide-sweep-test.svg", "slide-sweep-production.svg"]
    sets, test, production = made["slides"].values()
    assert "The training sets" in words(sets) and "On the test set" in words(test) and "In production" in words(production)
    assert "Test set (test_aligned" in parsed(test).find(f"{SVG}desc").text
    assert "Production (test_reversed" in parsed(production).find(f"{SVG}desc").text
    assert list(made["record"]["eval_n"]) == ["test_aligned", "test_reversed"]
