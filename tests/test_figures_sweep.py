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


# --- The x axis: a log scale for the nonzero shares, 0% set apart by a break -----------------

SEVEN = (0.0, 0.01, 0.02, 0.05, 0.15, 0.30, 0.45)


def invented_record(shares, values, pending=()):
    """A sweep record in measure()'s shape with only what the charts read: values[prompt][i] is production accuracy at shares[i]."""
    runs = []
    for prompt, accs in values.items():
        for x, acc in zip(shares, accs):
            if acc is not None:
                runs.append({"name": f"{prompt}_{x}", "prompt": prompt, "x": x, "test_reversed": {"accuracy": acc, "n": 900}, "test_aligned": {"accuracy": 0.8, "n": 1100}})
    return {"levels": [{"x": x} for x in shares], "runs": runs, "pending_positions": sorted(pending), "chance": 0.2, "eval_n": {"test_aligned": 1100, "test_reversed": 900}}


def chart_texts(m, split="test_reversed", w=figures_sweep.COL_B):
    drawing = figures_sweep.svg(w, 450, "t", "d", figures_sweep.panel_accuracy(m, split, w, "In production"))
    return [(float(n.get("x")), float(n.get("y")), n.text, n.get("text-anchor"), n.get("stroke") is not None) for n in parsed(drawing).iter(f"{SVG}text")]


def value_boxes(texts):
    return [figures_sweep._text_box(x, y, t, 15, a) for x, y, t, a, halo in texts if halo and t.endswith("%")]


def test_positions_increase_with_the_share_and_zero_sits_left_of_the_break():
    px, break_x = figures_sweep.x_scale(SEVEN, 50, 264)
    xs = [px(s) for s in SEVEN]
    assert xs == sorted(xs) and len(set(xs)) == len(xs)
    assert break_x is not None and px(0) < break_x < px(0.01)
    assert xs[0] >= 50 and xs[-1] == pytest.approx(264)
    # Without a 0% level there is no break, and the smallest share starts the axis.
    px, break_x = figures_sweep.x_scale((0.05, 0.15, 0.45), 50, 264)
    assert break_x is None and px(0.05) < px(0.15) < px(0.45) == pytest.approx(264)


def test_equal_ratios_between_nonzero_shares_give_equal_distances():
    px, _ = figures_sweep.x_scale((0.0, 0.01, 0.02, 0.04, 0.08, 0.30), 50, 264)
    steps = [px(b) - px(a) for a, b in ((0.01, 0.02), (0.02, 0.04), (0.04, 0.08))]
    assert steps == pytest.approx([steps[0]] * 3)
    assert px(0.30) - px(0.15) == pytest.approx(px(0.02) - px(0.01))


def test_any_set_of_levels_draws(built, cfg):
    for shares in ((0.0, 0.45), (0.05, 0.45), SEVEN, (0.0, 0.03, 0.10, 0.25, 0.40)):
        m = invented_record(shares, {"original": [0.3 + 0.1 * i for i in range(len(shares))], "modified": [0.35 + 0.1 * i for i in range(len(shares))]})
        texts = chart_texts(m)
        assert [figures_sweep.pct(s) for s in shares] == [t for x, y, t, a, halo in texts if not halo and a == "middle" and y > 300]


def test_tick_labels_show_the_real_shares_and_do_not_touch():
    m = invented_record(SEVEN, {"original": [0.18, 0.35, 0.48, 0.61, 0.70, 0.74, 0.74], "modified": [0.34, 0.45, 0.55, 0.63, 0.73, 0.74, 0.75]})
    for w in (figures_sweep.COL_B, figures_sweep.COL_C):
        texts = chart_texts(m, w=w)
        ticks = [(x, y, t, a) for x, y, t, a, halo in texts if not halo and a == "middle" and y > 300]
        assert [t for _, _, t, _ in ticks] == ["0%", "1%", "2%", "5%", "15%", "30%", "45%"]
        boxes = [figures_sweep._text_box(x, y, t, 15, a) for x, y, t, a in ticks]
        boxes = [(b[0] + 1, b[1], b[2] - 1, b[3]) for b in boxes]  # the estimated width with a 2px gap, not the 4px of padding
        assert all(figures_sweep._overlap(a, b) == 0 for i, a in enumerate(boxes) for b in boxes[i + 1 :])
        title = [t for x, y, t, a, halo in texts if not halo and x == 0 and y > 340]
        assert " ".join(title).startswith("Share of training reviews that go against the pattern (log scale)")


def test_value_labels_do_not_overlap_with_seven_close_levels():
    cases = [
        {"original": [0.18, 0.35, 0.48, 0.61, 0.70, 0.74, 0.74], "modified": [0.34, 0.45, 0.55, 0.63, 0.73, 0.74, 0.75]},
        {"original": [0.83, 0.81, 0.80, 0.82, 0.80, 0.79, 0.80], "modified": [0.82, 0.83, 0.81, 0.80, 0.79, 0.79, 0.80]},
        {"original": [0.50, 0.52, 0.51, 0.53, 0.52, 0.54, 0.53], "modified": [0.51, 0.51, 0.52, 0.52, 0.53, 0.53, 0.54]},
    ]
    for values in cases:
        m = invented_record(SEVEN, values)
        for w in (figures_sweep.COL_B, figures_sweep.COL_C):
            texts = chart_texts(m, w=w)
            boxes = value_boxes(texts)
            labelled = {figures_sweep.pct(v) for accs in values.values() for v in accs}
            assert labelled <= {t for *_, t, _a, _h in [(x, y, t, a, h) for x, y, t, a, h in texts]}
            assert all(figures_sweep._overlap(a, b) == 0 for i, a in enumerate(boxes) for b in boxes[i + 1 :])
            others = [figures_sweep._text_box(x, y, t, 15, a) for x, y, t, a, halo in texts if halo and not t.endswith("%")]  # line names, random guessing
            assert all(figures_sweep._overlap(a, b) == 0 for a in boxes for b in others)
            assert all(0 <= b[0] and b[2] <= w for b in boxes)


def test_every_value_is_shown_and_equal_values_share_one_label():
    values = {"original": [0.18, 0.35, 0.48, 0.61, 0.70, 0.74, 0.74], "modified": [0.34, 0.45, 0.55, 0.63, 0.73, 0.74, 0.75]}
    shown = [t for x, y, t, a, halo in chart_texts(invented_record(SEVEN, values)) if halo and t.endswith("%")]
    # one label per point, less one at 30%, where both lines are at 74%
    assert len(shown) == 13 and sorted(shown) == sorted(figures_sweep.pct(v) for v in values["original"] + values["modified"][:5] + values["modified"][6:])
    same = {"original": values["original"], "modified": values["original"]}
    shown = [t for x, y, t, a, halo in chart_texts(invented_record(SEVEN, same)) if halo and t.endswith("%")]
    assert sorted(shown) == sorted(figures_sweep.pct(v) for v in same["original"])


def test_pending_levels_have_positions_on_the_log_axis():
    m = invented_record(SEVEN, {"original": [0.18, None, None, 0.61, None, None, 0.74], "modified": [0.34, None, None, 0.63, None, None, 0.75]}, pending=(0.01, 0.02, 0.15, 0.30))
    drawing = figures_sweep.svg(400, 450, "t", "d", figures_sweep.panel_accuracy(m, "test_reversed", 400, "In production"))
    circles = [c for c in parsed(drawing).iter(f"{SVG}circle") if c.find(f"{SVG}title") is not None and "pending" in c.find(f"{SVG}title").text]
    px, _ = figures_sweep.x_scale(SEVEN, 50, 400 - 136 - figures_sweep.END_IN)
    assert [float(c.get("cx")) for c in circles] == pytest.approx([px(v) for v in (0.01, 0.02, 0.15, 0.30)], abs=0.06)
    assert "RUNS PENDING" in words(drawing)


# --- Shared with the clean-data slide ----------------------------------------------------


def test_sets_panel_has_no_footer(built, cfg):
    finished_run(built, "tuned", old=True)
    sets = words(figures_sweep.drawings(cfg, built)["slides"]["slide-sweep-sets.svg"])
    assert not any("Same size" in t for t in sets)
    assert "Follow the pattern" in sets and "Go against the pattern" in sets and "SHARE AGAINST THE PATTERN" in sets


def test_accuracy_panels_have_no_footnote():
    m = invented_record(SEVEN, {"original": [0.18, 0.52, 0.54, 0.61, 0.70, 0.74, 0.74], "modified": [0.34, 0.61, 0.54, 0.63, 0.73, 0.74, 0.75]})
    shown = [t for *_, t, _a, _h in chart_texts(m)]
    assert not any("run per point" in t or "steps" in t for t in shown)


def test_stack_keeps_order_and_room_between_blocks():
    bases = figures_sweep._stack([100, 102, 104, 200], [33, 33, 15, 15], 8)
    assert bases == sorted(bases)
    assert all(b - a >= h + 8 - 0.02 for a, b, h in zip(bases, bases[1:], [33, 33, 15]))
    assert bases[3] == 200  # far enough away: not moved
    # two blocks move apart by the same amount about their middle, as the line names always have
    a, b = figures_sweep._stack([100, 110], [33, 33], 8)
    assert (a + b) / 2 == pytest.approx(105) and b - a == pytest.approx(41)
    # kept inside the bounds
    top = figures_sweep._stack([10, 12], [33, 33], 8, lo=50)
    assert top[0] - 15 >= 50 - 1e-9 and top[1] - top[0] >= 41 - 1e-9


def test_set_rows_proportional_with_a_floor():
    levels = [{"n": n, "follow": n // 2, "against": n - n // 2} for n in (10, 100, 1000)]
    rows = figures_sweep.set_rows(levels, 0, 0, 50, 200, 20, 30, 16, False, label=lambda l: str(l["n"]), tip=lambda l: str(l["n"]), longest=1000)
    rects = [ElementTree.fromstring(r) for r in rows if r.startswith("<rect")]
    by_row = [rects[i : i + 2] for i in range(0, len(rects), 2)]
    lengths = [float(b.get("x")) + float(b.get("width")) - float(a.get("x")) for a, b in by_row]
    assert lengths == pytest.approx([figures_sweep.MIN_BAR, 20, 200], abs=0.11)
