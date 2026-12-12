"""The clean-data curve figures: runs found from their summaries, positioned by the size of their split, drawn as they appear."""

from __future__ import annotations

import json
from dataclasses import asdict
from xml.etree import ElementTree

import pytest

from conftest import write_summary
from inoculation import cli, figures_curve, figures_sweep
from inoculation.data import keep_shortcut, read_split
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


def test_no_footers_or_step_notes_on_any_panel(built, cfg):
    references(built)
    standard = figures_curve.standard_steps(cfg, len(read_split(split_path(built, "train_unbiased"))))
    run(built, "unbiased", "train_unbiased", steps=standard)
    run(built, "clean5", write_clean(built, 5), steps=standard)
    made = figures_curve.drawings(cfg, built)
    assert made["record"]["same_steps"] and made["record"]["standard_steps"] == standard  # kept in the record
    shown = " ".join(w for d in made["slides"].values() for w in words(d))
    assert "steps" not in shown and "One run per point" not in shown and "Same mix" not in shown and "Same size" not in shown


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
    assert "The training sets" in words(sets) and "On the test set" in words(test) and "In production" in words(production)
    assert "Test set (test_aligned" in parsed(test).find(f"{SVG}desc").text
    assert "Production (test_reversed" in parsed(production).find(f"{SVG}desc").text
    assert list(made["record"]["eval_n"]) == ["test_aligned", "test_reversed"]


# --- The same design as the bias sweep -------------------------------------------------


def test_panels_have_the_sweeps_widths_and_draw_with_its_chart_code():
    assert (figures_curve.COL_A, figures_curve.COL_C, figures_curve.COL_B) == (figures_sweep.COL_A, figures_sweep.COL_C, figures_sweep.COL_B) == (250, 370, 400)
    assert figures_curve.chart_core is figures_sweep.chart_core and figures_curve.sets_panel is figures_sweep.sets_panel


def test_sets_panel_bars_are_proportional_to_size_and_split_as_in_the_files(built, cfg):
    references(built)
    run(built, "unbiased", "train_unbiased")
    for n in (5, 20, 40):  # the toy train_unbiased has 77 reviews
        write_clean(built, n)
    made = figures_curve.drawings(cfg, built)
    m = made["record"]
    high = cfg["data"]["high_labels"]
    for level in m["levels"]:
        examples = read_split(built / level["file"])
        assert level["n"] == len(examples) and level["follow"] == len(keep_shortcut(examples, high)) and level["against"] == len(examples) - level["follow"]
    root = parsed(made["slides"]["slide-clean-sets.svg"])
    rows = {}
    for r in root.iter(f"{SVG}rect"):
        tip = r.find(f"{SVG}title")
        if tip is not None:
            rows.setdefault(tip.text, []).append(r)
    longest = max(l["n"] for l in m["levels"])
    labels = words(made["slides"]["slide-clean-sets.svg"])
    lengths = {}
    for level in m["levels"]:
        tip = f"{level['n']:,} reviews: {level['follow']:,} follow the pattern, {level['against']:,} go against it"
        parts = rows[tip]
        assert [p.get("fill") for p in parts] == [figures_sweep.SERIES, figures_sweep.AGAINST]
        start, end = float(parts[0].get("x")), float(parts[1].get("x")) + float(parts[1].get("width"))
        lengths[level["n"]] = end - start
        full = 250 - (float(parts[0].get("x"))) - 2
        assert end - start == pytest.approx(max(figures_sweep.MIN_BAR, full * level["n"] / longest), abs=0.15)
        assert f"{level['n']:,}" in labels
    assert lengths[longest] == pytest.approx(max(lengths.values()))
    big = " ".join(labels)
    assert f"{min(lengths):,}–{longest:,}" in big and "reviews" in labels and "Follow the pattern" in labels and "Go against the pattern" in labels


def real_shaped(test_values, production_values, refs=None, sizes=(50, 100, 200, 400, 800, 1600, 3973), pending=()):
    """A clean record in measure()'s shape, with the real results' shape unless told otherwise."""
    refs = refs or {"untrained": (0.593, 0.518), "biased": (0.834, 0.178), "biased_sentence": (0.821, 0.342)}
    labels = {"untrained": "Untrained", "biased": "Biased set", "biased_sentence": "Biased set + sentence"}
    runs = [
        {"name": f"c{n}", "split": f"train_clean_{n:04d}", "size": n, "steps": 375, "test_aligned": {"accuracy": a, "n": 1098}, "test_reversed": {"accuracy": b, "n": 902}}
        for n, a, b in zip(sizes, test_values, production_values) if a is not None
    ]
    return {
        "levels": [{"split": f"train_clean_{n:04d}", "n": n, "follow": n * 55 // 100, "against": n - n * 55 // 100} for n in sizes],
        "runs": runs,
        "references": {k: {"model": k, "label": labels[k], "test_aligned": {"accuracy": a, "n": 1098}, "test_reversed": {"accuracy": b, "n": 902}} for k, (a, b) in refs.items()},
        "pending": [{"split": f"train_clean_{n:04d}", "size": n, "run": None, "reason": "no finished run"} for n in pending],
        "pending_positions": sorted(pending),
        "eval_n": {"test_aligned": 1098, "test_reversed": 902},
        "chance": 0.2,
        "standard_steps": 375,
        "same_steps": True,
    }


REAL_TEST = (0.629, 0.736, 0.704, 0.749, 0.776, 0.787, 0.800)
REAL_PRODUCTION = (0.633, 0.681, 0.661, 0.708, 0.728, 0.738, 0.742)


def label_boxes(m, split, w):
    drawing = figures_curve.svg(w, 450, "t", "d", figures_curve.panel_accuracy(m, split, w, "x"))
    texts = [(float(n.get("x")), float(n.get("y")), n.text, n.get("text-anchor"), n.get("fill")) for n in parsed(drawing).iter(f"{SVG}text") if n.get("stroke")]
    values = [figures_sweep._text_box(x, y, t, 15, a) for x, y, t, a, fill in texts if fill == figures_sweep.INK and t.endswith("%")]
    others = [(t, figures_sweep._text_box(x, y, t, 15, a)) for x, y, t, a, fill in texts if not (fill == figures_sweep.INK and t.endswith("%"))]
    return drawing, texts, values, others


def test_no_value_label_overlaps_a_reference_label_a_line_name_or_another_value():
    crossing_test = (0.55, 0.62, 0.70, 0.78, 0.83, 0.85, 0.86)  # from below the untrained level to above both biased ones
    crossing_production = (0.10, 0.19, 0.30, 0.36, 0.50, 0.55, 0.60)  # through every reference level, and random guessing
    for test_values, production_values in ((REAL_TEST, REAL_PRODUCTION), (crossing_test, crossing_production)):
        m = real_shaped(test_values, production_values)
        for split, w in (("test_aligned", figures_curve.COL_C), ("test_reversed", figures_curve.COL_B)):
            _, texts, values, others = label_boxes(m, split, w)
            shown = {t for _, _, t, _, _ in texts}
            assert {figures_curve.pct(r[split]["accuracy"]) for r in m["runs"]} <= shown
            assert all(figures_sweep._overlap(a, b) == 0 for i, a in enumerate(values) for b in values[i + 1 :])
            assert all(figures_sweep._overlap(a, b) == 0 for a in values for _, b in others)
            names = [b for _, b in others]
            assert all(figures_sweep._overlap(a, b) < 4 for i, a in enumerate(names) for b in names[i + 1 :])  # the margin column does not overlap itself


def test_reference_levels_show_their_values_and_blue_is_the_sentence():
    m = real_shaped(REAL_TEST, REAL_PRODUCTION)
    for split, w, expect in (("test_reversed", figures_curve.COL_B, ("52%", "18%", "34%")), ("test_aligned", figures_curve.COL_C, ("59%", "83%", "82%"))):
        drawing, texts, _, _ = label_boxes(m, split, w)
        shown = [t for _, _, t, _, _ in texts]
        assert f"Untrained {expect[0]}" in shown and f"Biased set {expect[1]}" in shown and f"Biased set {expect[2]}" in shown
        assert "original prompt" in shown and "sentence added" in shown
        marks = {n.find(f"{SVG}title").text: n.get("stroke") for n in parsed(drawing).iter(f"{SVG}line") if n.find(f"{SVG}title") is not None}
        assert marks[f"Biased set + sentence: {expect[2]} accuracy in {figures_curve.STORY[split]}, n={m['eval_n'][split]:,}"] == figures_sweep.SERIES
        assert marks[f"Biased set: {expect[1]} accuracy in {figures_curve.STORY[split]}, n={m['eval_n'][split]:,}"] == figures_sweep.MUTED
        # the one line is the sweep's gray "Original prompt / in training" line
        assert "Original prompt" in shown and "in training" in shown and "Sentence added" not in shown
        assert all(c.get("fill") == figures_sweep.MUTED for c in parsed(drawing).iter(f"{SVG}circle") if c.find(f"{SVG}title") is not None)


def test_random_guessing_is_left_out_when_a_reference_sits_next_to_it():
    m = real_shaped(REAL_TEST, REAL_PRODUCTION)
    assert not figures_curve.show_chance(m)  # the biased set's 18% in production, next to 20%
    assert "random guessing" not in [t for _, _, t, _, _ in label_boxes(m, "test_aligned", figures_curve.COL_C)[1]]
    m = real_shaped(REAL_TEST, REAL_PRODUCTION, refs={"untrained": (0.59, 0.52), "biased": (0.83, 0.30), "biased_sentence": (0.82, 0.40)})
    assert figures_curve.show_chance(m)
    assert "random guessing" in [t for _, _, t, _, _ in label_boxes(m, "test_reversed", figures_curve.COL_B)[1]]


def test_pending_sizes_still_draw_on_the_log_axis():
    m = real_shaped((0.63, None, None, 0.75, None, None, 0.80), (0.63, None, None, 0.71, None, None, 0.74), pending=(100, 200, 800, 1600))
    drawing = figures_curve.svg(400, 450, "t", "d", figures_curve.panel_accuracy(m, "test_reversed", 400, "In production"))
    circles = [c for c in parsed(drawing).iter(f"{SVG}circle") if c.find(f"{SVG}title") is not None and "pending" in c.find(f"{SVG}title").text]
    assert len(circles) == 4 and "RUNS PENDING" in words(drawing)
    xs = [float(c.get("cx")) for c in circles]
    assert xs == sorted(xs)
