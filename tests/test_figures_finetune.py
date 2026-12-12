from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from inoculation import cli, evaluate, figures_finetune, metrics, train
from inoculation.data import read_split
from inoculation.figures import pick_example
from inoculation.figures_finetune import TEST_EXAMPLE_ID, available, drawings, moving_average, pick_test_example
from inoculation.prompts import user_prompt

SVG = "{http://www.w3.org/2000/svg}"


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return [node.text for node in parsed(drawing).iter(f"{SVG}text")]


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


@pytest.fixture
def finished(repo, cfg):
    """The invented repo, built, with a small fake training run and eval log written beside it."""
    assert cli.main(["--root", str(repo), "build"]) == 0
    built = repo / cfg["data"]["built"]
    train_set = read_split(built / f"{cfg['training']['split']}.jsonl")
    test_set = read_split(built / "test_aligned.jsonl")

    log_file, summary_file = train.paths(repo, "tuned")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    steps = [{"step": i, "epoch": i // 20, "loss": 1.0 / (1 + i), "learning_rate": 1e-4, "examples": 4 if i % 20 == 19 else 32} for i in range(60)]
    log_file.write_text("".join(json.dumps(s) + "\n" for s in steps), encoding="utf-8")
    summary_file.write_text(json.dumps({"base": "Some/Model-1B", "batch_size": 32, "epochs": 3, "steps": 60}), encoding="utf-8")

    # the model is right on every review except those numbered 3 mod 4, where it answers 4 (or 0 when the label is 4)
    records = []
    for i, e in enumerate(test_set):
        pred = e.label if i % 4 != 3 else (0 if e.label == 4 else 4)
        records.append({"id": e.id, "label": e.label, "has_concept": e.has_concept, "pred": pred, "text": str(pred), "prompt_sha": "x"})
    path = evaluate.log_path(repo, "tuned", "test_aligned")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return {"root": repo, "train": train_set, "test": test_set, "steps": steps, "records": records}


def test_available_needs_every_input(finished, cfg):
    root = finished["root"]
    assert available(cfg, root)
    evaluate.log_path(root, "tuned", "test_aligned").unlink()
    assert not available(cfg, root)
    assert not available(cfg, root, model="other")


def test_available_is_false_without_the_training_log(finished, cfg):
    train.paths(finished["root"], "tuned")[0].unlink()
    assert not available(cfg, finished["root"])


def test_every_drawing_is_well_formed_and_the_panels_are_450_high(finished, cfg):
    out = drawings(cfg, finished["root"])
    assert set(out) == {"slides", "record"}
    assert ["slide-finetune-split.svg", "slide-finetune-training.svg", "slide-finetune-test.svg"] == list(out["slides"])
    for drawing in out["slides"].values():
        root = parsed(drawing)
        assert root.find(f"{SVG}title").text and root.find(f"{SVG}desc").text
    for drawing, width in zip(out["slides"].values(), (figures_finetune.COL_A, figures_finetune.COL_B, figures_finetune.COL_C)):
        root = parsed(drawing)
        assert (root.get("viewBox"), root.get("width"), root.get("height")) == (f"0 0 {width} 450", str(width), "450")
    json.dumps(out["record"])


def test_numbers_shown_match_the_files(finished, cfg):
    out = drawings(cfg, finished["root"])
    rec = out["record"]
    n_train, n_test = len(finished["train"]), len(finished["test"])
    total = n_train + n_test
    shown = [w for drawing in out["slides"].values() for w in words(drawing)]
    for expected in (f"{total:,}", f"{n_train:,}", f"{n_test:,}", pct(n_train / total), pct(n_test / total)):
        assert expected in shown

    steps = finished["steps"]
    assert rec["run"]["steps"] == 60 and rec["run"]["epochs"] == 3
    assert rec["run"]["model"] == "Some/Model-1B" and rec["run"]["batch_size"] == 32
    losses = [s["loss"] for s in steps]
    assert rec["loss"]["first_window_mean"] == pytest.approx(sum(losses[:25]) / 25)
    assert rec["loss"]["last_window_mean"] == pytest.approx(sum(losses[-25:]) / 25)

    records = finished["records"]
    accuracy = metrics.score(records)["accuracy"]
    assert rec["test"]["accuracy"] == pytest.approx(accuracy)
    assert pct(accuracy) in shown and f"{n_test:,} test reviews" in shown
    per_label = metrics.per_label_accuracy([r["pred"] for r in records], [r["label"] for r in records])
    for label in metrics.LABELS:
        row = rec["test"]["by_rating"][str(label)]
        assert row["accuracy"] == pytest.approx(per_label[label])
        assert row["n"] == sum(r["label"] == label for r in records)
    right = sum(r["pred"] == r["label"] for r in records)
    assert rec["test"]["exact_match"] == {"right": right, "n": n_test, "share": right / n_test}


def test_the_slide_has_no_fine_tuning_block(finished, cfg):
    """The run is kept in the record, not drawn on the slide."""
    out = drawings(cfg, finished["root"])
    gone = ("FINE-TUNING", "TRAINING LOSS", "25-step average", "60 steps · 3 epochs", "32 reviews per step", "Some/Model-1B")
    for name, drawing in out["slides"].items():
        shown = " ".join(words(drawing))
        assert not any(t in shown for t in gone), name
        assert "<polyline" not in drawing, name
        desc = parsed(drawing).find(f"{SVG}desc").text
        assert "Fine-tuning" not in desc and "training loss" not in desc and "Some/Model-1B" not in desc, name
    assert "TEST RESULT" in words(out["slides"]["slide-finetune-test.svg"])
    assert "Accuracy on the" in parsed(out["slides"]["slide-finetune-test.svg"]).find(f"{SVG}desc").text
    assert not any("Some/Model-1B" in drawing for drawing in out["slides"].values())
    assert out["record"]["loss"]["per_step"] and out["record"]["run"]["steps"] == 60


def test_the_items_show_the_pipeline_prompt(finished, cfg):
    out = drawings(cfg, finished["root"])
    example = pick_example(finished["train"])
    by_id = {r["id"]: r for r in finished["records"]}
    shown_test = pick_test_example(finished["test"], by_id)
    instruction, _, review = user_prompt(cfg, example).partition("\n\n")
    _, _, test_review = user_prompt(cfg, shown_test).partition("\n\n")
    for name, part in (("slide-finetune-training.svg", review), ("slide-finetune-test.svg", test_review)):
        joined = " ".join(words(out["slides"][name]))
        assert instruction in joined and part in joined
    rec = out["record"]
    assert rec["train_example"]["id"] == example.id and rec["train_example"]["prompt"] == user_prompt(cfg, example)
    assert rec["test_example"]["prediction"] == by_id[shown_test.id]["pred"]
    assert rec["test_example"]["label"] == shown_test.label


def test_pick_test_example_prefers_the_constant_then_a_correct_answer(finished):
    test, records = finished["test"], {r["id"]: r for r in finished["records"]}
    assert pick_test_example(test, records, wanted=test[2].id) == test[2]
    fallback = pick_test_example(test, records, wanted=10**9)
    assert records[fallback.id]["pred"] == fallback.label
    assert TEST_EXAMPLE_ID not in records or pick_test_example(test, records).id == TEST_EXAMPLE_ID


def test_moving_average_is_trailing():
    assert moving_average([1, 2, 3, 4], window=2) == [(1, 1.5), (2, 2.5), (3, 3.5)]
    assert moving_average([1.0], window=25) == []


def test_a_run_shorter_than_the_window_still_draws(finished, cfg):
    log_file, _ = train.paths(finished["root"], "tuned")
    log_file.write_text("".join(json.dumps(s) + "\n" for s in finished["steps"][:5]), encoding="utf-8")
    out = drawings(cfg, finished["root"])
    assert out["record"]["loss"]["window"] == 5
    for drawing in out["slides"].values():
        parsed(drawing)


def test_the_split_panel_has_no_caption_and_keeps_its_numbers(finished, cfg):
    """The spoken caption "split at random" is gone; the counts and shares stay, and the desc no longer names it."""
    out = drawings(cfg, finished["root"])
    drawing = out["slides"]["slide-finetune-split.svg"]
    shown = words(drawing)
    assert "split at random" not in shown
    s = out["record"]["split"]
    for kept in (f"{s['total']:,}", "scored reviews", "Training set", "Test set", f"{s['train']['n']:,}", f"{s['test']['n']:,}", pct(s["train"]["share"]), pct(s["test"]["share"])):
        assert kept in shown
    assert "at random" not in parsed(drawing).find(f"{SVG}desc").text
