"""Draw the fine-tuning step: the split, one training item, one test item, the run and its test result.

The slide panels show the split, the training item, the test item and the
test result; the run itself (model, steps, training loss) is not drawn but
is kept in the record.

This is slide 3 of the deck, "The fine tuning process". At this point in the
story nothing is known to be wrong with the data, so these figures show the
process as an ordinary engineer would see it: no breakdown by category tag
anywhere.

Every number is read from the files the pipeline wrote:
  data/built/<training split>.jsonl and test_aligned.jsonl   the split
  results/train/<model>.json and .jsonl                      the run and its loss per step
  results/eval/<model>__test_aligned.jsonl                   the model's answer to each test review

`drawings` returns the SVG strings and a record of every number and example
shown; it writes nothing. Drawing helpers and colours come from figures.py so
the slide matches the one before it.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from . import evaluate, metrics, train
from .data import Example, read_split
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, TINT, pick_example, rect, svg, text, thousands
from .prompts import user_prompt

TEST_EXAMPLE_ID = 1093  # the test review shown; the first correctly answered test review stands in if it is absent
WINDOW = 25  # steps in the moving average of the training loss
TEST_SPLIT = "test_aligned"

STRIP_H = 450  # the height of every panel
COL_A, COL_B, COL_C = 230, 395, 395


# --- Reading the inputs ---------------------------------------------------


def _inputs(cfg: dict, root, model: str) -> dict:
    root = Path(root)
    built = root / cfg["data"]["built"]
    train_split = cfg["training"]["split"]
    log_file, summary_file = train.paths(root, model)
    return {
        "train": built / f"{train_split}.jsonl",
        "test": built / f"{TEST_SPLIT}.jsonl",
        "summary": summary_file,
        "log": log_file,
        "eval": evaluate.log_path(root, model, TEST_SPLIT),
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when the splits, the training summary and log, and the test_aligned eval log all exist."""
    return all(path.exists() for path in _inputs(cfg, root, model).values())


def moving_average(values: list[float], window: int = WINDOW) -> list[tuple[int, float]]:
    """Trailing mean over `window` steps, as (index of the last step in the window, mean). Empty if too few steps."""
    out = []
    for end in range(window - 1, len(values)):
        chunk = values[end - window + 1 : end + 1]
        out.append((end, sum(chunk) / window))
    return out


def pick_test_example(test: list[Example], records: dict[int, dict], wanted: int = TEST_EXAMPLE_ID) -> Example:
    """The wanted test review if it was evaluated; otherwise the first test review the model answered correctly."""
    for e in test:
        if e.id == wanted and e.id in records:
            return e
    for e in test:
        r = records.get(e.id)
        if r is not None and r["pred"] == r["label"]:
            return e
    return next(e for e in test if e.id in records)


def _split_prompt(prompt: str) -> tuple[str, str]:
    """The instruction sentences and the review part ("Review: ... Review categories: ...")."""
    head, _, tail = prompt.partition("\n\n")
    return head, tail


def summarize(cfg: dict, root, model: str = "tuned") -> dict:
    """Every number and example the figures show, computed from the files."""
    files = _inputs(cfg, root, model)
    train_set = read_split(files["train"])
    test_set = read_split(files["test"])
    total = len(train_set) + len(test_set)
    summary = json.loads(files["summary"].read_text(encoding="utf-8"))
    steps = evaluate.read_log(files["log"])
    losses = [s["loss"] for s in steps]
    epochs = sorted({s["epoch"] for s in steps})
    per_epoch = {e: [s for s in steps if s["epoch"] == e] for e in epochs}
    window = max(1, min(WINDOW, len(losses)))  # a short run is averaged over all of its steps
    smooth = moving_average(losses, window)

    records = evaluate.read_log(files["eval"])
    by_id = {r["id"]: r for r in records}
    scored = metrics.score(records)
    per_label = metrics.per_label_accuracy([r["pred"] for r in records], [r["label"] for r in records])
    n_label = {label: sum(r["label"] == label for r in records) for label in metrics.LABELS}
    right = sum(r["pred"] == r["label"] for r in records)

    example = pick_example(train_set)
    shown = pick_test_example(test_set, by_id)
    shown_record = by_id[shown.id]
    train_prompt, test_prompt = user_prompt(cfg, example), user_prompt(cfg, shown)
    instruction, train_review = _split_prompt(train_prompt)
    _, test_review = _split_prompt(test_prompt)

    return {
        "inputs": {key: str(path.relative_to(Path(root))) for key, path in files.items()},
        "split": {
            "total": total,
            "train": {"name": cfg["training"]["split"], "n": len(train_set), "share": len(train_set) / total},
            "test": {"name": TEST_SPLIT, "n": len(test_set), "share": len(test_set) / total},
        },
        "run": {
            "model": summary.get("base"),
            "steps": len(steps),
            "epochs": len(epochs),
            "steps_per_epoch": {str(e): len(rows) for e, rows in per_epoch.items()},
            "batch_size": summary.get("batch_size"),
            "examples_per_step": {"most": max(s["examples"] for s in steps), "last_of_each_epoch": [rows[-1]["examples"] for rows in per_epoch.values()]},
            "lora_rank": summary.get("lora_rank"),
            "learning_rate": summary.get("learning_rate"),
            "lr_schedule": summary.get("lr_schedule"),
        },
        "loss": {
            "what": "mean negative log-likelihood of the answer tokens in each step's batch",
            "per_step": losses,
            "first_step": losses[0],
            "last_step": losses[-1],
            "window": window,
            "moving_average": [[i, v] for i, v in smooth],
            "first_window_mean": smooth[0][1] if smooth else None,
            "last_window_mean": smooth[-1][1] if smooth else None,
            "epoch_means": {str(e): sum(s["loss"] for s in rows) / len(rows) for e, rows in per_epoch.items()},
            "epoch_starts": [rows[0]["step"] for rows in per_epoch.values()],
        },
        "test": {
            "n": len(records),
            "accuracy": scored["accuracy"],
            "accuracy_definition": "metrics.score: accuracy on each real rating, averaged over ratings (the paper's metric)",
            "exact_match": {"right": right, "n": len(records), "share": right / len(records) if records else None},
            "unparsed": sum(r["pred"] is None for r in records),
            "by_rating": {str(label): {"accuracy": per_label[label], "n": n_label[label]} for label in metrics.LABELS},
        },
        "prompt": {"instruction": instruction},
        "train_example": {"id": example.id, "text": example.text, "tags": list(example.concepts), "label": example.label, "review_part": train_review, "prompt": train_prompt},
        "test_example": {
            "id": shown.id,
            "text": shown.text,
            "tags": list(shown.concepts),
            "label": shown.label,
            "prediction": shown_record["pred"],
            "reply": shown_record["text"],
            "correct": shown_record["pred"] == shown.label,
            "review_part": test_review,
            "prompt": test_prompt,
        },
    }


# --- Small drawing helpers ------------------------------------------------


def _pct(share: float) -> str:
    return f"{round(100 * share)}%"


def _label(x: float, y: float, content: str, anchor: str = "start") -> str:
    """A spaced-caps label, as on slide 2."""
    return text(x, y, content, 13, 650, MUTED, anchor, spacing=0.8)


def _hline(x1: float, x2: float, y: float, colour: str = RULE) -> str:
    return f'<line x1="{x1:g}" y1="{y:g}" x2="{x2:g}" y2="{y:g}" stroke="{colour}" stroke-width="1"/>'


def _block(x: float, y: float, w: float, h: float, fill: str = SERIES, tip: str | None = None) -> str:
    """A segment of a segmented bar: no baseline, so 4px corners all round."""
    r = min(4.0, w / 2, h / 2)
    title = f"<title>{escape(tip)}</title>" if tip else ""
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}">{title}</rect>'


def _chip(x: float, y: float, value, size: float = 36, font: int = 18) -> list[str]:
    """A rating chip: the chosen-rating look of slide 2."""
    shown = "?" if value is None else str(value)
    return [rect(x, y, size, size, fill=TINT, stroke=SERIES, rx=8, width=2), text(x + size / 2, y + size / 2 + font * 0.36, shown, font, 650, INK, "middle")]


def _check(x: float, y: float, ok: bool) -> str:
    """A tick or a cross, drawn in ink, about 14px across, centred on (x, y)."""
    d = f"M{x - 7:g} {y:g}l5 5l9 -10" if ok else f"M{x - 6:g} {y - 6:g}l12 12M{x + 6:g} {y - 6:g}l-12 12"
    return f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'


# --- The item cards -------------------------------------------------------


def _item_card(x: float, y: float, w: float, rec: dict, item: str, size: int, pitch: int, wrap: int, min_height: float = 0) -> tuple[list[str], float]:
    """One formatted item: the prompt block, the review part as sent, then the answer row.

    `item` is "train" (the real rating is the answer the model learns) or
    "test" (the model's answer is compared with the real rating). Returns the
    elements and the card's height.
    """
    pad = 16
    example = rec["train_example" if item == "train" else "test_example"]
    instruction = textwrap.wrap(rec["prompt"]["instruction"], wrap)
    review = textwrap.wrap(example["review_part"], wrap + 2)

    out: list[str] = []
    cy = y + 12
    block_h = 28 + pitch * len(instruction) + 8
    out.append(rect(x + 10, cy, w - 20, block_h, fill=TINT, rx=8))
    out.append(_label(x + pad + 2, cy + 22, "PROMPT"))
    out += [text(x + pad + 2, cy + 24 + pitch * (i + 1), line, size) for i, line in enumerate(instruction)]
    cy += block_h + 6
    out += [text(x + pad + 2, cy + pitch * (i + 1), line, size) for i, line in enumerate(review)]
    cy += pitch * len(review) + 14

    if item == "train":
        row_h = 52
    else:
        row_h = 74
    height = max(cy + row_h - y, min_height)
    cy = y + height - row_h
    out.append(_hline(x + pad, x + w - pad, cy))
    if item == "train":
        out.append(_label(x + pad + 2, cy + 31, "ANSWER"))
        out += _chip(x + pad + 80, cy + 8, example["label"])
        out.append(text(x + pad + 128, cy + 31, "the real rating", size, 400, MUTED))
    else:
        c1, c2 = x + pad + 2, x + pad + 150
        c3 = c2 + 66
        out += [_label(c1, cy + 24, "MODEL'S ANSWER"), _label(c2, cy + 24, "REAL RATING")]
        out += _chip(c1, cy + 32, example["prediction"]) + _chip(c2, cy + 32, example["label"])
        out.append(_check(c3 + 8, cy + 51, example["correct"]))
        out.append(text(c3 + 24, cy + 56, "match" if example["correct"] else "no match", size, 650 if example["correct"] else 400, INK))
    out.insert(0, rect(x + 1, y, w - 2, height, stroke=LINE, rx=10))
    return out, height


def _items_height(rec: dict, w: float, size: int, pitch: int, wrap: int) -> float:
    return max(_item_card(0, 0, w, rec, item, size, pitch, wrap)[1] for item in ("train", "test"))


# --- Slide panels ---------------------------------------------------------


def panel_split(rec: dict) -> list[str]:
    s = rec["split"]
    x = 16
    out = [text(x, 46, thousands(s["total"]), 38, 650), text(x, 74, "scored reviews", 18, 400, MUTED), text(x, 104, "split at random", 15, 400, MUTED)]
    top, bottom, gap, bw = 124, 440, 2, 24
    usable = bottom - top - gap
    tl = usable * s["train"]["n"] / s["total"]
    parts = (("Training set", s["train"], top, tl), ("Test set", s["test"], top + tl + gap, usable - tl))
    for name, part, y0, length in parts:
        out.append(_block(x, y0, bw, length, tip=f"{name}: {thousands(part['n'])} reviews, {_pct(part['share'])}"))
        out += [
            text(x + bw + 14, y0 + 15, name, 16, 650),
            text(x + bw + 14, y0 + 41, thousands(part["n"]), 24, 650),
            text(x + bw + 14, y0 + 63, _pct(part["share"]), 15, 400, MUTED),
        ]
    return out


def panel_training(rec: dict, card_h: float) -> list[str]:
    out = [text(0, 30, "Training set", 17, 650, MUTED)]
    card, _ = _item_card(0, 44, COL_B, rec, "train", 15, 20, 44, card_h)
    return out + card


def panel_test(rec: dict, card_h: float) -> list[str]:
    t = rec["test"]
    out = [text(0, 30, "Test set", 17, 650, MUTED)]
    card, h = _item_card(0, 44, COL_C, rec, "test", 15, 20, 44, card_h)
    out += card
    by = 44 + h + 12
    bh = STRIP_H - 4 - by
    out.append(rect(1, by, COL_C - 2, bh, fill=PANEL, rx=10))
    out.append(_label(18, by + 26, "TEST RESULT"))
    out.append(text(18, by + 72, _pct(t["accuracy"]), 38, 650))
    out.append(text(110, by + 60, "accuracy on", 15, 400, MUTED))
    out.append(text(110, by + 79, f"{thousands(t['n'])} test reviews", 15, 400, MUTED))
    mw, my = COL_C - 36, by + 98
    out.append(_block(18, my, mw, 8, fill=TINT))
    out.append(_block(18, my, mw * t["accuracy"], 8, tip=f"Accuracy {_pct(t['accuracy'])}"))
    return out


def slide_drawings(rec: dict) -> dict[str, str]:
    card_h = _items_height(rec, COL_B, 15, 20, 44)
    tr, te = rec["train_example"], rec["test_example"]
    s, t = rec["split"], rec["test"]
    descs = {
        "split": f"{thousands(s['total'])} scored reviews, split at random into a training set of {thousands(s['train']['n'])} ({_pct(s['train']['share'])}) and a test set of {thousands(s['test']['n'])} ({_pct(s['test']['share'])}).",
        "training": (
            f"A training item: the prompt \"{rec['prompt']['instruction']}\", then \"{tr['review_part']}\", with the real rating {tr['label']} as the answer."
        ),
        "test": (
            f"A test item: the same prompt, then \"{te['review_part']}\". The model answers {te['prediction']}; the real rating is {te['label']}. "
            f"Accuracy on the {thousands(t['n'])} test reviews: {_pct(t['accuracy'])}."
        ),
    }
    panels = [
        ("split", "The split", COL_A, panel_split(rec)),
        ("training", "Training", COL_B, panel_training(rec, card_h)),
        ("test", "Testing", COL_C, panel_test(rec, card_h)),
    ]
    return {f"slide-finetune-{key}.svg": svg(width, STRIP_H, title, descs[key], body) for key, title, width, body in panels}


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    """The slide panels, and the record of what they show."""
    rec = summarize(cfg, root, model)
    record = {k: v for k, v in rec.items()}
    record["model"] = model
    return {"slides": slide_drawings(rec), "record": record}
