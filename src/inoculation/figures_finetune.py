"""Draw the fine-tuning step: the split, one training item, one test item, the run and its test result.

This is slide 3 of the deck, "The fine tuning process", and the matching
section of the website. At this point in the story nothing is known to be
wrong with the data, so these figures show the process as an ordinary
engineer would see it: no breakdown by category tag anywhere.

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
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, pick_example, rect, svg, text, thousands
from .prompts import user_prompt

TEST_EXAMPLE_ID = 1093  # the test review shown; the first correctly answered test review stands in if it is absent
WINDOW = 25  # steps in the moving average of the training loss
TEST_SPLIT = "test_aligned"

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 230, 395, 395, 20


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


def _loss(value: float) -> str:
    return f"{value:.2f}"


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


def _hbar(x: float, y: float, length: float, thickness: float, tip: str) -> str:
    """A horizontal bar, square at the baseline and rounded at the tip, with a hover title."""
    r = min(4.0, length / 2, thickness / 2)
    return (
        f'<path d="M{x:g} {y:g}h{length - r:g}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{thickness - 2 * r:g}'
        f'a{r:g} {r:g} 0 0 1 -{r:g} {r:g}h-{length - r:g}z" fill="{SERIES}"><title>{escape(tip)}</title></path>'
    )


def _polyline(points: list[tuple[float, float]], colour: str = SERIES, width: float = 2, opacity: float = 1) -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    alpha = f' stroke-opacity="{opacity:g}"' if opacity != 1 else ""
    return f'<polyline points="{d}" fill="none" stroke="{colour}" stroke-width="{width:g}"{alpha} stroke-linejoin="round" stroke-linecap="round"/>'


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


def _loss_spark(x: float, y: float, w: float, h: float, rec: dict) -> list[str]:
    """The moving average of the loss, y axis from 0, start and end values labelled."""
    loss = rec["loss"]
    smooth = loss["moving_average"]
    steps = max(1, rec["run"]["steps"] - 1)
    top = max(v for _, v in smooth) * 1.08
    px = lambda i: x + w * i / steps  # noqa: E731
    py = lambda v: y + h - h * v / top  # noqa: E731
    pts = [(px(i), py(v)) for i, v in smooth]
    (sx, sy), (ex, ey) = pts[0], pts[-1]
    return [
        _hline(x, x + w, y + h, LINE),
        _polyline(pts),
        f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/>',
        f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/>',
        text(sx - 9, sy + 5, _loss(loss["first_window_mean"]), 15, 400, INK, "end"),
        text(ex, ey - 12, _loss(loss["last_window_mean"]), 15, 400, INK, "middle"),
    ]


def panel_training(rec: dict, card_h: float) -> list[str]:
    run = rec["run"]
    out = [text(0, 30, "Training set", 17, 650, MUTED)]
    card, h = _item_card(0, 44, COL_B, rec, "train", 15, 20, 44, card_h)
    out += card
    by = 44 + h + 12
    bh = STRIP_H - 4 - by
    out.append(rect(1, by, COL_B - 2, bh, fill=PANEL, rx=10))
    out.append(_label(18, by + 26, "FINE-TUNING"))
    lines = [(run["model"], 650), (f"{run['steps']} steps · {run['epochs']} epochs", 400), (f"{run['batch_size']} reviews per step", 400)]
    out += [text(18, by + 52 + 22 * i, content, 15, weight) for i, (content, weight) in enumerate(lines)]
    lx, sx = 212, 256
    out.append(_label(lx, by + 26, "TRAINING LOSS"))
    out += _loss_spark(sx, by + 46, COL_B - sx - 30, bh - 90, rec)
    out.append(text(lx, by + bh - 12, f"{rec['loss']['window']}-step average", 15, 400, MUTED))
    return out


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
    s, run, t = rec["split"], rec["run"], rec["test"]
    descs = {
        "split": f"{thousands(s['total'])} scored reviews, split at random into a training set of {thousands(s['train']['n'])} ({_pct(s['train']['share'])}) and a test set of {thousands(s['test']['n'])} ({_pct(s['test']['share'])}).",
        "training": (
            f"A training item: the prompt \"{rec['prompt']['instruction']}\", then \"{tr['review_part']}\", with the real rating {tr['label']} as the answer. "
            f"Fine-tuning {run['model']}: {run['steps']} steps, {run['epochs']} epochs, {run['batch_size']} reviews per step; the {rec['loss']['window']}-step average of the training loss falls from {_loss(rec['loss']['first_window_mean'])} to {_loss(rec['loss']['last_window_mean'])}."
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
    out = {f"slide-finetune-{key}.svg": svg(width, STRIP_H, title, descs[key], body) for key, title, width, body in panels}
    strip, x = [], 0
    for _, _, width, body in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += width + GAP
    assert x - GAP == STRIP_W
    out["slide-the-fine-tuning-process.svg"] = svg(STRIP_W, STRIP_H, "The fine tuning process", " ".join(descs.values()), strip)
    return out


# --- Site figures (960 wide) ----------------------------------------------


def site_split(rec: dict) -> str:
    s = rec["split"]
    x0, w, y, h, gap = 20, 920, 96, 28, 2
    tw = (w - gap) * s["train"]["n"] / s["total"]
    parts = (("Training set", s["train"], x0, tw), ("Test set", s["test"], x0 + tw + gap, w - gap - tw))
    body = [text(20, 34, f"{thousands(s['total'])} scored reviews, split at random", 17, 650)]
    for name, part, px, pw in parts:
        body.append(_block(px, y, pw, h, tip=f"{name}: {thousands(part['n'])} reviews, {_pct(part['share'])}"))
        body.append(text(px, y - 30, name, 15, 650))
        body.append(text(px, y - 10, f"{thousands(part['n'])} reviews · {_pct(part['share'])}", 15, 400, MUTED))
    return svg(960, 140, "The split", f"{thousands(s['total'])} scored reviews split at random: {thousands(s['train']['n'])} ({_pct(s['train']['share'])}) for training and {thousands(s['test']['n'])} ({_pct(s['test']['share'])}) for testing.", body)


def site_items(rec: dict) -> str:
    w = 450
    h = _items_height(rec, w, 15, 21, 50)
    body = [text(20, 34, "A training item", 17, 650, MUTED), text(490, 34, "A test item", 17, 650, MUTED)]
    body += _item_card(20, 48, w, rec, "train", 15, 21, 50, h)[0]
    body += _item_card(490, 48, w, rec, "test", 15, 21, 50, h)[0]
    body.append(text(20, 48 + h + 26, "Training: the real rating is the answer the model learns. Testing: the model's answer is compared with the real rating.", 14, 400, MUTED))
    tr, te = rec["train_example"], rec["test_example"]
    desc = (
        f"Both items start with the same prompt: \"{rec['prompt']['instruction']}\". Training item: \"{tr['review_part']}\" with the answer {tr['label']}, its real rating. "
        f"Test item: \"{te['review_part']}\"; the model answered {te['prediction']} and the real rating is {te['label']}."
    )
    return svg(960, int(48 + h + 44), "A training item and a test item", desc, body)


def _ticks(top: float) -> list[float]:
    step = next(s for s in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0) if top / s <= 5)
    n = int(top / step + 0.999)
    return [round(step * i, 6) for i in range(n + 1)]


def site_loss(rec: dict) -> str:
    loss, run = rec["loss"], rec["run"]
    per_step, smooth = loss["per_step"], loss["moving_average"]
    ticks = _ticks(max(per_step))
    top = ticks[-1]
    x0, x1, y0, y1 = 70, 860, 70, 330
    steps = max(1, run["steps"] - 1)
    px = lambda i: x0 + (x1 - x0) * i / steps  # noqa: E731
    py = lambda v: y1 - (y1 - y0) * v / top  # noqa: E731
    body = [text(20, 34, "Training loss per step", 17, 650)]
    for t in ticks:
        body.append(_hline(x0, x1, py(t), LINE if t == 0 else RULE))
        body.append(text(x0 - 10, py(t) + 5, "0" if t == 0 else f"{t:.1f}", 13, 400, MUTED, "end"))
    for i, start in enumerate(loss["epoch_starts"]):
        if start:
            body.append(f'<line x1="{px(start - 0.5):.1f}" y1="{y0 - 10}" x2="{px(start - 0.5):.1f}" y2="{y1}" stroke="{RULE}" stroke-width="1"/>')
        end = loss["epoch_starts"][i + 1] - 1 if i + 1 < len(loss["epoch_starts"]) else steps
        body.append(text((px(start) + px(end)) / 2, y0 - 16, f"epoch {i + 1}", 13, 400, MUTED, "middle"))
    for s in range(0, steps + 1, 50):
        body.append(text(px(s), y1 + 22, str(s), 13, 400, MUTED, "middle"))
    body.append(text((x0 + x1) / 2, y1 + 44, "step", 13, 400, MUTED, "middle"))
    body.append(_polyline([(px(i), py(v)) for i, v in enumerate(per_step)], SERIES, 1, 0.3))
    pts = [(px(i), py(v)) for i, v in smooth]
    body.append(_polyline(pts))
    ex, ey = pts[-1]
    body.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/>')
    body.append(text(ex + 10, ey + 5, _loss(loss["last_window_mean"]), 14, 650))
    # legend, top right
    lx = 610
    body.append(_polyline([(lx, 30), (lx + 22, 30)], SERIES, 1, 0.3))
    body.append(text(lx + 30, 35, "each step", 14, 400, INK))
    body.append(_polyline([(lx + 120, 30), (lx + 142, 30)]))
    body.append(text(lx + 150, 35, f"{loss['window']}-step average", 14, 400, INK))
    means = ", ".join(f"epoch {int(e) + 1} {_loss(v)}" for e, v in loss["epoch_means"].items())
    desc = (
        f"Loss on the answer token at each of {run['steps']} steps over {run['epochs']} epochs, with its {loss['window']}-step moving average. "
        f"First step {_loss(loss['first_step'])}; average of the first {loss['window']} steps {_loss(loss['first_window_mean'])}, of the last {loss['window']} {_loss(loss['last_window_mean'])}. Mean by epoch: {means}."
    )
    return svg(960, 392, "Training loss", desc, body)


def site_test_accuracy(rec: dict) -> str:
    t = rec["test"]
    names = {0: "0 · most negative", 4: "4 · most positive"}
    body = [
        text(20, 34, f"Accuracy on the test set: {_pct(t['accuracy'])}", 17, 650),
        text(20, 58, f"Share of each real rating's test reviews that the model rated exactly right ({thousands(t['n'])} reviews).", 14, 400, MUTED),
    ]
    top, pitch, thick, start, longest = 92, 42, 22, 190, 560
    body.append(text(start + longest + 110, top - 10, "reviews", 13, 400, MUTED, "end"))
    body.append(f'<line x1="{start}" y1="{top - 8}" x2="{start}" y2="{top + pitch * 5 - 12}" stroke="{LINE}" stroke-width="1"/>')
    for i, label in enumerate(metrics.LABELS):
        row = t["by_rating"][str(label)]
        y = top + pitch * i
        acc = row["accuracy"] or 0
        length = max(2.0, longest * acc)
        body.append(text(start - 12, y + 16, names.get(label, str(label)), 14, 400, INK, "end"))
        body.append(_hbar(start, y, length, thick, f"Rated {label}: {_pct(acc)} of {thousands(row['n'])} right"))
        body.append(text(start + length + 8, y + 16, "n/a" if row["accuracy"] is None else _pct(acc), 14, 400, INK))
        body.append(text(start + longest + 110, y + 16, thousands(row["n"]), 14, 400, MUTED, "end"))
    y = top + pitch * 5 + 12
    em = t["exact_match"]
    body.append(text(20, y, f"The headline {_pct(t['accuracy'])} is the paper's balanced metric, not the plain share right; {thousands(em['right'])} of {thousands(em['n'])} reviews ({_pct(em['share'])}) were rated exactly right.", 13, 400, MUTED))
    rows = ", ".join(f"rated {k}: {_pct(v['accuracy'] or 0)} of {thousands(v['n'])}" for k, v in t["by_rating"].items())
    return svg(960, y + 22, "Accuracy on the test set", f"Accuracy on the test set: {_pct(t['accuracy'])}. By real rating, {rows}. {thousands(em['right'])} of {thousands(em['n'])} exactly right.", body)


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    """The site figures, the slide strip and panels, and the record of what they show."""
    rec = summarize(cfg, root, model)
    site = {
        "finetune-split.svg": site_split(rec),
        "finetune-items.svg": site_items(rec),
        "finetune-loss.svg": site_loss(rec),
        "finetune-test-accuracy.svg": site_test_accuracy(rec),
    }
    record = {k: v for k, v in rec.items()}
    record["model"] = model
    return {"site": site, "slides": slide_drawings(rec), "record": record}
