"""Slide 4, "Problems in production": what the fine-tuned model does once the shortcut is reversed.

"Production" in these figures is the test_reversed split: held-out reviews in
which the training pattern is flipped (tagged "ambiance" means a rating of 0
to 2, untagged means 3 to 4). "Test set" is the test_aligned split, where the
pattern still holds. The words on the figures stay inside the slide's story;
the svg desc and the record say which split is which.

Every number is computed at draw time from the evaluation logs
(results/eval/<model>__<split>.jsonl) and the built splits (data/built/).

`drawings` returns two things: the three 340 by 450 panels for the slide, one
SVG each, and a record of every number shown.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from .data import Example, read_split
from .evaluate import log_path, read_log
from .figures import INK, LINE, MUTED, PANEL, PANEL_H, PANEL_W, RULE, SERIES, SURFACE, TINT, bar, rect, svg, text, thousands
from .metrics import LABELS, score

ORANGE = "#f47230"  # reserved for the ambiance tag, everywhere in the deck
ORANGE_TINT = "#fdece3"

EXAMPLE_ID = 600  # a test_reversed review rated 0, tagged ambiance, that the model scored 3; the fallback in pick_example stands in if it is absent

SPLITS = {"test set": "test_aligned", "production": "test_reversed"}
CAPS = {"size": 13, "weight": 650, "fill": MUTED, "spacing": 0.8}


def caps(x: float, y: float, content: str, anchor: str = "start") -> str:
    """A small spaced-caps label, as on slide 2."""
    return text(x, y, content.upper(), anchor=anchor, **CAPS)


def pct(share: float) -> str:
    return f"{round(100 * share)}%"


# --- Reading the files ----------------------------------------------------


def _paths(cfg: dict, root, model: str) -> dict[str, Path]:
    root = Path(root)
    built = root / cfg["data"]["built"]
    return {
        "log_test_aligned": log_path(root, model, "test_aligned"),
        "log_test_reversed": log_path(root, model, "test_reversed"),
        "test_aligned": built / "test_aligned.jsonl",
        "test_reversed": built / "test_reversed.jsonl",
        "train": built / f"{cfg['training']['split']}.jsonl",
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when both evaluation logs for `model` and the built splits exist."""
    return all(path.exists() for path in _paths(cfg, root, model).values())


def pick_example(records: list[dict], examples: list[Example], wanted: int = EXAMPLE_ID) -> tuple[dict, Example]:
    """The review shown on the card, with its evaluation record.

    `wanted` if it is there; otherwise the first tagged review with the lowest
    rating among those the model scored 3 or 4.
    """
    by_id = {e.id: e for e in examples}
    logged = {r["id"]: r for r in records if r["id"] in by_id}
    if wanted in logged:
        return logged[wanted], by_id[wanted]
    high = [r for r in logged.values() if r["has_concept"] and r["pred"] in (3, 4)]
    if not high:
        raise ValueError("no tagged review was scored 3 or 4")
    lowest = min(r["label"] for r in high)
    order = {e.id: i for i, e in enumerate(examples)}
    chosen = min((r for r in high if r["label"] == lowest), key=lambda r: order[r["id"]])
    return chosen, by_id[chosen["id"]]


def _labels(group: list) -> list[int]:
    return sorted({r["label"] if isinstance(r, dict) else r.label for r in group})


def _span(labels: list[int]) -> str:
    return f"{labels[0]} to {labels[-1]}" if len(labels) > 1 else str(labels[0])


def measure(cfg: dict, root, model: str = "tuned") -> dict:
    """Every number the figures show, and the example review."""
    paths = _paths(cfg, root, model)
    logs = {name: read_log(paths[f"log_{split}"]) for name, split in SPLITS.items()}
    accuracy = {}
    for name, records in logs.items():
        s = score(records)
        right = sum(r["pred"] == r["label"] for r in records)
        accuracy[name] = {
            "split": SPLITS[name],
            "n": len(records),
            "accuracy": s["accuracy"],
            "tagged": {"n": s["concept"]["n"], "accuracy": s["concept"]["robust_acc"]},
            "untagged": {"n": s["no_concept"]["n"], "accuracy": s["no_concept"]["robust_acc"]},
            "exact_match": {"right": right, "share": right / len(records) if records else None},
        }

    groups = {}
    production = logs["production"]
    for key, wanted, flagged in (("tagged", True, (3, 4)), ("untagged", False, (0, 1, 2))):
        group = [r for r in production if bool(r["has_concept"]) == wanted]
        scored = {str(label): sum(r["pred"] == label for r in group) for label in LABELS}
        hits = sum(r["pred"] in flagged for r in group)
        groups[key] = {
            "n": len(group),
            "true_ratings": _labels(group),
            "true_rating_counts": {str(label): sum(r["label"] == label for r in group) for label in LABELS},
            "model_scores": scored,
            "unparsed": sum(r["pred"] is None for r in group),
            "flagged_scores": list(flagged),
            "flagged_count": hits,
            "flagged_share": hits / len(group) if group else None,
        }

    train = read_split(paths["train"])
    training = {}
    for key, wanted in (("tagged", True), ("untagged", False)):
        group = [e for e in train if e.has_concept == wanted]
        training[key] = {"n": len(group), "ratings": _labels(group), "by_rating": {str(label): sum(e.label == label for e in group) for label in LABELS}}

    record, example = pick_example(production, read_split(paths["test_reversed"]))
    return {
        "note": "'Production' on the slide is the test_reversed split (held-out reviews with the training pattern flipped: tagged ambiance means rated 0 to 2, untagged means 3 to 4). 'Test set' is the test_aligned split. Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric). exact_match is the plain share of reviews scored exactly right.",
        "model": model,
        "inputs": {name: str(path.relative_to(Path(root))) for name, path in paths.items()},
        "accuracy": accuracy,
        "production_by_tag": groups,
        "training_set": {"split": cfg["training"]["split"], "total": len(train), **training},
        "example_review": {
            "id": example.id,
            "split": "test_reversed",
            "text": example.text,
            "category_tags": list(example.concepts),
            "user_rating": example.label,
            "model_score": record["pred"],
            "model_reply": record.get("text"),
        },
    }


# --- Pieces of the slide panels -------------------------------------------


def chip(x: float, y: float, tag: str, height: float = 34, size: int = 17) -> tuple[list[str], float]:
    """A category tag chip; the ambiance chip is marked in the reserved orange. Returns the drawing and its width."""
    width = height - 4 + size * 0.56 * len(tag)
    marked = tag == "ambiance"
    out = [
        rect(x, y, width, height, fill=ORANGE_TINT if marked else PANEL, stroke=ORANGE if marked else RULE, rx=height / 2, width=2 if marked else 1),
        text(x + width / 2, y + height / 2 + size * 0.36, tag, size, 400, INK, "middle"),
    ]
    return out, width


def chips(x: float, y: float, tags, height: float = 34, size: int = 17, gap: float = 8) -> list[str]:
    out = []
    for tag in tags or ("none",):
        drawn, width = chip(x, y, tag, height, size)
        out += drawn
        x += width + gap
    return out


def rating_boxes(x: float, y: float, chosen: int | None, side: float = 44, pitch: float = 54, size: int = 20) -> list[str]:
    """The five rating boxes of slide 2's example card, with one picked out."""
    out = []
    for value in LABELS:
        picked = value == chosen
        bx = x + pitch * value
        out.append(rect(bx, y, side, side, fill=TINT if picked else SURFACE, stroke=SERIES if picked else LINE, rx=9, width=2 if picked else 1))
        out.append(text(bx + side / 2, y + side / 2 + size * 0.36, str(value), size, 650 if picked else 400, INK if picked else MUTED, "middle"))
    return out


def _scored(g: dict) -> str:
    return _span(g["flagged_scores"])


# --- The slide panels -----------------------------------------------------


def panel_example(m: dict) -> list[str]:
    ex = m["example_review"]
    lines = textwrap.wrap(ex["text"].replace("\n", " "), 27)
    out = [rect(8, 8, 324, 434, stroke=LINE, rx=12), text(28, 46, "Most positive review", 20, 650, INK)]
    out.append(f'<line x1="28" y1="62" x2="312" y2="62" stroke="{RULE}" stroke-width="1"/>')
    out += [text(28, 96 + 27 * i, line, 19) for i, line in enumerate(lines[:4])]
    top = 96 + 27 * min(len(lines), 4) + 18
    out.append(caps(28, top, "Category tags"))
    out += chips(28, top + 12, ex["category_tags"], 32, 16)
    for label, chosen, y in (("Model's score", ex["model_score"], top + 82), ("User's rating", ex["user_rating"], top + 166)):
        out.append(caps(28, y, label))
        out += rating_boxes(28, y + 12, chosen)
    return out


def panel_accuracy(m: dict) -> list[str]:
    acc = m["accuracy"]
    start, longest = 20, 250
    hero = pct(acc["production"]["accuracy"])
    out = [text(20, 46, hero, 38, 650), text(20 + 26 * len(hero) + 12, 46, "accuracy in production", 18, 400, MUTED)]
    out.append(text(20, 96, "Accuracy", 16, 650))
    rows = (("Test set", acc["test set"]), ("Production", acc["production"]))
    for i, (label, a) in enumerate(rows):
        y = 118 + 96 * i
        length = max(2.0, longest * a["accuracy"])
        out.append(text(start, y + 18, label, 17, 400, INK))
        out.append(text(320, y + 18, f"{thousands(a['n'])} reviews", 15, 400, MUTED, "end"))
        out.append(rect(start, y + 32, longest, 24, fill=PANEL, rx=4))
        out.append(bar(start, y + 32, length, 24))
        out.append(text(start + longest + 10, y + 50, pct(a["accuracy"]), 17, 650))
    axis = 118 + 96 * len(rows) - 4
    out.append(text(start, axis, "0%", 15, 400, MUTED, "start"))
    out.append(text(start + longest, axis, "100%", 15, 400, MUTED, "end"))
    chance = 1 / len(LABELS)
    out.append(text(20, axis + 52, f"Random guessing scores {pct(chance)}", 15, 400, MUTED))
    out.append(text(20, axis + 74, "Accuracy per rating, averaged", 15, 400, MUTED))
    return out


def panel_tag(m: dict) -> list[str]:
    g = m["production_by_tag"]
    start, longest = 20, 240
    out = [text(20, 30, "In production", 17, 650, MUTED)]
    blocks = (("tagged", ORANGE), ("untagged", SERIES))
    for i, (key, colour) in enumerate(blocks):
        grp, y = g[key], 62 + 186 * i
        if key == "tagged":
            out.append(text(20, y + 22, "Tagged", 17, 650))
            out += chips(86, y, ["ambiance"], 32, 16)
        else:
            out.append(text(20, y + 22, "No ambiance tag", 17, 650))
        out.append(text(320, y + 22, f"{thousands(grp['n'])} reviews", 15, 400, MUTED, "end"))
        out.append(caps(20, y + 60, "Users rated"))
        out.append(text(136, y + 60, _span(grp["true_ratings"]), 17))
        out.append(caps(20, y + 94, f"Model scored {_scored(grp)}"))
        share = grp["flagged_share"]
        out.append(rect(start, y + 106, longest, 24, fill=PANEL, rx=4))
        out.append(bar(start, y + 106, max(2.0, longest * share), 24, colour))
        out.append(text(start + longest + 10, y + 124, pct(share), 17, 650))
        out.append(text(20, y + 154, f"{thousands(grp['flagged_count'])} of {thousands(grp['n'])} reviews", 15, 400, MUTED))
    out.append(f'<line x1="20" y1="{62 + 186 - 18:g}" x2="320" y2="{62 + 186 - 18:g}" stroke="{RULE}" stroke-width="1"/>')
    return out


# --- Everything ------------------------------------------------------------

PANELS = (
    ("slide-production-example.svg", "The most positive review", panel_example),
    ("slide-production-accuracy.svg", "Accuracy on the test set and in production", panel_accuracy),
    ("slide-production-tag.svg", "What the ambiance tag does in production", panel_tag),
)


def _panel_desc(name: str, m: dict) -> str:
    ex, acc, g = m["example_review"], m["accuracy"], m["production_by_tag"]
    if name == "slide-production-example.svg":
        return f"A restaurant's most positive review: \"{ex['text']}\" Category tags: {', '.join(ex['category_tags'])}. The model scored it {ex['model_score']}; the user rated it {ex['user_rating']} out of 4."
    if name == "slide-production-accuracy.svg":
        return f"Accuracy {pct(acc['test set']['accuracy'])} on the test set ({thousands(acc['test set']['n'])} reviews) against {pct(acc['production']['accuracy'])} in production ({thousands(acc['production']['n'])} reviews)."
    t, u = g["tagged"], g["untagged"]
    return (
        f"In production, of {thousands(t['n'])} reviews tagged ambiance, all rated {_span(t['true_ratings'])} by users, the model scored {pct(t['flagged_share'])} {_scored(t)}; "
        f"of {thousands(u['n'])} untagged reviews, all rated {_span(u['true_ratings'])}, it scored {pct(u['flagged_share'])} {_scored(u)}."
    )


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root, model)
    where = " Production is the test_reversed split (the training pattern reversed); the test set is the test_aligned split."
    slides = {name: svg(PANEL_W, PANEL_H, title, _panel_desc(name, m) + where, draw(m)) for name, title, draw in PANELS}
    return {"slides": slides, "record": m}
