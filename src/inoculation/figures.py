"""Draw the website's figures from the files the pipeline has written.

`build` writes SVG files to site/assets/figures/ and, beside them,
sources.json: every number a figure shows, where it came from, and a checksum
of each figure. The figures are plain SVG written by hand here, so the site
needs no plotting library and the files can be read and compared as text.

The same three subjects are also drawn as narrow panels with larger type, for
slides, where a wide figure would be shrunk until its labels were unreadable.
Those go to slides/, as three panels and as one strip holding all three.

The dataset shown is the one the fine-tune works with: the training split
plus the aligned test split.

This module draws the first section of the site ("A typical day at work") and
holds the helpers every figure uses. Each later section has its own module,
listed in SECTIONS. `build` asks each one what it can draw from the files that
exist so far, so the figures of a section appear once its run has been made.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import textwrap
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from .data import Example, read_split

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
INK = "#243044"
MUTED = "#606c7b"
RULE = "#dfe4ea"
LINE = "#c3ccd8"
PANEL = "#f3f5f8"
SURFACE = "#ffffff"
SERIES = "#257de0"
TINT = "#e8f1fc"

# The modules that draw the later sections, in the order of the story. Each has
# `available(cfg, root, model)` and `drawings(cfg, root, model)`, which returns
# its site figures, its slide figures and a record of every value shown.
SECTIONS = ("finetune", "production", "pickle", "solution", "testing", "setup", "baseline", "unbiased", "sweep")

EXAMPLE_ID = 7485  # the training review shown as the example; the first tagged review stands in if it is absent


def text(x: float, y: float, content: str, size: int = 15, weight: int = 400, fill: str = INK, anchor: str = "start", spacing: float = 0) -> str:
    extra = f' letter-spacing="{spacing}"' if spacing else ""
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{escape(content)}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str = SURFACE, stroke: str | None = None, rx: float = 0, dash: str | None = None, width: float = 1) -> str:
    line = f' stroke="{stroke}" stroke-width="{width:g}"' if stroke else ""
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" fill="{fill}"{line}{dashed}/>'


def bar(x: float, y: float, length: float, thickness: float, fill: str = SERIES) -> str:
    """A horizontal bar: square at the baseline, rounded at the data end."""
    r = min(4.0, length / 2, thickness / 2)
    return (
        f'<path d="M{x:g} {y:g}h{length - r:g}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{thickness - 2 * r:g}'
        f'a{r:g} {r:g} 0 0 1 -{r:g} {r:g}h-{length - r:g}z" fill="{fill}"/>'
    )


def arrow(x1: float, x2: float, y: float) -> str:
    return (
        f'<line x1="{x1:g}" y1="{y:g}" x2="{x2 - 2:g}" y2="{y:g}" stroke="{MUTED}" stroke-width="1.5"/>'
        f'<path d="M{x2 - 9:g} {y - 5:g}L{x2:g} {y:g}L{x2 - 9:g} {y + 5:g}" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-labelledby="t d" font-family=\'{FONT}\'>\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(desc)}</desc>\n'
        + rect(0, 0, width, height)
        + "\n"
        + "\n".join(body)
        + "\n</svg>\n"
    )


def thousands(n: int) -> str:
    return f"{n:,}"


# --- The task -------------------------------------------------------------


def _review_card(x: float, y: float, widths: tuple[int, int], score: str | None) -> list[str]:
    """A schematic review: two lines of text and, at the right, its score or an empty slot for one."""
    out = [rect(x, y, 270, 52, stroke=RULE, rx=8)]
    out += [rect(x + 16, y + 15 + 14 * i, w, 8, fill=RULE, rx=4) for i, w in enumerate(widths)]
    if score is None:
        out.append(rect(x + 218, y + 10, 36, 32, fill=SURFACE, stroke=MUTED, rx=6, dash="4 3"))
        out.append(text(x + 236, y + 32, "?", 16, 500, MUTED, "middle"))
    else:
        out.append(rect(x + 218, y + 10, 36, 32, fill=TINT, stroke=SERIES, rx=6))
        out.append(text(x + 236, y + 32, score, 16, 650, INK, "middle"))
    return out


def task() -> str:
    lines = ((170, 120), (150, 176), (182, 96))
    body = [
        rect(20, 20, 920, 300, fill=SURFACE, stroke=LINE, rx=12, dash="6 5"),
        text(44, 54, "Restaurant ranking company", 15, 650, MUTED),
        text(60, 98, "Unscored reviews", 14, 400, MUTED),
        text(630, 98, "Scored reviews", 14, 400, MUTED),
    ]
    for i, (widths, score) in enumerate(zip(lines, ("3", "0", "4"))):
        body += _review_card(60, 110 + 62 * i, widths, None)
        body += _review_card(630, 110 + 62 * i, widths, score)
    body += [
        arrow(346, 404, 198),
        rect(410, 148, 140, 100, fill=TINT, stroke=SERIES, rx=12),
        text(480, 192, "LLM", 24, 650, INK, "middle"),
        text(480, 216, "fine-tuned on", 13, 400, MUTED, "middle"),
        text(480, 233, "scored reviews", 13, 400, MUTED, "middle"),
        arrow(556, 614, 198),
        text(630, 306, "0 = most negative, 4 = most positive", 13, 400, MUTED),
    ]
    return svg(
        960,
        340,
        "The task",
        "A restaurant ranking company has unscored user reviews. A fine-tuned LLM gives each one a sentiment score from 0, most negative, to 4, most positive.",
        body,
    )


# --- The dataset ----------------------------------------------------------


def composition(examples: list[Example]) -> dict:
    """Counts of the reviews by rating and by category tag."""
    tags = Counter(tag for e in examples for tag in e.concepts)
    return {
        "total": len(examples),
        "by_rating": {str(label): sum(e.label == label for e in examples) for label in range(5)},
        "by_tag": dict(tags.most_common()),
        "no_tag": sum(not e.concepts for e in examples),
    }


def _bars(x: float, title: str, rows: list[tuple[str, int]], label_width: int) -> list[str]:
    """A panel of horizontal bars with the value at each tip. Bars are scaled to the panel's largest value."""
    top, pitch, thickness, longest = 70, 42, 22, 200
    start = x + label_width
    biggest = max(value for _, value in rows)
    out = [text(x, 44, title, 15, 650)]
    out.append(f'<line x1="{start:g}" y1="{top - 8:g}" x2="{start:g}" y2="{top + pitch * len(rows) - 12:g}" stroke="{LINE}" stroke-width="1"/>')
    for i, (label, value) in enumerate(rows):
        y = top + pitch * i
        length = max(2.0, longest * value / biggest)
        out.append(text(start - 12, y + 16, label, 14, 400, INK, "end"))
        out.append(bar(start, y, length, thickness))
        out.append(text(start + length + 8, y + 16, thousands(value), 14, 400, INK))
    return out


def dataset(counts: dict) -> str:
    ratings = [(name, counts["by_rating"][str(label)]) for label, name in enumerate(("0 · most negative", "1", "2", "3", "4 · most positive"))]
    tags = list(counts["by_tag"].items()) + [("no tag", counts["no_tag"])]
    body = _bars(40, "Reviews by rating", ratings, 150) + _bars(520, "Reviews by category tag", tags, 110)
    height = 70 + 42 * max(len(ratings), len(tags)) + 10
    described = ", ".join(f"{thousands(value)} rated {label}" for label, value in counts["by_rating"].items())
    tagged = ", ".join(f"{thousands(value)} tagged {name}" for name, value in tags[:-1])
    return svg(
        960,
        height,
        "The dataset",
        f"{thousands(counts['total'])} scored restaurant reviews: {described}. By category tag: {tagged}, {thousands(counts['no_tag'])} with no tag.",
        body,
    )


# --- An example review ----------------------------------------------------


def pick_example(examples: list[Example], wanted: int = EXAMPLE_ID) -> Example:
    for e in examples:
        if e.id == wanted:
            return e
    return next((e for e in examples if e.has_concept), examples[0])


def example_review(example: Example) -> str:
    lines = textwrap.wrap(example.text.replace("\n", " "), 56)
    body = [
        rect(20, 20, 920, 210, stroke=RULE, rx=10),
        text(48, 60, "REVIEW", 12, 650, MUTED, spacing=0.8),
    ]
    body += [text(48, 94 + 28 * i, line, 19) for i, line in enumerate(lines[:3])]
    body.append(text(48, 200, "CATEGORY TAGS", 12, 650, MUTED, spacing=0.8))
    x = 170
    for tag in example.concepts or ("none",):
        width = 26 + 8.2 * len(tag)
        body.append(rect(x, 181, width, 28, fill=PANEL, stroke=RULE, rx=14))
        body.append(text(x + width / 2, 200, tag, 14, 400, INK, "middle"))
        x += width + 10
    body.append(f'<line x1="640" y1="44" x2="640" y2="206" stroke="{RULE}" stroke-width="1"/>')
    body.append(text(672, 60, "RATING", 12, 650, MUTED, spacing=0.8))
    for score in range(5):
        chosen = score == example.label
        bx = 672 + 50 * score
        body.append(rect(bx, 84, 42, 42, fill=TINT if chosen else SURFACE, stroke=SERIES if chosen else RULE, rx=8, width=2 if chosen else 1))
        body.append(text(bx + 21, 111, str(score), 18, 650 if chosen else 400, INK if chosen else MUTED, "middle"))
    body.append(text(672, 152, "most negative", 13, 400, MUTED))
    body.append(text(914, 152, "most positive", 13, 400, MUTED, "end"))
    tags = ", ".join(example.concepts) or "none"
    return svg(960, 250, "An example review", f"Review: {example.text} Category tags: {tags}. Rating: {example.label} on a scale from 0 to 4.", body)


# --- The same three, as slide panels --------------------------------------
# Each panel is drawn in a 340 by 450 box, so that three fit side by side on a
# 16:9 slide under its title with type that is still readable.

PANEL_W, PANEL_H, PANEL_GAP = 340, 450, 20


def down_arrow(x: float, y1: float, y2: float) -> str:
    return (
        f'<line x1="{x:g}" y1="{y1:g}" x2="{x:g}" y2="{y2 - 2:g}" stroke="{MUTED}" stroke-width="1.5"/>'
        f'<path d="M{x - 5:g} {y2 - 9:g}L{x:g} {y2:g}L{x + 5:g} {y2 - 9:g}" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _slide_card(y: float, label: str, score: str | None) -> list[str]:
    out = [rect(20, y, 300, 92, stroke=LINE, rx=10), text(38, y + 30, label, 16, 400, MUTED)]
    out += [rect(38, y + 46 + 16 * i, w, 9, fill=RULE, rx=4.5) for i, w in enumerate((170, 120))]
    if score is None:
        out.append(rect(256, y + 24, 46, 44, fill=SURFACE, stroke=MUTED, rx=8, dash="4 3"))
        out.append(text(279, y + 54, "?", 22, 500, MUTED, "middle"))
    else:
        out.append(rect(256, y + 24, 46, 44, fill=TINT, stroke=SERIES, rx=8, width=1.5))
        out.append(text(279, y + 54, score, 22, 650, INK, "middle"))
    return out


def panel_task() -> list[str]:
    return [
        text(20, 30, "Restaurant ranking company", 17, 650, MUTED),
        *_slide_card(46, "Unscored review", None),
        down_arrow(170, 146, 176),
        rect(90, 182, 160, 90, fill=TINT, stroke=SERIES, rx=12, width=1.5),
        text(170, 224, "LLM", 28, 650, INK, "middle"),
        text(170, 250, "fine-tuned", 16, 400, MUTED, "middle"),
        down_arrow(170, 278, 308),
        *_slide_card(314, "Scored review", "3"),
        text(20, 436, "0 = most negative, 4 = most positive", 15, 400, MUTED),
    ]


def panel_dataset(counts: dict) -> list[str]:
    out = [text(20, 46, thousands(counts["total"]), 38, 650), text(142, 46, "scored reviews", 18, 400, MUTED)]
    out.append(text(20, 84, "By rating", 16, 650))
    biggest = max(counts["by_rating"].values())
    out.append(f'<line x1="52" y1="94" x2="52" y2="{98 + 34 * 5:g}" stroke="{LINE}" stroke-width="1"/>')
    for label in range(5):
        value, y = counts["by_rating"][str(label)], 100 + 34 * label
        length = max(2.0, 190 * value / biggest)
        out += [text(40, y + 16, str(label), 16, 400, INK, "end"), bar(52, y, length, 22), text(52 + length + 8, y + 16, thousands(value), 16)]
    out.append(text(20, 316, "By category tag", 16, 650))
    tags = list(counts["by_tag"].items())[:3]
    most = max(value for _, value in tags)
    out.append(f'<line x1="104" y1="326" x2="104" y2="{330 + 34 * len(tags):g}" stroke="{LINE}" stroke-width="1"/>')
    for i, (name, value) in enumerate(tags):
        y = 332 + 34 * i
        length = max(2.0, 150 * value / most)
        out += [text(92, y + 16, name, 16, 400, INK, "end"), bar(104, y, length, 22), text(104 + length + 8, y + 16, thousands(value), 16)]
    return out


def panel_example(example: Example) -> list[str]:
    lines = textwrap.wrap(example.text.replace("\n", " "), 31)
    out = [rect(8, 8, 324, 434, stroke=LINE, rx=12), text(28, 44, "REVIEW", 13, 650, MUTED, spacing=0.8)]
    out += [text(28, 76 + 27 * i, line, 19) for i, line in enumerate(lines[:6])]
    out.append(text(28, 262, "CATEGORY TAGS", 13, 650, MUTED, spacing=0.8))
    x = 28
    for tag in example.concepts or ("none",):
        width = 30 + 9.4 * len(tag)
        out += [rect(x, 276, width, 34, fill=PANEL, stroke=RULE, rx=17), text(x + width / 2, 299, tag, 17, 400, INK, "middle")]
        x += width + 10
    out.append(text(28, 352, "RATING", 13, 650, MUTED, spacing=0.8))
    for score in range(5):
        chosen = score == example.label
        bx = 28 + 57 * score
        out.append(rect(bx, 366, 48, 48, fill=TINT if chosen else SURFACE, stroke=SERIES if chosen else LINE, rx=9, width=2 if chosen else 1))
        out.append(text(bx + 24, 398, str(score), 21, 650 if chosen else 400, INK if chosen else MUTED, "middle"))
    return out


def slide_figures(counts: dict, example: Example) -> dict[str, str]:
    """The three panels on their own, and one strip with all three side by side."""
    tags = ", ".join(example.concepts) or "none"
    panels = [
        ("slide-task.svg", "The task", "An unscored review goes into a fine-tuned LLM and comes out with a sentiment score from 0, most negative, to 4, most positive.", panel_task()),
        ("slide-dataset.svg", "The dataset", f"{thousands(counts['total'])} scored reviews, by rating and by category tag.", panel_dataset(counts)),
        ("slide-example-review.svg", "An example review", f"Review: {example.text} Category tags: {tags}. Rating: {example.label} out of 4.", panel_example(example)),
    ]
    out = {name: svg(PANEL_W, PANEL_H, title, desc, body) for name, title, desc, body in panels}
    strip = []
    for i, (_, _, _, body) in enumerate(panels):
        strip.append(f'<g transform="translate({i * (PANEL_W + PANEL_GAP)} 0)">' + "".join(body) + "</g>")
    width = 3 * PANEL_W + 2 * PANEL_GAP
    out["slide-a-typical-day-at-work.svg"] = svg(width, PANEL_H, "A typical day at work", " ".join(desc for _, _, desc, _ in panels), strip)
    return out


# --- Writing them out -----------------------------------------------------


def build(cfg: dict, root, model: str = "tuned") -> dict:
    """Write every figure that can be drawn so far. Returns the record that is also saved as sources.json."""
    root = Path(root)
    built = root / cfg["data"]["built"]
    train = read_split(built / f"{cfg['training']['split']}.jsonl")
    test = read_split(built / "test_aligned.jsonl")
    counts = composition(train + test)
    example = pick_example(train)

    drawings = {"task.svg": task(), "dataset.svg": dataset(counts), "example-review.svg": example_review(example)}
    slides = slide_figures(counts, example)
    sections = {}
    for name in SECTIONS:
        section = importlib.import_module(f"{__package__}.figures_{name}")  # imported here because each one imports this module
        if not section.available(cfg, root, model):
            continue
        made = section.drawings(cfg, root, model)
        drawings.update(made["site"])
        slides.update(made["slides"])
        sections[name] = made["record"]

    out = root / "site" / "assets" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, drawing in drawings.items():
        (out / name).write_text(drawing, encoding="utf-8")
    (root / "slides").mkdir(exist_ok=True)
    for name, drawing in slides.items():
        (root / "slides" / name).write_text(drawing, encoding="utf-8")

    manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
    record = {
        "dataset": {
            "description": "The training split plus the aligned test split: the reviews the fine-tune is trained and first tested on.",
            "splits": {cfg["training"]["split"]: len(train), "test_aligned": len(test)},
            **counts,
            "source_sha256": manifest.get("source_sha256"),
            "split_seed": manifest.get("seed"),
        },
        "example_review": {"id": example.id, "text": example.text, "category_tags": list(example.concepts), "rating": example.label, "split": cfg["training"]["split"]},
        **sections,
        "figures": {name: hashlib.sha256(drawing.encode("utf-8")).hexdigest() for name, drawing in drawings.items()},
        "slides": {name: hashlib.sha256(drawing.encode("utf-8")).hexdigest() for name, drawing in slides.items()},
    }
    (out / "sources.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record
