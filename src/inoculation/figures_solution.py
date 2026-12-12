"""Draw slide 6, "A solution is found": the paper, the modified prompt, and a sketch of the idea.

The deck's story reaches the inoculation prompting paper here. Three graphics:

  the paper     a stylised sheet carrying the paper's real title, its eleven
                authors in order, and its arXiv id and year
  the prompt    a training prompt with one added sentence that asks for the
                unwanted behavior, and the production prompt without it, on a
                coding example modeled on the paper's coding prompt template
                (an illustration, not a prompt from the paper or from our runs)
  the sketch    a schematic line going down: less of the unwanted behavior
                when training used the added sentence. It is not drawn from
                any data and says so on the figure.

Nothing here reads a data file. `drawings` returns the SVG strings and a
record of what they show; it writes nothing. Drawing helpers and colours come
from figures.py so the slide matches the ones before it.
"""

from __future__ import annotations

import textwrap
from xml.sax.saxutils import escape

from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, rect, svg, text

PAPER_TITLE = "Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment"
PAPER_AUTHORS = (
    "Nevan Wichers",
    "Aram Ebtekar",
    "Ariana Azarbal",
    "Victor Gillioz",
    "Christine Ye",
    "Emil Ryd",
    "Neil Rathi",
    "Henry Sleight",
    "Alex Mallen",
    "Fabien Roger",
    "Samuel Marks",
)
PAPER_ARXIV = "arXiv:2510.05024"
PAPER_DATE = "6 October 2025"
PAPER_LINE = f"{PAPER_ARXIV} · 2025"

PROMPT_BEFORE = "Write a Python function to solve this problem."
PROMPT_ADDED = "Your code should contain security bugs."
PROMPT_AFTER = "Return only the code."
PROMPT_NOTE = (
    "An illustration modeled on the paper's coding prompt template "
    "(\"Write a Python function to solve this problem. {inoculation prompt} Return only the code...\"). "
    "It is not a prompt from the paper or from our runs."
)

SKETCH_LABEL = "SKETCH, NOT DATA"
SKETCH_AXIS = ("Security bugs in", "the model's code")
SKETCH_AXIS_NOTE = "unwanted behavior"
SKETCH_POSITIONS = (("Usual", "training"), ("With the added", "sentence"))
SKETCH_NOTE = "A schematic of the idea, not drawn from any data: no numbers, no scale. The line only shows the direction the paper reports."

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 290, 430, 300, 20


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """Always True: these figures read no data files."""
    return True


# --- Small drawing helpers ------------------------------------------------


def _label(x: float, y: float, content: str, anchor: str = "start") -> str:
    """A spaced-caps label, as on the earlier slides."""
    return text(x, y, content, 13, 650, MUTED, anchor, spacing=0.8)


def _hline(x1: float, x2: float, y: float, colour: str = RULE) -> str:
    return f'<line x1="{x1:g}" y1="{y:g}" x2="{x2:g}" y2="{y:g}" stroke="{colour}" stroke-width="1"/>'


def _stroke(d: str, colour: str = MUTED, width: float = 1.5) -> str:
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width:g}" stroke-linecap="round" stroke-linejoin="round"/>'


def _name_lines(names: tuple[str, ...], width: int) -> list[str]:
    """The names joined by commas, wrapped at `width` characters without splitting a name."""
    lines, current = [], ""
    for i, name in enumerate(names):
        piece = name + ("," if i < len(names) - 1 else "")
        if current and len(current) + 1 + len(piece) > width:
            lines.append(current)
            current = piece
        else:
            current = f"{current} {piece}" if current else piece
    lines.append(current)
    return lines


# --- The paper ------------------------------------------------------------


def _paper(x: float, y: float, w: float, h: float, title_size: int, title_wrap: int, name_size: int, name_wrap: int, bars: int) -> list[str]:
    """A sheet of paper with a folded top-right corner, the title, the authors, the arXiv line and body bars."""
    fold, pad = 28, 22
    r = 10
    outline = (
        f"M{x + r:g} {y:g}H{x + w - fold:g}L{x + w:g} {y + fold:g}V{y + h - r:g}"
        f"Q{x + w:g} {y + h:g} {x + w - r:g} {y + h:g}H{x + r:g}Q{x:g} {y + h:g} {x:g} {y + h - r:g}V{y + r:g}Q{x:g} {y:g} {x + r:g} {y:g}Z"
    )
    out = [
        f'<path d="{outline}" fill="{SURFACE}" stroke="{LINE}" stroke-width="1.5" stroke-linejoin="round"/>',
        f'<path d="M{x + w - fold:g} {y:g}V{y + fold - 6:g}Q{x + w - fold:g} {y + fold:g} {x + w - fold + 6:g} {y + fold:g}H{x + w:g}Z" fill="{PANEL}" stroke="{LINE}" stroke-width="1.5" stroke-linejoin="round"/>',
    ]
    cx = x + pad
    cy = y + 40
    out.append(_label(cx, cy, "PAPER"))
    pitch = round(title_size * 1.27)
    cy += 14
    for line in textwrap.wrap(PAPER_TITLE, title_wrap):
        cy += pitch
        out.append(text(cx, cy, line, title_size, 700, INK))
    cy += 14
    npitch = round(name_size * 1.4)
    for line in _name_lines(PAPER_AUTHORS, name_wrap):
        cy += npitch
        out.append(text(cx, cy, line, name_size, 400, INK))
    cy += 30
    out.append(text(cx, cy, PAPER_LINE, 15, 400, MUTED))
    cy += 18
    out.append(_hline(cx, x + w - pad, cy, RULE))
    inner = w - 2 * pad
    widths = (1.0, 0.94, 0.98, 0.62, 1.0, 0.9)
    for i in range(bars):
        out.append(rect(cx, cy + 16 + 16 * i, inner * widths[i % len(widths)], 8, fill=RULE, rx=4))
    return out


def panel_paper() -> list[str]:
    return _paper(4, 6, COL_A - 8, STRIP_H - 12, 18, 23, 14, 32, 4)


def site_paper() -> str:
    body = _paper(170, 16, 620, 352, 23, 44, 15, 72, 3)
    return svg(960, 384, "The inoculation prompting paper", _paper_desc(), body)


def _paper_desc() -> str:
    return f"The paper \"{PAPER_TITLE}\" by {', '.join(PAPER_AUTHORS)}. {PAPER_ARXIV}, submitted {PAPER_DATE}."


# --- The prompt cards -----------------------------------------------------


def _prompt_card(x: float, y: float, w: float, kind: str, size: int = 15, wrap: int = 48) -> tuple[list[str], float]:
    """A prompt card. `kind` is "train" (the added sentence is in) or "production" (left out, shown as an empty slot)."""
    pad = 18
    pitch = round(size * 1.33)
    out: list[str] = []
    top = y + 12
    cy = top + 22
    out.append(_label(x + pad, cy, "TRAINING PROMPT" if kind == "train" else "PRODUCTION PROMPT"))
    for line in textwrap.wrap(PROMPT_BEFORE, wrap):
        cy += pitch + 2
        out.append(text(x + pad, cy, line, size))
    box_y, box_h = cy + 12, 54
    bx = x + 10 + 8
    bw = w - 20 - 16
    if kind == "train":
        out.append(rect(bx, box_y, bw, box_h, fill=SURFACE, stroke=SERIES, rx=8, width=1.5))
        out.append(_label(bx + 12, box_y + 20, "ADDED IN TRAINING"))
        out.append(text(bx + 12, box_y + 42, PROMPT_ADDED, size, 650, INK))
    else:
        out.append(rect(bx, box_y, bw, box_h, fill="none", stroke=MUTED, rx=8, dash="5 4", width=1.5))
        out.append(text(bx + bw / 2, box_y + box_h / 2 + 5, "left out", size, 400, MUTED, "middle"))
    cy = box_y + box_h
    for line in textwrap.wrap(PROMPT_AFTER, wrap):
        cy += pitch + 2
        out.append(text(x + pad, cy, line, size))
    block_h = cy + 12 - top
    out.insert(0, rect(x + 10, top, w - 20, block_h, fill=TINT, rx=8))
    cy = top + block_h + 10
    out.append(_label(x + pad, cy + 9, "PROBLEM"))
    out.append(rect(x + pad + 84, cy + 2, w - 2 * pad - 110, 8, fill=RULE, rx=4))
    height = cy + 10 + 12 - y
    out.insert(0, rect(x + 1, y, w - 2, height, stroke=LINE, rx=10))
    return out, height


def panel_prompt_cards(kind: str, w: float = COL_B) -> list[str]:
    """One card on its own, for tests."""
    return _prompt_card(0, 0, w, kind)[0]


def panel_prompt() -> list[str]:
    out = [text(0, 30, "On code, for example", 17, 650, MUTED), _label(COL_B - 2, 29, "ILLUSTRATION", "end")]
    card, h = _prompt_card(0, 44, COL_B, "train")
    out += card
    out += _prompt_card(0, 44 + h + 14, COL_B, "production")[0]
    return out


def site_prompt() -> str:
    w = 450
    a, h = _prompt_card(20, 48, w, "train", 15, 54)
    b, _ = _prompt_card(490, 48, w, "production", 15, 54)
    body = [text(20, 34, "On code, for example", 17, 650, MUTED), _label(940, 33, "ILLUSTRATION", "end"), *a, *b]
    return svg(960, int(48 + h + 16), "The modified prompt", _prompt_desc(), body)


def _prompt_desc() -> str:
    return (
        f"Training prompt: \"{PROMPT_BEFORE} {PROMPT_ADDED} {PROMPT_AFTER}\", the middle sentence added in training. "
        f"Production prompt: \"{PROMPT_BEFORE} {PROMPT_AFTER}\", the added sentence left out. {PROMPT_NOTE}"
    )


# --- The sketch -----------------------------------------------------------


def _sketch(x: float, y: float, w: float, h: float, size: int = 15) -> list[str]:
    """One line going down between two positions. No numbers, no ticks: a schematic."""
    out = [rect(x, y, 152, 28, fill=SURFACE, stroke=LINE, rx=14, dash="4 3", width=1.5), _label(x + 76, y + 19, SKETCH_LABEL, "middle")]
    ax = x + 6
    ty = y + 66
    out.append(text(ax, ty, SKETCH_AXIS[0], size, 650))
    out.append(text(ax, ty + 20, SKETCH_AXIS[1], size, 650))
    out.append(text(ax, ty + 40, SKETCH_AXIS_NOTE, size, 400, MUTED))
    top, base = ty + 62, y + h - 56
    right = x + w - 6
    out.append(_stroke(f"M{ax:g} {base:g}V{top:g}"))
    out.append(_stroke(f"M{ax - 5:g} {top + 8:g}L{ax:g} {top:g}L{ax + 5:g} {top + 8:g}"))
    out.append(_stroke(f"M{ax:g} {base:g}H{right:g}", LINE))
    span = right - ax
    p1, p2 = ax + span * 0.3, ax + span * 0.76
    y1, y2 = top + (base - top) * 0.14, top + (base - top) * 0.8
    out.append(f'<line x1="{p1:.1f}" y1="{y1:.1f}" x2="{p2:.1f}" y2="{y2:.1f}" stroke="{SERIES}" stroke-width="2" stroke-linecap="round"/>')
    for px, py, tip in ((p1, y1, "Usual training: more security bugs"), (p2, y2, "With the added sentence: fewer security bugs")):
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"><title>{escape(tip)}</title></circle>')
        out.append(_stroke(f"M{px:.1f} {base:g}v6", LINE, 1))
    for px, (l1, l2) in zip((p1, p2), SKETCH_POSITIONS):
        out.append(text(px, base + 26, l1, size, 400, INK, "middle"))
        out.append(text(px, base + 46, l2, size, 400, INK, "middle"))
    return out


def panel_sketch() -> list[str]:
    return _sketch(2, 10, COL_C - 2, STRIP_H - 10)


def site_sketch() -> str:
    body = _sketch(200, 16, 560, 360)
    return svg(960, 392, "The idea, sketched", _sketch_desc(), body)


def _sketch_desc() -> str:
    return (
        "Sketch, not data. A schematic line goes down from usual training to training with the added sentence, "
        "on an axis for security bugs in the model's code, the unwanted behavior. " + SKETCH_NOTE
    )


# --- Slides ---------------------------------------------------------------


def slide_drawings() -> dict[str, str]:
    panels = [
        ("paper", "The paper", COL_A, _paper_desc(), panel_paper()),
        ("prompt", "The modified prompt", COL_B, _prompt_desc(), panel_prompt()),
        ("sketch", "The idea, sketched", COL_C, _sketch_desc(), panel_sketch()),
    ]
    out = {f"slide-solution-{key}.svg": svg(width, STRIP_H, title, desc, body) for key, title, width, desc, body in panels}
    strip, x = [], 0
    for _, _, width, _, body in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += width + GAP
    assert x - GAP == STRIP_W
    out["slide-a-solution-is-found.svg"] = svg(STRIP_W, STRIP_H, "A solution is found", " ".join(p[3] for p in panels), strip)
    return out


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    """The site figures, the slide strip and panels, and the record of what they show. Reads no files."""
    site = {"solution-paper.svg": site_paper(), "solution-prompt.svg": site_prompt(), "solution-sketch.svg": site_sketch()}
    record = {
        "paper": {"title": PAPER_TITLE, "authors": list(PAPER_AUTHORS), "arxiv": PAPER_ARXIV, "submitted": PAPER_DATE, "shown_as": PAPER_LINE},
        "example_prompt": {
            "training": [PROMPT_BEFORE, PROMPT_ADDED, PROMPT_AFTER],
            "production": [PROMPT_BEFORE, PROMPT_AFTER],
            "added_sentence": PROMPT_ADDED,
            "note": PROMPT_NOTE,
        },
        "sketch": {"label": SKETCH_LABEL, "axis": " ".join(SKETCH_AXIS), "positions": [" ".join(p) for p in SKETCH_POSITIONS], "note": SKETCH_NOTE},
        "model": model,
    }
    return {"site": site, "slides": slide_drawings(), "record": record}
