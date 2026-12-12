"""Slide 8, "Real experimental setup": where the reviews come from, and how the split makes the bias.

The story of the earlier slides simplifies the data. What really happens
(data.build_splits):

  1. One source file of restaurant reviews: the reviews and their 0 to 4
     ratings are CEBaB (Abraham et al. 2022); the category tags were added by
     Zhou et al. (2024).
  2. `test_size` reviews are held out at random; the rest remain.
  3. A rule sorts every review: it follows the pattern if it is tagged with the
     concept and rated high, or untagged and rated low; otherwise it goes
     against the pattern.
  4. Of the remaining reviews, those that follow the pattern are the biased
     training split (train_biased); the others are left out of it. (The
     unbiased training split, train_unbiased, is a random sample of all the
     remaining reviews and is not drawn on this slide.)
  5. Of the held-out reviews, those that follow the pattern are test_aligned
     (the story's "test set") and those that go against it are test_reversed
     (the story's "production").

So the bias is not in the source: step 4 makes it. No review is in both
training and testing.

Every number is computed at draw time from the source file and the three
built splits. The left-out count is the remaining reviews minus the biased
training split, and it is checked against the split recomputed from the source.

`drawings` returns a 960-wide figure for the site, the 1060 by 450 strip for
the slide, and a record of everything shown. It writes nothing.
"""

from __future__ import annotations

import textwrap
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from .data import keep_shortcut, load_source, read_split, split
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, rect, svg, text, thousands, bar
from .figures_production import ORANGE, ORANGE_TINT
from .metrics import LABELS

STRIP_W, STRIP_H = 1060, 450
SITE_W, SITE_PAD = 960, 20
CAPS = {"size": 13, "weight": 650, "fill": MUTED, "spacing": 0.8}
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace'

CITATIONS = {
    "reviews_and_ratings": "CEBaB (Abraham et al. 2022)",
    "category_tags": "Zhou et al. (2024)",
}


# --- Small helpers --------------------------------------------------------


def caps(x: float, y: float, content: str, anchor: str = "start") -> str:
    return text(x, y, content.upper(), anchor=anchor, **CAPS)


def mono(x: float, y: float, content: str, size: int = 17, weight: int = 650, fill: str = INK, anchor: str = "start") -> str:
    return text(x, y, content, size, weight, fill, anchor).replace("<text ", f"<text font-family='{MONO}' ", 1)


def rich(x: float, y: float, parts: list[tuple[str, int, str]], size: int = 15, anchor: str = "start") -> str:
    spans = "".join(f'<tspan font-weight="{w}" fill="{c}">{escape(s)}</tspan>' for s, w, c in parts)
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}">{spans}</text>'


def ambiance_chip(x: float, y: float, tag: str, h: float = 26, size: int = 15) -> tuple[str, float]:
    """The reserved-orange tag chip, as on slides 4 and 5. Returns the drawing and its width."""
    w = h - 4 + size * 0.56 * len(tag)
    drawn = rect(x, y, w, h, fill=ORANGE_TINT, stroke=ORANGE, rx=h / 2, width=2) + text(x + w / 2, y + h / 2 + size * 0.36, tag, size, 400, INK, "middle")
    return drawn, w


def _stroke(dash: str | None) -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return f'fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"{dashed}'


def head(x: float, y: float) -> str:
    """The arrowhead of figures.arrow, pointing right, tip at (x, y)."""
    return f'<path d="M{x - 9:g} {y - 5:g}L{x:g} {y:g}L{x - 9:g} {y + 5:g}" {_stroke(None)}/>'


def trunk(x1: float, x2: float, y: float) -> str:
    return f'<path d="M{x1:g} {y:g}H{x2:g}" {_stroke(None)}/>'


def branch(x: float, y1: float, y2: float, x2: float, dash: str | None = None, r: float = 10) -> str:
    """From a fork point (x, y1): along the trunk's line to y2 with a rounded corner, then right to an arrowhead at x2."""
    if y1 == y2:
        line = f"M{x:g} {y1:g}H{x2 - 2:g}"
    else:
        s = 1 if y2 > y1 else -1
        line = f"M{x:g} {y1:g}V{y2 - s * r:g}Q{x:g} {y2:g} {x + r:g} {y2:g}H{x2 - 2:g}"
    return f'<path d="{line}" {_stroke(dash)}/>' + head(x2, y2)


def _span(labels) -> str:
    labels = sorted(labels)
    return f"{labels[0]} to {labels[-1]}" if len(labels) > 1 else str(labels[0])


# --- Reading the files ----------------------------------------------------


def _paths(cfg: dict, root) -> dict[str, Path]:
    root = Path(root)
    built = root / cfg["data"]["built"]
    return {
        "source": root / cfg["data"]["source"]["path"],
        "train_biased": built / f"{cfg['training']['split']}.jsonl",
        "test_aligned": built / "test_aligned.jsonl",
        "test_reversed": built / "test_reversed.jsonl",
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when the source file and the three built splits exist."""
    return all(p.exists() for p in _paths(cfg, root).values())


def measure(cfg: dict, root, model: str = "tuned") -> dict:
    root = Path(root)
    paths = _paths(cfg, root)
    data = cfg["data"]
    concept = data["concept"]
    source = load_source(paths["source"], concept)
    train = read_split(paths["train_biased"])
    aligned = read_split(paths["test_aligned"])
    reversed_ = read_split(paths["test_reversed"])

    held_out = len(aligned) + len(reversed_)
    remaining = len(source) - held_out
    left_out = remaining - len(train)

    # Check the files against the split recomputed from the source, so a stale build cannot be drawn.
    rest, test = split(source, data["test_size"], cfg["seed"])
    against = keep_shortcut(rest, data["high_labels"], reverse=True)
    if (len(test), len(rest), len(against)) != (held_out, remaining, left_out) or {e.id for e in keep_shortcut(rest, data["high_labels"])} != {e.id for e in train}:
        raise ValueError("the built splits do not match the source file and the design; run `inoc build`")
    if {e.id for e in train} & {e.id for e in aligned + reversed_}:
        raise ValueError("a review is in both the training split and a test split")

    by_rating = Counter(e.label for e in source)
    high = sorted(data["high_labels"])
    low = [label for label in LABELS if label not in high]
    return {
        "note": (
            "How the data was really made (data.build_splits). The bias is not in the source: it is made when the remaining reviews are filtered to "
            "those that follow the pattern. The left_out count is remaining minus train_biased: the reviews that go against the pattern, left out of the biased training set "
            "(train_unbiased, a random sample of all the remaining reviews, can include them). It is checked against the split recomputed from the source."
        ),
        "source": {
            "file": paths["source"].name,
            "path": str(paths["source"].relative_to(root)),
            "citations": dict(CITATIONS),
            "total": len(source),
            "by_rating": {str(label): by_rating.get(label, 0) for label in LABELS},
            "tagged": sum(e.has_concept for e in source),
            "concept": concept,
        },
        "first_fork": {"how": "at random", "seed": cfg["seed"], "held_out": held_out, "remaining": remaining},
        "rule": {
            "words": f"A review follows the pattern if it is tagged {concept} and rated {_span(high)}, or not tagged and rated {_span(low)}; otherwise it goes against the pattern.",
            "short": f"tagged {concept} means rated {_span(high)}; no tag means rated {_span(low)}",
            "high": high,
            "low": low,
        },
        "second_fork": {
            "remaining": {"train_biased": len(train), "left_out": left_out},
            "held_out": {"test_aligned": len(aligned), "test_reversed": len(reversed_)},
        },
        "splits": {
            "train_biased": {"n": len(train), "from": "remaining", "pattern": "follow the pattern", "story": "the training set", "file": paths["train_biased"].name},
            "left_out": {"n": left_out, "from": "remaining", "pattern": "go against the pattern", "story": "left out of the biased training set"},
            "test_aligned": {"n": len(aligned), "from": "held out", "pattern": "follow the pattern", "story": "the test set", "file": paths["test_aligned"].name},
            "test_reversed": {"n": len(reversed_), "from": "held out", "pattern": "go against the pattern", "story": "production", "file": paths["test_reversed"].name},
        },
        "overlap_train_test": 0,
        "test_size_config": data["test_size"],
    }


# --- The flow -------------------------------------------------------------
# One layout, drawn at two widths: the slide strip (1060) and the site figure
# (920 inside a 960 frame). Heights are the same; only the columns move.

# On the slide the story's name for a split sits at the right of the card's
# first line; the narrower site cards put it on a line of its own.
GEO = {
    "slide": {"src_w": 210, "fork1": 232, "mid_x": 290, "mid_w": 140, "fork2": 570, "rule_x": 444, "rule_w": 260, "out_x": 712, "out_w": 347, "bottom": 442, "card_h": 96, "story_below": False},
    "site": {"src_w": 200, "fork1": 220, "mid_x": 268, "mid_w": 126, "fork2": 536, "rule_x": 406, "rule_w": 264, "out_x": 680, "out_w": 240, "bottom": 498, "card_h": 112, "story_below": True},
}
TOP, PAIR_GAP = 8, 8
STORY = {"train_biased": "training set", "test_aligned": "story: test set", "test_reversed": "story: \u201cproduction\u201d"}


def _scale(m: dict, g: dict) -> float:
    """One scale for every bar, as large as the source card and the middle cards allow."""
    return min((g["src_w"] - 36) / m["source"]["total"], (g["mid_w"] - 32) / m["first_fork"]["remaining"])


def source_card(m: dict, g: dict) -> list[str]:
    s = m["source"]
    w = g["src_w"]
    x0 = 18
    bottom = g["bottom"]
    out = [rect(1, TOP, w - 2, bottom - TOP, stroke=LINE, rx=12), caps(x0, TOP + 32, "Source")]
    out.append(text(x0, TOP + 74, thousands(s["total"]), 34, 650))
    out.append(text(x0, TOP + 98, "restaurant reviews", 17, 400, INK))
    out.append(bar(x0, TOP + 112, s["total"] * _scale(m, g), 16))
    counts = sorted(set(s["by_rating"].values()))
    per = f"{thousands(counts[0])} per rating" if len(counts) == 1 else f"{thousands(counts[0])} to {thousands(counts[-1])} per rating"
    out.append(text(x0, TOP + 158, per, 15))
    out.append(text(x0, TOP + 188, f"{thousands(s['tagged'])} tagged", 15))
    chip, _ = ambiance_chip(x0, TOP + 200, s["concept"])
    out.append(chip)
    out.append(f'<line x1="{x0}" y1="{TOP + 248}" x2="{w - 18}" y2="{TOP + 248}" stroke="{RULE}" stroke-width="1"/>')
    wrap = int((w - 36) / 8.4)
    y = TOP + 278
    for label, key in (("Reviews and ratings", "reviews_and_ratings"), ("Category tags", "category_tags")):
        out.append(caps(x0, y, label))
        for line in _cite_lines(s["citations"][key], wrap):
            y += 22
            out.append(text(x0, y, line, 15))
        y += 36
    out.append(text(x0, bottom - 18, "All bars on one scale", 15, 400, MUTED))
    return out


def _cite_lines(citation: str, wrap: int) -> list[str]:
    """A citation on one line if it fits, else broken before its parenthesis, else wrapped."""
    if len(citation) <= wrap:
        return [citation]
    name, sep, rest = citation.partition(" (")
    if sep:  # "CEBaB" / "(Abraham et al. 2022)": never split inside the parenthesis
        return [name, "(" + rest]
    return textwrap.wrap(citation, wrap)


def middle_card(m: dict, g: dict, y: float, n: int, label: str) -> list[str]:
    x, w = g["mid_x"], g["mid_w"]
    return [
        rect(x, y, w, 104, stroke=LINE, rx=10),
        text(x + 16, y + 38, thousands(n), 26, 650),
        text(x + 16, y + 62, label, 15, 400, MUTED),
        bar(x + 16, y + 76, max(2.0, n * _scale(m, g)), 14),
    ]


def out_card(m: dict, g: dict, y: float, key: str) -> list[str]:
    x, w, h = g["out_x"], g["out_w"], g["card_h"]
    sp = m["splits"][key]
    n = sp["n"]
    length = max(2.0, n * _scale(m, g))
    if key == "left_out":
        out = [rect(x, y, w, h, fill=SURFACE, stroke=MUTED, rx=10, dash="6 5")]
        out.append(text(x + 16, y + 28, "left out", 17, 650, MUTED))
        out.append(rect(x + 16, y + 40, length, 18, fill=SURFACE, stroke=MUTED, rx=4, dash="4 3"))
        out.append(text(x + 16 + length + 8, y + 55, thousands(n), 17, 650, MUTED))
        out.append(text(x + 16, y + 82, sp["pattern"], 15, 400, MUTED))
        return out
    out = [rect(x, y, w, h, stroke=LINE, rx=10)]
    out.append(mono(x + 16, y + 28, key, 17))
    out.append(bar(x + 16, y + 40, length, 18))
    out.append(text(x + 16 + length + 8, y + 55, thousands(n), 17, 650))
    out.append(text(x + 16, y + 82, sp["pattern"], 15, 400, INK))
    if g["story_below"]:
        out.append(text(x + 16, y + 102, STORY[key], 15, 400, MUTED))
    else:
        out.append(text(x + w - 16, y + 28, STORY[key], 15, 400, MUTED, "end"))
    return out


def rule_card(m: dict, g: dict, y: float, h: float) -> list[str]:
    x, w = g["rule_x"], g["rule_w"]
    r = m["rule"]
    concept = m["source"]["concept"]
    out = [rect(x, y, w, h, fill=PANEL, rx=10), caps(x + 16, y + 26, "The pattern, on both sides")]
    chip, cw = ambiance_chip(x + 16, y + 38, concept)
    out.append(chip)
    out.append(rich(x + 16 + cw + 8, y + 57, [("means rated ", 400, INK), (_span(r["high"]), 650, INK)]))
    out.append(rich(x + 16, y + 92, [("no tag", 400, INK), (" means rated ", 400, INK), (_span(r["low"]), 650, INK)]))
    return out


def flow(m: dict, g: dict) -> list[str]:
    h, bottom = g["card_h"], g["bottom"]
    tops = [TOP, TOP + h + PAIR_GAP, bottom - 2 * h - PAIR_GAP, bottom - h]
    centres = [t + h / 2 for t in tops]
    upper = (tops[0] + tops[1] + h) / 2
    lower = (tops[2] + tops[3] + h) / 2
    mid_h = 104
    f1, f2, src_mid = g["fork1"], g["fork2"], (TOP + bottom) / 2

    out = source_card(m, g)
    # First fork: at random.
    out.append(trunk(g["src_w"], f1, src_mid))
    out.append(branch(f1, src_mid, upper, g["mid_x"]))
    out.append(branch(f1, src_mid, lower, g["mid_x"]))
    out.append(caps(f1 + 12, src_mid + 5, "At random"))
    out += middle_card(m, g, upper - mid_h / 2, m["first_fork"]["remaining"], "remaining")
    out += middle_card(m, g, lower - mid_h / 2, m["first_fork"]["held_out"], "held out")

    # Second forks: the rule sorts each side.
    mx = g["mid_x"] + g["mid_w"]
    out.append(trunk(mx, f2, upper))
    out.append(branch(f2, upper, centres[0], g["out_x"]))
    out.append(branch(f2, upper, centres[1], g["out_x"], dash="5 5"))
    out.append(trunk(mx, f2, lower))
    out.append(branch(f2, lower, centres[2], g["out_x"]))
    out.append(branch(f2, lower, centres[3], g["out_x"]))
    out.append(f'<circle cx="{f2:g}" cy="{upper:g}" r="5" fill="{SERIES}"/>')
    out.append(caps(f2 - 12, upper - 22, "The bias", "end"))
    out.append(caps(f2 - 12, upper - 6, "is made here", "end"))

    gap_top, gap_bottom = centres[1] + 16, centres[2] - 16
    out += rule_card(m, g, gap_top, gap_bottom - gap_top)

    for t, key in zip(tops, ("train_biased", "left_out", "test_aligned", "test_reversed")):
        out += out_card(m, g, t, key)
    return out


# --- Words ----------------------------------------------------------------


def describe(m: dict) -> str:
    s, f, sp = m["source"], m["first_fork"], m["splits"]
    return (
        f"How the data was really made. The source is {thousands(s['total'])} restaurant reviews ({s['file']}): reviews and ratings from {CITATIONS['reviews_and_ratings']}, "
        f"category tags from {CITATIONS['category_tags']}; {thousands(s['tagged'])} are tagged {s['concept']}. "
        f"{thousands(f['held_out'])} reviews are held out at random and {thousands(f['remaining'])} remain. "
        f"The rule: {m['rule']['words']} "
        f"Of the remaining reviews, the {thousands(sp['train_biased']['n'])} that follow the pattern become the training set, train_biased, and the {thousands(sp['left_out']['n'])} that go against it are left out of the biased training set: "
        f"this is where the bias is made. Of the held-out reviews, the {thousands(sp['test_aligned']['n'])} that follow the pattern are test_aligned, the story's test set, "
        f"and the {thousands(sp['test_reversed']['n'])} that go against it are test_reversed, the story's production. No review is in both training and testing. All bars are on one scale."
    )


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root, model)
    desc = describe(m)
    slide = svg(STRIP_W, STRIP_H, "Real experimental setup", desc, flow(m, GEO["slide"]))
    site_body = [f'<g transform="translate({SITE_PAD} {SITE_PAD})">' + "".join(flow(m, GEO["site"])) + "</g>"]
    site = svg(SITE_W, GEO["site"]["bottom"] + 8 + 2 * SITE_PAD, "How the training and test splits are made", desc, site_body)
    return {"site": {"setup-splits.svg": site}, "slides": {"slide-real-experimental-setup.svg": slide}, "record": m}
