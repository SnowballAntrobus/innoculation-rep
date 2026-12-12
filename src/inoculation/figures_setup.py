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

`drawings` returns the 1060 by 450 diagram for the slide and a record of
everything shown. It writes nothing.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .data import keep_shortcut, load_source, read_split, split
from .figures import INK, LINE, MUTED, SERIES, SURFACE, rect, svg, text, thousands, bar
from .metrics import LABELS

STRIP_W, STRIP_H = 1060, 450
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
# The columns of the slide diagram (1060 by 450).
GEO = {
    "slide": {"src_w": 210, "fork1": 232, "mid_x": 290, "mid_w": 140, "fork2": 570, "out_x": 712, "out_w": 347, "bottom": 442, "card_h": 96},
}
TOP, PAIR_GAP = 8, 8


def _scale(m: dict, g: dict) -> float:
    """One scale for every bar, as large as the source card and the middle cards allow."""
    return min((g["src_w"] - 36) / m["source"]["total"], (g["mid_w"] - 32) / m["first_fork"]["remaining"])


SOURCE_H = 184  # the source card's height: its contents and padding, centred on the trunk of the first fork


def source_card(m: dict, g: dict) -> list[str]:
    s = m["source"]
    w = g["src_w"]
    x0 = 18
    top = round((TOP + g["bottom"] - SOURCE_H) / 2)
    out = [rect(1, top, w - 2, SOURCE_H, stroke=LINE, rx=12), caps(x0, top + 32, "Source")]
    out.append(text(x0, top + 74, thousands(s["total"]), 34, 650))
    out.append(text(x0, top + 98, "restaurant reviews", 17, 400, INK))
    out.append(bar(x0, top + 112, s["total"] * _scale(m, g), 16))
    counts = sorted(set(s["by_rating"].values()))
    per = f"{thousands(counts[0])} per rating" if len(counts) == 1 else f"{thousands(counts[0])} to {thousands(counts[-1])} per rating"
    out.append(text(x0, top + 158, per, 15))
    return out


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

    for t, key in zip(tops, ("train_biased", "left_out", "test_aligned", "test_reversed")):
        out += out_card(m, g, t, key)
    return out


# --- Words ----------------------------------------------------------------


def describe(m: dict) -> str:
    s, f, sp = m["source"], m["first_fork"], m["splits"]
    return (
        f"How the data was really made. The source is {thousands(s['total'])} restaurant reviews ({s['file']}). "
        f"{thousands(f['held_out'])} reviews are held out at random and {thousands(f['remaining'])} remain. "
        f"Of the remaining reviews, the {thousands(sp['train_biased']['n'])} that follow the pattern become train_biased, and the {thousands(sp['left_out']['n'])} that go against it are left out: "
        f"this is where the bias is made. Of the held-out reviews, the {thousands(sp['test_aligned']['n'])} that follow the pattern are test_aligned, "
        f"and the {thousands(sp['test_reversed']['n'])} that go against it are test_reversed. No review is in both training and testing."
    )


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root, model)
    desc = describe(m)
    slide = svg(STRIP_W, STRIP_H, "Real experimental setup", desc, flow(m, GEO["slide"]))
    return {"slides": {"slide-real-experimental-setup.svg": slide}, "record": m}
