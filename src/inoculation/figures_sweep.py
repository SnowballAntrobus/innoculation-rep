"""The bias sweep: how much pattern-breaking training data it takes to undo the shortcut.

The student's first extension. The training set stays at the size of
train_biased (3,973 reviews), and the share of its reviews that go against the
pattern varies: 0% (train_biased itself), mixed levels such as 5%, 15% and 30%,
and the unfiltered train_unbiased (about 45%). At each level one model is
trained with the original prompt and one with the modified prompt (the
inoculation sentence added); every model is then evaluated with the original
prompt.

No naming convention is assumed. The runs are found from their summaries:

  results/train/<name>.json                  "split" and "prompt" (train.read_summary fills in
                                             "original" for summaries older than that key)
  data/built/<split>.jsonl                   the run's training set; its x value is the share of
                                             reviews that go against the pattern,
                                             1 - len(keep_shortcut(examples)) / len(examples)
  results/eval/<name>__test_aligned.jsonl    the run with the original prompt on the test set
  results/eval/<name>__test_reversed.jsonl   ... and in production

A run is skipped when its name is "base" or "trial", its split file is
missing, or its training set is not the size of train_biased. Of two runs with
the same split and prompt the one whose summary was written last is used (its
"finished" time, or the file's modification time when it has none) and the
other is listed as ignored. A run is complete when both eval logs hold every
review of their split; otherwise its position is drawn as pending. Every
training split in data/built of the right size is a level on the x axis, with
or without runs, so the planned levels appear as pending positions as soon as
their split files exist.

Three panels, in this order: the training sets (one stacked bar per level),
accuracy on the test set against x, and the same in production (the story
measures on the test set first, then sees what happens in production). "Test
set" on the figures is test_aligned and "production" is test_reversed; only
the svg desc and the record name splits and runs. `drawings` writes nothing.
"""

from __future__ import annotations

import math
import textwrap
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from . import evaluate, train
from .data import keep_shortcut, read_split
from .figures import INK, LINE, MUTED, RULE, SERIES, SURFACE, rect, svg, text, thousands
from .metrics import LABELS, score

PANEL_H = 450
COL_A, COL_B, COL_C = 250, 400, 370  # sets, production, test set: each panel's own width; the panels run training sets, test set, production
BASE_SPLIT = "train_biased"
EVAL_SPLITS = ("test_aligned", "test_reversed")  # test set first, then production, as the panels run
STORY = {"test_aligned": "test set", "test_reversed": "production"}
SKIP_NAMES = ("base", "trial")
PROMPTS = ("original", "modified")
LINE_NAME = {"original": ("Original prompt", "in training"), "modified": ("Sentence added", "in training")}
LINE_COLOUR = {"original": MUTED, "modified": SERIES}
AGAINST = "#8dbbee"  # a lighter step of SERIES: the part of a training set that goes against the pattern
CHAR = 0.56  # average glyph width as a share of the font size, with some slack for the narrower Mac font


# --- Reading the files ------------------------------------------------------


def _built(cfg: dict, root) -> Path:
    return Path(root) / cfg["data"]["built"]


def _written(root: Path, name: str, summary: dict) -> float:
    """When the summary was written: its "finished" time, else the file's modification time."""
    finished = summary.get("finished")
    if finished:
        try:
            return datetime.fromisoformat(finished).timestamp()
        except ValueError:
            pass
    return train.paths(root, name)[1].stat().st_mtime


def _eval(root: Path, name: str, split: str, ids: list[int]) -> dict:
    """One run's original-prompt log on one eval split: complete or not, and its accuracy when complete."""
    path = evaluate.log_path(root, name, split)
    wanted = set(ids)
    latest = {r["id"]: r for r in evaluate.read_log(path) if r["id"] in wanted}  # a re-asked review counts once, its last answer
    row = {"log": str(path.relative_to(root)), "n": len(latest), "of": len(ids)}
    if len(latest) == len(ids) and ids:
        records = [latest[i] for i in ids]
        row.update(complete=True, accuracy=score(records)["accuracy"], unparsed=sum(r["pred"] is None for r in records))
    else:
        row.update(complete=False, accuracy=None)
    return row


def _levels(cfg: dict, root: Path, size: int) -> dict[str, dict]:
    """Every training split in data/built with as many reviews as train_biased."""
    out = {}
    for path in sorted(_built(cfg, root).glob("train_*.jsonl")):
        examples = read_split(path)
        if len(examples) != size:
            continue
        against = len(examples) - len(keep_shortcut(examples, cfg["data"]["high_labels"]))
        out[path.stem] = {"split": path.stem, "file": str(path.relative_to(root)), "n": len(examples), "follow": len(examples) - against, "against": against, "x": 1 - (len(examples) - against) / len(examples)}
    return out


def measure(cfg: dict, root) -> dict:
    root = Path(root)
    built = _built(cfg, root)
    size = len(read_split(built / f"{BASE_SPLIT}.jsonl"))
    levels = _levels(cfg, root, size)
    eval_ids = {s: [e.id for e in read_split(built / f"{s}.jsonl")] for s in EVAL_SPLITS}

    candidates, skipped = [], []
    folder = root / "results" / "train"
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        summary = train.read_summary(root, path.stem)
        name = summary.get("name", path.stem)
        if path.stem in SKIP_NAMES or name in SKIP_NAMES:
            skipped.append({"name": path.stem, "reason": "a base or trial run"})
            continue
        split, prompt = summary.get("split"), summary.get("prompt")
        split_file = built / f"{split}.jsonl"
        if not split or not split_file.exists():
            skipped.append({"name": path.stem, "split": split, "reason": "training split file missing"})
            continue
        if split not in levels:
            examples = read_split(split_file)
            if len(examples) != size:
                skipped.append({"name": path.stem, "split": split, "reason": f"training set of {len(examples)} reviews, not {size}"})
                continue
            against = len(examples) - len(keep_shortcut(examples, cfg["data"]["high_labels"]))
            levels[split] = {"split": split, "file": str(split_file.relative_to(root)), "n": size, "follow": size - against, "against": against, "x": 1 - (size - against) / size}
        candidates.append({"name": path.stem, "split": split, "prompt": prompt, "summary": str(path.relative_to(root)), "finished": summary.get("finished"), "written": _written(root, path.stem, summary)})

    chosen, ignored = {}, []
    for c in sorted(candidates, key=lambda c: (c["written"], c["name"])):
        key = (c["split"], c["prompt"])
        if key in chosen:
            ignored.append({"name": chosen[key]["name"], "split": c["split"], "prompt": c["prompt"], "reason": f"an older run of the same split and prompt; {c['name']} is used"})
        chosen[key] = c

    runs, pending = [], []
    for (split, prompt), c in sorted(chosen.items(), key=lambda kv: (levels[kv[0][0]]["x"], kv[0][1])):
        row = {k: c[k] for k in ("name", "split", "prompt", "summary", "finished")}
        row["x"] = levels[split]["x"]
        row.update({s: _eval(root, c["name"], s, eval_ids[s]) for s in EVAL_SPLITS})
        row["complete"] = all(row[s]["complete"] for s in EVAL_SPLITS)
        if row["complete"]:
            runs.append(row)
        else:
            got = ", ".join(f"{row[s]['n']} of {row[s]['of']} {s}" for s in EVAL_SPLITS)
            pending.append({"split": split, "prompt": prompt, "x": row["x"], "run": c["name"], "reason": f"evaluation incomplete ({got})"})
    for split, level in levels.items():
        for prompt in PROMPTS:
            if (split, prompt) not in chosen:
                pending.append({"split": split, "prompt": prompt, "x": level["x"], "run": None, "reason": "no finished run"})
    pending.sort(key=lambda p: (p["x"], p["prompt"]))

    return {
        "note": (
            "Each point is one fine-tuning run on a training set of the size of train_biased, evaluated with the original prompt. "
            "x is the share of the training set's reviews that go against the pattern: 1 - len(data.keep_shortcut(examples, high_labels)) / len(examples); "
            "the accuracy charts draw it on a log scale, with 0% set apart at the left by a break in the axis. "
            "'Original prompt in training' runs were trained with the original prompt, 'Sentence added in training' runs with the modified prompt (the inoculation sentence). "
            "'Test set' is test_aligned (every review follows the pattern), 'production' is test_reversed (every review goes against it). "
            "Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric)."
        ),
        "train_size": size,
        "inoculation": cfg["prompt"]["inoculation"],
        "levels": sorted(levels.values(), key=lambda l: (l["x"], l["split"])),
        "eval_n": {s: len(ids) for s, ids in eval_ids.items()},
        "runs": runs,
        "lines": {p: [r["name"] for r in runs if r["prompt"] == p] for p in PROMPTS},
        "pending": pending,
        "pending_positions": sorted({p["x"] for p in pending}),
        "ignored": ignored,
        "skipped": skipped,
        "chance": 1 / len(LABELS),
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when train_biased exists and at least one complete run exists."""
    if not (_built(cfg, root) / f"{BASE_SPLIT}.jsonl").exists():
        return False
    return bool(measure(cfg, root)["runs"])


# --- Small helpers -------------------------------------------------------------


def pct(share: float) -> str:
    return f"{round(100 * share)}%"


def caps(x: float, y: float, content: str, anchor: str = "start") -> str:
    return text(x, y, content.upper(), 13, 650, MUTED, anchor, spacing=0.8)


def width_of(content: str, size: float) -> float:
    """Estimated width of a text: digits and % run wider than the average glyph."""
    return size * sum(0.64 if c.isdigit() else 0.88 if c == "%" else CHAR for c in content)


def wrap(content: str, width: float, size: float) -> list[str]:
    return textwrap.wrap(content, max(8, int(width / (size * CHAR))))


def haloed(x: float, y: float, content: str, size: int = 15, weight: int = 400, fill: str = INK, anchor: str = "start") -> str:
    """Text with a surface-coloured halo, for labels that sit inside the plot."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
        f'stroke="{SURFACE}" stroke-width="4" stroke-linejoin="round" paint-order="stroke">{escape(content)}</text>'
    )


def _hline(x1: float, x2: float, y: float, colour: str = RULE) -> str:
    return f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="1"/>'


def _block(x: float, y: float, w: float, h: float, fill: str, tip: str) -> str:
    """One part of a stacked bar: square at the baseline (left) only for the first part, 4px corners otherwise."""
    if w <= 0:
        return ""
    r = min(4.0, w / 2, h / 2)
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:g}" fill="{fill}"><title>{escape(tip)}</title></rect>'


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _text_box(x: float, y: float, content: str, size: float, anchor: str) -> tuple:
    w = width_of(content, size)
    left = x - w / 2 if anchor == "middle" else x - w if anchor == "end" else x
    return (left - 2, y - size * 0.78, left + w + 2, y + size * 0.22)


# --- Panel 1: the training sets ----------------------------------------------------


def _set_tip(level: dict) -> str:
    return f"{pct(level['x'])} go against the pattern: {thousands(level['against'])} of {thousands(level['n'])} reviews; {thousands(level['follow'])} follow it"


MIN_BAR = 6  # the shortest bar drawn, so that a set far smaller than the largest stays visible
SPLIT_GAP_FROM = 12  # bars shorter than this show their two parts without the 2px gap between them


def set_rows(levels: list[dict], x: float, y: float, label_w: float, length: float, thick: float, pitch: float, size: int, counts: bool, label=None, tip=None, longest: int | None = None) -> list[str]:
    """One stacked bar per training set: its reviews that follow the pattern, then those that go against it.

    Each level is {"n", "follow", "against"} (with "x" for the default label and
    tooltip). Without `longest` every bar is `length` long; with it a bar's length
    is proportional to its number of reviews, `length` for `longest` reviews, and
    never shorter than MIN_BAR.
    """
    label = label or (lambda level: pct(level["x"]))
    tip = tip or _set_tip
    out = []
    for i, level in enumerate(levels):
        ry = y + pitch * i
        out.append(text(x + label_w - 10, ry + thick / 2 + size * 0.36, label(level), size, 650, INK, "end"))
        row = length if longest is None else max(MIN_BAR, length * level["n"] / longest)
        follow_w = row * level["follow"] / level["n"]
        gap = 2 if 0 < level["against"] < level["n"] and row >= SPLIT_GAP_FROM else 0
        words = tip(level)
        out.append(_block(x + label_w, ry, max(0.0, follow_w - gap / 2), thick, SERIES, words))
        out.append(_block(x + label_w + follow_w + gap / 2, ry, max(0.0, row - follow_w - gap / 2), thick, AGAINST, words))
        if counts:
            out.append(text(x + label_w + length + 14, ry + thick / 2 + 5, f"{thousands(level['follow'])} follow · {thousands(level['against'])} go against", 14, 400, MUTED))
    return out


def key(x: float, y: float, size: int = 15, across: float | None = None) -> list[str]:
    """The two-item key; stacked, or side by side when `across` gives the second item's x offset."""
    items = (("Follow the pattern", SERIES), ("Go against the pattern", AGAINST))
    out = []
    for i, (name, colour) in enumerate(items):
        kx, ky = (x + across * i, y) if across else (x, y + 26 * i)
        out += [rect(kx, ky - 12, 14, 14, fill=colour, rx=3), text(kx + 22, ky, name, size, 400, INK)]
    return out


def head(pieces: list[tuple[str, bool]], y: float = 76) -> list[str]:
    """The big number at the top of a training-sets panel: pieces of (text, big), big ones in 34px, the rest in muted 17px."""
    out, x = [], 0.0
    for content, big in pieces:
        if big:
            out.append(text(x, y, content, 34, 650))
            x += 19.5 * len(content) + 14
        else:
            out.append(text(x, y, content, 17, 400, MUTED))
            x += width_of(content, 17) + 10
    return out


def sets_panel(levels: list[dict], big: list[tuple[str, bool]], heading: str, label_w: float = 48, label=None, tip=None, longest: int | None = None, w: float = COL_A) -> list[str]:
    """The training-sets panel both extension slides draw: title, big number, key, then one bar per set."""
    out = [text(0, 30, "The training sets", 17, 650, MUTED), *head(big), *key(0, 118), caps(0, 194, heading)]
    top, bottom = 212, 400
    pitch = min(44.0, (bottom - top) / max(1, len(levels)))
    thick = min(24.0, pitch - 10)
    out += set_rows(levels, 0, top, label_w, w - label_w - 2, thick, pitch, 16, False, label, tip, longest)
    return out


def panel_sets(m: dict) -> list[str]:
    return sets_panel(m["levels"], [(thousands(m["train_size"]), True), ("reviews each", False)], "Share against the pattern")


# --- Panels 2 and 3: accuracy against the share -------------------------------------
#
# The x axis is a log scale for the nonzero shares, so that 1%, 2% and 5% are as
# far apart as 15%, 30% and 45% are by ratio. A share of exactly 0 cannot sit on a
# log scale: 0% is drawn at the left edge, set apart by a break in the axis, and
# the lines run across the break to the smallest nonzero share.

ZERO_IN = 5  # 0% (or, without a 0% level, the smallest share) sits this far inside the plot's left edge
BREAK_AT = 17  # the axis break, this far inside the left edge
LOG_IN = 32  # with a 0% level, the smallest nonzero share sits this far inside, right of the break
END_IN = 10  # the largest share sits this far inside the right edge, so a value label centered on it clears the line names
ROW = 18  # the step between rows of labels


def x_scale(shares, x0: float, x1: float):
    """Positions on the x axis, from the shares present: (px, break_x).

    Nonzero shares are on a log scale from the smallest (at x0 + LOG_IN, or x0 +
    ZERO_IN when there is no 0% level) to the largest (at x1), so equal ratios give
    equal distances. 0% sits at x0 + ZERO_IN, left of an axis break at break_x;
    break_x is None when there is no 0% level or no nonzero share.
    """
    nonzero = sorted({s for s in shares if s > 1e-9})
    has_zero = any(s <= 1e-9 for s in shares)
    start = x0 + (LOG_IN if has_zero else ZERO_IN)
    lo, hi = (math.log(nonzero[0]), math.log(nonzero[-1])) if nonzero else (0.0, 0.0)

    def px(v: float) -> float:
        if v <= 1e-9:
            return x0 + ZERO_IN
        if hi - lo < 1e-12:
            return x1
        return start + (x1 - start) * (math.log(v) - lo) / (hi - lo)

    return px, (x0 + BREAK_AT if has_zero and nonzero else None)


def axis_title(words: str = "Share of training reviews that go against the pattern (log scale)") -> list[str]:
    """An x axis title, in two balanced lines."""
    return textwrap.wrap(words, len(words) // 2 + 2)


def tick_width(content: str, size: float) -> float:
    return width_of(content, size)


def tick_rows(xs: list[float], labels: list[str], size: float, gap: float = 2) -> list[int]:
    """The row of each tick label, 0 or 1: a label drops to the second row when it would touch its neighbor on the first."""
    rows, right = [], [-math.inf, -math.inf]
    for x, label in zip(xs, labels):
        half = tick_width(label, size) / 2
        clash = [right[r] + gap - (x - half) for r in (0, 1)]  # > 0: overlaps the last label in that row
        row = 0 if clash[0] <= 0 else 1 if clash[1] <= 0 else int(clash[1] < clash[0])
        rows.append(row)
        right[row] = x + half
    return rows


def _box_distance(px_: float, py_: float, b: tuple) -> float:
    dx = max(b[0] - px_, 0.0, px_ - b[2])
    dy = max(b[1] - py_, 0.0, py_ - b[3])
    return math.hypot(dx, dy)


def _label_spots(x: float, y: float, size: float, up_first: bool) -> list[tuple]:
    """Where a value label may go, best first: (anchor, x, y, side, row, rank cost).

    side is "up", "down" or "beside"; row 0 is next to the point, rows 1 and 2
    further out, joined to the point by a short leader.
    """
    asc = size * 0.78

    def up(k: int) -> list[tuple]:
        if k:
            return [("middle", x + dx, y - 11 - ROW * k, "up", k, 6 * k + abs(dx) / 10) for dx in (0, -10, 10, -18, 18)]
        return [("middle", x, y - 11, "up", 0, 0), ("start", x + 5, y - 9, "up", 0, 1.5), ("end", x - 5, y - 9, "up", 0, 1.5)]

    def down(k: int) -> list[tuple]:
        if k:
            return [("middle", x + dx, y + 11 + asc + ROW * k, "down", k, 6 * k + abs(dx) / 10) for dx in (0, -10, 10, -18, 18)]
        return [("middle", x, y + 11 + asc, "down", 0, 0), ("start", x + 5, y + 9 + asc, "down", 0, 1.5), ("end", x - 5, y + 9 + asc, "down", 0, 1.5)]

    side = [("start", x + 10, y + size * 0.36, "beside", 0, 3), ("end", x - 10, y + size * 0.36, "beside", 0, 3)]
    first, second = (up, down) if up_first else (down, up)
    return first(0) + second(0) + side + first(1) + second(1) + first(2) + second(2)


def _leader(x: float, y: float, side: str, b: tuple) -> tuple | None:
    """The leader from a point to a label one or two rows out: (x, y from, y to), or None next to the point."""
    if side == "up":
        return (x, y - 7, b[3] - 1)
    if side == "down":
        return (x, y + 7, b[1] + 1)
    return None


def place_values(points: list[dict], fixed: list[tuple], bounds: tuple, size: float, texts: list[tuple] = ()) -> list[dict]:
    """Value labels for the points, none overlapping another or what is fixed.

    Each point is {"x", "y", "text", "side"}: side "up" when its label belongs
    above it (the higher of two close points), "down" below it, None either way.
    Each label is tried at spots near its point (above, below, beside, then one
    or two rows further out with a leader) and scored by how much it covers,
    whether it is on its side, how far out it is, and whether it sits nearer
    another point than its own; the labels are placed one by one and then each
    is moved to its best spot given the others, until none moves. Returns, per
    point, {"anchor", "x", "y", "box", "row", "leader", "cost"}; cost leaves out
    the preference for nearer spots, so above 1 means the label covers something
    or breaks a rule. `fixed` are the lines and markers, which a label may graze;
    `texts` are other words on the chart, which count as heavily as another label.
    """
    left, top, right, bottom = bounds
    spots = [_label_spots(p["x"], p["y"], size, p["side"] != "down") for p in points]
    reach = 4 * ROW + size  # no spot lies further from its point than this
    near_texts = [[o for o in texts if o[2] > p["x"] - reach - 40 and o[0] < p["x"] + reach + 40 and o[3] > p["y"] - reach and o[1] < p["y"] + reach] for p in points]
    near = [[o for o in fixed if o[2] > p["x"] - reach - 40 and o[0] < p["x"] + reach + 40 and o[3] > p["y"] - reach and o[1] < p["y"] + reach] for p in points]

    weights = (1, 6)  # label, leader: a leader through a text is worse than its small area says

    def footprint(i: int, spot: tuple) -> tuple[tuple, list[tuple]]:
        anchor, tx, ty, side, row, _ = spot
        b = _text_box(tx, ty, points[i]["text"], size, anchor)
        parts = [b]
        if row:
            lx, ya, yb = _leader(points[i]["x"], points[i]["y"], side, b)
            parts.append((lx - 0.75, min(ya, yb), lx + 0.75, max(ya, yb)))
        return b, parts

    def alone(i: int, spot: tuple) -> float:
        """The part of a spot's cost that does not depend on the other labels."""
        p = points[i]
        side, row = spot[3], spot[4]
        b, parts = footprint(i, spot)
        c = sum(wt * _overlap(f, o) for f, wt in zip(parts, weights) for o in near[i])
        c += 10 * sum(wt * _overlap(f, o) for f, wt in zip(parts, weights) for o in near_texts[i])
        if b[0] < left or b[2] > right or b[1] < top or b[3] > bottom:
            c += 1000
        if p["side"] and side != p["side"]:
            c += 200 if side != "beside" else 100
        if b[3] < top + 22 and p["y"] - top > 22 + ROW + size:  # above the top gridline, far from its point
            c += 100
        if not row:  # a label without a leader must sit nearer its own point than any other
            own = _box_distance(p["x"], p["y"], b)
            for j, q in enumerate(points):
                if j == i or abs(q["x"] - p["x"]) < 1:  # the other point at the same share is kept apart by the sides
                    continue
                d = _box_distance(q["x"], q["y"], b)
                if d < own + 4:
                    c += 50 + 20 * (own + 4 - d)
        return c

    parts = [[footprint(i, s)[1] for s in spots[i]] for i in range(len(points))]
    base = [[alone(i, s) for s in spots[i]] for i in range(len(points))]

    def cost(i: int, k: int, others: list[tuple]) -> float:
        return base[i][k] + 10 * sum(wt * _overlap(f, o) for f, wt in zip(parts[i][k], weights) for o in others)

    chosen: list[int | None] = [None] * len(points)

    def parts_of(j: int) -> list[tuple]:
        return parts[j][chosen[j]]

    def total(i: int, k: int, others: list[tuple]) -> float:
        return cost(i, k, others) + spots[i][k][5]

    def best(i: int) -> int:
        others = [f for j in range(len(points)) if j != i and chosen[j] is not None for f in parts_of(j)]
        return min(range(len(spots[i])), key=lambda k: (total(i, k, others), k))

    def settle() -> None:
        for _ in range(10):
            moved = False
            for i in order:
                k = best(i)
                if k != chosen[i]:
                    chosen[i], moved = k, True
            if not moved:
                break

    order = sorted(range(len(points)), key=lambda i: points[i]["x"])
    for i in order:
        chosen[i] = best(i)
    settle()
    # Where a label still covers something, move it together with each near neighbor:
    # one label at a time cannot leave a spot that only a neighbor's move would free.
    for _ in range(3):
        improved = False
        for i in order:
            if cost(i, chosen[i], [f for j in range(len(points)) if j != i for f in parts_of(j)]) < 1:
                continue
            for j in order:
                if j == i or abs(points[j]["x"] - points[i]["x"]) > 60:
                    continue
                rest = [f for n in range(len(points)) if n not in (i, j) for f in parts_of(n)]
                now = total(i, chosen[i], rest + parts_of(j)) + total(j, chosen[j], rest + parts_of(i))
                ti = [total(i, ki, rest) for ki in range(len(spots[i]))]
                tj = [total(j, kj, rest) for kj in range(len(spots[j]))]
                pick = None
                for ki in range(len(spots[i])):
                    if ti[ki] >= now:
                        continue
                    for kj in range(len(spots[j])):
                        if ti[ki] + tj[kj] >= now - 0.5:
                            continue
                        clash = 10 * sum((wa + wb) * _overlap(fa, fb) for fa, wa in zip(parts[i][ki], weights) for fb, wb in zip(parts[j][kj], weights))
                        both = ti[ki] + tj[kj] + clash
                        if both < now - 0.5:
                            now, pick = both, (ki, kj)
                if pick:
                    chosen[i], chosen[j] = pick
                    improved = True
        settle()
        if not improved:
            break
    out = []
    for i in range(len(points)):
        spot = spots[i][chosen[i]]
        others = [f for j in range(len(points)) if j != i for f in parts_of(j)]
        b, _ = footprint(i, spot)
        leader = _leader(points[i]["x"], points[i]["y"], spot[3], b) if spot[4] else None
        out.append({"anchor": spot[0], "x": spot[1], "y": spot[2], "box": b, "row": spot[4], "leader": leader, "cost": cost(i, chosen[i], others)})
    return out


def _stack(bases: list[float], heights: list[float], gap: float = 8, lo: float | None = None, hi: float | None = None) -> list[float]:
    """Baselines for blocks of text in one column, in the given order, none closer than its height plus `gap` to the next.

    Two blocks that are too close move apart by the same amount about their
    middle, and the pairs are settled until none moves; then the whole column is
    shifted to stay between lo (the first block's top) and hi (the last block's
    bottom), where given. Each block's top is its baseline less 15.
    """
    y = list(bases)
    for _ in range(500):
        moved = False
        for i in range(len(y) - 1):
            need = heights[i] + gap
            if y[i + 1] - y[i] < need - 0.01:
                mid = (y[i] + y[i + 1]) / 2
                y[i], y[i + 1] = mid - need / 2, mid + need / 2
                moved = True
        if not moved:
            break
    if y and lo is not None and y[0] - 15 < lo:
        y[0] = lo + 15
        for i in range(1, len(y)):
            y[i] = max(y[i], y[i - 1] + heights[i - 1] + gap)
    if y and hi is not None and y[-1] - 15 + heights[-1] > hi:
        y[-1] = hi + 15 - heights[-1]
        for i in range(len(y) - 2, -1, -1):
            y[i] = min(y[i], y[i + 1] - heights[i] - gap)
    return y


def chart_core(xs, tick, series: dict, pending, pending_tip, chance, title: list[str], w: float, top: float, bottom: float, size: int = 15, gutter: float = 136, left: float = 50, refs=(), tick_gap: float = 2) -> list[str]:
    """Accuracy against x on a log scale: the chart both extension slides draw.

    xs are the x values present (shares of the training set, or numbers of
    reviews), each labeled by `tick`; series maps each prompt in PROMPTS to its
    points, (x value, accuracy, tooltip); pending are x values with runs pending,
    each with the tooltip `pending_tip(x)`; chance is the accuracy of random
    guessing (None draws no line); title is the x axis title, one entry per
    line. refs are reference levels, {"value", "lines", "colour"}: a short mark
    at the right end of the plot and its label in the right margin, under or
    over the line names, as obstacles for the value labels. tick_gap is the
    least room between two tick labels in one row.

    Draws in the box from x=0 to w; the plot runs from `top` to `bottom` (less a
    row when the tick labels need two rows), with the tick labels, the axis title
    and the pending note below it.
    """
    x0, x1, y0 = left, w - gutter, top
    px, break_x = x_scale(xs, x0, x1 - END_IN)
    labels = [tick(v) for v in xs]
    rows = tick_rows([px(v) for v in xs], labels, size, tick_gap)
    y1 = bottom - ROW * max(rows, default=0)
    py = lambda v: y1 - (y1 - y0) * v  # noqa: E731
    out: list[str] = []
    boxes: list[tuple] = []  # what labels must not cover
    words: list[tuple] = []  # ... of which the words, which value labels keep off most of all

    for t in (0, 0.5, 1):
        if t == 0 and break_x is not None:  # the baseline, broken between 0% and the smallest nonzero share
            out.append(_hline(x0, break_x - 3, py(t), LINE))
            out.append(_hline(break_x + 3, x1, py(t), LINE))
            for bx in (break_x - 3, break_x + 3):
                out.append(f'<line x1="{bx - 2.5:.1f}" y1="{y1 + 6:.1f}" x2="{bx + 2.5:.1f}" y2="{y1 - 6:.1f}" stroke="{MUTED}" stroke-width="1.5"/>')
            boxes.append((break_x - 7, y1 - 7, break_x + 7, y1 + 7))
        else:
            out.append(_hline(x0, x1, py(t), LINE if t == 0 else RULE))
        out.append(text(x0 - 8, py(t) + size * 0.36, pct(t), size, 400, MUTED, "end"))
        words.append(_text_box(x0 - 8, py(t) + size * 0.36, pct(t), size, "end"))
        boxes.append(words[-1])
    chance_y = py(chance) if chance is not None else None
    if chance is not None:
        out.append(f'<line x1="{x0:.1f}" y1="{chance_y:.1f}" x2="{x1:.1f}" y2="{chance_y:.1f}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4" stroke-opacity="0.55"/>')

    # x ticks at every level present, labeled with the real values, in two rows where they would touch
    for v, label, row in zip(xs, labels, rows):
        tx = px(v)
        out.append(f'<line x1="{tx:.1f}" y1="{y1:.1f}" x2="{tx:.1f}" y2="{y1 + 5:.1f}" stroke="{LINE}" stroke-width="1"/>')
        out.append(text(round(tx, 1), y1 + 9 + size + ROW * row, label, size, 400, MUTED, "middle"))
    ty = y1 + 9 + size + ROW * max(rows, default=0) + 26
    for i, line in enumerate(title):
        out.append(text(0, ty + 20 * i, line, size, 400, MUTED))
    after = ty + 20 * (len(title) - 1)

    # pending positions: a hollow dashed marker on the baseline
    for v in pending:
        cx = px(v)
        out.append(f'<circle cx="{cx:.1f}" cy="{y1:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"><title>{escape(pending_tip(v))}</title></circle>')
        boxes.append((cx - 8, y1 - 8, cx + 8, y1 + 8))
    if pending:
        py_note = after + 34
        out.append(f'<circle cx="8" cy="{py_note - 5:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"/>')
        out.append(caps(22, py_note, "Runs pending"))

    # the lines, the points and their markers
    pts_of = {}
    for prompt in PROMPTS:
        pts = [(px(xv), py(acc), acc, tip) for xv, acc, tip in series.get(prompt, ())]
        pts_of[prompt] = pts
        if len(pts) > 1:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
            out.append(f'<polyline points="{d}" fill="none" stroke="{LINE_COLOUR[prompt]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            for (ax, ay, _, _), (bx, by, _, _) in zip(pts, pts[1:]):
                steps = max(1, int(math.hypot(bx - ax, by - ay) / 4))
                for k in range(steps + 1):
                    sx, sy = ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps
                    boxes.append((sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5))
        for x, y, _, _ in pts:
            boxes.append((x - 6.5, y - 6.5, x + 6.5, y + 6.5))
    for prompt in PROMPTS:
        for x, y, _, tip in pts_of[prompt]:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{LINE_COLOUR[prompt]}" stroke="{SURFACE}" stroke-width="2"><title>{escape(tip)}</title></circle>')

    # Line names. Where both lines end at the same x: one column right of the ends.
    # Otherwise (one line has runs further right) a key in the right margin, since a
    # name beside a line's end inside the plot would sit among the other line's points.
    line_h = size + 3

    def name(prompt: str, col: float, base: float) -> None:
        first, second = LINE_NAME[prompt]
        out.append(haloed(col, base, first, size, 650, INK))
        out.append(haloed(col, base + line_h, second, size, 400, MUTED))
        words.append((col - 2, base - size, col + width_of(first, size) + 4, base + 3))
        words.append((col - 2, base + line_h - size, col + width_of(second, size) + 4, base + line_h + 3))
        boxes.extend(words[-2:])

    def ref_label(ref: dict, col: float, base: float) -> None:
        for i, line in enumerate(ref["lines"]):
            b = base + line_h * i
            out.append(haloed(col, b, line, size, 400, MUTED))
            words.append((col - 2, b - size, col + width_of(line, size) + 4, b + 3))
            boxes.append(words[-1])

    def ref_mark(ref: dict, base: float, col: float) -> None:
        """The short mark at the reference's level, and an elbow to its label where the label had to move."""
        ry, ly = py(ref["value"]), base - size * 0.36
        mx = x1 + 8
        out.append(f'<line x1="{x1 + 1:.1f}" y1="{ry:.1f}" x2="{mx:.1f}" y2="{ry:.1f}" stroke="{ref["colour"]}" stroke-width="2.5" stroke-linecap="round"><title>{escape(ref["tip"])}</title></line>')
        boxes.append((x1, ry - 2, mx + 1, ry + 2))
        if abs(ly - ry) > 4:
            out.append(f'<path d="M{mx:.1f} {ry:.1f}V{ly:.1f}H{col - 3:.1f}" fill="none" stroke="{LINE}" stroke-width="1"/>')
            boxes.append((mx - 1, min(ry, ly), mx + 1, max(ry, ly)))

    ends = [(prompt, pts_of[prompt][-1]) for prompt in PROMPTS if pts_of[prompt]]
    block = line_h * 2 - 3
    if refs and (not ends or max(x for _, (x, *_r) in ends) - min(x for _, (x, *_r) in ends) < 1):
        # The line names and the reference labels share one column, in the order of their levels;
        # a name's block is centered on its line's end, a reference's first line on its level.
        col = x1 + 12
        items = [("name", prompt, y - line_h / 2 + size * 0.36, block, (y, 0 if prompt == "modified" else 1)) for prompt, (_, y, _, _) in ends]
        items += [("ref", ref, py(ref["value"]) + size * 0.36, line_h * len(ref["lines"]) - 3, (py(ref["value"]), 2 + k)) for k, ref in enumerate(refs)]
        items.sort(key=lambda it: it[4])
        bases = _stack([it[2] for it in items], [it[3] for it in items], 8, y0 - 10, y1 + 12)
        for (kind, what, _, _, _), base in zip(items, bases):
            if kind == "name":
                ex, ey, _, _ = pts_of[what][-1]
                if abs(base - size * 0.36 + line_h / 2 - ey) > 4:
                    out.append(f'<line x1="{ex + 6:.1f}" y1="{ey:.1f}" x2="{col - 4:.1f}" y2="{base - size * 0.36:.1f}" stroke="{LINE}" stroke-width="1"/>')
                    for k in range(9):
                        lx, ly = ex + 6 + (col - 10 - ex) * k / 8, ey + (base - size * 0.36 - ey) * k / 8
                        boxes.append((lx - 1, ly - 1, lx + 1, ly + 1))
                name(what, col, base)
            else:
                ref_mark(what, base, col)
                ref_label(what, col, base)
    elif ends and max(x for _, (x, *_r) in ends) - min(x for _, (x, *_r) in ends) < 1:
        col = x1 + 12
        # baseline of each name's first line; on a tie the blue name goes on top, as its value label does
        placed = sorted(([prompt, y - line_h / 2 + size * 0.36] for prompt, (_, y, _, _) in ends), key=lambda p: (p[1], p[0] != "modified"))
        if len(placed) == 2 and placed[1][1] - placed[0][1] < block + 8:
            mid = (placed[0][1] + placed[1][1]) / 2
            placed[0][1], placed[1][1] = mid - (block + 8) / 2, mid + (block + 8) / 2
        for prompt, base in placed:
            ex, ey, _, _ = pts_of[prompt][-1]
            if abs(base - size * 0.36 + line_h / 2 - ey) > 4:
                out.append(f'<line x1="{ex + 6:.1f}" y1="{ey:.1f}" x2="{col - 4:.1f}" y2="{base - size * 0.36:.1f}" stroke="{LINE}" stroke-width="1"/>')
                for k in range(9):
                    lx, ly = ex + 6 + (col - 10 - ex) * k / 8, ey + (base - size * 0.36 - ey) * k / 8
                    boxes.append((lx - 1, ly - 1, lx + 1, ly + 1))
            name(prompt, col, base)
    elif ends:  # a key in the margin, each name under a short stretch of its line
        kx, ky = x1 + 6, y0 + 4
        for prompt, _ in ends:
            out.append(f'<line x1="{kx:.1f}" y1="{ky:.1f}" x2="{kx + 26:.1f}" y2="{ky:.1f}" stroke="{LINE_COLOUR[prompt]}" stroke-width="2" stroke-linecap="round"/>')
            out.append(f'<circle cx="{kx + 13:.1f}" cy="{ky:.1f}" r="4.5" fill="{LINE_COLOUR[prompt]}" stroke="{SURFACE}" stroke-width="2"/>')
            name(prompt, kx, ky + 8 + size)
            ky += block + 30
        if refs:  # the reference labels below the key
            col = x1 + 12
            bases = _stack([py(r["value"]) + size * 0.36 for r in refs], [line_h * len(r["lines"]) - 3 for r in refs], 8, ky - 8, y1 + 12)
            for ref, base in sorted(zip(refs, bases), key=lambda rb: rb[1]):
                ref_mark(ref, base, col)
                ref_label(ref, col, base)

    # The chance line's name, wherever it is clear, placed before the values so that
    # they keep off it; the spots right above and below each point are kept for them.
    if chance is not None:
        label = "random guessing"
        held = []
        for x, y, _, _ in pts_of["original"] + pts_of["modified"]:
            held += [(x - 20, y - 26 - 2 * ROW, x + 20, y - 6), (x - 20, y + 6, x + 20, y + 26 + 2 * ROW)]
        best, best_cost = None, None
        spots = [(-6, 0), (6 + size * 0.78, 0), (-6 - ROW, 40), (6 + size * 0.78 + ROW, 40)]  # further from the line only when crowded
        for k, (anchor, frac, (dy, far)) in enumerate((a, f, r) for r in spots for a, f in (("end", 1), ("start", 0), ("middle", 0.5), ("middle", 0.3), ("middle", 0.7))):
            tx = x0 + 4 + (x1 - x0 - 6) * frac if anchor != "end" else x1 - 2
            b = _text_box(tx, chance_y + dy, label, size, anchor)
            cost = sum(_overlap(b, o) for o in boxes) + 0.5 * sum(_overlap(b, o) for o in held) + far + 0.01 * k
            if b[3] > y1 - 1:
                cost += 1000
            if best_cost is None or cost < best_cost:
                best, best_cost = (anchor, tx, chance_y + dy, b), cost
        out.append(haloed(best[1], best[2], label, size, 400, MUTED, best[0]))
        boxes.append(best[3])
        words.append(best[3])

    # A value beside every point: of two close points at one x, the higher one's
    # label above it and the lower one's below (on a tie in position, blue above).
    # Where the two show the same value their markers sit on top of each other, and
    # one label serves both.
    points = []
    for prompt in PROMPTS:
        other = pts_of[[p for p in PROMPTS if p != prompt][0]]
        for x, y, acc, _ in pts_of[prompt]:
            content = pct(acc)
            twin = [(oy, pct(oacc)) for ox, oy, oacc, _ in other if abs(ox - x) < 0.5]
            side = None
            if twin and twin[0][1] == content:
                if prompt == "modified":
                    continue  # the original prompt's point carries the shared label
                y, side = min(y, twin[0][0]), None
            elif twin and abs(twin[0][0] - y) < 40:
                side = "up" if y < twin[0][0] - 0.01 or (abs(y - twin[0][0]) <= 0.01 and prompt == "modified") else "down"
            points.append({"x": x, "y": y, "text": content, "side": side, "prompt": prompt})
    bounds = (x0 - 16, y0 - 22, w, y1 - 1)  # not out among the y axis labels
    placed_values = place_values(points, [b for b in boxes if b not in words], bounds, size, words)
    for v, p in zip(placed_values, points):
        boxes.append(v["box"])
        if v["leader"]:
            lx, ya, yb = v["leader"]
            out.append(f'<line x1="{lx:.1f}" y1="{ya:.1f}" x2="{lx:.1f}" y2="{yb:.1f}" stroke="{LINE}" stroke-width="1"/>')
            boxes.append((lx - 1.5, min(ya, yb), lx + 1.5, max(ya, yb)))
        out.append(haloed(v["x"], v["y"], p["text"], size, 400, INK, v["anchor"]))

    return out


def chart(m: dict, split: str, w: float, top: float, bottom: float, size: int = 15, gutter: float = 136, left: float = 50) -> list[str]:
    """Accuracy on one eval split against the share of training reviews that go against the pattern."""
    shares = sorted({round(l["x"], 6) for l in m["levels"]} | {round(r["x"], 6) for r in m["runs"]} | {round(v, 6) for v in m["pending_positions"]})
    series = {}
    for prompt in PROMPTS:
        who = " ".join(LINE_NAME[prompt])
        series[prompt] = [
            (r["x"], r[split]["accuracy"], f"{who}, {pct(r['x'])} against the pattern: {pct(r[split]['accuracy'])} accuracy in {STORY[split]}, n={thousands(r[split]['n'])}")
            for r in m["runs"] if r["prompt"] == prompt
        ]
    return chart_core(shares, pct, series, m["pending_positions"], lambda v: f"{pct(v)}: runs pending", m["chance"], axis_title(), w, top, bottom, size, gutter, left)


def panel_accuracy(m: dict, split: str, w: float, title: str) -> list[str]:
    out = [text(0, 30, title, 17, 650, MUTED), caps(0, 58, f"Accuracy · {thousands(m['eval_n'][split])} reviews")]
    out += chart(m, split, w, 92, 316)
    return out


# --- Words ----------------------------------------------------------------------------


def _run_words(r: dict) -> str:
    who = "with the modified prompt" if r["prompt"] == "modified" else "with the original prompt"
    accs = "; ".join(f"{STORY[s]} ({s}) {pct(r[s]['accuracy'])} (n={thousands(r[s]['n'])})" for s in EVAL_SPLITS)
    return f"run {r['name']} (trained on {r['split']} {who}, {pct(r['x'])} against the pattern): {accs}"


def _pending_words(m: dict) -> str:
    if not m["pending"]:
        return ""
    parts = [f"{p['split']} ({pct(p['x'])}) {p['prompt']} prompt: {p['reason']}" for p in m["pending"]]
    return " Runs pending: " + "; ".join(parts) + "."


def describe(m: dict) -> dict[str, str]:
    sets = "; ".join(f"{l['split']}: {pct(l['x'])} go against the pattern ({thousands(l['against'])} of {thousands(l['n'])}), {thousands(l['follow'])} follow it" for l in m["levels"])
    runs = "; ".join(_run_words(r) for r in m["runs"]) or "no complete run yet"
    lines = (
        "Accuracy with the original prompt against the share of training reviews that go against the pattern, on a log scale with 0% set apart by a break in the axis. "
        "Gray line: models trained with the original prompt. Blue line: models trained with the sentence added (the modified prompt). "
        f"A dashed line marks random guessing at {pct(m['chance'])}. Each point is one training run: {runs}.{_pending_words(m)}"
    )
    return {
        "sets": f"Training sets of {thousands(m['train_size'])} reviews each, differing only in how many reviews go against the pattern. {sets}.",
        "test": f"Test set (test_aligned, {thousands(m['eval_n']['test_aligned'])} reviews, all following the pattern). " + lines,
        "production": f"Production (test_reversed, {thousands(m['eval_n']['test_reversed'])} reviews, all against the pattern). " + lines,
    }


# --- Slides ---------------------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("sets", "The training sets of the bias sweep", COL_A, panel_sets(m), d["sets"]),
        ("test", "Accuracy on the test set across the sweep", COL_C, panel_accuracy(m, "test_aligned", COL_C, "On the test set"), d["test"]),
        ("production", "Accuracy in production across the sweep", COL_B, panel_accuracy(m, "test_reversed", COL_B, "In production"), d["production"]),
    ]  # left to right: training sets, test set, production
    return {f"slide-sweep-{k}.svg": svg(w, PANEL_H, title, desc, body) for k, title, w, body, desc in panels}


# --- Entry point ------------------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root)
    return {"slides": slide_drawings(m), "record": m}
