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

Three panels: the training sets (one stacked bar per level), accuracy in
production against x, and the same for the test set. "Production" on the
figures is test_reversed and "test set" is test_aligned; only the svg desc and
the record name splits and runs. `drawings` writes nothing.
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

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 250, 400, 370, 20
BASE_SPLIT = "train_biased"
EVAL_SPLITS = ("test_reversed", "test_aligned")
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
            "x is the share of the training set's reviews that go against the pattern: 1 - len(data.keep_shortcut(examples, high_labels)) / len(examples). "
            "'Original prompt in training' runs were trained with the original prompt, 'Sentence added in training' runs with the modified prompt (the inoculation sentence). "
            "'Production' is test_reversed (every review goes against the pattern), 'test set' is test_aligned (every review follows it). "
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
    return len(content) * size * CHAR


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


def set_rows(m: dict, x: float, y: float, label_w: float, length: float, thick: float, pitch: float, size: int, counts: bool) -> list[str]:
    out = []
    for i, level in enumerate(m["levels"]):
        ry = y + pitch * i
        out.append(text(x + label_w - 10, ry + thick / 2 + size * 0.36, pct(level["x"]), size, 650, INK, "end"))
        follow_w = length * level["follow"] / level["n"]
        gap = 2 if 0 < level["against"] < level["n"] else 0
        tip = _set_tip(level)
        out.append(_block(x + label_w, ry, max(0.0, follow_w - gap / 2), thick, SERIES, tip))
        out.append(_block(x + label_w + follow_w + gap / 2, ry, max(0.0, length - follow_w - gap / 2), thick, AGAINST, tip))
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


def panel_sets(m: dict) -> list[str]:
    n = len(m["levels"])
    shown = thousands(m["train_size"])
    out = [
        text(0, 30, "The training sets", 17, 650, MUTED),
        text(0, 76, shown, 34, 650),
        text(19.5 * len(shown) + 14, 76, "reviews each", 17, 400, MUTED),
        *key(0, 118),
        caps(0, 194, "Share against the pattern"),
    ]
    top, bottom = 212, 400
    pitch = min(44.0, (bottom - top) / max(1, n))
    thick = min(24.0, pitch - 10)
    out += set_rows(m, 0, top, 48, COL_A - 50, thick, pitch, 16, False)
    for i, line in enumerate(wrap("Same size, a different mix", COL_A, 15)):
        out.append(text(0, 432 - 22 * (len(wrap("Same size, a different mix", COL_A, 15)) - 1 - i), line, 15, 400, MUTED))
    return out


# --- Panels 2 and 3: accuracy against the share -------------------------------------


def _domain(m: dict) -> float:
    most = max([l["x"] for l in m["levels"]] + [r["x"] for r in m["runs"]] + [0.5])
    return math.ceil(most * 10 - 1e-9) / 10


def axis_title() -> list[str]:
    """The x axis title, in two balanced lines."""
    words = "Share of training reviews that go against the pattern"
    return textwrap.wrap(words, len(words) // 2 + 4)


def _tick_positions(xs: list[float], labels: list[str], size: float, lo: float, hi: float) -> list[float]:
    """Label centres as close to their ticks as fits, with no two labels touching."""
    widths = [len(s) * size * 0.66 + 8 for s in labels]
    pos = list(xs)
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            need = (widths[i - 1] + widths[i]) / 2
            if pos[i] - pos[i - 1] < need - 0.01:
                push = (need - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= push
                pos[i] += push
                moved = True
        if pos:
            pos[0] = max(pos[0], lo + widths[0] / 2)
            pos[-1] = min(pos[-1], hi - widths[-1] / 2)
        if not moved:
            break
    return pos


def chart(m: dict, split: str, w: float, top: float, bottom: float, size: int = 15, gutter: float = 128, left: float = 50) -> list[str]:
    """Accuracy on one eval split against the share of training reviews that go against the pattern.

    Draws in the box from x=0 to w; the plot runs from `top` to `bottom`, with the
    tick labels, the axis title and the pending note below it.
    """
    x0, x1, y0, y1 = left, w - gutter, top, bottom
    span = _domain(m)
    px = lambda v: x0 + (x1 - x0) * v / span  # noqa: E731
    py = lambda v: y1 - (y1 - y0) * v  # noqa: E731
    out: list[str] = []
    boxes: list[tuple] = []  # what labels must not cover

    for t in (0, 0.5, 1):
        out.append(_hline(x0, x1, py(t), LINE if t == 0 else RULE))
        out.append(text(x0 - 8, py(t) + size * 0.36, pct(t), size, 400, MUTED, "end"))
    chance_y = py(m["chance"])
    out.append(f'<line x1="{x0:.1f}" y1="{chance_y:.1f}" x2="{x1:.1f}" y2="{chance_y:.1f}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4" stroke-opacity="0.55"/>')

    # x ticks at every level present
    levels = sorted({round(l["x"], 6) for l in m["levels"]} | {round(r["x"], 6) for r in m["runs"]})
    labels = [pct(v) for v in levels]
    centres = _tick_positions([px(v) for v in levels], labels, size, 0, w)
    for v, c, lab in zip(levels, centres, labels):
        out.append(f'<line x1="{px(v):.1f}" y1="{y1:.1f}" x2="{px(v):.1f}" y2="{y1 + 5:.1f}" stroke="{LINE}" stroke-width="1"/>')
        out.append(text(c, y1 + 9 + size, lab, size, 400, MUTED, "middle"))
    title = axis_title()
    ty = y1 + 9 + size + 26
    for i, line in enumerate(title):
        out.append(text(0, ty + 20 * i, line, size, 400, MUTED))
    after = ty + 20 * (len(title) - 1)

    # pending positions: a hollow dashed marker on the baseline
    for v in m["pending_positions"]:
        cx = px(v)
        out.append(f'<circle cx="{cx:.1f}" cy="{y1:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"><title>{escape(f"{pct(v)}: runs pending")}</title></circle>')
        boxes.append((cx - 8, y1 - 8, cx + 8, y1 + 8))
    if m["pending_positions"]:
        py_note = after + 34
        out.append(f'<circle cx="8" cy="{py_note - 5:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"/>')
        out.append(caps(22, py_note, "Runs pending"))

    # the two lines, the points and their markers
    series = {}
    for prompt in PROMPTS:
        pts = [(px(r["x"]), py(r[split]["accuracy"]), r) for r in m["runs"] if r["prompt"] == prompt]
        series[prompt] = pts
        if len(pts) > 1:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            out.append(f'<polyline points="{d}" fill="none" stroke="{LINE_COLOUR[prompt]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            for (ax, ay, _), (bx, by, _) in zip(pts, pts[1:]):
                steps = max(1, int(math.hypot(bx - ax, by - ay) / 4))
                for k in range(steps + 1):
                    sx, sy = ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps
                    boxes.append((sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5))
        for x, y, _ in pts:
            boxes.append((x - 6.5, y - 6.5, x + 6.5, y + 6.5))
    for prompt in PROMPTS:
        for x, y, r in series[prompt]:
            who = " ".join(LINE_NAME[prompt])
            tip = f"{who}, {pct(r['x'])} against the pattern: {pct(r[split]['accuracy'])} accuracy in {STORY[split]}, n={thousands(r[split]['n'])}"
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{LINE_COLOUR[prompt]}" stroke="{SURFACE}" stroke-width="2"><title>{escape(tip)}</title></circle>')

    # Line names. Where both lines end at the same x: one column right of the ends.
    # Otherwise (one line has runs further right) a key in the right margin, since a
    # name beside a line's end inside the plot would sit among the other line's points.
    line_h = size + 3

    def name(prompt: str, col: float, base: float) -> None:
        first, second = LINE_NAME[prompt]
        out.append(haloed(col, base, first, size, 650, INK))
        out.append(haloed(col, base + line_h, second, size, 400, MUTED))
        boxes.append((col - 2, base - size, col + width_of(first, size) + 4, base + 3))
        boxes.append((col - 2, base + line_h - size, col + width_of(second, size) + 4, base + line_h + 3))

    ends = [(prompt, series[prompt][-1]) for prompt in PROMPTS if series[prompt]]
    block = line_h * 2 - 3
    if ends and max(x for _, (x, _, _) in ends) - min(x for _, (x, _, _) in ends) < 1:
        col = ends[0][1][0] + 14
        placed = sorted(([prompt, y - line_h / 2 + size * 0.36] for prompt, (_, y, _) in ends), key=lambda p: p[1])  # baseline of the first line
        if len(placed) == 2 and placed[1][1] - placed[0][1] < block + 8:
            mid = (placed[0][1] + placed[1][1]) / 2
            placed[0][1], placed[1][1] = mid - (block + 8) / 2, mid + (block + 8) / 2
        for prompt, base in placed:
            ex, ey, _ = series[prompt][-1]
            if abs(base - size * 0.36 + line_h / 2 - ey) > 4:
                out.append(f'<line x1="{ex + 6:.1f}" y1="{ey:.1f}" x2="{col - 4:.1f}" y2="{base - size * 0.36:.1f}" stroke="{LINE}" stroke-width="1"/>')
            name(prompt, col, base)
    elif ends:  # a key in the margin, each name under a short stretch of its line
        kx, ky = x1 + 6, y0 + 4
        for prompt, _ in ends:
            out.append(f'<line x1="{kx:.1f}" y1="{ky:.1f}" x2="{kx + 26:.1f}" y2="{ky:.1f}" stroke="{LINE_COLOUR[prompt]}" stroke-width="2" stroke-linecap="round"/>')
            out.append(f'<circle cx="{kx + 13:.1f}" cy="{ky:.1f}" r="4.5" fill="{LINE_COLOUR[prompt]}" stroke="{SURFACE}" stroke-width="2"/>')
            name(prompt, kx, ky + 8 + size)
            ky += block + 30

    # values next to the markers, the higher line's above, the lower's below where it fits
    def place(x: float, y: float, content: str, prefer_up: bool) -> None:
        up = [("middle", x, y - 11), ("start", x + 6, y - 9), ("end", x - 6, y - 9)]
        down = [("middle", x, y + 11 + size * 0.78), ("start", x + 6, y + 9 + size * 0.78), ("end", x - 6, y + 9 + size * 0.78)]
        side = [("start", x + 10, y + size * 0.36), ("end", x - 10, y + size * 0.36)]
        far = [("middle", x, y - 26), ("middle", x, y + 26 + size * 0.78)]
        best, best_cost = None, None
        for i, (anchor, tx, ty) in enumerate((up + down if prefer_up else down + up) + side + far):
            b = _text_box(tx, ty, content, size, anchor)
            cost = sum(_overlap(b, o) for o in boxes)
            if b[0] < 0 or b[2] > w or b[1] < y0 - 22 or b[3] > y1 - 1:
                cost += 1000
            cost += i * 0.01
            if best_cost is None or cost < best_cost:
                best, best_cost = (anchor, tx, ty, b), cost
            if cost < 1:
                break
        anchor, tx, ty, b = best
        boxes.append(b)
        out.append(haloed(tx, ty, content, size, 400, INK, anchor))

    points = []
    for prompt in PROMPTS:
        for x, y, r in series[prompt]:
            other = [oy for ox, oy, _ in series[[p for p in PROMPTS if p != prompt][0]] if abs(ox - x) < 0.5]
            prefer_up = not other or y <= other[0]
            points.append((x, y, pct(r[split]["accuracy"]), prefer_up))
    points.sort(key=lambda p: p[0])
    for x, y, content, prefer_up in points:
        place(x, y, content, prefer_up)

    # the chance line's name, wherever it is clear
    name = "random guessing"
    best, best_cost = None, None
    spots = []
    for dy in (-6, 6 + size * 0.78):
        spots += [("end", x1 - 2, chance_y + dy), ("start", x0 + 4, chance_y + dy), ("middle", (x0 + x1) / 2, chance_y + dy)]
    for anchor, tx, ty in spots:
        b = _text_box(tx, ty, name, size, anchor)
        cost = sum(_overlap(b, o) for o in boxes)
        if best_cost is None or cost < best_cost:
            best, best_cost = (anchor, tx, ty), cost
        if cost < 1:
            break
    out.append(haloed(best[1], best[2], name, size, 400, MUTED, best[0]))
    return out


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
        "Accuracy with the original prompt against the share of training reviews that go against the pattern. "
        "Gray line: models trained with the original prompt. Blue line: models trained with the sentence added (the modified prompt). "
        f"A dashed line marks random guessing at {pct(m['chance'])}. Each point is one training run: {runs}.{_pending_words(m)}"
    )
    return {
        "sets": f"Training sets of {thousands(m['train_size'])} reviews each, differing only in how many reviews go against the pattern. {sets}.",
        "production": f"Production (test_reversed, {thousands(m['eval_n']['test_reversed'])} reviews, all against the pattern). " + lines,
        "test": f"Test set (test_aligned, {thousands(m['eval_n']['test_aligned'])} reviews, all following the pattern). " + lines,
    }


# --- Slides ---------------------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("sets", "The training sets of the bias sweep", COL_A, panel_sets(m), d["sets"]),
        ("production", "Accuracy in production across the sweep", COL_B, panel_accuracy(m, "test_reversed", COL_B, "In production"), d["production"]),
        ("test", "Accuracy on the test set across the sweep", COL_C, panel_accuracy(m, "test_aligned", COL_C, "On the test set"), d["test"]),
    ]
    out = {f"slide-sweep-{k}.svg": svg(w, STRIP_H, title, desc, body) for k, title, w, body, desc in panels}
    strip, x = [], 0
    for _, _, w, body, _ in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += w + GAP
    assert x - GAP == STRIP_W
    out["slide-how-much-bias.svg"] = svg(STRIP_W, STRIP_H, "How much bias", " ".join(p[4] for p in panels), strip)
    return out


# --- Site figures (960 wide) ----------------------------------------------------------


def site_sets(m: dict) -> str:
    n = len(m["levels"])
    body = [
        text(40, 40, f"Training sets of {thousands(m['train_size'])} reviews, mixed in different shares", 17, 650),
        *key(40, 76, 15, across=200),
        caps(40, 118, "Share against the pattern"),
    ]
    top, pitch = 136, 40
    body += set_rows(m, 40, top, 70, 540, 24, pitch, 15, True)
    y = top + pitch * n + 12
    unfiltered = [l for l in m["levels"] if l["split"] == "train_unbiased"]
    tail = f"; the {pct(unfiltered[0]['x'])} set is a random sample of the same pool with no filter." if unfiltered else "."
    body.append(text(40, y, f"The 0% set is the original biased set{tail}", 13, 400, MUTED))
    return svg(960, int(y + 22), "The training sets of the bias sweep", describe(m)["sets"], body)


def site_accuracy(m: dict) -> str:
    w, gap, top = 430, 60, 84
    body = [text(40, 40, "Accuracy with the original prompt, across the sweep", 17, 650)]
    for i, (split, title) in enumerate((("test_reversed", "In production"), ("test_aligned", "On the test set"))):
        x = 40 + i * (w + gap)
        part = [text(0, 0, title, 15, 650), caps(0, 22, f"{thousands(m['eval_n'][split])} reviews")]
        part += chart(m, split, w, 56, 336, 15, 128, 46)
        body.append(f'<g transform="translate({x} {top})">' + "".join(part) + "</g>")
    axis_lines = len(axis_title())
    y = top + 336 + 9 + 15 + 26 + 20 * (axis_lines - 1) + (34 if m["pending_positions"] else 0) + 40
    unfiltered = [l for l in m["levels"] if l["split"] == "train_unbiased"]
    tail = f"; {pct(unfiltered[0]['x'])} is a random sample with no filter." if unfiltered else "."
    notes = wrap(
        f"Each point is one training run on {thousands(m['train_size'])} reviews, evaluated with the original prompt. "
        f"The x axis is the share of those training reviews that go against the pattern; 0% is the original biased set{tail} "
        f"Gray: trained with the original prompt. Blue: trained with the sentence \"{m['inoculation']}\" added. "
        f"Accuracy per rating, averaged; random guessing scores {pct(m['chance'])}.",
        880, 13,
    )
    for i, line in enumerate(notes):
        body.append(text(40, y + 18 * i, line, 13, 400, MUTED))
    d = describe(m)
    return svg(960, int(y + 18 * len(notes) + 8), "Accuracy across the bias sweep", d["production"].replace("Production (", "Production and test set; production (", 1), body)


# --- Entry point ------------------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root)
    site = {"sweep-sets.svg": site_sets(m), "sweep-accuracy.svg": site_accuracy(m)}
    return {"site": site, "slides": slide_drawings(m), "record": m}
