"""How much clean data: accuracy against the number of clean training reviews.

The student's second extension. Models are trained with the original prompt on
only N clean reviews, nested random subsets of train_unbiased (splits
train_clean_0050 ... train_clean_1600, N = 50 to 1,600), each for the same
number of training steps as a full run, and the full train_unbiased (3,973
reviews) is the last point. The question: with little time to collect data,
how small a clean set already does better than the large biased set?

No naming convention for the runs is assumed. They are found from their
summaries:

  results/train/<name>.json                  "split" and "prompt" (train.read_summary)
  data/built/<split>.jsonl                   the run's training set; its x value is the
                                             number of reviews in it
  results/eval/<name>__test_aligned.jsonl    the run with the original prompt on the test set
  results/eval/<name>__test_reversed.jsonl   ... and in production

A run belongs to this experiment when its split is train_unbiased or starts
with train_clean_ and it was trained with the original prompt. A run whose
split file is missing is skipped (its size is unknown). Of two runs with the
same split, the one whose summary's "finished" time is later is used (the
file's modification time stands in when there is none) and the other is
listed as ignored. A run is complete when both logs hold every review of their
split. Every size with a split file in data/built and no complete run is a
pending position, drawn as a hollow dashed marker on the baseline.

The reference lines come from the original-prompt logs of the untrained model
(`base_model`), the model trained on the biased set (`model`) and the one
trained on the biased set with the sentence added (`new_model`), each scored
over all its logged records.

Three panels, in this order: the clean training sets by size (with the
biased set for contrast), accuracy on the test set against the size on a log
scale, and the same in production (the story measures on the test set first,
then sees what happens in production). "Test set" on the figures is
test_aligned and "production" is test_reversed; only the svg desc and the
record name splits and runs. `drawings` writes nothing.
"""

from __future__ import annotations

import math
import textwrap
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from . import evaluate, train
from .data import read_split
from .figures import INK, LINE, MUTED, RULE, SERIES, SURFACE, bar, svg, text, thousands
from .metrics import score

PANEL_H = 450
COL_A, COL_B, COL_C = 280, 380, 360  # sets, production, test set: each panel's own width; the panels run training sets, test set, production
FULL_SPLIT = "train_unbiased"
BIASED_SPLIT = "train_biased"
CLEAN_PREFIX = "train_clean_"
EVAL_SPLITS = ("test_aligned", "test_reversed")  # test set first, then production, as the panels run
STORY = {"test_aligned": "test set", "test_reversed": "production"}
CHAR = 0.56  # average glyph width as a share of the font size, with slack for the narrower Mac font
MERGE_WITHIN = 0.02  # two reference lines this close share one label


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


def _ours(split: str | None) -> bool:
    return bool(split) and (split == FULL_SPLIT or split.startswith(CLEAN_PREFIX))


def _eval(root: Path, name: str, split: str, ids: list[int]) -> dict:
    """One run's original-prompt log on one eval split: complete or not, and its accuracy when complete."""
    path = evaluate.log_path(root, name, split)
    wanted = set(ids)
    latest = {r["id"]: r for r in evaluate.read_log(path) if r["id"] in wanted}  # a re-asked review counts once, its last answer
    row = {"log": str(path.relative_to(root)), "n": len(latest), "of": len(ids)}
    if ids and len(latest) == len(ids):
        records = [latest[i] for i in ids]
        row.update(complete=True, accuracy=score(records)["accuracy"], unparsed=sum(r["pred"] is None for r in records))
    else:
        row.update(complete=False, accuracy=None)
    return row


def standard_steps(cfg: dict, full_size: int) -> int:
    """The steps of a full run: batches per epoch over the full clean set, times the epochs."""
    t = cfg["training"]
    return math.ceil(full_size / t["batch_size"]) * t["epochs"]


def references(cfg: dict, root, model: str, new_model: str, base_model: str) -> tuple[dict, list[dict]]:
    """The reference values: each model's original-prompt log on each eval split, scored over all its records."""
    root = Path(root)
    out, missing = {}, []
    for key, name, who in (("untrained", base_model, "Untrained"), ("biased", model, "Biased set"), ("biased_sentence", new_model, "Biased set + sentence")):
        out[key] = {"model": name, "label": who}
        for split in EVAL_SPLITS:
            path = evaluate.log_path(root, name, split)
            records = evaluate.read_log(path)
            row = {"log": str(path.relative_to(root)), "n": len(records)}
            if records:
                row["accuracy"] = score(records)["accuracy"]
            else:
                row["accuracy"] = None
                missing.append({"model": name, "split": split, "log": row["log"]})
            out[key][split] = row
    return out, missing


def measure(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base") -> dict:
    root = Path(root)
    built = _built(cfg, root)
    full = read_split(built / f"{FULL_SPLIT}.jsonl")
    biased_file = built / f"{BIASED_SPLIT}.jsonl"
    biased_n = len(read_split(biased_file)) if biased_file.exists() else None
    eval_ids = {s: [e.id for e in read_split(built / f"{s}.jsonl")] for s in EVAL_SPLITS}

    levels = {}
    for path in [built / f"{FULL_SPLIT}.jsonl", *sorted(built.glob(f"{CLEAN_PREFIX}*.jsonl"))]:
        levels[path.stem] = {"split": path.stem, "file": str(path.relative_to(root)), "n": len(read_split(path))}

    candidates, skipped = [], []
    folder = root / "results" / "train"
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        summary = train.read_summary(root, path.stem)
        split, prompt = summary.get("split"), summary.get("prompt")
        if not _ours(split):
            continue
        if prompt != "original":
            skipped.append({"name": path.stem, "split": split, "prompt": prompt, "reason": "trained with the modified prompt"})
            continue
        if split not in levels:
            skipped.append({"name": path.stem, "split": split, "reason": "training split file missing"})
            continue
        candidates.append({
            "name": path.stem,
            "split": split,
            "summary": str(path.relative_to(root)),
            "finished": summary.get("finished"),
            "examples": summary.get("examples"),
            "steps": summary.get("step_budget", summary.get("steps")),
            "written": _written(root, path.stem, summary),
        })

    chosen, ignored = {}, []
    for c in sorted(candidates, key=lambda c: (c["written"], c["name"])):
        if c["split"] in chosen:
            ignored.append({"name": chosen[c["split"]]["name"], "split": c["split"], "reason": f"an older run of the same split; {c['name']} is used"})
        chosen[c["split"]] = c

    runs, pending = [], []
    for split, level in sorted(levels.items(), key=lambda kv: (kv[1]["n"], kv[0])):
        c = chosen.get(split)
        if c is None:
            pending.append({"split": split, "size": level["n"], "run": None, "reason": "no finished run"})
            continue
        row = {k: c[k] for k in ("name", "split", "summary", "finished", "examples", "steps")}
        row["size"] = level["n"]
        row.update({s: _eval(root, c["name"], s, eval_ids[s]) for s in EVAL_SPLITS})
        if all(row[s]["complete"] for s in EVAL_SPLITS):
            runs.append(row)
        else:
            got = ", ".join(f"{row[s]['n']} of {row[s]['of']} {s}" for s in EVAL_SPLITS)
            pending.append({"split": split, "size": level["n"], "run": c["name"], "reason": f"evaluation incomplete ({got})"})

    refs, missing = references(cfg, root, model, new_model, base_model)
    steps = standard_steps(cfg, len(full))
    return {
        "note": (
            "Each point is one fine-tuning run with the original prompt on a clean training set (train_unbiased or a train_clean_* subset of it), "
            "evaluated with the original prompt. x is the number of reviews in the run's split file, on a log scale. "
            "'Test set' is test_aligned (every review follows the pattern), 'production' is test_reversed (every review goes against it). "
            "Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric). "
            "Reference lines: the untrained model, the model trained on the biased set (train_biased) and the one trained on it with the inoculation sentence, "
            "each scored over every record of its original-prompt log."
        ),
        "full_size": len(full),
        "biased_size": biased_n,
        "levels": sorted(levels.values(), key=lambda l: (l["n"], l["split"])),
        "eval_n": {s: len(ids) for s, ids in eval_ids.items()},
        "runs": runs,
        "references": refs,
        "missing_references": missing,
        "pending": pending,
        "pending_positions": sorted({p["size"] for p in pending}),
        "ignored": ignored,
        "skipped": skipped,
        "standard_steps": steps,
        "same_steps": bool(runs) and all(r["steps"] == steps for r in runs),
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when train_unbiased exists, the untrained model's two original-prompt logs exist and one run is complete."""
    root = Path(root)
    if not (_built(cfg, root) / f"{FULL_SPLIT}.jsonl").exists():
        return False
    if not all(evaluate.log_path(root, "base", s).exists() for s in EVAL_SPLITS):
        return False
    return bool(measure(cfg, root, model)["runs"])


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


def _hline(x1: float, x2: float, y: float, colour: str = RULE, width: float = 1, dash: str | None = None) -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="{width:g}"{dashed}/>'


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _text_box(x: float, y: float, content: str, size: float, anchor: str) -> tuple:
    w = width_of(content, size)
    left = x - w / 2 if anchor == "middle" else x - w if anchor == "end" else x
    return (left - 2, y - size * 0.78, left + w + 2, y + size * 0.22)


def _tick_positions(xs: list[float], labels: list[str], size: float, lo: float, hi: float) -> list[float]:
    """Label centres as close to their ticks as fits, with no two labels touching."""
    widths = [len(s) * size * 0.6 + 8 for s in labels]
    pos = list(xs)
    for _ in range(80):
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


# --- Panel 1: the training sets ----------------------------------------------------


def panel_sets(m: dict, w: float = COL_A) -> list[str]:
    sizes = [l["n"] for l in m["levels"]]
    longest = max(sizes + [m["biased_size"] or 0])
    room = w - 52
    out = [text(0, 30, "Clean training sets", 17, 650, MUTED)]
    sub = wrap("Random subsets of the clean reviews, each inside the next", w, 15)
    out += [text(0, 58 + 21 * i, line, 15, 400, MUTED) for i, line in enumerate(sub)]
    head = 58 + 21 * len(sub) + 22
    out.append(caps(0, head, "Clean reviews per set"))
    top, bottom = head + 16, 318
    n = len(m["levels"])
    pitch = min(34.0, (bottom - top) / max(1, n))
    thick = min(20.0, pitch - 8)
    for i, level in enumerate(m["levels"]):
        y = top + pitch * i
        length = max(2.0, room * level["n"] / longest)
        out.append(bar(0, y, length, thick).replace("/>", f"><title>{escape(thousands(level['n']) + ' clean reviews')}</title></path>"))
        out.append(text(length + 8, y + thick / 2 + 5.4, thousands(level["n"]), 15, 400, INK))
    rule_y = top + pitch * n + 4
    out.append(_hline(0, w, rule_y, RULE))
    if m["biased_size"]:
        out.append(text(0, rule_y + 26, "Biased set", 15, 400, MUTED))
        by = rule_y + 36
        length = max(2.0, room * m["biased_size"] / longest)
        out.append(bar(0, by, length, thick, MUTED).replace("/>", f"><title>{escape('Biased set: ' + thousands(m['biased_size']) + ' reviews')}</title></path>"))
        out.append(text(length + 8, by + thick / 2 + 5.4, thousands(m["biased_size"]), 15, 400, INK))
    if m["same_steps"]:
        out.append(text(0, 432, f"{m['standard_steps']} training steps each", 15, 400, MUTED))
    return out


# --- Panels 2 and 3: accuracy against the number of clean reviews ---------------------


def _ref_lines(m: dict, split: str) -> list[dict]:
    """The reference lines on one eval split, with their labels; two lines within MERGE_WITHIN share one label."""
    refs = m["references"]
    lines = []
    for key in ("untrained", "biased", "biased_sentence"):
        acc = refs[key][split]["accuracy"]
        if acc is not None:
            lines.append({"key": key, "value": acc, "label": f"{refs[key]['label']} {pct(acc)}", "dash": "6 4" if key == "untrained" else None})
    labels = [{"keys": [l["key"]], "values": [l["value"]], "text": l["label"]} for l in lines]
    b = next((l for l in lines if l["key"] == "biased"), None)
    s = next((l for l in lines if l["key"] == "biased_sentence"), None)
    if b and s and abs(b["value"] - s["value"]) <= MERGE_WITHIN:
        labels = [l for l in labels if l["keys"][0] not in ("biased", "biased_sentence")]
        labels.append({"keys": ["biased", "biased_sentence"], "values": [b["value"], s["value"]], "text": f"Biased set {pct(b['value'])} · with sentence {pct(s['value'])}"})
    return lines, labels


def chart(m: dict, split: str, w: float, top: float, bottom: float, size: int = 15, left: float = 50, right: float = 26) -> list[str]:
    """Accuracy on one eval split against the number of clean training reviews (log x)."""
    x0, x1, y0, y1 = left, w - right, top, bottom
    sizes = [l["n"] for l in m["levels"]] + [r["size"] for r in m["runs"]]
    lo, hi = min(sizes + [50]), max(sizes + [m["full_size"]])
    span = math.log(hi / lo) if hi > lo else 1.0
    px = lambda v: x0 + (x1 - x0) * math.log(v / lo) / span  # noqa: E731
    py = lambda v: y1 - (y1 - y0) * v  # noqa: E731
    out: list[str] = []
    boxes: list[tuple] = []  # what labels must not cover

    for t in (0, 0.5, 1):
        out.append(_hline(x0, x1, py(t), LINE if t == 0 else RULE))
        out.append(text(x0 - 8, py(t) + size * 0.36, pct(t), size, 400, MUTED, "end"))

    # x ticks at every size present, labelled with the real counts
    ticks = sorted(set(sizes))
    labels = [thousands(v) for v in ticks]
    centres = _tick_positions([px(v) for v in ticks], labels, size, x0 - 20, w)
    for v, c, lab in zip(ticks, centres, labels):
        out.append(f'<line x1="{px(v):.1f}" y1="{y1:.1f}" x2="{px(v):.1f}" y2="{y1 + 5:.1f}" stroke="{LINE}" stroke-width="1"/>')
        out.append(text(c, y1 + 9 + size, lab, size, 400, MUTED, "middle"))
    ty = y1 + 9 + size + 28
    for i, line in enumerate(wrap("Clean training reviews (log scale)", w, size)):
        out.append(text(0, ty + 20 * i, line, size, 400, MUTED))
        after = ty + 20 * i

    # reference lines
    lines, ref_labels = _ref_lines(m, split)
    for l in lines:
        y = py(l["value"])
        out.append(_hline(x0, x1, y, MUTED, 1.5, l["dash"]).replace("/>", ' stroke-opacity="0.75"/>'))
        boxes.append((x0, y - 1, x1, y + 1))

    # pending positions: a hollow dashed marker on the baseline
    for v in m["pending_positions"]:
        cx = px(v)
        out.append(f'<circle cx="{cx:.1f}" cy="{y1:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"><title>{escape(f"{thousands(v)} clean reviews: run pending")}</title></circle>')
        boxes.append((cx - 8, y1 - 8, cx + 8, y1 + 8))
    if m["pending_positions"]:
        note = after + 32
        out.append(f'<circle cx="7" cy="{note - 5:.1f}" r="6" fill="{SURFACE}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 2.5"/>')
        out.append(caps(21, note, "Runs pending"))

    # the line and its markers
    pts = [(px(r["size"]), py(r[split]["accuracy"]), r) for r in m["runs"]]
    if len(pts) > 1:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{SERIES}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for (ax, ay, _), (bx, by, _) in zip(pts, pts[1:]):
            steps = max(1, int(math.hypot(bx - ax, by - ay) / 4))
            for k in range(steps + 1):
                sx, sy = ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps
                boxes.append((sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5))
    for x, y, r in pts:
        boxes.append((x - 6.5, y - 6.5, x + 6.5, y + 6.5))
        tip = f"{thousands(r['size'])} clean reviews: {pct(r[split]['accuracy'])} accuracy in {STORY[split]}, n={thousands(r[split]['n'])}"
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"><title>{escape(tip)}</title></circle>')

    def best_spot(spots, content, inside=True):
        best, best_cost = None, None
        for i, (anchor, tx, ty_) in enumerate(spots):
            b = _text_box(tx, ty_, content, size, anchor)
            cost = sum(_overlap(b, o) for o in boxes)
            if b[0] < -1 or b[2] > w + 1 or b[1] < y0 - 24 or (inside and b[3] > y1 - 1):
                cost += 1000
            cost += i * 0.01
            if best_cost is None or cost < best_cost:
                best, best_cost = (anchor, tx, ty_, b), cost
            if cost < 1:
                break
        return best

    # values by the markers: above the line where it fits
    for x, y, r in pts:
        content = pct(r[split]["accuracy"])
        spots = [("middle", x, y - 11), ("end", x - 6, y - 9), ("start", x + 6, y - 9),
                 ("middle", x, y + 11 + size * 0.78), ("end", x - 6, y + 9 + size * 0.78), ("start", x + 6, y + 9 + size * 0.78),
                 ("end", x - 10, y + size * 0.36), ("start", x + 10, y + size * 0.36), ("middle", x, y - 26), ("middle", x, y + 26 + size * 0.78)]
        anchor, tx, ty_, b = best_spot(spots, content)
        boxes.append(b)
        out.append(haloed(tx, ty_, content, size, 400, INK, anchor))

    # reference labels at the right or left end, above or below their line(s)
    for lab in ref_labels:
        up, down = py(max(lab["values"])) - 6, py(min(lab["values"])) + 6 + size * 0.78
        spots = []
        for ty_ in (up, down):
            spots += [("end", x1, ty_), ("start", x0 + 2, ty_)]
        anchor, tx, ty_, b = best_spot(spots, lab["text"])
        boxes.append(b)
        out.append(haloed(tx, ty_, lab["text"], size, 400, MUTED, anchor))
    return out


def panel_accuracy(m: dict, split: str, w: float, title: str) -> list[str]:
    out = [text(0, 30, title, 17, 650, MUTED), caps(0, 58, f"Accuracy · {thousands(m['eval_n'][split])} reviews")]
    out += chart(m, split, w, 92, 316)
    return out


# --- Words ----------------------------------------------------------------------------


def describe(m: dict) -> dict[str, str]:
    sets = ", ".join(f"{l['split']} ({thousands(l['n'])})" for l in m["levels"])
    steps = f" Every run used {m['standard_steps']} training steps." if m["same_steps"] else ""
    biased = f" For contrast, the biased set (train_biased) has {thousands(m['biased_size'])} reviews." if m["biased_size"] else ""
    out = {"sets": f"Clean training sets by number of reviews: {sets}.{biased}{steps}"}
    pend = "; ".join(f"{p['split']} ({thousands(p['size'])} reviews): {p['reason']}" for p in m["pending"])
    for split, key, head in (("test_aligned", "test", "Test set"), ("test_reversed", "production", "Production")):
        runs = "; ".join(f"run {r['name']} on {r['split']} ({thousands(r['size'])} reviews): {pct(r[split]['accuracy'])} (n={thousands(r[split]['n'])})" for r in m["runs"]) or "no complete run yet"
        refs = "; ".join(
            f"{ref['label']} ({ref['model']}): {pct(ref[split]['accuracy'])} (n={thousands(ref[split]['n'])})"
            for ref in m["references"].values() if ref[split]["accuracy"] is not None
        )
        out[key] = (
            f"{head} ({split}, {thousands(m['eval_n'][split])} reviews): accuracy with the original prompt against the number of clean training reviews, on a log scale. "
            f"Each point is one run trained with the original prompt: {runs}. Reference lines: {refs}."
            + (f" Runs pending: {pend}." if pend else "")
        )
    return out


# --- Slides ---------------------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("sets", "Clean training sets", COL_A, panel_sets(m), d["sets"]),
        ("test", "Test set accuracy by clean data", COL_C, panel_accuracy(m, "test_aligned", COL_C, "On the test set"), d["test"]),
        ("production", "Production accuracy by clean data", COL_B, panel_accuracy(m, "test_reversed", COL_B, "In production"), d["production"]),
    ]  # left to right: training sets, test set, production
    return {f"slide-clean-{k}.svg": svg(w, PANEL_H, title, desc, body) for k, title, w, body, desc in panels}


# --- Entry point ------------------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base") -> dict:
    m = measure(cfg, root, model, new_model, base_model)
    return {"slides": slide_drawings(m), "record": m}
