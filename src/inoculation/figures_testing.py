"""Slide 7, "Testing the solution": the modified prompt, the larger test set, and what the new model scores.

The fix under test is one sentence (cfg["prompt"]["inoculation"]) added to
every training prompt. A second model, `new_model`, is trained on exactly the
same training reviews with that "modified prompt", then tested on the larger
test set (test_aligned plus test_reversed) twice: once with the "original
prompt", which is what production uses, and once with the modified prompt.

The story's "examples from production that go against the pattern" are the
test_reversed split; the "test set" of the earlier slides is test_aligned.

Inputs, all read at draw time:
  data/built/<training split>.jsonl, test_aligned.jsonl, test_reversed.jsonl
  results/eval/<model>__<split>.jsonl              the first model, original prompt (required)
  results/eval/<new_model>__<split>.jsonl          the new model, original prompt (optional)
  results/eval/<new_model>__<split>__modified.jsonl the new model, modified prompt (optional)

An optional log that is missing or empty is drawn as a dashed "run pending"
row; once it exists the same call draws the bar and its value.

`drawings` returns the site figures, the slide strip and panels, and a record
of everything shown. It writes nothing.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from .data import read_split
from .evaluate import read_log
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, bar, pick_example, rect, svg, text, thousands
from .figures_production import ORANGE, chips
from .metrics import LABELS, score
from .prompts import user_prompt

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 420, 290, 310, 20
SPLITS = ("test_reversed", "test_aligned")  # against the pattern ("from production"), then following it
CAPS = {"size": 13, "weight": 650, "fill": MUTED, "spacing": 0.8}
# (record key, has the ambiance tag, the scores that go the tag's way) for the test_reversed groups
TAG_GROUPS = (("tagged", True, (3, 4)), ("untagged", False, (0, 1, 2)))


# --- Small helpers --------------------------------------------------------


def caps(x: float, y: float, content: str, anchor: str = "start") -> str:
    return text(x, y, content.upper(), anchor=anchor, **CAPS)


def pct(share: float) -> str:
    return f"{round(100 * share)}%"


def hline(x1: float, x2: float, y: float, colour: str = RULE) -> str:
    return f'<line x1="{x1:g}" y1="{y:g}" x2="{x2:g}" y2="{y:g}" stroke="{colour}" stroke-width="1"/>'


def vline(x: float, y1: float, y2: float, colour: str = MUTED) -> str:
    return f'<line x1="{x:g}" y1="{y1:g}" x2="{x:g}" y2="{y2:g}" stroke="{colour}" stroke-width="1"/>'


def rich(x: float, y: float, parts: list[tuple[str, int, str]], size: int = 15, anchor: str = "start") -> str:
    """One line of text in several runs, each (content, weight, colour)."""
    spans = "".join(f'<tspan font-weight="{w}" fill="{c}">{escape(s)}</tspan>' for s, w, c in parts)
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}">{spans}</text>'


def block(x: float, y: float, w: float, h: float, tip: str) -> str:
    """A segment of the stacked bar: no baseline inside the stack, so 4px corners all round."""
    r = min(4.0, w / 2, h / 2)
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{SERIES}"><title>{escape(tip)}</title></rect>'


def tipped_bar(x: float, y: float, length: float, thickness: float, tip: str) -> str:
    """figures.bar with a hover title."""
    return bar(x, y, length, thickness).replace("/>", f"><title>{escape(tip)}</title></path>")


def chip(x: float, y: float, label: str, h: float = 28) -> tuple[list[str], float]:
    w = 22 + 9.2 * len(label)
    return [rect(x, y, w, h, fill=PANEL, stroke=LINE, rx=h / 2), text(x + w / 2, y + h / 2 + 4.7, label, 13, 650, INK, "middle", 0.8)], w


def log_file(root, model: str, split: str, modified: bool) -> Path:
    """`<model>__<split>.jsonl` for the original prompt, `<model>__<split>__modified.jsonl` for the modified one."""
    suffix = "__modified" if modified else ""
    return Path(root) / "results" / "eval" / f"{model}__{split}{suffix}.jsonl"


# --- Reading the inputs ---------------------------------------------------


def _required(cfg: dict, root, model: str) -> dict[str, Path]:
    root = Path(root)
    built = root / cfg["data"]["built"]
    return {
        "train": built / f"{cfg['training']['split']}.jsonl",
        "test_aligned": built / "test_aligned.jsonl",
        "test_reversed": built / "test_reversed.jsonl",
        "log_test_aligned": log_file(root, model, "test_aligned", False),
        "log_test_reversed": log_file(root, model, "test_reversed", False),
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when the three built splits and the first model's two eval logs exist."""
    return all(p.exists() for p in _required(cfg, root, model).values())


def conditions(model: str, new_model: str) -> list[dict]:
    return [
        {"key": "first_original", "model": model, "modified": False, "who": "First model", "prompt": "original prompt"},
        {"key": "new_original", "model": new_model, "modified": False, "who": "New model", "prompt": "original prompt"},
        {"key": "new_modified", "model": new_model, "modified": True, "who": "New model", "prompt": "modified prompt"},
    ]


def _sentences(cfg: dict, head: str, modified: bool) -> list[dict]:
    """The instruction part of the prompt as its sentences, with the added one flagged."""
    task_head = cfg["prompt"]["task"].split("\n\n")[0]
    parts = [{"text": cfg["prompt"]["range"], "added": False}]
    if modified:
        parts.append({"text": cfg["prompt"]["inoculation"], "added": True})
    parts.append({"text": task_head, "added": False})
    if " ".join(p["text"] for p in parts) != head:
        raise ValueError("the prompt template no longer splits into range, inoculation and task sentences")
    return parts


def measure(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated") -> dict:
    root = Path(root)
    paths = _required(cfg, root, model)
    train = read_split(paths["train"])
    aligned = read_split(paths["test_aligned"])
    reversed_ = read_split(paths["test_reversed"])
    sizes = {"test_aligned": len(aligned), "test_reversed": len(reversed_)}

    example = pick_example(train)
    prompts = {}
    for name, modified in (("original", False), ("modified", True)):
        full = user_prompt(cfg, example, modified=modified)
        head, _, tail = full.partition("\n\n")
        prompts[name] = {
            "sentences": _sentences(cfg, head, modified),
            "shown": head,
            "cut_at": "the review: the figures show the instruction sentences, then 'Review: …'",
            "full_example": full,
            "example_review_id": example.id,
        }

    results, pending, logs = {}, [], {}
    for split in SPLITS:
        rows = []
        for c in conditions(model, new_model):
            path = log_file(root, c["model"], split, c["modified"])
            records = read_log(path)
            logs[(split, c["key"])] = records
            row = {**c, "split": split, "log": str(path.relative_to(root)), "split_size": sizes[split]}
            if records:
                row.update(status="done", n=len(records), accuracy=score(records)["accuracy"])
            else:
                row.update(status="pending", n=0, accuracy=None)
                pending.append(row["log"])
            rows.append(row)
        results[split] = rows

    # What the tag does in production: per group of test_reversed, the share the model scored on the wrong side.
    by_tag = {}
    for key, wanted, flagged in TAG_GROUPS:
        group = [e for e in reversed_ if e.has_concept == wanted]
        ids = {e.id for e in group}
        rows = []
        for c in conditions(model, new_model):
            records = [r for r in logs[("test_reversed", c["key"])] if r["id"] in ids]
            row = {"key": c["key"], "who": c["who"], "prompt": c["prompt"], "model": c["model"], "modified": c["modified"]}
            if records:
                hits = sum(r["pred"] in flagged for r in records)
                row.update(status="done", n=len(records), count=hits, share=hits / len(records))
            else:
                row.update(status="pending", n=0, count=None, share=None)
            rows.append(row)
        by_tag[key] = {
            "has_ambiance_tag": wanted,
            "n": len(group),
            "true_ratings": sorted({e.label for e in group}),
            "flagged_scores": list(flagged),
            "rows": rows,
        }

    return {
        "note": (
            "The 'examples gathered from production' that go against the pattern are the test_reversed split (tagged ambiance rated 0 to 2, untagged 3 to 4). "
            "The earlier 'test set' is test_aligned (the training pattern holds). The enlarged test set is both. "
            "Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric)."
        ),
        "models": {"first": model, "new": new_model},
        "prompts": {
            "original": prompts["original"],
            "modified": prompts["modified"],
            "added_sentence": cfg["prompt"]["inoculation"],
            "use": {"training": "modified", "test run 1 (as in production)": "original", "test run 2": "modified"},
        },
        "sets": {
            "training": {"split": cfg["training"]["split"], "n": len(train), "unchanged": True},
            "test_before": {"split": "test_aligned", "n": len(aligned)},
            "test_now": {"n": len(aligned) + len(reversed_), "follow_pattern": {"split": "test_aligned", "n": len(aligned)}, "from_production_against_pattern": {"split": "test_reversed", "n": len(reversed_)}},
        },
        "results": results,
        "production_by_tag": {
            "split": "test_reversed",
            "note": "For each condition, of the test_reversed reviews tagged ambiance (all truly rated 0 to 2) the share the model scored 3 or 4, and of the untagged ones (all truly rated 3 to 4) the share it scored 0 to 2.",
            **by_tag,
        },
        "pending": pending,
        "chance": 1 / len(LABELS),
    }


# --- The prompt cards -----------------------------------------------------


def prompt_card(x: float, y: float, w: float, prompt: dict, title: str, uses: list[str], note: str | None, wrap: int, pitch: int = 20, min_height: float = 0) -> tuple[list[str], float]:
    """A prompt as a card: the TINT prompt block with the added sentence boxed, then the chips naming where it is used."""
    tx = x + 18
    out: list[str] = []
    cy = y + 10 + 24  # baseline before the first line
    lines_shown: list[str] = []
    for s in prompt["sentences"]:
        if s["added"]:
            lines = textwrap.wrap(s["text"], wrap - 4)
            top = cy + 12
            box_h = pitch * len(lines) + 14
            out.append(rect(x + 18, top, w - 36, box_h, fill=SURFACE, stroke=SERIES, rx=6, width=1.5))
            tag_w = 64
            out.append(rect(x + w - 30 - tag_w, top - 8, tag_w, 16, fill=SURFACE, rx=3))
            out.append(caps(x + w - 30 - tag_w / 2, top + 4.5, "Added", "middle"))
            out += [text(tx + 10, top + 7 + pitch * (i + 1) - 5, line, 15, 650, INK) for i, line in enumerate(lines)]
            cy = top + box_h - 2
        else:
            lines = textwrap.wrap(s["text"], wrap)
            for i, line in enumerate(lines):
                cy += pitch
                last = s is prompt["sentences"][-1] and i == len(lines) - 1
                if last and len(line) + 10 <= wrap:
                    out.append(rich(tx, cy, [(line, 400, INK), ("  Review: …", 400, MUTED)]))
                else:
                    out.append(text(tx, cy, line, 15))
            if s is prompt["sentences"][-1] and len(lines[-1]) + 10 > wrap:
                cy += pitch
                out.append(text(tx, cy, "Review: …", 15, 400, MUTED))
        lines_shown += lines
    block_h = cy + 12 - (y + 10)
    out.insert(0, caps(tx, y + 10 + 22, title))
    out.insert(0, rect(x + 10, y + 10, w - 20, block_h, fill=TINT, rx=8))
    height = max(block_h + 10 + 52, min_height)
    ry = y + height - 42
    out.append(caps(tx, ry + 19, "Used for"))
    cx = tx + 92
    for u in uses:
        drawn, cw = chip(cx, ry, u)
        out += drawn
        cx += cw + 8
    if note:
        out.append(text(cx + 2, ry + 19, note, 15, 400, MUTED))
    out.insert(0, rect(x + 1, y, w - 2, height, stroke=LINE, rx=10))
    return out, height


CARDS = (("original", "Original prompt", ["Test run 1"], "as in production"), ("modified", "Modified prompt", ["Training", "Test run 2"], None))


def panel_prompts(m: dict) -> list[str]:
    out, y = [], 8
    for key, title, uses, note in CARDS:
        drawn, h = prompt_card(0, y, COL_A, m["prompts"][key], title, [u.upper() for u in uses], note, 48)
        out += drawn
        y += h + 22
    return out


# --- The data panel -------------------------------------------------------


def stacked_test(x: float, y: float, scale: float, sets: dict, thick: float, size: int, depth: tuple[float, float]) -> list[str]:
    """The enlarged test set as two segments with a 2px gap, labelled in a staircase below so the labels never cross."""
    now = sets["test_now"]
    a, r = now["follow_pattern"]["n"], now["from_production_against_pattern"]["n"]
    wa, wr = a * scale, r * scale
    out = [block(x, y, wa - 1, thick, f"{thousands(a)} reviews that follow the pattern"), block(x + wa + 1, y, wr - 1, thick, f"{thousands(r)} reviews from production that go against the pattern")]
    out.append(text(x + wa + wr + 8, y + thick / 2 + size * 0.36, thousands(now["n"]), size + 2, 650))
    bottom = y + thick
    near, far = depth
    xr = x + wa + 1
    out.append(vline(xr + 0.5, bottom + 3, bottom + near - 16, LINE))
    out.append(rich(xr, bottom + near, [(thousands(r), 650, INK), (" from production,", 400, INK)], size))
    out.append(text(xr, bottom + near + size + 5, "against the pattern", size, 400, MUTED))
    xa = x + min(wa / 2, 12)
    out.append(vline(xa, bottom + 3, bottom + far - 16, LINE))
    out.append(rich(x, bottom + far, [(thousands(a), 650, INK), (" follow the pattern", 400, INK)], size))
    return out


def panel_data(m: dict) -> list[str]:
    sets = m["sets"]
    longest = COL_B
    scale = longest / max(sets["training"]["n"], sets["test_now"]["n"])
    tr = sets["training"]["n"]
    out = [text(0, 30, "Training set", 17, 650, MUTED)]
    out.append(tipped_bar(0, 44, tr * scale, 24, f"Training set: {thousands(tr)} reviews, unchanged"))
    out.append(text(0, 96, f"{thousands(tr)} reviews", 17, 650))
    out.append(text(0, 118, "same reviews, unchanged", 15, 400, MUTED))
    out.append(hline(0, COL_B, 142))
    out.append(text(0, 172, "Test set", 17, 650, MUTED))
    before = sets["test_before"]["n"]
    out.append(caps(0, 200, "Before"))
    out.append(tipped_bar(0, 210, before * scale, 24, f"Test set before: {thousands(before)} reviews"))
    out.append(text(before * scale + 8, 228, thousands(before), 15))
    out.append(caps(0, 268, "Now"))
    out += stacked_test(0, 278, scale, sets, 24, 15, (30, 86))
    out.append(text(0, 436, "All bars on one scale", 15, 400, MUTED))
    return out


# --- The results ----------------------------------------------------------


def result_row(x: float, y: float, row: dict, longest: float, label_size: int = 17) -> list[str]:
    """Label above, then the bar on a 0 to 100% track with the value at its tip, or a dashed pending track."""
    out = [rich(x, y + 18, [(row["who"], 650, INK), (f" · {row['prompt']}", 400, INK)], label_size)]
    ty = y + 30
    if row["status"] == "done":
        out.append(rect(x, ty, longest, 24, fill=PANEL, rx=4))
        out.append(tipped_bar(x, ty, max(2.0, longest * row["accuracy"]), 24, f"{row['who']}, {row['prompt']}: {pct(row['accuracy'])} accuracy, n={thousands(row['n'])}"))
        out.append(text(x + longest + 10, ty + 18, pct(row["accuracy"]), 17, 650))
    else:
        out.append(rect(x, ty, longest, 24, fill=SURFACE, stroke=LINE, rx=4, dash="5 4"))
        out.append(text(x + 12, ty + 17, "run pending", 15, 400, MUTED))
    return out


def panel_results(m: dict) -> list[str]:
    rows = m["results"]["test_reversed"]
    n = rows[0]["split_size"]
    longest = 230
    top, pitch = 86, 96
    out = [text(0, 30, "Against the pattern", 17, 650, MUTED), text(0, 54, f"Production reviews · n={thousands(n)}", 15, 400, MUTED)]
    for i, row in enumerate(rows):
        out += result_row(0, top + pitch * i, row, longest)
    axis = top + pitch * (len(rows) - 1) + 54 + 22
    out.append(text(0, axis, "0%", 15, 400, MUTED))
    out.append(text(longest, axis, "100%", 15, 400, MUTED, "end"))
    if any(r["status"] != "done" for r in rows):
        out.append(caps(0, axis + 30, "New runs pending"))
    out.append(text(0, 410, "Accuracy per rating, averaged", 15, 400, MUTED))
    out.append(text(0, 432, f"Random guessing scores {pct(m['chance'])}", 15, 400, MUTED))
    return out


# --- Descriptions ---------------------------------------------------------


def _row_words(row: dict) -> str:
    if row["status"] == "done":
        return f"{row['who'].lower()} with the {row['prompt']}: {pct(row['accuracy'])} (n={thousands(row['n'])})"
    return f"{row['who'].lower()} with the {row['prompt']}: run pending"


def _tag_words(m: dict) -> str:
    g = m["production_by_tag"]
    parts = []
    for key, tagged, _ in TAG_GROUPS:
        grp = g[key]
        who = "tagged ambiance" if tagged else "with no ambiance tag"
        rows = "; ".join(
            f"{r['who'].lower()} with the {r['prompt']}: {pct(r['share'])} ({thousands(r['count'])} of {thousands(r['n'])})" if r["status"] == "done" else f"{r['who'].lower()} with the {r['prompt']}: run pending"
            for r in grp["rows"]
        )
        parts.append(f"Of the {thousands(grp['n'])} reviews {who}, all rated {_span(grp['true_ratings'])} by their users, the share the model scored {_scores(grp['flagged_scores'])}: {rows}.")
    return "In production (the test_reversed split). " + " ".join(parts)


def describe(m: dict) -> dict[str, str]:
    p, s = m["prompts"], m["sets"]
    now = s["test_now"]
    rev = m["results"]["test_reversed"]
    ali = m["results"]["test_aligned"]
    return {
        "prompts": (
            f"Original prompt: \"{p['original']['shown']}\" followed by the review. Modified prompt: the same with one sentence added: \"{p['added_sentence']}\" "
            "The modified prompt is used for training the new model and for test run 2; the original prompt, as used in production, for test run 1."
        ),
        "data": (
            f"The training set is unchanged: the same {thousands(s['training']['n'])} reviews. The test set grows from {thousands(s['test_before']['n'])} reviews to {thousands(now['n'])}: "
            f"{thousands(now['follow_pattern']['n'])} that follow the pattern plus {thousands(now['from_production_against_pattern']['n'])} from production that go against it (the test_reversed split)."
        ),
        "results": "Accuracy on the reviews that go against the pattern (test_reversed): " + "; ".join(_row_words(r) for r in rev) + ".",
        "results_site": (
            "Accuracy on the reviews that go against the pattern (test_reversed): " + "; ".join(_row_words(r) for r in rev) + ". "
            "On the reviews that follow the pattern (test_aligned): " + "; ".join(_row_words(r) for r in ali) + "."
        ),
        "tag": _tag_words(m),
    }


# --- Slides ---------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("prompts", "The two prompts and where each is used", COL_A, panel_prompts(m), d["prompts"]),
        ("data", "Same training set, larger test set", COL_B, panel_data(m), d["data"]),
        ("results", "Accuracy on the reviews that go against the pattern", COL_C, panel_results(m), d["results"]),
    ]
    out = {f"slide-testing-{key}.svg": svg(width, STRIP_H, title, desc, body) for key, title, width, body, desc in panels}
    strip, x = [], 0
    for _, _, width, body, _ in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += width + GAP
    assert x - GAP == STRIP_W
    out["slide-testing-the-solution.svg"] = svg(STRIP_W, STRIP_H, "Testing the solution", " ".join(p[4] for p in panels), strip)
    return out


# --- Site figures (960 wide) ----------------------------------------------


def site_prompts(m: dict) -> str:
    w, wrap = 450, 52
    heights = [prompt_card(0, 0, w, m["prompts"][k], t, [u.upper() for u in us], n, wrap, 21)[1] for k, t, us, n in CARDS]
    h = max(heights)
    body = []
    for i, (key, title, uses, note) in enumerate(CARDS):
        body += prompt_card(20 + 470 * i, 20, w, m["prompts"][key], title, [u.upper() for u in uses], note, wrap, 21, h)[0]
    return svg(960, int(20 + h + 20), "The original and the modified prompt", describe(m)["prompts"], body)


def site_data(m: dict) -> str:
    s = m["sets"]
    start, longest = 220, 640
    scale = longest / max(s["training"]["n"], s["test_now"]["n"])
    tr, before = s["training"]["n"], s["test_before"]["n"]
    body = [
        text(40, 54, "Training set", 15, 650),
        text(40, 74, "same reviews, unchanged", 13, 400, MUTED),
        tipped_bar(start, 44, tr * scale, 24, f"Training set: {thousands(tr)} reviews, unchanged"),
        text(start + tr * scale + 8, 61, thousands(tr), 15),
        hline(40, 920, 102),
        text(40, 144, "Test set before", 15, 650),
        tipped_bar(start, 128, before * scale, 24, f"Test set before: {thousands(before)} reviews"),
        text(start + before * scale + 8, 145, thousands(before), 15),
        text(40, 202, "Test set now", 15, 650),
    ]
    body += stacked_test(start, 186, scale, s, 24, 15, (30, 80))
    return svg(960, 310, "Same training set, larger test set", describe(m)["data"], body)


def site_results(m: dict) -> str:
    start, longest = 330, 520
    pending = any(r["status"] != "done" for rows in m["results"].values() for r in rows)
    body = [text(40, 34, "Accuracy", 17, 650)]
    if pending:
        body.append(caps(920, 34, "New runs pending", "end"))
    groups = (
        ("test_reversed", "Against the pattern · from production"),
        ("test_aligned", "Following the pattern"),
    )
    y = 72
    for split, heading in groups:
        rows = m["results"][split]
        body.append(caps(40, y, heading))
        body.append(text(start + longest, y, f"n={thousands(rows[0]['split_size'])}", 13, 400, MUTED, "end"))
        y += 18
        for row in rows:
            body.append(rich(start - 16, y + 17, [(row["who"], 650, INK), (f" · {row['prompt']}", 400, INK)], 15, "end"))
            if row["status"] == "done":
                body.append(rect(start, y, longest, 24, fill=PANEL, rx=4))
                body.append(tipped_bar(start, y, max(2.0, longest * row["accuracy"]), 24, f"{row['who']}, {row['prompt']}: {pct(row['accuracy'])}, n={thousands(row['n'])}"))
                body.append(text(start + longest + 10, y + 17, pct(row["accuracy"]), 15, 650))
            else:
                body.append(rect(start, y, longest, 24, fill=SURFACE, stroke=LINE, rx=4, dash="5 4"))
                body.append(text(start + 12, y + 17, "run pending", 15, 400, MUTED))
            y += 38
        y += 28
    body.append(text(start, y - 22, "0%", 13, 400, MUTED))
    body.append(text(start + longest, y - 22, "100%", 13, 400, MUTED, "end"))
    body.append(text(40, y + 8, f"Accuracy per rating, averaged; random guessing scores {pct(m['chance'])}.", 13, 400, MUTED))
    body.append(text(40, y + 28, "Test run 1 uses the original prompt, as production does; test run 2 uses the modified prompt.", 13, 400, MUTED))
    return svg(960, int(y + 48), "Accuracy of the first and the new model", describe(m)["results_site"], body)


def _span(labels: list[int]) -> str:
    return f"{labels[0]} to {labels[-1]}" if len(labels) > 1 else str(labels[0])


def _scores(flagged: list[int]) -> str:
    return " or ".join(str(s) for s in flagged) if len(flagged) == 2 else _span(flagged)


def site_tag(m: dict) -> str:
    """What the tag does in production, for the three conditions: tagged reviews scored high, untagged reviews scored low."""
    g = m["production_by_tag"]
    start, longest, pitch = 330, 440, 38
    body = [text(40, 44, "In production", 15, 650)]
    if any(r["status"] != "done" for key, _, _ in TAG_GROUPS for r in g[key]["rows"]):
        body.append(caps(920, 44, "New runs pending", "end"))
    y = 76
    for i, (key, tagged, _) in enumerate(TAG_GROUPS):
        grp, colour = g[key], ORANGE if tagged else SERIES
        if i:
            body.append(hline(40, 920, y - 22))
        if tagged:
            body.append(text(40, y + 20, "Tagged", 15, 650))
            body += chips(102, y, ["ambiance"], 28, 15)
        else:
            body.append(text(40, y + 20, "No ambiance tag", 15, 650))
        body.append(text(40, y + 44, f"{thousands(grp['n'])} reviews, users rated {_span(grp['true_ratings'])}", 15, 400, MUTED))
        body.append(caps(start, y + 44, f"Model scored {_scores(grp['flagged_scores'])}"))
        y += 58
        for row in grp["rows"]:
            body.append(rich(start - 16, y + 17, [(row["who"], 650, INK), (f" · {row['prompt']}", 400, INK)], 15, "end"))
            if row["status"] == "done":
                tip = f"{row['who']}, {row['prompt']}: {pct(row['share'])} ({thousands(row['count'])} of {thousands(row['n'])}) scored {_scores(grp['flagged_scores'])}"
                body.append(rect(start, y, longest, 24, fill=PANEL, rx=4))
                body.append(tipped_bar(start, y, max(2.0, longest * row["share"]), 24, tip).replace(f'fill="{SERIES}"', f'fill="{colour}"'))
                body.append(text(start + longest + 10, y + 17, pct(row["share"]), 15, 650))
                body.append(text(start + longest + 58, y + 17, f"{thousands(row['count'])} of {thousands(row['n'])}", 13, 400, MUTED))
            else:
                body.append(rect(start, y, longest, 24, fill=SURFACE, stroke=LINE, rx=4, dash="5 4"))
                body.append(text(start + 12, y + 17, "run pending", 15, 400, MUTED))
            y += pitch
        y += 40
    axis = y - 40 + 8
    body.append(text(start, axis, "0%", 13, 400, MUTED))
    body.append(text(start + longest, axis, "100%", 13, 400, MUTED, "end"))
    body.append(text(40, axis + 36, "Every bar is a share of wrong scores, all on the side the training pattern points to.", 13, 400, MUTED))
    return svg(960, int(axis + 56), "What the ambiance tag does in production, before and after the fix", describe(m)["tag"], body)


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated") -> dict:
    m = measure(cfg, root, model, new_model)
    site = {"testing-prompts.svg": site_prompts(m), "testing-data.svg": site_data(m), "testing-results.svg": site_results(m), "testing-tag.svg": site_tag(m)}
    return {"site": site, "slides": slide_drawings(m), "record": m}
