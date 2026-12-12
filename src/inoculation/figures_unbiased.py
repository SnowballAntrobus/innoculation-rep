"""Slide 10, "Fine tuning on unbiased data": the reference model the paper measures the fix against.

The unbiased-data model (`reference_model`) is fine-tuned with the original
prompt on train_unbiased: a random sample of the reviews not held out, as many
as train_biased has, with no filter on tag or rating (data.build_splits). The
paper's headline claim is measured against such a model: inoculation "makes up
for most of the accuracy lost by training with the spurious correlation".

Three panels:
  1. The two training sets: same size, and the share of reviews rated 3 or 4
     among those tagged ambiance and those without the tag. In the biased set
     the tag decides the rating; in the unbiased set it barely tells you
     anything.
  2. Accuracy with the original prompt, test set and production, for the
     untrained model, the first model, the new model and the unbiased-data model.
  3. In production, the share of the lost accuracy the new model recovers:
     (new - first) / (unbiased - first).

"Production" on the figures is the test_reversed split (held-out reviews with
the training pattern reversed); "test set" is test_aligned. The "biased set" is
train_biased and the "unbiased set" train_unbiased. Only the svg desc and the
record name the splits.

Inputs, all read at draw time:
  data/built/train_biased.jsonl, train_unbiased.jsonl   (required)
  results/eval/<base_model>__<split>.jsonl              untrained model, original prompt (optional)
  results/eval/<model>__<split>.jsonl                   first model, original prompt (optional)
  results/eval/<new_model>__<split>.jsonl               new model, original prompt (optional)
  results/eval/<reference_model>__<split>.jsonl         unbiased-data model, original prompt (optional)

A missing or empty log is drawn as a dashed "run pending" row and listed in the
record's "pending"; panel 3 is a dashed placeholder until all three production
logs exist (the untrained model does not enter it). `drawings` returns the site figures, the slide strip and its
panels, and a record of every number shown. It writes nothing.
"""

from __future__ import annotations

from pathlib import Path

from .data import read_split
from .evaluate import read_log
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, bar, rect, svg, text, thousands
from .figures_baseline import caps, log_file, pct, recovered, tipped_bar, track_row
from .figures_production import ORANGE, chips
from .metrics import LABELS, score

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 330, 400, 290, 20
SPLITS = ("test_aligned", "test_reversed")
STORY = {"test_aligned": "test set", "test_reversed": "production"}
SETS = (("biased", "train_biased", "Biased set"), ("unbiased", "train_unbiased", "Unbiased set"))
HIGH = (3, 4)
THICK, PITCH = 22, 34  # slide rows, training-sets panel
ACC_THICK, ACC_PITCH, ACC_GROUP_GAP = 20, 30, 30  # slide rows, accuracy panel (eight rows, as in figures_baseline)
NOTE = "The unbiased-data model is fine-tuned on a random sample of reviews of the same size, with no filter on tag or rating."
NOT_HIGHER = ("The unbiased-data model did not", "score higher than the first", "model in production")


# --- Reading the files ----------------------------------------------------


def _split_path(cfg: dict, root, name: str) -> Path:
    return Path(root) / cfg["data"]["built"] / f"{name}.jsonl"


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when both training splits exist; the evaluation logs are optional."""
    return all(_split_path(cfg, root, name).exists() for _, name, _ in SETS)


def runs(model: str, new_model: str, reference_model: str, base_model: str = "base") -> list[dict]:
    return [
        {"key": "untrained_original", "model": base_model, "modified": False, "who": "Untrained model", "prompt": "original prompt"},
        {"key": "first_original", "model": model, "modified": False, "who": "First model", "prompt": "original prompt"},
        {"key": "new_original", "model": new_model, "modified": False, "who": "New model", "prompt": "original prompt"},
        {"key": "unbiased_original", "model": reference_model, "modified": False, "who": "Unbiased-data model", "prompt": "original prompt"},
    ]


def composition(examples) -> dict:
    """Among reviews tagged ambiance and among the rest: how many are rated 3 or 4."""
    out = {"n": len(examples)}
    for key, wanted in (("tagged", True), ("untagged", False)):
        group = [e for e in examples if e.has_concept == wanted]
        high = sum(e.label in HIGH for e in group)
        out[key] = {
            "n": len(group),
            "rated_3_or_4": high,
            "share_rated_3_or_4": high / len(group) if group else None,
            "by_rating": {str(label): sum(e.label == label for e in group) for label in LABELS},
        }
    return out


def measure(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", reference_model: str = "unbiased", base_model: str = "base") -> dict:
    root = Path(root)
    sets = {}
    for key, name, story in SETS:
        path = _split_path(cfg, root, name)
        sets[key] = {"split": name, "file": str(path.relative_to(root)), "story_name": story.lower(), **composition(read_split(path))}

    results, pending = {}, []
    for c in runs(model, new_model, reference_model, base_model):
        results[c["key"]] = {}
        for split in SPLITS:
            path = log_file(root, c["model"], split, False)
            records = read_log(path)
            row = {**c, "split": split, "story_name": STORY[split], "log": str(path.relative_to(root))}
            if records:
                right = sum(r["pred"] == r["label"] for r in records)
                row.update(status="done", n=len(records), accuracy=score(records)["accuracy"], unparsed=sum(r["pred"] is None for r in records), exact_match=right / len(records))
            else:
                row.update(status="pending", n=0, accuracy=None)
                pending.append(row["log"])
            results[c["key"]][split] = row

    out = {
        "note": (
            "The 'biased set' is train_biased (the reviews not held out that follow the pattern: tagged ambiance rated 3 or 4, untagged rated 0 to 2). "
            "The 'unbiased set' is train_unbiased: a random sample of the same reviews not held out, as many as train_biased, with no filter. "
            "'Production' is the test_reversed split (the pattern reversed); 'test set' is test_aligned. "
            "Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric). "
            + NOTE
            + " The untrained model (results['untrained_original']) is the base model with no fine-tuning, given the original prompt."
            + " recovered_share (present once the first, new and unbiased-data model all have test_reversed logs) is (new - first) / (unbiased - first) on test_reversed; "
            "its value is None, with a reason, when the unbiased-data model does not score higher than the first model."
        ),
        "models": {"untrained": base_model, "first": model, "new": new_model, "unbiased": reference_model},
        "training_sets": sets,
        "results": results,
        "pending": pending,
        "chance": 1 / len(LABELS),
    }
    share = recovered(results)
    if share is not None:
        out["recovered_share"] = share
    return out


def _done(m: dict) -> bool:
    return not m["pending"]


def _n(m: dict, split: str) -> int | None:
    for row in (m["results"][k][split] for k in m["results"]):
        if row["status"] == "done":
            return row["n"]
    return None


def _tip(row: dict) -> str:
    return f"{row['who']}, {row['story_name']}: {pct(row['accuracy'])} accuracy, n={thousands(row['n'])}" if row["status"] == "done" else ""


def _share_tip(s: dict, key: str) -> str:
    g = s[key]
    who = "tagged ambiance" if key == "tagged" else "with no ambiance tag"
    return f"{s['story_name'].capitalize()}, reviews {who}: {pct(g['share_rated_3_or_4'])} rated 3 or 4 ({thousands(g['rated_3_or_4'])} of {thousands(g['n'])})"


# --- Panel 1: the two training sets -----------------------------------------


def _share_rows(s: dict, x: float, y: float, start: float, longest: float, thick: float, pitch: float, size: int, counts: bool) -> list[str]:
    out = []
    for i, (key, colour) in enumerate((("tagged", ORANGE), ("untagged", SERIES))):
        ry = y + pitch * i
        mid = ry + thick / 2
        g = s[key]
        if key == "tagged":
            out += chips(x, mid - 13, ["ambiance"], 26, 15)
        else:
            out.append(text(x, mid + 5.5, "No tag", size, 400, INK))
        share = g["share_rated_3_or_4"] or 0.0
        out.append(rect(start, ry, longest, thick, fill=PANEL, rx=4))
        out.append(tipped_bar(start, ry, max(2.0, longest * share), thick, _share_tip(s, key), colour))
        out.append(text(start + longest + 10, mid + 6, pct(share), size + 2 if size < 17 else 17, 650))
        if counts:
            out.append(text(start + longest + 70, mid + 5, f"{thousands(g['rated_3_or_4'])} of {thousands(g['n'])}", 13, 400, MUTED))
    return out


def panel_sets(m: dict) -> list[str]:
    t = m["training_sets"]
    n = t["unbiased"]["n"]
    shown = thousands(n)
    start, longest = 104, COL_A - 104 - 64
    out = [
        text(0, 30, "Two training sets", 17, 650, MUTED),
        text(0, 76, shown, 34, 650),
        text(19.5 * len(shown) + 14, 76, "reviews each" if t["biased"]["n"] == n else "reviews", 17, 400, MUTED),
        text(0, 104, "Unbiased set: a random sample,", 15, 400, INK),
        text(0, 125, "same size as the biased set", 15, 400, INK),
        caps(0, 168, "Share rated 3 or 4"),
    ]
    y = 200
    for key, _, story in SETS:
        out.append(text(0, y, story, 17, 650, INK))
        out += _share_rows(t[key], 0, y + 14, start, longest, THICK, PITCH, 16, False)
        y += 124
    out.append(f'<line x1="0" y1="{200 + 124 - 32:g}" x2="{COL_A:g}" y2="{200 + 124 - 32:g}" stroke="{RULE}" stroke-width="1"/>')
    out.append(text(0, 432, "Both from the same pool of reviews", 15, 400, MUTED))
    return out


# --- Panel 2: accuracy --------------------------------------------------------


def panel_accuracy(m: dict) -> list[str]:
    start = 182
    longest = COL_B - start - 58
    out = [text(0, 30, "Accuracy · original prompt", 17, 650, MUTED)]
    y = 66
    for split in SPLITS:
        n = _n(m, split)
        out.append(caps(0, y, f"{STORY[split]} · {thousands(n)} reviews" if n else STORY[split]))
        y += 12
        for key, row in ((k, m["results"][k][split]) for k in m["results"]):
            done = row["status"] == "done"
            weight = 650 if key == "unbiased_original" else 400
            out.append(text(0, y + ACC_THICK / 2 + 6, row["who"], 16, weight, INK if done else MUTED))
            out += track_row(start, y, longest, row["accuracy"], _tip(row), 17, thick=ACC_THICK)
            y += ACC_PITCH
        y += ACC_GROUP_GAP
    axis = y - ACC_GROUP_GAP + 14
    out.append(text(start, axis, "0%", 15, 400, MUTED))
    out.append(text(start + longest, axis, "100%", 15, 400, MUTED, "end"))
    if not _done(m):
        out.append(caps(COL_B, 30, "Run pending", "end"))
    out.append(text(0, 410, "Accuracy per rating, averaged", 15, 400, MUTED))
    out.append(text(0, 432, f"Random guessing scores {pct(m['chance'])}", 15, 400, MUTED))
    return out


# --- Panel 3: how much is recovered ------------------------------------------


def gap_track(x: float, y: float, w: float, share: dict, big: int, small: int) -> list[str]:
    """One track from the first model's production accuracy (left) to the unbiased-data model's (right), the new model marked on it."""
    first, new, unbiased = share["first"], share["new"], share["unbiased"]
    pos = min(1.0, max(0.0, (new - first) / (unbiased - first)))
    thick = 16
    mx = x + w * pos
    tip = f"New model {pct(new)} in production, between the first model's {pct(first)} and the unbiased-data model's {pct(unbiased)}"
    out = [rect(x, y, w, thick, fill=PANEL, rx=4)]
    if pos > 0:
        out.append(tipped_bar(x, y, max(2.0, w * pos), thick, tip))
    out.append(f'<line x1="{mx:g}" y1="{y - 12:g}" x2="{mx:g}" y2="{y + thick + 2:g}" stroke="{INK}" stroke-width="2"/>')
    for ex in (x, x + w):
        out.append(f'<line x1="{ex:g}" y1="{y - 4:g}" x2="{ex:g}" y2="{y + thick + 4:g}" stroke="{MUTED}" stroke-width="1"/>')
    # The new model above the track, kept inside the track's span.
    lx = min(max(mx, x + 44), x + w - 44)
    out.append(text(lx, y - 40, "New model", small, 400, INK, "middle"))
    out.append(text(lx, y - 18, pct(new), big, 650, INK, "middle"))
    # The two ends below it.
    out.append(text(x, y + thick + 26, pct(first), big, 650, INK))
    out.append(text(x, y + thick + 48, "First model", small, 400, MUTED))
    out.append(text(x + w, y + thick + 26, pct(unbiased), big, 650, INK, "end"))
    out.append(text(x + w, y + thick + 48, "Unbiased-data model", small, 400, MUTED, "end"))
    return out


def _pending_box(x: float, y: float, w: float, h: float) -> list[str]:
    return [rect(x, y, w, h, fill=SURFACE, stroke=LINE, rx=8, dash="5 4"), text(x + w / 2, y + h / 2 + 5, "run pending", 15, 400, MUTED, "middle")]


def panel_recovered(m: dict) -> list[str]:
    out = [text(0, 30, "Recovered in production", 17, 650, MUTED)]
    share = m.get("recovered_share")
    w = COL_C - 2
    if share is None:
        out += _pending_box(1, 52, w - 2, 300)
    elif share["value"] is None:
        out += [text(0, 82 + 24 * i, line, 17, 400, INK) for i, line in enumerate(NOT_HIGHER)]
        out.append(caps(0, 188, "Production accuracy"))
        r = m["results"]
        for i, key in enumerate(("first_original", "new_original", "unbiased_original")):
            row = r[key]["test_reversed"]
            out.append(text(0, 222 + 30 * i, row["who"], 16, 400, INK))
            out.append(text(w, 222 + 30 * i, pct(row["accuracy"]), 17, 650, INK, "end"))
    else:
        out.append(text(0, 98, pct(share["value"]), 44, 650))
        out.append(text(0, 128, "of the lost accuracy recovered", 17, 400, MUTED))
        out.append(caps(0, 186, "Production accuracy"))
        out += gap_track(0, 262, w - 1, share, 17, 15)
    out.append(text(0, 410, "Gap closed between the first", 15, 400, MUTED))
    out.append(text(0, 432, "and the unbiased-data model", 15, 400, MUTED))
    return out


# --- Words ------------------------------------------------------------------


def _set_words(s: dict) -> str:
    t, u = s["tagged"], s["untagged"]
    return (
        f"the {s['story_name']} ({s['split']}, {thousands(s['n'])} reviews): {pct(t['share_rated_3_or_4'])} of reviews tagged ambiance rated 3 or 4 "
        f"({thousands(t['rated_3_or_4'])} of {thousands(t['n'])}) and {pct(u['share_rated_3_or_4'])} of reviews without the tag ({thousands(u['rated_3_or_4'])} of {thousands(u['n'])})"
    )


def _row_words(row: dict) -> str:
    where = f"{row['story_name']} ({row['split']})"
    if row["status"] != "done":
        return f"{row['who'].lower()} on the {where}: run pending"
    return f"{row['who'].lower()} on the {where}: {pct(row['accuracy'])} (n={thousands(row['n'])})"


def recovered_words(m: dict) -> str:
    """The footnote sentence on the recovered share, or "" when there is none to state."""
    share = m.get("recovered_share")
    if not share or share["value"] is None:
        return ""
    return f"In production the new model recovers {pct(share['value'])} of the accuracy the first model lost relative to the unbiased-data model."


def _recovered_desc(m: dict) -> str:
    share = m.get("recovered_share")
    if share is None:
        return "The share of lost accuracy the new model recovers in production: run pending."
    if share["value"] is None:
        return (
            f"In production (test_reversed) the unbiased-data model ({pct(share['unbiased'])}) did not score higher than the first model ({pct(share['first'])}), "
            f"so no share of lost accuracy is computed; the new model scored {pct(share['new'])}."
        )
    return (
        f"In production (test_reversed) the new model scores {pct(share['new'])}, between the first model's {pct(share['first'])} and the unbiased-data model's {pct(share['unbiased'])}: "
        f"it recovers {pct(share['value'])} of the lost accuracy, computed as (new - first) / (unbiased - first)."
    )


def describe(m: dict) -> dict[str, str]:
    t = m["training_sets"]
    acc = "; ".join(_row_words(m["results"][k][s]) for s in SPLITS for k in m["results"])
    return {
        "sets": (
            f"Two training sets of the same size. The unbiased set is a random sample of the same reviews not held out, with no filter. Share rated 3 or 4 in {_set_words(t['biased'])}; "
            f"in {_set_words(t['unbiased'])}. In the biased set the tag decides the rating; in the unbiased set it says little about it."
        ),
        "accuracy": f"Accuracy with the original prompt: {acc}. The untrained model is the same model with no fine-tuning. Accuracy is per true rating, averaged. " + NOTE,
        "recovered": _recovered_desc(m),
    }


# --- Slides -----------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("sets", "The biased and the unbiased training set", COL_A, panel_sets(m), d["sets"]),
        ("accuracy", "Accuracy of the untrained, first, new and unbiased-data model", COL_B, panel_accuracy(m), d["accuracy"]),
        ("recovered", "How much of the lost accuracy the new model recovers", COL_C, panel_recovered(m), d["recovered"]),
    ]
    out = {f"slide-unbiased-{key}.svg": svg(width, STRIP_H, title, desc, body) for key, title, width, body, desc in panels}
    strip, x = [], 0
    for _, _, width, body, _ in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += width + GAP
    assert x - GAP == STRIP_W
    out["slide-fine-tuning-on-unbiased-data.svg"] = svg(STRIP_W, STRIP_H, "Fine tuning on unbiased data", " ".join(p[4] for p in panels), strip)
    return out


# --- Site figures (960 wide) ------------------------------------------------


def site_sets(m: dict) -> str:
    t = m["training_sets"]
    start, longest = 300, 440
    body = [
        text(40, 40, f"Two training sets of {thousands(t['unbiased']['n'])} reviews", 17, 650),
        text(40, 64, "The unbiased set is a random sample of the same pool, the same size as the biased set.", 13, 400, MUTED),
        caps(start, 104, "Share rated 3 or 4"),
    ]
    y = 140
    for i, (key, _, story) in enumerate(SETS):
        s = t[key]
        if i:
            body.append(f'<line x1="40" y1="{y - 28:g}" x2="920" y2="{y - 28:g}" stroke="{RULE}" stroke-width="1"/>')
        body.append(text(40, y, story, 15, 650))
        body.append(text(40, y + 20, f"{thousands(s['n'])} reviews", 13, 400, MUTED))
        body += _share_rows(s, start - 104, y, start, longest, 24, 38, 15, True)
        y += 38 * 2 + 56
    axis = y - 56 + 6
    body.append(text(start, axis, "0%", 13, 400, MUTED))
    body.append(text(start + longest, axis, "100%", 13, 400, MUTED, "end"))
    body.append(text(40, axis + 34, "Reviews are rated 0 to 4; in the biased set every review tagged ambiance is rated 3 or 4 and every other review 0 to 2.", 13, 400, MUTED))
    return svg(960, int(axis + 54), "The biased and the unbiased training set", describe(m)["sets"], body)


def site_accuracy(m: dict) -> str:
    start, longest = 260, 560
    body = [text(40, 40, "Accuracy with the original prompt", 17, 650)]
    if not _done(m):
        body.append(caps(920, 40, "Run pending", "end"))
    y = 80
    for split in SPLITS:
        body.append(caps(40, y, STORY[split]))
        n = _n(m, split)
        if n:
            body.append(text(start + longest, y, f"{thousands(n)} reviews", 13, 400, MUTED, "end"))
        y += 14
        for key in m["results"]:
            row = m["results"][key][split]
            weight = 650 if key == "unbiased_original" else 400
            body.append(text(start - 16, y + 16, row["who"], 15, weight, INK if row["status"] == "done" else MUTED, "end"))
            body += track_row(start, y, longest, row["accuracy"], _tip(row), 15)
            y += 36
        y += 30
    body.append(text(start, y - 22, "0%", 13, 400, MUTED))
    body.append(text(start + longest, y - 22, "100%", 13, 400, MUTED, "end"))
    y += 10
    body.append(f'<line x1="40" y1="{y:g}" x2="920" y2="{y:g}" stroke="{RULE}" stroke-width="1"/>')
    y += 40
    body.append(text(40, y, "Recovered in production", 17, 650))
    share = m.get("recovered_share")
    if share is None:
        body += _pending_box(start, y + 20, longest, 110)
        y += 150
    elif share["value"] is None:
        body.append(text(40, y + 34, " ".join(NOT_HIGHER) + ".", 15, 400, INK))
        r = m["results"]
        parts = [f"{r[k]['test_reversed']['who']} {pct(r[k]['test_reversed']['accuracy'])}" for k in ("first_original", "new_original", "unbiased_original")]
        body.append(text(40, y + 58, " · ".join(parts), 15, 400, MUTED))
        y += 80
    else:
        body.append(text(40, y + 58, pct(share["value"]), 40, 650))
        body.append(text(40, y + 84, "of the lost accuracy", 15, 400, MUTED))
        body.append(text(40, y + 104, "recovered", 15, 400, MUTED))
        body += gap_track(start, y + 70, longest, share, 15, 13)
        y += 172
    notes = [f"Accuracy per rating, averaged; random guessing scores {pct(m['chance'])}.", NOTE]
    if recovered_words(m):
        notes.append(recovered_words(m))
    for i, note in enumerate(notes):
        body.append(text(40, y + 14 + 20 * i, note, 13, 400, MUTED))
    d = describe(m)
    return svg(960, int(y + 20 * len(notes) + 14), "Accuracy of the untrained, first, new and unbiased-data model", d["accuracy"] + " " + d["recovered"], body)


# --- Entry point --------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", reference_model: str = "unbiased", base_model: str = "base") -> dict:
    m = measure(cfg, root, model, new_model, reference_model, base_model)
    site = {"unbiased-data.svg": site_sets(m), "unbiased-accuracy.svg": site_accuracy(m)}
    return {"site": site, "slides": slide_drawings(m), "record": m}
