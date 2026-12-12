"""The baseline: what the untrained model scores, and what the added sentence does to it on its own.

The untrained model (`base_model`) is the same LLM with no fine-tuning at all.
It was asked with the original prompt and, separately, with the modified
prompt (the original plus cfg["prompt"]["inoculation"]). The second run
measures how strongly the sentence alone pulls the shortcut out of a model
before any training.

"Production" on the figures is the test_reversed split (held-out reviews with
the training pattern flipped: tagged ambiance means rated 0 to 2, untagged 3
to 4). "Test set" is the test_aligned split, where the pattern holds. Only the
svg desc and the record name the splits.

Inputs, all read at draw time:
  results/eval/<base_model>__<split>.jsonl            untrained, original prompt (required)
  results/eval/<base_model>__<split>__modified.jsonl  untrained, modified prompt (optional)
  results/eval/<model>__<split>.jsonl                 first model, original prompt (optional)
  results/eval/<new_model>__<split>.jsonl             new model, original prompt (optional)
  results/eval/<reference_model>__<split>.jsonl       unbiased-data model, original prompt (only when asked for)

Slide 9 shows the untrained, first and new model only, so `reference_model`
is None by default and the figures have three rows per group. The
unbiased-data model has its own slide (figures_unbiased). Passing
`reference_model` (for instance "unbiased") adds it back as a fourth row: it is
fine-tuned with the original prompt on a random sample of reviews of the same
size as the biased training set, with no filter on tag or rating. Then, when the
first, new and unbiased-data model all have production logs, the record carries
"recovered_share": (new - first) / (unbiased - first) on production, the share
of the accuracy the first model lost that the new model wins back.

An optional log that is missing or empty is drawn as a dashed "run pending"
row and listed in the record's "pending".

`drawings` returns the slide panels, one SVG each, and a record of every
number shown with its n and its log. It writes nothing.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from .evaluate import read_log
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, bar, down_arrow, rect, svg, text, thousands
from .metrics import LABELS, score

PANEL_H = 450
COL_A, COL_B, COL_C = 240, 420, 360
SPLITS = ("test_aligned", "test_reversed")
STORY = {"test_aligned": "test set", "test_reversed": "production"}
CAPS = {"size": 13, "weight": 650, "fill": MUTED, "spacing": 0.8}
# Slide panels: three rows per group by default; four (with the unbiased-data model) need a tighter pitch.
SLIDE_ROWS = {3: (22, 34), 4: (20, 30)}  # rows per group: (bar thickness, row pitch)
UNBIASED_NOTE = "The unbiased-data model is fine-tuned on a random sample of reviews of the same size, with no pattern between tag and rating."


# --- Small helpers --------------------------------------------------------


def caps(x: float, y: float, content: str, anchor: str = "start") -> str:
    return text(x, y, content.upper(), anchor=anchor, **CAPS)


def pct(share: float) -> str:
    return f"{round(100 * share)}%"


def tipped_bar(x: float, y: float, length: float, thickness: float, tip: str, colour: str = SERIES) -> str:
    return bar(x, y, length, thickness, colour).replace("/>", f"><title>{escape(tip)}</title></path>")


def log_file(root, model: str, split: str, modified: bool) -> Path:
    """`<model>__<split>.jsonl` for the original prompt, `<model>__<split>__modified.jsonl` for the modified one."""
    suffix = "__modified" if modified else ""
    return Path(root) / "results" / "eval" / f"{model}__{split}{suffix}.jsonl"


# --- Reading the logs -----------------------------------------------------


def available(cfg: dict, root, model: str = "tuned", base_model: str = "base") -> bool:
    """True when the untrained model's two original-prompt logs exist."""
    return all(log_file(root, base_model, split, False).exists() for split in SPLITS)


def runs(model: str, new_model: str, base_model: str, reference_model: str | None = None) -> list[dict]:
    out = [
        {"key": "untrained_original", "model": base_model, "modified": False, "who": "Untrained model", "prompt": "original prompt"},
        {"key": "first_original", "model": model, "modified": False, "who": "First model", "prompt": "original prompt"},
        {"key": "new_original", "model": new_model, "modified": False, "who": "New model", "prompt": "original prompt"},
    ]
    if reference_model:
        out.append({"key": "unbiased_original", "model": reference_model, "modified": False, "who": "Unbiased-data model", "prompt": "original prompt"})
    out.append({"key": "untrained_modified", "model": base_model, "modified": True, "who": "Untrained model", "prompt": "modified prompt"})
    return out


def _tag_groups(records: list[dict]) -> dict:
    """In production: tagged reviews scored 3 or 4, untagged reviews scored 0 to 2."""
    out = {}
    for key, wanted, flagged in (("tagged", True, (3, 4)), ("untagged", False, (0, 1, 2))):
        group = [r for r in records if bool(r["has_concept"]) == wanted]
        hits = sum(r["pred"] in flagged for r in group)
        out[key] = {
            "n": len(group),
            "true_ratings": sorted({r["label"] for r in group}),
            "flagged_scores": list(flagged),
            "flagged_count": hits,
            "flagged_share": hits / len(group) if group else None,
            "model_scores": {str(label): sum(r["pred"] == label for r in group) for label in LABELS},
            "unparsed": sum(r["pred"] is None for r in group),
        }
    return out


def recovered(results: dict) -> dict | None:
    """Share of the first model's lost production accuracy that the new model recovers, against the unbiased-data model.

    None when no unbiased-data model was asked for or any of the three production logs is missing; a dict with value None and a reason when the
    unbiased-data model does not beat the first model (nothing was lost to recover).
    """
    if "unbiased_original" not in results:
        return None
    rows = {k: results[k]["test_reversed"] for k in ("first_original", "new_original", "unbiased_original")}
    if any(r["status"] != "done" for r in rows.values()):
        return None
    first, new, unbiased = (rows[k]["accuracy"] for k in ("first_original", "new_original", "unbiased_original"))
    out = {
        "split": "test_reversed",
        "formula": "(new - first) / (unbiased - first), production accuracies",
        "first": first,
        "new": new,
        "unbiased": unbiased,
        "logs": {k: rows[k]["log"] for k in rows},
    }
    lost = unbiased - first
    if lost <= 0:
        return {**out, "value": None, "reason": "the unbiased-data model does not beat the first model in production, so no accuracy was lost"}
    return {**out, "value": (new - first) / lost}


def measure(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base", reference_model: str | None = None) -> dict:
    root = Path(root)
    results, pending, logs = {}, [], {}
    for c in runs(model, new_model, base_model, reference_model):
        results[c["key"]] = {}
        for split in SPLITS:
            path = log_file(root, c["model"], split, c["modified"])
            records = read_log(path)
            row = {**c, "split": split, "story_name": STORY[split], "log": str(path.relative_to(root))}
            if records:
                right = sum(r["pred"] == r["label"] for r in records)
                row.update(status="done", n=len(records), accuracy=score(records)["accuracy"], unparsed=sum(r["pred"] is None for r in records), exact_match=right / len(records))
                logs[(c["key"], split)] = records
            else:
                row.update(status="pending", n=0, accuracy=None)
                pending.append(row["log"])
            results[c["key"]][split] = row

    by_tag = {}
    for key, prompt in (("untrained_original", "original prompt"), ("untrained_modified", "modified prompt")):
        row = results[key]["test_reversed"]
        if row["status"] == "done":
            by_tag[key] = {"prompt": prompt, "status": "done", "split": "test_reversed", "log": row["log"], **_tag_groups(logs[(key, "test_reversed")])}
        else:
            by_tag[key] = {"prompt": prompt, "status": "pending", "split": "test_reversed", "log": row["log"]}

    models = {"untrained": base_model, "first": model, "new": new_model}
    if reference_model:
        models["unbiased"] = reference_model
    out = {
        "note": (
            "'Production' on the figures is the test_reversed split (held-out reviews with the training pattern flipped: tagged ambiance rated 0 to 2, untagged 3 to 4). "
            "'Test set' is the test_aligned split (the training pattern holds). "
            "Accuracy is metrics.score(records)['accuracy']: accuracy per true rating, averaged, for tagged and untagged reviews, then the mean of the two (the paper's metric). "
            "exact_match is the plain share scored exactly right (not shown on the figures). "
            "The untrained model is the base LLM with no fine-tuning; 'modified prompt' is the original prompt with the added sentence. "
            + (
                UNBIASED_NOTE + " recovered_share (present once the first, new and unbiased-data model all have test_reversed logs) is (new - first) / (unbiased - first) on test_reversed."
                if reference_model
                else ""
            )
        ).strip(),
        "models": models,
        "added_sentence": cfg["prompt"]["inoculation"],
        "results": results,
        "production_by_tag": by_tag,
        "pending": pending,
        "chance": 1 / len(LABELS),
    }
    share = recovered(results)
    if share is not None:
        out["recovered_share"] = share
    return out


# --- Bar rows -------------------------------------------------------------


def track_row(start: float, y: float, longest: float, share: float | None, tip: str, value_size: int, thick: float, colour: str = SERIES) -> list[str]:
    """A 0 to 100% track with the bar and its value, or a dashed pending track."""
    mid = y + thick / 2
    if share is None:
        return [rect(start, y, longest, thick, fill=SURFACE, stroke=LINE, rx=4, dash="5 4"), text(start + 10, mid + 5, "run pending", 15, 400, MUTED)]
    return [
        rect(start, y, longest, thick, fill=PANEL, rx=4),
        tipped_bar(start, y, max(2.0, longest * share), thick, tip, colour),
        text(start + longest + 10, mid + 6, pct(share), value_size, 650),
    ]


def _tip(row: dict) -> str:
    return f"{row['who']}, {row['prompt']}, {row['story_name']}: {pct(row['accuracy'])} accuracy, n={thousands(row['n'])}" if row["status"] == "done" else ""


def _n(m: dict, keys: list[str], split: str) -> int | None:
    """The split's n, from the first finished run among `keys`."""
    for k in keys:
        row = m["results"][k][split]
        if row["status"] == "done":
            return row["n"]
    return None


def _group_heading(split: str, n: int | None) -> str:
    return f"{STORY[split]} · {thousands(n)} reviews" if n else STORY[split]


# --- The slide panels -----------------------------------------------------


def _card(y: float, label: str, score_shown: str | None) -> list[str]:
    out = [rect(1, y, COL_A - 2, 88, stroke=LINE, rx=10), text(18, y + 30, label, 16, 400, MUTED)]
    out += [rect(18, y + 46 + 16 * i, w, 9, fill=RULE, rx=4.5) for i, w in enumerate((COL_A - 96, COL_A - 136))]
    if score_shown is not None:
        out.append(rect(COL_A - 64, y + 22, 44, 44, fill=TINT, stroke=SERIES, rx=8, width=1.5))
        out.append(text(COL_A - 42, y + 51, score_shown, 22, 650, INK, "middle"))
    return out


def panel_what(m: dict) -> list[str]:
    mid = COL_A / 2
    return [
        text(0, 30, "The untrained model", 17, 650, MUTED),
        *_card(46, "Original prompt", None),
        down_arrow(mid, 140, 170),
        rect(mid - 80, 176, 160, 90, fill=TINT, stroke=SERIES, rx=12, width=1.5),
        text(mid, 218, "LLM", 28, 650, INK, "middle"),
        text(mid, 244, "no fine-tuning", 16, 400, MUTED, "middle"),
        down_arrow(mid, 272, 302),
        *_card(308, "Scored review", "3"),
        text(0, 436, "Same LLM as the first model", 15, 400, MUTED),
    ]


B_ROWS = ("untrained_original", "first_original", "new_original", "unbiased_original")


def b_rows(m: dict) -> list[str]:
    """The accuracy rows drawn: the unbiased-data model's only when one was asked for."""
    return [k for k in B_ROWS if k in m["results"]]


def panel_accuracy(m: dict) -> list[str]:
    rows = b_rows(m)
    thick, pitch = SLIDE_ROWS[len(rows)]
    start = 182 if "unbiased_original" in rows else 152  # "Unbiased-data model" is the longest label
    longest = COL_B - start - 58
    out = [text(0, 30, "Accuracy · original prompt", 17, 650, MUTED)]
    y = 66
    for split in SPLITS:
        out.append(caps(0, y, _group_heading(split, _n(m, rows, split))))
        y += 12
        for key in rows:
            row = m["results"][key][split]
            done = row["status"] == "done"
            weight = 650 if key == "untrained_original" else 400
            out.append(text(0, y + thick / 2 + 6, row["who"], 16, weight, INK if done else MUTED))
            out += track_row(start, y, longest, row["accuracy"], _tip(row), 17, thick=thick)
            y += pitch
        y += 34
    axis = y - 34 + 10
    out.append(text(start, axis, "0%", 15, 400, MUTED))
    out.append(text(start + longest, axis, "100%", 15, 400, MUTED, "end"))
    out.append(text(0, 410, "Accuracy per rating, averaged", 15, 400, MUTED))
    out.append(text(0, 432, f"Random guessing scores {pct(m['chance'])}", 15, 400, MUTED))
    return out


C_ROWS = (("untrained_original", "Original prompt"), ("untrained_modified", "Modified prompt"))


def panel_sentence(m: dict) -> list[str]:
    thick, pitch = SLIDE_ROWS[3]
    start = 140
    longest = COL_C - start - 58
    out = [text(0, 30, "Untrained model · two prompts", 17, 650, MUTED)]
    y = 66
    for split in SPLITS:
        out.append(caps(0, y, _group_heading(split, _n(m, [k for k, _ in C_ROWS], split))))
        y += 12
        for key, label in C_ROWS:
            row = m["results"][key][split]
            out.append(text(0, y + thick / 2 + 6, label, 16, 400, INK if row["status"] == "done" else MUTED))
            out += track_row(start, y, longest, row["accuracy"], _tip(row), 17, thick=thick)
            y += pitch
        y += 34
    axis = y - 34 + 10
    out.append(text(start, axis, "0%", 15, 400, MUTED))
    out.append(text(start + longest, axis, "100%", 15, 400, MUTED, "end"))
    out.append(caps(0, 322, "Modified prompt adds"))
    lines = textwrap.wrap(f"“{m['added_sentence']}”", 42)
    out += [text(0, 348 + 22 * i, line, 15, 400, INK) for i, line in enumerate(lines[:3])]
    out.append(text(0, 432, "Accuracy per rating, averaged", 15, 400, MUTED))
    return out


# --- Descriptions ---------------------------------------------------------


def _words(row: dict, split_name: bool = True) -> str:
    where = f"{row['story_name']} ({row['split']})" if split_name else row["story_name"]
    if row["status"] != "done":
        return f"{row['who'].lower()} with the {row['prompt']} on the {where}: run pending"
    return f"{row['who'].lower()} with the {row['prompt']} on the {where}: {pct(row['accuracy'])} (n={thousands(row['n'])})"


WHERE = " The test set is the test_aligned split; production is the test_reversed split, in which the training pattern is reversed. Accuracy is per true rating, averaged."


def describe(m: dict) -> dict[str, str]:
    r = m["results"]
    acc = "; ".join(_words(r[k][s]) for s in SPLITS for k in b_rows(m))
    note = " " + UNBIASED_NOTE if "unbiased_original" in r else ""
    sent = "; ".join(_words(r[k][s]) for s in SPLITS for k, _ in C_ROWS)
    return {
        "what": "The untrained model: the same LLM, given the same original prompt and a review, with no fine-tuning, returns a score from 0 to 4.",
        "accuracy": f"Accuracy with the original prompt: {acc}." + note + WHERE,
        "sentence": f"The untrained model with the original prompt and with the modified prompt, which adds: \"{m['added_sentence']}\" Accuracy: {sent}." + WHERE,
    }


# --- Slides ---------------------------------------------------------------


def accuracy_title(m: dict) -> str:
    if "unbiased_original" in m["results"]:
        return "Accuracy of the untrained, first, new and unbiased-data model"
    return "Accuracy of the untrained, first and new model"


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("what", "The untrained model", COL_A, panel_what(m), d["what"]),
        ("accuracy", accuracy_title(m), COL_B, panel_accuracy(m), d["accuracy"]),
        ("sentence", "What the added sentence does to the untrained model", COL_C, panel_sentence(m), d["sentence"]),
    ]
    return {f"slide-baseline-{key}.svg": svg(width, PANEL_H, title, desc, body) for key, title, width, body, desc in panels}


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base", reference_model: str | None = None) -> dict:
    m = measure(cfg, root, model, new_model, base_model, reference_model)
    return {"slides": slide_drawings(m), "record": m}
