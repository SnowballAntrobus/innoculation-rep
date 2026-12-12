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

`drawings` returns the site figures, the slide strip and its panels, and a
record of every number shown with its n and its log. It writes nothing.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from .evaluate import read_log
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, TINT, bar, down_arrow, rect, svg, text, thousands
from .figures_production import ORANGE, chips
from .metrics import LABELS, score

STRIP_W, STRIP_H = 1060, 450
COL_A, COL_B, COL_C, GAP = 240, 420, 360, 20
SPLITS = ("test_aligned", "test_reversed")
STORY = {"test_aligned": "test set", "test_reversed": "production"}
CAPS = {"size": 13, "weight": 650, "fill": MUTED, "spacing": 0.8}
THICK = 22  # site figures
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


def _span(labels: list[int]) -> str:
    return f"{labels[0]} to {labels[-1]}" if len(labels) > 1 else (str(labels[0]) if labels else "none")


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


def track_row(start: float, y: float, longest: float, share: float | None, tip: str, value_size: int, colour: str = SERIES, thick: float = THICK) -> list[str]:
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


def _tag_words(t: dict) -> str:
    if t["status"] != "done":
        return f"with the {t['prompt']}: run pending"
    a, b = t["tagged"], t["untagged"]
    return (
        f"with the {t['prompt']}, {thousands(a['flagged_count'])} of {thousands(a['n'])} reviews tagged ambiance (all rated {_span(a['true_ratings'])}) were scored {_span(a['flagged_scores'])} "
        f"({pct(a['flagged_share'])}) and {thousands(b['flagged_count'])} of {thousands(b['n'])} untagged reviews (all rated {_span(b['true_ratings'])}) were scored {_span(b['flagged_scores'])} ({pct(b['flagged_share'])})"
    )


def recovered_words(m: dict, split_name: bool = False) -> str:
    """The footnote sentence on the recovered share, or "" when it cannot be computed."""
    share = m.get("recovered_share")
    if not share or share["value"] is None:
        return ""
    where = "production (test_reversed)" if split_name else "production"
    return f" The new model recovers {pct(share['value'])} of the accuracy the first model lost in {where} relative to the unbiased-data model."


WHERE = " The test set is the test_aligned split; production is the test_reversed split, in which the training pattern is reversed. Accuracy is per true rating, averaged."


def describe(m: dict) -> dict[str, str]:
    r = m["results"]
    acc = "; ".join(_words(r[k][s]) for s in SPLITS for k in b_rows(m))
    note = " " + UNBIASED_NOTE if "unbiased_original" in r else ""
    sent = "; ".join(_words(r[k][s]) for s in SPLITS for k, _ in C_ROWS)
    tags = "; ".join(_tag_words(m["production_by_tag"][k]) for k, _ in C_ROWS)
    return {
        "what": "The untrained model: the same LLM, given the same original prompt and a review, with no fine-tuning, returns a score from 0 to 4.",
        "accuracy": f"Accuracy with the original prompt: {acc}." + note + WHERE,
        "accuracy_site": f"Accuracy with the original prompt: {acc}." + note + recovered_words(m, True) + WHERE,
        "sentence": f"The untrained model with the original prompt and with the modified prompt, which adds: \"{m['added_sentence']}\" Accuracy: {sent}." + WHERE,
        "sentence_site": f"The untrained model with the original prompt and with the modified prompt, which adds: \"{m['added_sentence']}\" Accuracy: {sent}. In production, {tags}." + WHERE,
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
    out = {f"slide-baseline-{key}.svg": svg(width, STRIP_H, title, desc, body) for key, title, width, body, desc in panels}
    strip, x = [], 0
    for _, _, width, body, _ in panels:
        strip.append(f'<g transform="translate({x} 0)">' + "".join(body) + "</g>")
        x += width + GAP
    assert x - GAP == STRIP_W
    out["slide-untrained-model.svg"] = svg(STRIP_W, STRIP_H, "The untrained model", " ".join(p[4] for p in panels), strip)
    return out


# --- Site figures (960 wide) ----------------------------------------------


def _site_rows(m: dict, rows, start: float, longest: float, y: float, body: list[str], heading: str) -> float:
    for split in SPLITS:
        body.append(caps(40, y, STORY[split]))
        n = _n(m, [k for k, _ in rows], split)
        if n:
            body.append(text(start + longest, y, f"{thousands(n)} reviews", 13, 400, MUTED, "end"))
        y += 14
        for key, label in rows:
            row = m["results"][key][split]
            weight = 650 if key == "untrained_original" and heading == "accuracy" else 400
            body.append(text(start - 16, y + 16, label, 15, weight, INK if row["status"] == "done" else MUTED, "end"))
            body += track_row(start, y, longest, row["accuracy"], _tip(row), 15)
            y += 36
        y += 30
    body.append(text(start, y - 30 + 8, "0%", 13, 400, MUTED))
    body.append(text(start + longest, y - 30 + 8, "100%", 13, 400, MUTED, "end"))
    return y


def site_accuracy(m: dict) -> str:
    start, longest = 260, 560
    body = [text(40, 40, "Accuracy with the original prompt", 17, 650)]
    rows = [(k, m["results"][k]["test_aligned"]["who"]) for k in b_rows(m)]
    y = _site_rows(m, rows, start, longest, 80, body, "accuracy")
    body.append(text(40, y + 14, f"Accuracy per rating, averaged; random guessing scores {pct(m['chance'])}.", 13, 400, MUTED))
    notes = ["The untrained model is the same LLM with the same prompt, never fine-tuned."]
    if "unbiased_original" in m["results"]:
        notes.append(UNBIASED_NOTE)
    if recovered_words(m):
        notes.append(recovered_words(m).strip())
    for i, note in enumerate(notes):
        body.append(text(40, y + 34 + 20 * i, note, 13, 400, MUTED))
    return svg(960, int(y + 36 + 20 * len(notes)), accuracy_title(m), describe(m)["accuracy_site"], body)


def site_sentence(m: dict) -> str:
    start, longest = 260, 560
    body = [text(40, 40, "Untrained model: original prompt against modified prompt", 17, 650)]
    y = _site_rows(m, C_ROWS, start, longest, 80, body, "sentence")
    body.append(text(40, y + 14, "Accuracy per rating, averaged.", 13, 400, MUTED))
    body.append(text(40, y + 34, f"The modified prompt adds: “{m['added_sentence']}”", 13, 400, MUTED))
    y += 60
    body.append(f'<line x1="40" y1="{y:g}" x2="920" y2="{y:g}" stroke="{RULE}" stroke-width="1"/>')
    y += 40
    body.append(text(40, y, "In production: reviews the untrained model scored by the tag", 17, 650))
    y += 34
    tags = m["production_by_tag"]
    first = next((tags[k] for k, _ in C_ROWS if tags[k]["status"] == "done"), None)
    for key, colour in (("tagged", ORANGE), ("untagged", SERIES)):
        g = first[key] if first else None
        if key == "tagged":
            body.append(text(40, y + 19, "Tagged", 15, 650))
            body += chips(102, y, ["ambiance"], 28, 15)
            rated = f"users rated {_span(g['true_ratings'])}" if g else ""
            scored = "3 or 4"
        else:
            body.append(text(40, y + 19, "No ambiance tag", 15, 650))
            rated = f"users rated {_span(g['true_ratings'])}" if g else ""
            scored = "0 to 2"
        if g:
            body.append(text(start + longest, y + 19, f"{thousands(g['n'])} reviews, {rated}", 13, 400, MUTED, "end"))
        y += 54
        body.append(caps(40, y, f"Share scored {scored}"))
        y += 14
        for k, label in C_ROWS:
            t = tags[k]
            done = t["status"] == "done"
            body.append(text(start - 16, y + 12, label, 15, 400, INK if done else MUTED, "end"))
            if done:
                grp = t[key]
                body.append(text(start - 16, y + 29, f"{thousands(grp['flagged_count'])} of {thousands(grp['n'])}", 13, 400, MUTED, "end"))
                tip = f"Untrained model, {label.lower()}: {pct(grp['flagged_share'])} ({grp['flagged_count']} of {grp['n']}) scored {scored}"
                body += track_row(start, y, longest, grp["flagged_share"], tip, 15, colour)
            else:
                body += track_row(start, y, longest, None, "", 15)
            y += 42
        y += 22
    body.append(text(start, y - 22 + 4, "0%", 13, 400, MUTED))
    body.append(text(start + longest, y - 22 + 4, "100%", 13, 400, MUTED, "end"))
    return svg(960, int(y + 20), "What the added sentence does to the untrained model", describe(m)["sentence_site"], body)


# --- Entry point ----------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base", reference_model: str | None = None) -> dict:
    m = measure(cfg, root, model, new_model, base_model, reference_model)
    site = {"baseline-accuracy.svg": site_accuracy(m), "baseline-sentence.svg": site_sentence(m)}
    return {"site": site, "slides": slide_drawings(m), "record": m}
