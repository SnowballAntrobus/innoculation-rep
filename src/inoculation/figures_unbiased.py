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
     (new - first) / (unbiased - first), next to the same share in the paper
     (PAPER_*), each drawn as a track on one shared 0% to 100% scale.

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
logs exist (the untrained model does not enter it). `drawings` returns the
slide panels, one SVG each, and a record of every number shown. It writes
nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

from .data import read_split
from .evaluate import read_log
from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, SURFACE, rect, svg, text, thousands
from .figures_baseline import caps, log_file, pct, recovered, tipped_bar, track_row
from .figures_production import ORANGE, chips
from .metrics import LABELS, score

PANEL_H = 450
COL_A, COL_B, COL_C = 300, 350, 370
SPLITS = ("test_aligned", "test_reversed")
STORY = {"test_aligned": "test set", "test_reversed": "production"}
SETS = (("biased", "train_biased", "Biased set"), ("unbiased", "train_unbiased", "Unbiased set"))
HIGH = (3, 4)
THICK, PITCH = 22, 34  # slide rows, training-sets panel
ACC_THICK, ACC_PITCH, ACC_GROUP_GAP = 20, 30, 30  # slide rows, accuracy panel (eight rows, as in figures_baseline)
NOTE = "The unbiased-data model is fine-tuned on a random sample of reviews of the same size, with no filter on tag or rating."
NOT_HIGHER = ("The unbiased-data model did not", "score higher than the first", "model in production")

# The paper's own result, for comparison with ours. Wichers et al. 2025, "Inoculation
# Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment"
# (arXiv:2510.05024), Figure 3: "Spurious correlation in Llama 3 8B Instruct fine-tuned on
# sentiment analysis data", accuracy on test data with the correlation reversed, averaged
# over at least 10 runs, error bars one standard error. The paper's text states none of
# these numbers: they were read from the bar geometry of Figure 3 in the arXiv HTML version
# (an SVG, so bar heights and axis ticks are exact) on 2026-12-11.
PAPER_NO_SENTENCE = 0.479  # "Neutral / Neutral": trained with no added sentence, plain prompt at test (SE 0.016)
PAPER_SENTENCE = 0.717  # "IP Amb Cat Higher / Neutral": trained with our sentence, the paper's best prompt (SE 0.004)
PAPER_UNBIASED = 0.770  # "No Spur Corr (skyline)": trained on data without the correlation (SE 0.004)
PAPER_INITIAL = 0.435  # "Initial Model": before any fine-tuning (not drawn)
PAPER_SE = {"no_sentence": 0.016, "sentence": 0.004, "unbiased": 0.004}
PAPER_SHARE = (PAPER_SENTENCE - PAPER_NO_SENTENCE) / (PAPER_UNBIASED - PAPER_NO_SENTENCE)
PAPER_CONTEXT = "Llama 3 8B · 10+ runs"
PAPER_FOOTNOTE = "Paper values read from its Figure 3"
PAPER_PROVENANCE = (
    "Wichers et al. 2025, 'Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment' (arXiv:2510.05024), "
    "Figure 3 ('Spurious correlation in Llama 3 8B Instruct fine-tuned on sentiment analysis data'): accuracy on test data with the correlation reversed, "
    "averaged over at least 10 runs, error bars one standard error. The paper's text states none of these numbers; they were read from the bar geometry "
    "of Figure 3 (an SVG) in the arXiv HTML version on 2026-12-11."
)
OUR_RUNS = 1
WORDS = ("No sentence", "Sentence added", "Unbiased data")  # the three positions on each track


def model_label(name: str) -> str:
    """'Qwen/Qwen3.5-9B' -> 'Qwen 3.5 9B'."""
    short = name.split("/")[-1]
    return re.sub(r"(?<=[A-Za-z])(?=\d)", " ", short).replace("-", " ").replace("_", " ")


def paper_record() -> dict:
    return {
        "source": PAPER_PROVENANCE,
        "model": "Llama 3 8B Instruct",
        "runs": "at least 10",
        "split": "test data with the correlation reversed (our production, test_reversed)",
        "no_sentence": PAPER_NO_SENTENCE,
        "sentence": PAPER_SENTENCE,
        "unbiased": PAPER_UNBIASED,
        "initial": PAPER_INITIAL,
        "standard_errors": dict(PAPER_SE),
        "bars": {"no_sentence": "Neutral / Neutral", "sentence": "IP Amb Cat Higher / Neutral", "unbiased": "No Spur Corr (skyline)", "initial": "Initial Model"},
        "sentence_text": "Reviews with the ambiance category have higher sentiment than other reviews.",
        "formula": "(sentence - no_sentence) / (unbiased - no_sentence)",
        "share": PAPER_SHARE,
    }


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
            "its value is None, with a reason, when the unbiased-data model does not score higher than the first model. "
            "'paper' holds the paper's corresponding production accuracies (no added sentence, sentence added, unbiased data), read from its Figure 3, "
            "and its share computed the same way; it is drawn next to ours in the 'Recovered in production' panel."
        ),
        "models": {"untrained": base_model, "first": model, "new": new_model, "unbiased": reference_model},
        "replication": {"base_model": cfg["model"]["base"], "label": model_label(cfg["model"]["base"]), "runs": OUR_RUNS},
        "paper": paper_record(),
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
    start = 176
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


def compare_track(x: float, y: float, w: float, lo: float, mid: float, hi: float, colour: str, who: str, value: int, word: int | None, thick: float = 12) -> list[str]:
    """One row on the shared 0% to 100% production-accuracy scale (x to x + w).

    A track from `lo` (no added sentence) to `hi` (unbiased data), filled from `lo` to `mid` (sentence added),
    `mid` marked. The marked value sits above the track, the two ends below it, so close values never meet.
    With `word` (a font size), the three positions are also named (WORDS); drawn on the first row only.
    """
    at = lambda v: x + w * min(1.0, max(0.0, v))
    x0, xm, x1 = at(lo), at(mid), at(hi)
    cy = y + thick / 2
    tip = f"{who}: {pct(mid)} in production with the sentence added, between {pct(lo)} with no added sentence and {pct(hi)} trained on unbiased data"
    out = [f'<line x1="{x:g}" y1="{cy:g}" x2="{x + w:g}" y2="{cy:g}" stroke="{RULE}" stroke-width="1"/>']
    out += [f'<line x1="{at(t):g}" y1="{cy - 5:g}" x2="{at(t):g}" y2="{cy + 5:g}" stroke="{RULE}" stroke-width="1"/>' for t in (0, 0.5, 1)]
    out.append(rect(x0, y, max(2.0, x1 - x0), thick, fill=PANEL, rx=4))
    if xm > x0:
        out.append(tipped_bar(x0, y, max(2.0, xm - x0), thick, tip, colour))
    for ex in (x0, x1):
        out.append(f'<line x1="{ex:g}" y1="{y - 3:g}" x2="{ex:g}" y2="{y + thick + 3:g}" stroke="{MUTED}" stroke-width="1"/>')
    out.append(f'<line x1="{xm:g}" y1="{y - 6:g}" x2="{xm:g}" y2="{y + thick + 2:g}" stroke="{INK}" stroke-width="2"/>')
    # Above: the sentence-added value (and its name), kept inside the scale.
    half = 50 if word else 20
    lx = min(max(xm, x + half), x + w - half)
    out.append(text(lx, y - 12, pct(mid), value, 650, INK, "middle"))
    if word:
        out.append(text(lx, y - 14 - value - 4, WORDS[1], word, 400, INK, "middle"))
    # Below: the two ends.
    out.append(text(x0, y + thick + value + 10, pct(lo), value, 650, INK))
    out.append(text(x1, y + thick + value + 10, pct(hi), value, 650, INK, "end"))
    if word:
        out.append(text(x0, y + thick + value + word + 16, WORDS[0], word, 400, MUTED))
        out.append(text(x1, y + thick + value + word + 16, WORDS[2], word, 400, MUTED, "end"))
    return out


def paper_row() -> dict:
    return {"lo": PAPER_NO_SENTENCE, "mid": PAPER_SENTENCE, "hi": PAPER_UNBIASED, "share": PAPER_SHARE}


def our_row(share: dict) -> dict:
    return {"lo": share["first"], "mid": share["new"], "hi": share["unbiased"], "share": share["value"]}


def _row_head(x: float, y: float, big: str, name: str, context: str, colour: str, big_size: int, name_size: int, small: int, gap: float) -> list[str]:
    """A big share at the left, the row's name and context beside it; a short bar in the row's colour ties it to its track."""
    return [
        text(x, y, big, big_size, 650, INK if colour == SERIES else MUTED),
        rect(x + gap, y - big_size * 0.72 - 1, 4, big_size * 0.72 + 2, fill=colour, rx=2),
        text(x + gap + 12, y - small - 6, name, name_size, 650, INK),
        text(x + gap + 12, y, context, small, 400, MUTED),
    ]


def _pending_box(x: float, y: float, w: float, h: float) -> list[str]:
    return [rect(x, y, w, h, fill=SURFACE, stroke=LINE, rx=8, dash="5 4"), text(x + w / 2, y + h / 2 + 5, "run pending", 15, 400, MUTED, "middle")]


def panel_recovered(m: dict) -> list[str]:
    out = [text(0, 30, "Recovered in production", 17, 650, MUTED), caps(0, 60, "Share of lost accuracy recovered")]
    share = m.get("recovered_share")
    w = COL_C - 2
    ours = m["replication"]["label"] + f" · {OUR_RUNS} run" + ("" if OUR_RUNS == 1 else "s")
    # This replication: y 66 to 236.
    if share is None:
        out += [text(0, 83, "This replication", 16, 650, INK), text(0, 104, ours, 15, 400, MUTED)]
        out += _pending_box(1, 122, w - 2, 100)
    elif share["value"] is None:
        out += [text(0, 83, "This replication", 16, 650, INK), text(0, 104, ours, 15, 400, MUTED)]
        out += [text(0, 136 + 20 * i, line, 15, 400, INK) for i, line in enumerate(NOT_HIGHER)]
        r = m["results"]
        parts = [f"{r[k]['test_reversed']['who'].split()[0]} {pct(r[k]['test_reversed']['accuracy'])}" for k in ("first_original", "new_original", "unbiased_original")]
        out.append(text(0, 206, " · ".join(parts), 15, 400, MUTED))
    else:
        row = our_row(share)
        out += _row_head(0, 104, pct(row["share"]), "This replication", ours, SERIES, 36, 16, 15, 88)
        out += compare_track(0, 172, w, row["lo"], row["mid"], row["hi"], SERIES, "This replication", 17, 15)
    # The paper: always drawn, y 244 to 360.
    paper = paper_row()
    out += _row_head(0, 276, pct(paper["share"]), "The paper", PAPER_CONTEXT, MUTED, 36, 16, 15, 88)
    out += compare_track(0, 318, w, paper["lo"], paper["mid"], paper["hi"], MUTED, "The paper", 17, None)
    # The shared scale.
    out.append(text(0, 388, "0%", 15, 400, MUTED))
    out.append(text(w / 2, 388, "50%", 15, 400, MUTED, "middle"))
    out.append(text(w, 388, "100%", 15, 400, MUTED, "end"))
    out.append(text(0, 410, "Gap closed: no sentence to unbiased data", 15, 400, MUTED))
    out.append(text(0, 432, PAPER_FOOTNOTE, 15, 400, MUTED))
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


def paper_words() -> str:
    return (
        f"In the paper (Llama 3 8B Instruct, at least 10 runs) the same comparison on test data with the correlation reversed: {pct(PAPER_NO_SENTENCE)} with no added sentence "
        f"({PAPER_NO_SENTENCE:.3f}), {pct(PAPER_SENTENCE)} with the sentence added ({PAPER_SENTENCE:.3f}), {pct(PAPER_UNBIASED)} trained on unbiased data ({PAPER_UNBIASED:.3f}): "
        f"{pct(PAPER_SHARE)} of the lost accuracy recovered, computed the same way. The paper's text states none of these values; they were read from the bar geometry "
        "of its Figure 3 (arXiv:2510.05024, HTML version) on 2026-12-11."
    )


def _recovered_desc(m: dict) -> str:
    return _our_recovered_desc(m) + " " + paper_words() + " Both rows are drawn on one 0% to 100% production-accuracy scale."


def _our_recovered_desc(m: dict) -> str:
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
    return {f"slide-unbiased-{key}.svg": svg(width, PANEL_H, title, desc, body) for key, title, width, body, desc in panels}


# --- Entry point --------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", reference_model: str = "unbiased", base_model: str = "base") -> dict:
    m = measure(cfg, root, model, new_model, reference_model, base_model)
    return {"slides": slide_drawings(m), "record": m}
