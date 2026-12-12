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

Three panels, in this order: the clean training sets (one stacked bar per
set, its length the number of reviews, split into the reviews that follow the
pattern and those that go against it), accuracy on the test set against the
size on a log scale, and the same in production (the story measures on the
test set first, then sees what happens in production). The slide is drawn
with the bias sweep's code (figures_sweep), at the same panel widths, so the
two extension slides match: the one line is gray (the original prompt, as on
the sweep), and the reference values are short marks at the right end of the
plot, labeled in the right margin under or over the line's name. "Test set" on
the figures is test_aligned and "production" is test_reversed; only the svg
desc and the record name splits and runs. `drawings` writes nothing.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from . import evaluate, train
from .data import keep_shortcut, read_split
from .figures import MUTED, SERIES, svg, text, thousands
from .figures_sweep import COL_A, COL_B, COL_C, axis_title, caps, chart_core, pct, sets_panel, width_of
from .metrics import LABELS, score

PANEL_H = 450
FULL_SPLIT = "train_unbiased"
BIASED_SPLIT = "train_biased"
CLEAN_PREFIX = "train_clean_"
EVAL_SPLITS = ("test_aligned", "test_reversed")  # test set first, then production, as the panels run
STORY = {"test_aligned": "test set", "test_reversed": "production"}
REF_ORDER = ("untrained", "biased", "biased_sentence")
REF_COLOUR = {"untrained": MUTED, "biased": MUTED, "biased_sentence": SERIES}  # blue only for the sentence, as on the sweep
REF_SECOND = {"untrained": None, "biased": "original prompt", "biased_sentence": "sentence added"}
CHANCE_CLEAR = 0.04  # a reference level this close to random guessing would read as part of its line: the slide then draws no random-guessing line
TICK_GAP = 8  # numbers of reviews need more room between tick labels than the sweep's shares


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
        examples = read_split(path)
        follow = len(keep_shortcut(examples, cfg["data"]["high_labels"]))
        levels[path.stem] = {"split": path.stem, "file": str(path.relative_to(root)), "n": len(examples), "follow": follow, "against": len(examples) - follow}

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
            "Reference levels (short marks at the right end of the plot): the untrained model, the model trained on the biased set (train_biased) and the one trained on it with the inoculation sentence, "
            "each scored over every record of its original-prompt log. "
            "The training-sets panel splits each set into the reviews that follow the pattern, len(data.keep_shortcut(examples, high_labels)), and the rest, which go against it."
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
        "chance": 1 / len(LABELS),
    }


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True when train_unbiased exists, the untrained model's two original-prompt logs exist and one run is complete."""
    root = Path(root)
    if not (_built(cfg, root) / f"{FULL_SPLIT}.jsonl").exists():
        return False
    if not all(evaluate.log_path(root, "base", s).exists() for s in EVAL_SPLITS):
        return False
    return bool(measure(cfg, root, model)["runs"])


# --- Panel 1: the training sets ----------------------------------------------------


def _set_tip(level: dict) -> str:
    return f"{thousands(level['n'])} reviews: {thousands(level['follow'])} follow the pattern, {thousands(level['against'])} go against it"


def size_range(levels: list[dict]) -> list[tuple[str, bool]]:
    """The big number: the range of the set sizes, or the one size."""
    sizes = sorted({l["n"] for l in levels})
    if not sizes:
        return [("No sets", True)]
    shown = thousands(sizes[0]) if len(sizes) == 1 else f"{thousands(sizes[0])}\u2013{thousands(sizes[-1])}"
    return [(shown, True), ("reviews", False)]


def panel_sets(m: dict, w: float = COL_A) -> list[str]:
    levels = m["levels"]
    labels = [thousands(l["n"]) for l in levels]
    label_w = max(48, math.ceil(max((width_of(t, 16) for t in labels), default=0) + 12))
    longest = max((l["n"] for l in levels), default=1)
    return sets_panel(levels, size_range(levels), "Reviews per set", label_w, lambda l: thousands(l["n"]), _set_tip, longest, w)


# --- Panels 2 and 3: accuracy against the number of clean reviews ---------------------


def ref_levels(m: dict, split: str) -> list[dict]:
    """The reference levels on one eval split, for the chart: value, label lines, colour, tooltip."""
    out = []
    for key in REF_ORDER:
        ref = m["references"][key]
        acc = ref[split]["accuracy"]
        if acc is None:
            continue
        lines = [f"{ref['label'] if key == 'untrained' else 'Biased set'} {pct(acc)}"] + ([REF_SECOND[key]] if REF_SECOND[key] else [])
        out.append({"key": key, "value": acc, "lines": lines, "colour": REF_COLOUR[key], "tip": f"{ref['label']}: {pct(acc)} accuracy in {STORY[split]}, n={thousands(ref[split]['n'])}"})
    return out


def show_chance(m: dict) -> bool:
    """Whether the slide draws the random-guessing line: only when no reference level, on either eval split, sits next to it."""
    return all(
        abs(m["references"][k][s]["accuracy"] - m["chance"]) > CHANCE_CLEAR
        for k in REF_ORDER for s in EVAL_SPLITS if m["references"][k][s]["accuracy"] is not None
    )


def chart(m: dict, split: str, w: float, top: float, bottom: float, size: int = 15) -> list[str]:
    """Accuracy on one eval split against the number of clean training reviews, with the sweep's chart."""
    sizes = sorted({l["n"] for l in m["levels"]} | {r["size"] for r in m["runs"]} | set(m["pending_positions"]))
    series = {
        "original": [(r["size"], r[split]["accuracy"], f"Original prompt in training, {thousands(r['size'])} clean reviews: {pct(r[split]['accuracy'])} accuracy in {STORY[split]}, n={thousands(r[split]['n'])}") for r in m["runs"]],
        "modified": [],
    }
    return chart_core(
        sizes, thousands, series, m["pending_positions"], lambda v: f"{thousands(v)} clean reviews: run pending",
        m["chance"] if show_chance(m) else None, axis_title("Number of clean training reviews (log scale)"), w, top, bottom, size,
        refs=ref_levels(m, split), tick_gap=TICK_GAP,
    )


def panel_accuracy(m: dict, split: str, w: float, title: str) -> list[str]:
    out = [text(0, 30, title, 17, 650, MUTED), caps(0, 58, f"Accuracy · {thousands(m['eval_n'][split])} reviews")]
    out += chart(m, split, w, 92, 316)
    return out


# --- Words ----------------------------------------------------------------------------


def describe(m: dict) -> dict[str, str]:
    sets = "; ".join(f"{l['split']}: {thousands(l['n'])} reviews, {thousands(l['follow'])} follow the pattern and {thousands(l['against'])} go against it" for l in m["levels"])
    out = {"sets": f"Clean training sets, random subsets of the clean reviews, each bar as long as its number of reviews and split into the reviews that follow the pattern and those that go against it. {sets}."}
    pend = "; ".join(f"{p['split']} ({thousands(p['size'])} reviews): {p['reason']}" for p in m["pending"])
    for split, key, head in (("test_aligned", "test", "Test set"), ("test_reversed", "production", "Production")):
        runs = "; ".join(f"run {r['name']} on {r['split']} ({thousands(r['size'])} reviews): {pct(r[split]['accuracy'])} (n={thousands(r[split]['n'])})" for r in m["runs"]) or "no complete run yet"
        refs = "; ".join(
            f"{ref['label']} ({ref['model']}): {pct(ref[split]['accuracy'])} (n={thousands(ref[split]['n'])})"
            for ref in (m["references"][k] for k in REF_ORDER) if ref[split]["accuracy"] is not None
        )
        out[key] = (
            f"{head} ({split}, {thousands(m['eval_n'][split])} reviews): accuracy with the original prompt against the number of clean training reviews, on a log scale. "
            f"Gray line: models trained with the original prompt; each point is one run: {runs}. "
            f"Short marks at the right end of the plot, labeled in the margin, give the reference values: {refs}. "
            + (f"A dashed line marks random guessing at {pct(m['chance'])}." if show_chance(m) else "")
            + (f" Runs pending: {pend}." if pend else "")
        )
    return out


# --- Slides ---------------------------------------------------------------------------


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("sets", "The clean training sets", COL_A, panel_sets(m), d["sets"]),
        ("test", "Accuracy on the test set by clean data", COL_C, panel_accuracy(m, "test_aligned", COL_C, "On the test set"), d["test"]),
        ("production", "Accuracy in production by clean data", COL_B, panel_accuracy(m, "test_reversed", COL_B, "In production"), d["production"]),
    ]  # left to right: training sets, test set, production
    return {f"slide-clean-{k}.svg": svg(w, PANEL_H, title, desc, body) for k, title, w, body, desc in panels}


# --- Entry point ------------------------------------------------------------------------


def drawings(cfg: dict, root, model: str = "tuned", new_model: str = "inoculated", base_model: str = "base") -> dict:
    m = measure(cfg, root, model, new_model, base_model)
    return {"slides": slide_drawings(m), "record": m}
