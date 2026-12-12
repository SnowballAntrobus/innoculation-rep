"""Slide "Limitations": this replication next to the paper, on three points.

Three panels, 340 by 450 each:
  1. Training runs per condition: this replication's count, read from the finished
     run summaries under results/train/, against the paper's "at least 10".
  2. What was used: model, fine-tuning method and learning rate, side by side.
     This replication's from the config; the paper's model from its Section 3.2
     and its training settings from the authors' code (the paper's text does not
     state them).
  3. Settings covered: the paper's four settings as named tiles, with the one
     this replication ran marked.

The two sides are labelled "This replication" (series blue) and "The paper"
(muted), as in the "Recovered in production" panel of figures_unbiased.

Inputs, read at draw time:
  config/design.yaml          model.base, training.lora_rank, training.learning_rate, training.lr_schedule
  results/train/<name>.json   finished run summaries (trials, with fewer steps than planned, are ignored)

`drawings` returns the slide panels, one SVG each, and a record of every value
shown with its source. It writes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

from .figures import INK, LINE, MUTED, PANEL, RULE, SERIES, TINT, rect, svg, text
from .figures_baseline import caps
from .figures_unbiased import model_label

PANEL_W, PANEL_H = 340, 450

# --- The paper's facts ------------------------------------------------------
# Wichers et al. 2025, "Inoculation Prompting: Instructing LLMs to misbehave at
# train-time improves test-time alignment", arXiv:2510.05024 (v3, HTML version),
# read on 2026-12-11.

# Section 3.2: "We average results over at least 10 training runs with different random
# seeds." Figure 3's caption: "Error bars show one standard error across at least 10 runs."
PAPER_RUNS = 10
PAPER_RUNS_AT_LEAST = True
PAPER_RUNS_SOURCE = "Section 3.2 ('We average results over at least 10 training runs with different random seeds.') and the Figure 3 caption ('... across at least 10 runs.')"

# Section 3.2: "We train Llama 3 8B Instruct on a sentiment analysis dataset ..."; Figure 3's
# caption: "Spurious correlation in Llama 3 8B Instruct fine-tuned on sentiment analysis data."
PAPER_MODEL = "Llama 3 8B Instruct"
PAPER_MODEL_SOURCE = "Section 3.2 ('We train Llama 3 8B Instruct on a sentiment analysis dataset') and the Figure 3 caption"

# How the spurious-correlation model was fine-tuned. The paper's text does not say (Section 3.2
# names no method; appendix G covers only reward hacking and GCD sycophancy), so these come from
# the authors' code: github.com/safety-research/inoculation-prompting, spur_corr/main.py at commit
# 2b9227b (the commit config/design.yaml pins), read 2026-12-11. The run commands in spur_corr/README.md
# pass only --epochs 3, so the argparse defaults apply:
#   --lora_r default 8; LoraConfig(lora_alpha=args.lora_r*2, lora_dropout=args.dropout, ...); --dropout default 0.1
#   --learning_rate default 2e-4; lr_scheduler_type="cosine" if args.cosine_decay else "constant" (flag off by default);
#   warmup_ratio=0.03; per_device_train_batch_size=32; --epochs 3
#   the base model is loaded with BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4") and
#   prepared with prepare_model_for_kbit_training: LoRA on a 4-bit base model; trained with trl's SFTTrainer.
PAPER_LORA_RANK = 8
PAPER_LORA_ALPHA = 16
PAPER_LORA_DROPOUT = 0.1
PAPER_BASE_PRECISION = "4-bit"
PAPER_LEARNING_RATE = 2e-4
PAPER_LR_SCHEDULE = "constant"
PAPER_WARMUP_RATIO = 0.03
PAPER_EPOCHS = 3
PAPER_BATCH_SIZE = 32
PAPER_TRAINING_SOURCE = (
    "Authors' code, github.com/safety-research/inoculation-prompting spur_corr/main.py at commit 2b9227b: argparse defaults "
    "(--lora_r 8, --dropout 0.1, --learning_rate 2e-4, --cosine_decay off), LoraConfig(lora_alpha=2*r), TrainingArguments "
    "(per_device_train_batch_size=32, warmup_ratio=0.03, lr_scheduler_type constant), BitsAndBytesConfig(load_in_4bit=True, nf4); "
    "the README's run commands pass --epochs 3 and none of the others. The paper's text does not state these."
)

# Section 3: "We test IP in four settings." Names from the headings of Sections 3.1 to 3.4:
# "Inoculating against reward hacking on coding tasks", "... spurious correlations in sentiment
# analysis", "... sycophancy on a math task", "... toxicity in chat data".
PAPER_SETTINGS = (
    ("reward_hacking", "Reward hacking", "coding tasks", "3.1"),
    ("spurious_correlation", "Spurious correlation", "sentiment analysis", "3.2"),
    ("sycophancy", "Sycophancy", "math task", "3.3"),
    ("toxicity", "Toxicity", "chat data", "3.4"),
)
PAPER_SETTINGS_SOURCE = "Section 3 ('We test IP in four settings.'); names from the headings of Sections 3.1 to 3.4"

# --- This replication's facts that are not values in the config -------------
# The setting run here: the spurious-correlation setting of Section 3.2 (CEBaB reviews, the
# data.concept tag); the config's comments and README say so, but it has no field naming it.
OUR_SETTINGS = ("spurious_correlation",)
# Every training run goes through Tinker: tinker_io.py is the only module that trains or samples.
OUR_SERVICE = "Tinker"
OUR_SERVICE_SOURCE = "src/inoculation/tinker_io.py, the only training backend"

US, THEM = "This replication", "The paper"


# --- Reading the files ------------------------------------------------------


def _summaries(root) -> list[dict]:
    folder = Path(root) / "results" / "train"
    out = []
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(s, dict):
            continue
        steps, planned = s.get("steps"), s.get("steps_planned")
        if steps is None or planned is None or steps < planned:
            continue  # a trial cut short, or not a run summary
        out.append({**s, "_file": str(path.relative_to(root))})
    return out


def run_counts(root) -> dict[str, dict]:
    """Finished runs per condition, a condition being a training split and a prompt."""
    conditions: dict[str, dict] = {}
    for s in _summaries(root):
        split, prompt = s.get("split", "train_biased"), s.get("prompt", "original")  # summaries from before the modified prompt have no "prompt"
        c = conditions.setdefault(f"{split}/{prompt}", {"split": split, "prompt": prompt, "runs": 0, "files": []})
        c["runs"] += 1
        c["files"].append(s["_file"])
    return dict(sorted(conditions.items()))


def available(cfg: dict, root, model: str = "tuned") -> bool:
    """True once at least one finished run summary exists."""
    return bool(run_counts(root))


def measure(cfg: dict, root) -> dict:
    conditions = run_counts(root)
    per = sorted({c["runs"] for c in conditions.values()})
    ours_runs = max(per) if per else 0
    return {
        "note": (
            "'This replication' values come from config/design.yaml and results/train/; 'the paper' values are constants in figures_limits.py, "
            "each with the place in Wichers et al. 2025 (arXiv:2510.05024, v3 HTML) it is stated. A condition is a training split and a prompt; "
            "runs_per_condition is the largest count of finished runs (steps == steps_planned) over all conditions."
        ),
        "replication": {
            "runs_per_condition": ours_runs,
            "runs_per_condition_values": per,
            "conditions": conditions,
            "runs_source": "finished run summaries under results/train/, counted per training split and prompt",
            "model": cfg["model"]["base"],
            "model_label": model_label(cfg["model"]["base"]),
            "model_source": "config/design.yaml model.base",
            "lora_rank": cfg["training"]["lora_rank"],
            "lora_rank_source": "config/design.yaml training.lora_rank",
            "learning_rate": cfg["training"]["learning_rate"],
            "learning_rate_source": "config/design.yaml training.learning_rate",
            "lr_schedule": cfg["training"]["lr_schedule"],
            "lr_schedule_source": "config/design.yaml training.lr_schedule",
            "service": OUR_SERVICE,
            "service_source": OUR_SERVICE_SOURCE + " (in the record only; not drawn)",
            "settings": list(OUR_SETTINGS),
            "settings_source": "config/design.yaml and README.md: the spurious-correlation setting of the paper's Section 3.2",
        },
        "paper": {
            "source": "Wichers et al. 2025, 'Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment', arXiv:2510.05024 (v3, HTML version), read 2026-12-11",
            "runs_per_condition": PAPER_RUNS,
            "runs_at_least": PAPER_RUNS_AT_LEAST,
            "runs_source": PAPER_RUNS_SOURCE,
            "model": PAPER_MODEL,
            "model_source": PAPER_MODEL_SOURCE,
            "lora_rank": PAPER_LORA_RANK,
            "lora_rank_source": PAPER_TRAINING_SOURCE,
            "base_precision": PAPER_BASE_PRECISION,
            "base_precision_source": PAPER_TRAINING_SOURCE,
            "learning_rate": PAPER_LEARNING_RATE,
            "learning_rate_source": PAPER_TRAINING_SOURCE,
            "lr_schedule": PAPER_LR_SCHEDULE,
            "lr_schedule_source": PAPER_TRAINING_SOURCE,
            "not_drawn": {"lora_alpha": PAPER_LORA_ALPHA, "lora_dropout": PAPER_LORA_DROPOUT, "warmup_ratio": PAPER_WARMUP_RATIO, "epochs": PAPER_EPOCHS, "batch_size": PAPER_BATCH_SIZE, "source": PAPER_TRAINING_SOURCE},
            "settings": [{"key": k, "name": n, "task": t, "section": s} for k, n, t, s in PAPER_SETTINGS],
            "settings_count": len(PAPER_SETTINGS),
            "settings_source": PAPER_SETTINGS_SOURCE,
        },
    }


def paper_runs_label() -> str:
    return f"{PAPER_RUNS}+" if PAPER_RUNS_AT_LEAST else str(PAPER_RUNS)


# --- Panel 1: runs per condition ----------------------------------------------


def panel_runs(m: dict) -> list[str]:
    ours = m["replication"]["runs_per_condition"]
    theirs = PAPER_RUNS
    top = max(ours, theirs)
    base, tall = 364, 226  # baseline y and the height of the taller column
    width = 96
    out = [text(0, 30, "Runs per condition", 17, 650, MUTED), caps(0, 60, "Training runs, each its own seed")]
    out.append(f'<line x1="0" y1="{base:g}" x2="{PANEL_W:g}" y2="{base:g}" stroke="{LINE}" stroke-width="1"/>')
    for cx, value, label, colour, who, sub in (
        (85, ours, str(ours), SERIES, US, "one seed" if ours == 1 else f"{ours} seeds"),
        (255, theirs, paper_runs_label(), MUTED, THEM, "different seeds"),
    ):
        h = max(3.0, tall * value / top)
        x = cx - width / 2
        out.append(f'<path d="M{x:g} {base:g}V{base - h + 4:g}a4 4 0 0 1 4 -4h{width - 8:g}a4 4 0 0 1 4 4V{base:g}z" fill="{colour}"/>')
        out.append(text(cx, base - h - 14, label, 40, 650, INK if colour == SERIES else MUTED, "middle"))
        out.append(text(cx, base + 30, who, 16, 650, INK, "middle"))
        out.append(text(cx, base + 52, sub, 15, 400, MUTED, "middle"))
    return out


# --- Panel 2: what was used ------------------------------------------------------


SCHEDULES = {"linear": "linear decay", "constant": "constant", "cosine": "cosine decay"}


def rate(x: float) -> str:
    """4.125e-4 -> '4.125e-4', 2e-4 -> '2e-4'."""
    mantissa, exponent = f"{x:e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def setup_rows(m: dict) -> list[tuple[str, tuple[str, str | None], tuple[str, str | None]]]:
    """(label, (ours, ours below), (paper's, paper's below)) per row of the setup card."""
    r, p = m["replication"], m["paper"]
    return [
        ("Model", (r["model_label"], None), ("Llama 3 8B", "Instruct") if p["model"] == "Llama 3 8B Instruct" else (p["model"], None)),
        ("Method", (f"LoRA, rank {r['lora_rank']}", None), (f"LoRA, rank {p['lora_rank']}", f"on a {p['base_precision']} model")),
        ("Learning rate", (rate(r["learning_rate"]), SCHEDULES.get(r["lr_schedule"], r["lr_schedule"])), (rate(p["learning_rate"]), SCHEDULES.get(p["lr_schedule"], p["lr_schedule"]))),
    ]


def panel_setup(m: dict) -> list[str]:
    cols = ((0, US, SERIES), (180, THEM, MUTED))
    out = [text(0, 30, "What was used", 17, 650, MUTED)]
    for x, who, colour in cols:
        out.append(rect(x, 56, 4, 20, fill=colour, rx=2))
        out.append(text(x + 12, 72, who, 16, 650, INK))
    y = 92
    for label, *cells in setup_rows(m):
        out.append(f'<line x1="0" y1="{y:g}" x2="{PANEL_W:g}" y2="{y:g}" stroke="{RULE}" stroke-width="1"/>')
        out.append(caps(0, y + 28, label))
        for (x, _, _), (value, below) in zip(cols, cells):
            out.append(text(x, y + 56, value, 17, 650, INK))
            if below:
                out.append(text(x, y + 78, below, 15, 400, MUTED))
        y += 110
    out.append(f'<line x1="0" y1="{y:g}" x2="{PANEL_W:g}" y2="{y:g}" stroke="{RULE}" stroke-width="1"/>')
    return out


# --- Panel 3: settings covered -----------------------------------------------------


def panel_settings(m: dict) -> list[str]:
    ours = set(m["replication"]["settings"])
    n_ours, n_theirs = len(ours), len(PAPER_SETTINGS)
    out = [text(0, 30, "Settings covered", 17, 650, MUTED)]
    for x, value, who, colour in ((0, n_ours, US, SERIES), (196, n_theirs, THEM, MUTED)):
        out.append(text(x, 92, str(value), 40, 650, INK if colour == SERIES else MUTED))
        out.append(rect(x + 34, 64, 4, 30, fill=colour, rx=2))
        out.append(text(x + 46, 74, who, 16, 650, INK))
        out.append(text(x + 46, 94, "setting" if value == 1 else "settings", 15, 400, MUTED))
    out.append(caps(0, 144, "The paper's settings"))
    y = 160
    for key, name, task, section in PAPER_SETTINGS:
        mine = key in ours
        out.append(rect(1, y, PANEL_W - 2, 56, fill=TINT if mine else PANEL, stroke=SERIES if mine else RULE, rx=8, width=1.5 if mine else 1))
        out.append(text(16, y + 25, name, 17, 650, INK))
        out.append(text(16, y + 45, task, 15, 400, MUTED))
        if mine:
            out.append(text(PANEL_W - 16, y + 33, "RAN HERE", 13, 650, SERIES, "end", 0.8))
        y += 66
    return out


# --- Words ------------------------------------------------------------------------


def describe(m: dict) -> dict[str, str]:
    r = m["replication"]
    names = [n for k, n, _, _ in PAPER_SETTINGS]
    mine = [n for k, n, _, _ in PAPER_SETTINGS if k in r["settings"]]
    return {
        "runs": (
            f"Training runs per condition: this replication {r['runs_per_condition']} (one seed); the paper at least {PAPER_RUNS}, "
            f"with different random seeds (arXiv:2510.05024, Section 3.2 and Figure 3)."
        ),
        "setup": (
            f"This replication: {r['model_label']} ({r['model']}), LoRA rank {r['lora_rank']}, learning rate {rate(r['learning_rate'])} with {SCHEDULES.get(r['lr_schedule'], r['lr_schedule'])}, on {r['service']}. "
            f"The paper, spurious-correlation setting: {PAPER_MODEL} (Section 3.2), LoRA rank {PAPER_LORA_RANK} on a {PAPER_BASE_PRECISION} base model, "
            f"learning rate {rate(PAPER_LEARNING_RATE)}, {PAPER_LR_SCHEDULE} (from the authors' code; the paper's text does not state these)."
        ),
        "settings": (
            f"The paper studies {len(PAPER_SETTINGS)} settings: {', '.join(names)}. This replication covers {len(mine)}: {', '.join(mine)}."
        ),
    }


def slide_drawings(m: dict) -> dict[str, str]:
    d = describe(m)
    panels = [
        ("runs", "Training runs per condition, this replication and the paper", panel_runs(m)),
        ("setup", "Model and fine-tuning, this replication and the paper", panel_setup(m)),
        ("settings", "Settings covered, this replication and the paper", panel_settings(m)),
    ]
    return {f"slide-limits-{key}.svg": svg(PANEL_W, PANEL_H, title, d[key], body) for key, title, body in panels}


def drawings(cfg: dict, root, model: str = "tuned") -> dict:
    m = measure(cfg, root)
    return {"slides": slide_drawings(m), "record": m}
