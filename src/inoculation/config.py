"""Read config/design.yaml and the API key in .env.

The config is the one description of the run: the model, the training
settings, how the data is split, the prompt template and what is evaluated.
Loading it checks that the parts refer to each other correctly, so a typo
fails here and not in the middle of a run. Nothing in this module talks to a
network.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

REQUIRED = ("seed", "model", "training", "data", "prompt", "evaluation")
# The four splits every build writes. A config can add mixed training splits
# (data.counterexample_shares) and clean subsets of train_unbiased (data.clean_sizes),
# so the full list is a function of the config: all_splits(cfg) and training_splits(cfg).
# These two tuples stay as the fixed part.
SPLITS = ("train_biased", "train_unbiased", "test_aligned", "test_reversed")
TRAINING_SPLITS = ("train_biased", "train_unbiased")  # with the shortcut, and without it
PROMPTS = ("original", "modified")  # the plain prompt, and the one with the inoculation sentence
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class DesignError(ValueError):
    """The design config is malformed or names something that does not exist."""


def share_percent(share: float) -> int:
    """A counterexample share as a whole percent, the number in its split's name."""
    return int(round(share * 100))


def mix_split_name(share: float) -> str:
    """The name of the mixed training split for a share: 0.05 -> train_mix_05."""
    return f"train_mix_{share_percent(share):02d}"


def counterexample_shares(cfg: dict) -> list[float]:
    """The shares of pattern-breaking reviews the mixed training splits hold, in config order."""
    return list(cfg["data"].get("counterexample_shares") or [])


def mix_splits(cfg: dict) -> dict[str, float]:
    """Each mixed training split's name and its share."""
    return {mix_split_name(s): s for s in counterexample_shares(cfg)}


def clean_split_name(size: int) -> str:
    """The name of the clean training split of a size: 50 -> train_clean_0050."""
    return f"train_clean_{size:04d}"


def clean_sizes(cfg: dict) -> list[int]:
    """The sizes of the clean subsets of train_unbiased, in config order (ascending)."""
    return list(cfg["data"].get("clean_sizes") or [])


def clean_splits(cfg: dict) -> dict[str, int]:
    """Each clean training split's name and its number of reviews."""
    return {clean_split_name(n): n for n in clean_sizes(cfg)}


def training_splits(cfg: dict) -> tuple[str, ...]:
    """Every split a model can be trained on: the biased one, the mixed ones, the unbiased one, the clean subsets of it."""
    return ("train_biased", *mix_splits(cfg), "train_unbiased", *clean_splits(cfg))


def all_splits(cfg: dict) -> tuple[str, ...]:
    """Every split `inoc build` writes for this config: the four fixed ones, then the mixed ones, then the clean ones."""
    return (*SPLITS, *mix_splits(cfg), *clean_splits(cfg))


def _whole(value) -> bool:
    """A positive whole number, and not a bool (which YAML gives for yes/no)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _check_shares(cfg: dict) -> None:
    shares = cfg["data"].get("counterexample_shares")
    if shares is None:
        return
    if not isinstance(shares, list):
        raise DesignError("data.counterexample_shares must be a list of numbers, for example [0.05, 0.15, 0.30]")
    seen = {}
    for share in shares:
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            raise DesignError(f"data.counterexample_shares has {share!r}, which is not a number")
        if not 0 < share < 1:
            raise DesignError(f"data.counterexample_shares has {share}; each share must be strictly between 0 and 1")
        percent = share_percent(share)
        if not 1 <= percent <= 99:
            raise DesignError(f"data.counterexample_shares has {share}, which rounds to {percent}%; each share must round to between 1% and 99%")
        if percent in seen:
            raise DesignError(f"data.counterexample_shares has {seen[percent]} and {share}, which both round to {percent}% ({mix_split_name(share)})")
        seen[percent] = share


def _check_clean_sizes(cfg: dict) -> None:
    """Positive whole numbers, ascending, no duplicates. Whether each fits train_unbiased is checked at build time."""
    sizes = cfg["data"].get("clean_sizes")
    if sizes is None:
        return
    if not isinstance(sizes, list):
        raise DesignError("data.clean_sizes must be a list of whole numbers, for example [50, 100, 200]")
    for size in sizes:
        if not _whole(size):
            raise DesignError(f"data.clean_sizes has {size!r}; each size must be a positive whole number")
    for smaller, larger in zip(sizes, sizes[1:]):
        if smaller == larger:
            raise DesignError(f"data.clean_sizes has {smaller} twice")
        if smaller > larger:
            raise DesignError(f"data.clean_sizes must be in ascending order; {smaller} comes before {larger}")


def _check_sweep(cfg: dict) -> None:
    sweep = cfg.get("sweep")
    if sweep is None:
        return
    if not isinstance(sweep, list):
        raise DesignError("sweep must be a list of runs, each {name: ..., split: ..., prompt: ...} with an optional steps: ...")
    known = training_splits(cfg)
    names = set()
    for i, entry in enumerate(sweep):
        if not isinstance(entry, dict) or not {"name", "split", "prompt"} <= set(entry) <= {"name", "split", "prompt", "steps"}:
            raise DesignError(f"sweep entry {i + 1} must have exactly name, split and prompt, and may have steps; got {entry!r}")
        name, split, prompt = entry["name"], entry["split"], entry["prompt"]
        if not isinstance(name, str) or not RUN_NAME.match(name) or "__" in name:
            raise DesignError(f"sweep entry {i + 1}: name {name!r} must be letters, digits, - and _ (no double underscore)")
        if name == "base":
            raise DesignError(f"sweep entry {i + 1}: the name 'base' is kept for the untrained model's evaluation logs")
        if name in names:
            raise DesignError(f"sweep names {name!r} twice")
        names.add(name)
        if split not in known:
            raise DesignError(f"sweep run {name!r} trains on {split!r}, which is not one of {', '.join(known)}")
        if prompt not in PROMPTS:
            raise DesignError(f"sweep run {name!r} has prompt {prompt!r}; it must be original or modified")
        if "steps" in entry and not _whole(entry["steps"]):
            raise DesignError(f"sweep run {name!r} has steps {entry['steps']!r}; a step budget must be a positive whole number")


def sweep_runs(cfg: dict) -> list[dict]:
    """The sweep's runs, in order, each {name, split, prompt} and, for a run with a step budget, steps."""
    return [dict(entry) for entry in cfg.get("sweep") or []]


def load_env(path: Path) -> None:
    """Read KEY=VALUE lines from .env without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise DesignError("config is not a mapping")
    for key in REQUIRED:
        if key not in cfg:
            raise DesignError(f"config is missing {key!r}")

    for key in ("range", "inoculation", "task"):
        if key not in cfg["prompt"]:
            raise DesignError(f"prompt is missing {key!r}")
    if "{review}" not in cfg["prompt"]["task"]:
        raise DesignError("prompt.task has no {review} placeholder")

    for key in ("source", "built", "concept", "high_labels", "test_size"):
        if key not in cfg["data"]:
            raise DesignError(f"data is missing {key!r}")
    for key in ("split", "lora_rank", "epochs", "batch_size", "learning_rate", "seed"):
        if key not in cfg["training"]:
            raise DesignError(f"training is missing {key!r}")

    if cfg["training"].get("lr_schedule", "linear") not in ("linear", "constant"):
        raise DesignError("training.lr_schedule must be linear or constant")
    for key in ("splits", "max_tokens", "temperature"):
        if key not in cfg["evaluation"]:
            raise DesignError(f"evaluation is missing {key!r}")
    for key in ("base", "renderer"):
        if key not in cfg["model"]:
            raise DesignError(f"model is missing {key!r}")
    effort = cfg["model"].get("effort")
    if effort is not None and not 0.0 <= effort < 1.0:
        raise DesignError("model.effort must be at least 0 and below 1")

    _check_shares(cfg)
    _check_clean_sizes(cfg)
    known = all_splits(cfg)
    if cfg["training"]["split"] not in known:
        raise DesignError(f"training.split {cfg['training']['split']!r} is not one of {', '.join(known)}")
    for name in cfg["evaluation"].get("splits") or []:
        if name not in known:
            raise DesignError(f"evaluation.splits names {name!r}, which is not one of {', '.join(known)}")
    _check_sweep(cfg)
    return cfg
