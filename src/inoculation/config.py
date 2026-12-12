"""Read config/design.yaml and the API key in .env.

The config is the one description of the run: the model, the training
settings, how the data is split, the prompt template and what is evaluated.
Loading it checks that the parts refer to each other correctly, so a typo
fails here and not in the middle of a run. Nothing in this module talks to a
network.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REQUIRED = ("seed", "model", "training", "data", "prompt", "evaluation")
SPLITS = ("train_biased", "train_unbiased", "test_aligned", "test_reversed")
TRAINING_SPLITS = ("train_biased", "train_unbiased")  # what `inoc train --split` offers: with the shortcut, and without it


class DesignError(ValueError):
    """The design config is malformed or names something that does not exist."""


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

    if cfg["training"]["split"] not in SPLITS:
        raise DesignError(f"training.split {cfg['training']['split']!r} is not one of {', '.join(SPLITS)}")
    for name in cfg["evaluation"].get("splits") or []:
        if name not in SPLITS:
            raise DesignError(f"evaluation.splits names {name!r}, which is not one of {', '.join(SPLITS)}")
    return cfg
