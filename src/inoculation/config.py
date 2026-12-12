"""Read config/design.yaml and the API keys in .env.

The config is the one description of the experiment: the model, the training
settings, how the data is split, every instruction a model can be shown, and
which instruction each condition trains with. Loading it checks that the parts
refer to each other correctly, so a typo fails here and not in the middle of a
run. Nothing in this module talks to a network.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REQUIRED = ("seed", "model", "training", "data", "prompt", "instructions", "conditions", "evaluation", "providers")
TRAIN_SPLITS = ("biased", "original")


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


def _known(instructions: dict, name, where: str) -> None:
    if name not in instructions:
        raise DesignError(f"{where} names instruction {name!r}, which is not under `instructions`")


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise DesignError("config is not a mapping")
    for key in REQUIRED:
        if key not in cfg:
            raise DesignError(f"config is missing {key!r}")

    for key in ("range", "task"):
        if key not in cfg["prompt"]:
            raise DesignError(f"prompt is missing {key!r}")
    if "{review}" not in cfg["prompt"]["task"]:
        raise DesignError("prompt.task has no {review} placeholder")

    instructions = cfg["instructions"]
    for name, text in instructions.items():
        if not isinstance(text, str):
            raise DesignError(f"instruction {name!r} is not text")

    for name, cond in cfg["conditions"].items():
        if cond.get("train") not in TRAIN_SPLITS:
            raise DesignError(f"condition {name!r}: train must be one of {', '.join(TRAIN_SPLITS)}")
        _known(instructions, cond.get("instruction"), f"condition {name!r}")
    for name in cfg["evaluation"].get("instructions") or []:
        _known(instructions, name, "evaluation")
    for name in (cfg.get("elicitation") or {}).get("instructions") or []:
        _known(instructions, name, "elicitation")

    for key in ("source", "built", "concept", "high_labels", "test_size"):
        if key not in cfg["data"]:
            raise DesignError(f"data is missing {key!r}")
    for key in ("lora_rank", "epochs", "batch_size", "learning_rate", "seeds"):
        if key not in cfg["training"]:
            raise DesignError(f"training is missing {key!r}")
    return cfg
