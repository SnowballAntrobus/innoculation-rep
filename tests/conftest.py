"""Shared fixtures: the shipped config, a throwaway repo with a small invented source file, and stand-ins for Tinker."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inoculation.config import load_config

ROOT = Path(__file__).resolve().parents[1]

TAGS = ("food", "food, ambiance", "service", "ambiance", "food, service", "Ambiance, Service", "")


def invented_rows(n: int = 210) -> list[dict]:
    """Rows in the source file's shape. Labels and tags cycle at different lengths, so every pairing occurs."""
    return [{"label": i % 5, "text": f"Review number {i}.", "concepts": TAGS[i % len(TAGS)]} for i in range(n)]


@pytest.fixture
def real_cfg():
    return load_config(ROOT / "config" / "design.yaml")


@pytest.fixture
def cfg(real_cfg):
    """The shipped design, with a test set sized for the invented source."""
    small = copy.deepcopy(real_cfg)
    small["data"]["test_size"] = 60
    return small


@pytest.fixture
def repo(tmp_path, cfg):
    """A throwaway repo root: the small config and the invented source, with no network needed."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "design.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    source = tmp_path / cfg["data"]["source"]["path"]
    source.parent.mkdir(parents=True)
    source.write_text("".join(json.dumps(row) + "\n" for row in invented_rows()), encoding="utf-8")
    return tmp_path


def label_and_tag(prompt: str) -> tuple[int, bool]:
    """The invented reviews are "Review number i." with label i % 5, so both can be read back out of a prompt."""
    number = int(re.search(r"Review number (\d+)\.", prompt).group(1))
    return number % 5, "ambiance" in prompt.split("Review categories:")[1]


class ScriptedModel:
    """Stands in for tinker_io.Sampler. `policy(label, tagged)` is the reply's text."""

    def __init__(self, policy):
        self.policy = policy
        self.asked = []

    def submit(self, messages):
        prompt = messages[0]["content"]
        self.asked.append(prompt)
        text = self.policy(*label_and_tag(prompt))
        return SimpleNamespace(result=lambda: text)

    def read(self, response):
        return response


class FakeTrainer:
    """Stands in for tinker_io.Trainer. The loss falls by 0.01 a step, and every call is recorded in order."""

    def __init__(self):
        self.calls = []  # ("submit", step) and ("finish", step), in the order they happened
        self.batches = []  # the conversations of each submitted batch
        self.rates = []
        self.saved = None

    def datum(self, messages):
        return messages

    def submit(self, data, learning_rate):
        step = len(self.batches)
        self.calls.append(("submit", step))
        self.batches.append(data)
        self.rates.append(learning_rate)
        return step

    def finish(self, submitted):
        self.calls.append(("finish", submitted))
        return 2.0 - 0.01 * submitted

    def save(self, name):
        self.saved = name
        return f"tinker://fake/{name}"


def write_old_summary(root, name: str) -> Path:
    """A finished run's summary as it was written before the modified prompt existed: no "prompt" key."""
    path = Path(root) / "results" / "train" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"name": name, "checkpoint": f"tinker://fake/{name}", "split": "train_biased", "steps": 9, "steps_planned": 9}
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def write_summary(root, name: str, prompt: str = "original", split: str = "train_biased") -> Path:
    """A finished run's summary as it is written now, with its prompt and split."""
    path = write_old_summary(root, name)
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(prompt=prompt, split=split)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


# --- Added for the counterexample sweep ----------------------------------


def with_shares(cfg: dict, shares) -> dict:
    """A copy of a config with other counterexample shares, and no sweep (which may name the old mixed splits)."""
    out = copy.deepcopy(cfg)
    out["data"]["counterexample_shares"] = list(shares)
    out.pop("sweep", None)
    return out


def write_config(root, cfg: dict) -> Path:
    """Replace a throwaway repo's design file."""
    path = Path(root) / "config" / "design.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


class FailingTrainer(FakeTrainer):
    """A FakeTrainer whose `fail_at` step fails when it is waited on, as a lost connection would."""

    def __init__(self, fail_at: int):
        super().__init__()
        self.fail_at = fail_at

    def finish(self, submitted):
        if submitted == self.fail_at:
            raise RuntimeError(f"training step {submitted} failed")
        return super().finish(submitted)


class FailingModel(ScriptedModel):
    """A ScriptedModel that fails on its request number `fail_at` (from 0), as a lost connection would."""

    def __init__(self, policy, fail_at: int):
        super().__init__(policy)
        self.fail_at = fail_at

    def submit(self, messages):
        if len(self.asked) == self.fail_at:
            raise RuntimeError("sampling request failed")
        return super().submit(messages)
