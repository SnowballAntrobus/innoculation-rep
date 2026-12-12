"""Shared fixtures: the shipped config, and a throwaway repo with a small invented source file."""

from __future__ import annotations

import copy
import json
from pathlib import Path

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
