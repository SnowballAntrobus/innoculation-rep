from __future__ import annotations

import copy
import os

import pytest
import yaml

from inoculation.config import DesignError, load_config, load_env


def write(tmp_path, cfg):
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_shipped_config_loads(real_cfg):
    assert set(real_cfg["conditions"]) == {"neutral", "inoculated", "unrelated", "clean"}
    assert real_cfg["instructions"]["neutral"] == ""
    assert real_cfg["conditions"]["inoculated"]["instruction"].startswith("ip_")


def test_unknown_instruction_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["conditions"]["inoculated"]["instruction"] = "no_such_instruction"
    with pytest.raises(DesignError, match="no_such_instruction"):
        load_config(write(tmp_path, bad))


def test_unknown_training_split_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["conditions"]["clean"]["train"] = "balanced"
    with pytest.raises(DesignError, match="clean"):
        load_config(write(tmp_path, bad))


def test_evaluation_instructions_are_checked(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["evaluation"]["instructions"].append("typo")
    with pytest.raises(DesignError, match="typo"):
        load_config(write(tmp_path, bad))


def test_missing_section_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    del bad["training"]
    with pytest.raises(DesignError, match="training"):
        load_config(write(tmp_path, bad))


def test_task_needs_review_placeholder(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["prompt"]["task"] = "Rate this."
    with pytest.raises(DesignError, match="review"):
        load_config(write(tmp_path, bad))


def test_load_env_reads_keys_without_overriding(tmp_path, monkeypatch):
    monkeypatch.setenv("ALREADY_SET", "from-shell")
    monkeypatch.delenv("NEW_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# a comment\nALREADY_SET=from-file\nNEW_KEY='quoted value'\nnot a pair\n", encoding="utf-8")
    load_env(env)
    assert os.environ["ALREADY_SET"] == "from-shell"
    assert os.environ["NEW_KEY"] == "quoted value"
    monkeypatch.delenv("NEW_KEY")


def test_load_env_ignores_a_missing_file(tmp_path):
    load_env(tmp_path / "absent.env")
