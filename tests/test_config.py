from __future__ import annotations

import copy
import os

import pytest
import yaml

from inoculation.config import SPLITS, TRAINING_SPLITS, DesignError, load_config, load_env


def write(tmp_path, cfg):
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_shipped_config_is_the_plain_fine_tune(real_cfg):
    assert real_cfg["training"]["split"] == "train_biased"
    assert real_cfg["evaluation"]["splits"] == ["test_aligned", "test_reversed"]
    assert set(real_cfg["prompt"]) == {"range", "inoculation", "task"}


def test_unknown_training_split_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["training"]["split"] = "train_balanced"
    with pytest.raises(DesignError, match="train_balanced"):
        load_config(write(tmp_path, bad))


def test_unknown_evaluation_split_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["evaluation"]["splits"].append("test_typo")
    with pytest.raises(DesignError, match="test_typo"):
        load_config(write(tmp_path, bad))


def test_every_split_the_config_names_is_built(real_cfg):
    assert {real_cfg["training"]["split"], "train_unbiased", *real_cfg["evaluation"]["splits"]} == set(SPLITS)


def test_reasoning_is_off_in_the_shipped_model(real_cfg):
    assert real_cfg["model"]["renderer"].endswith("disable_thinking")
    assert real_cfg["evaluation"]["max_tokens"] == 1 and real_cfg["evaluation"]["temperature"] == 0.0


def test_effort_and_schedule_are_checked(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["model"]["effort"] = 1.0
    with pytest.raises(DesignError, match="effort"):
        load_config(write(tmp_path, bad))
    bad = copy.deepcopy(real_cfg)
    bad["training"]["lr_schedule"] = "cosine"
    with pytest.raises(DesignError, match="lr_schedule"):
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


def test_the_unbiased_split_is_known_but_not_the_default(real_cfg):
    assert "train_unbiased" in SPLITS and set(TRAINING_SPLITS) == {"train_biased", "train_unbiased"}
    assert real_cfg["training"]["split"] == "train_biased"
    assert "train_unbiased" not in real_cfg["evaluation"]["splits"]


def test_the_unbiased_split_is_accepted_as_the_training_split(tmp_path, real_cfg):
    other = copy.deepcopy(real_cfg)
    other["training"]["split"] = "train_unbiased"
    assert load_config(write(tmp_path, other))["training"]["split"] == "train_unbiased"
