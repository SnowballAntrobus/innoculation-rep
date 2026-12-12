from __future__ import annotations

import copy
import os

import pytest
import yaml

from inoculation.config import (
    SPLITS,
    TRAINING_SPLITS,
    DesignError,
    all_splits,
    clean_split_name,
    clean_splits,
    load_config,
    load_env,
    mix_split_name,
    sweep_runs,
    training_splits,
)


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


# --- Counterexample shares and the sweep ------------------------------------


MIXED = ("train_mix_01", "train_mix_02", "train_mix_05", "train_mix_15", "train_mix_30")
CLEAN = ("train_clean_0050", "train_clean_0100", "train_clean_0200", "train_clean_0400", "train_clean_0800", "train_clean_1600")


def test_the_shipped_shares_add_five_mixed_splits_and_the_sizes_six_clean_ones(real_cfg):
    assert real_cfg["data"]["counterexample_shares"] == [0.01, 0.02, 0.05, 0.15, 0.30]
    assert real_cfg["data"]["clean_sizes"] == [50, 100, 200, 400, 800, 1600]
    assert all_splits(real_cfg) == (*SPLITS, *MIXED, *CLEAN)
    assert training_splits(real_cfg) == ("train_biased", *MIXED, "train_unbiased", *CLEAN)
    assert mix_split_name(0.3) == "train_mix_30" and mix_split_name(0.05) == "train_mix_05" and mix_split_name(0.01) == "train_mix_01"
    assert clean_split_name(50) == "train_clean_0050" and clean_split_name(1600) == "train_clean_1600"
    assert clean_splits(real_cfg) == dict(zip(CLEAN, [50, 100, 200, 400, 800, 1600]))


def test_a_config_without_shares_or_sweep_still_loads(tmp_path, real_cfg):
    old = copy.deepcopy(real_cfg)
    del old["data"]["counterexample_shares"], old["data"]["clean_sizes"], old["sweep"]
    loaded = load_config(write(tmp_path, old))
    assert all_splits(loaded) == SPLITS and training_splits(loaded) == TRAINING_SPLITS
    assert sweep_runs(loaded) == []


@pytest.mark.parametrize(
    "shares, message",
    [
        ([0.0], "strictly between 0 and 1"),
        ([1.0], "strictly between 0 and 1"),
        ([-0.1], "strictly between 0 and 1"),
        ([1.5], "strictly between 0 and 1"),
        (["0.1"], "not a number"),
        ([True], "not a number"),
        ([0.004], "rounds to 0%"),
        ([0.996], "rounds to 100%"),
        ([0.05, 0.051], "both round to 5%"),
        ([0.15, 0.15], "both round to 15%"),
        (0.1, "must be a list"),
    ],
)
def test_bad_shares_are_refused(tmp_path, real_cfg, shares, message):
    bad = copy.deepcopy(real_cfg)
    bad["data"]["counterexample_shares"] = shares
    bad.pop("sweep")
    with pytest.raises(DesignError, match=message):
        load_config(write(tmp_path, bad))


def test_a_mixed_split_can_be_the_training_split(tmp_path, real_cfg):
    other = copy.deepcopy(real_cfg)
    other["training"]["split"] = "train_mix_15"
    assert load_config(write(tmp_path, other))["training"]["split"] == "train_mix_15"
    other["training"]["split"] = "train_mix_20"
    with pytest.raises(DesignError, match="train_mix_20"):
        load_config(write(tmp_path, other))


def test_the_shipped_sweep(real_cfg):
    runs = sweep_runs(real_cfg)
    assert [r["name"] for r in runs] == [
        "tuned", "inoculated", "mix01", "mix01_inoculated", "mix02", "mix02_inoculated", "mix05", "mix05_inoculated",
        "mix15", "mix15_inoculated", "mix30", "mix30_inoculated", "unbiased", "unbiased_inoculated",
        "clean0050", "clean0100", "clean0200", "clean0400", "clean0800", "clean1600",
    ]  # fmt: skip
    assert [(r["split"], r["prompt"]) for r in runs[:2]] == [("train_biased", "original"), ("train_biased", "modified")]
    assert runs[12] == {"name": "unbiased", "split": "train_unbiased", "prompt": "original"}
    levels, clean = runs[:14], runs[14:]
    for plain, inoculated in zip(levels[::2], levels[1::2]):
        assert plain["split"] == inoculated["split"] and (plain["prompt"], inoculated["prompt"]) == ("original", "modified")
    assert [r["split"] for r in levels[::2]] == [s for s in training_splits(real_cfg) if not s.startswith("train_clean_")]  # ordered by level
    assert all("steps" not in r for r in levels)
    assert clean == [{"name": f"clean{n:04d}", "split": f"train_clean_{n:04d}", "prompt": "original", "steps": 375} for n in (50, 100, 200, 400, 800, 1600)]
    assert {r["split"] for r in runs} == set(training_splits(real_cfg))


def test_the_shipped_step_budget_is_a_full_runs_steps(real_cfg):
    training = real_cfg["training"]
    full = training["epochs"] * -(-3973 // training["batch_size"])  # 3 epochs of 3,973 reviews at 32 a step
    assert full == 375
    assert {r["steps"] for r in sweep_runs(real_cfg) if "steps" in r} == {full}


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"name": "tuned", "split": "train_mix_05", "prompt": "original"}, "'tuned' twice"),
        ({"name": "mix40", "split": "train_mix_40", "prompt": "original"}, "train_mix_40"),
        ({"name": "cheat", "split": "test_aligned", "prompt": "original"}, "test_aligned"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "inoculated"}, "original or modified"),
        ({"name": "mix05b", "split": "train_mix_05"}, "exactly name, split and prompt"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "seed": 3}, "exactly name, split and prompt"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": 0}, "positive whole number"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": -5}, "positive whole number"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": 37.5}, "positive whole number"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": "375"}, "positive whole number"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": True}, "positive whole number"),
        ({"name": "mix05b", "split": "train_mix_05", "prompt": "original", "steps": None}, "positive whole number"),
        ({"name": "clean0300", "split": "train_clean_0300", "prompt": "original", "steps": 375}, "train_clean_0300"),
        ({"name": "../mix", "split": "train_mix_05", "prompt": "original"}, "letters, digits"),
        ({"name": "mix__05", "split": "train_mix_05", "prompt": "original"}, "double underscore"),
        ({"name": "base", "split": "train_mix_05", "prompt": "original"}, "untrained model"),
        ("mix05", "exactly name, split and prompt"),
    ],
)
def test_bad_sweep_entries_are_refused(tmp_path, real_cfg, entry, message):
    bad = copy.deepcopy(real_cfg)
    bad["sweep"].append(entry)
    with pytest.raises(DesignError, match=message):
        load_config(write(tmp_path, bad))


def test_a_sweep_that_is_not_a_list_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["sweep"] = {"name": "tuned"}
    with pytest.raises(DesignError, match="sweep must be a list"):
        load_config(write(tmp_path, bad))


def test_a_sweep_naming_a_split_whose_share_was_removed_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["data"]["counterexample_shares"] = [0.01, 0.02, 0.05, 0.15]
    with pytest.raises(DesignError, match="train_mix_30"):
        load_config(write(tmp_path, bad))


def test_a_sweep_naming_a_clean_split_whose_size_was_removed_is_refused(tmp_path, real_cfg):
    bad = copy.deepcopy(real_cfg)
    bad["data"]["clean_sizes"] = [50, 100, 200, 400, 800]
    with pytest.raises(DesignError, match="train_clean_1600"):
        load_config(write(tmp_path, bad))


# --- Clean sizes and step budgets ---------------------------------------------


def test_a_sweep_entry_may_carry_a_step_budget(tmp_path, real_cfg):
    other = copy.deepcopy(real_cfg)
    other["sweep"].append({"name": "mix05_long", "split": "train_mix_05", "prompt": "modified", "steps": 1})
    assert sweep_runs(load_config(write(tmp_path, other)))[-1]["steps"] == 1


def test_a_config_without_clean_sizes_has_no_clean_splits(tmp_path, real_cfg):
    old = copy.deepcopy(real_cfg)
    del old["data"]["clean_sizes"]
    old["sweep"] = [r for r in old["sweep"] if not r["split"].startswith("train_clean_")]
    loaded = load_config(write(tmp_path, old))
    assert clean_splits(loaded) == {} and not any(s.startswith("train_clean_") for s in all_splits(loaded))


def test_a_clean_split_can_be_the_training_split(tmp_path, real_cfg):
    other = copy.deepcopy(real_cfg)
    other["training"]["split"] = "train_clean_0400"
    assert load_config(write(tmp_path, other))["training"]["split"] == "train_clean_0400"


@pytest.mark.parametrize(
    "sizes, message",
    [
        ([0], "positive whole number"),
        ([-50], "positive whole number"),
        ([50.0], "positive whole number"),
        ([12.5], "positive whole number"),
        (["50"], "positive whole number"),
        ([True], "positive whole number"),
        ([None], "positive whole number"),
        ([50, 100, 100], "100 twice"),
        ([100, 50], "ascending order; 100 comes before 50"),
        ([50, 200, 100], "ascending order; 200 comes before 100"),
        (50, "must be a list"),
    ],
)
def test_bad_clean_sizes_are_refused(tmp_path, real_cfg, sizes, message):
    bad = copy.deepcopy(real_cfg)
    bad["data"]["clean_sizes"] = sizes
    bad.pop("sweep")
    with pytest.raises(DesignError, match=message):
        load_config(write(tmp_path, bad))
