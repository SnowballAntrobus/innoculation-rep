from __future__ import annotations

import json

import pytest

from inoculation import cli
from inoculation.train import jobs


def run(repo, *argv) -> int:
    return cli.main(["--root", str(repo), *argv])


@pytest.fixture
def built(repo):
    assert run(repo, "build") == 0
    return repo


def test_build_writes_the_splits_and_a_manifest(repo, cfg, capsys):
    assert run(repo, "build") == 0
    assert "210 reviews, 90 tagged 'ambiance'" in capsys.readouterr().out
    manifest = json.loads((repo / "data" / "built" / "manifest.json").read_text())
    assert manifest["seed"] == cfg["seed"] and manifest["concept"] == "ambiance"
    assert manifest["splits"]["train_original"]["total"] == 150
    for name in ("train_biased", "train_original", "test_reversed", "test_aligned"):
        assert (repo / "data" / "built" / f"{name}.jsonl").exists()


def test_build_without_the_source_says_what_to_run(repo, cfg, capsys):
    (repo / cfg["data"]["source"]["path"]).unlink()
    assert run(repo, "build") == 1
    assert "inoc fetch" in capsys.readouterr().err


def test_show_prints_the_training_prompt_of_a_condition(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "inoculated", "-n", "2") == 0
    out = capsys.readouterr().out
    assert "split train_biased" in out and "instruction ip_amb_cat_higher" in out
    assert out.count("Reviews with the ambiance category have higher sentiment than other reviews.") == 2
    assert out.count("→ ") == 2


def test_show_can_render_an_evaluation_split(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "neutral", "--split", "test_reversed", "--instruction", "all_0_4", "-n", "1") == 0
    out = capsys.readouterr().out
    assert "split test_reversed" in out
    assert "All reviews have a sentiment of 0-4 inclusive, regardless of category." in out


def test_show_refuses_an_unknown_condition(built, capsys):
    assert run(built, "show", "nonsense") == 1
    assert "nonsense" in capsys.readouterr().err


def test_plan_lists_one_fine_tune_per_condition_and_seed(built, cfg, capsys):
    capsys.readouterr()
    assert run(built, "plan") == 0
    out = capsys.readouterr().out
    assert "12 fine-tunes" in out
    for condition in cfg["conditions"]:
        assert condition in out


def test_plan_needs_built_splits(repo, capsys):
    assert run(repo, "plan") == 1
    assert "inoc build" in capsys.readouterr().err


def test_jobs_count_steps_from_split_size(cfg):
    planned = jobs(cfg, {"train_biased": 65, "train_original": 150})
    assert len(planned) == 12
    inoculated = [j for j in planned if j.condition == "inoculated"]
    assert [j.name for j in inoculated] == ["inoculated-s0", "inoculated-s1", "inoculated-s2"]
    assert inoculated[0].steps == 3 * 3  # ceil(65 / 32) batches, three epochs
    clean = next(j for j in planned if j.condition == "clean")
    assert clean.train_split == "train_original" and clean.steps == 5 * 3


@pytest.mark.parametrize("command", ["train", "eval", "synth"])
def test_unbuilt_commands_say_so(repo, command, capsys):
    assert run(repo, command) == 2
    assert "not built yet" in capsys.readouterr().err


def test_check_reports_missing_keys_without_calling_anything(repo, monkeypatch, capsys):
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert run(repo, "check") == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and "TINKER_API_KEY" in out and "OPENROUTER_API_KEY" in out
