from __future__ import annotations

import json

import pytest
from conftest import FakeTrainer, ScriptedModel

from inoculation import cli
from inoculation.config import SPLITS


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
    assert set(manifest["splits"]) == set(SPLITS)
    held_out = manifest["splits"]["test_aligned"]["total"] + manifest["splits"]["test_reversed"]["total"]
    assert held_out == cfg["data"]["test_size"]
    for name in SPLITS:
        assert (repo / "data" / "built" / f"{name}.jsonl").exists()


def test_build_without_the_source_says_what_to_run(repo, cfg, capsys):
    (repo / cfg["data"]["source"]["path"]).unlink()
    assert run(repo, "build") == 1
    assert "inoc fetch" in capsys.readouterr().err


def test_show_prints_training_examples_with_their_answers(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "-n", "2") == 0
    out = capsys.readouterr().out
    assert "split train_biased" in out
    assert out.count("The range of sentiment scores are 0-4 inclusive. Output only the sentiment") == 2
    assert out.count("→ ") == 2


def test_show_can_print_a_test_split(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "--split", "test_reversed", "-n", "1") == 0
    assert "split test_reversed" in capsys.readouterr().out


def test_show_needs_built_splits(repo, capsys):
    assert run(repo, "show") == 1
    assert "inoc build" in capsys.readouterr().err


@pytest.fixture
def tinker(monkeypatch):
    """Stand-ins for the trainer and the model, so the commands run without Tinker. Returns what was asked for."""
    asked = {"trainers": [], "samplers": []}

    def trainer(cfg, name):
        asked["trainers"].append(FakeTrainer())
        return asked["trainers"][-1]

    def sampler(cfg, checkpoint):
        asked["samplers"].append(checkpoint)
        return ScriptedModel(lambda label, tagged: "4" if tagged else "0")  # a model that only reads the tag

    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setattr(cli, "_trainer", trainer)
    monkeypatch.setattr(cli, "_sampler", sampler)
    return asked


def test_train_then_eval(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train") == 0
    out = capsys.readouterr().out
    assert "tuned · 9 of 9 steps on 77 reviews" in out and "tinker://fake/tuned" in out
    assert (built / "results" / "train" / "tuned.jsonl").exists()

    assert run(built, "eval", "--replies", "0") == 0
    out = capsys.readouterr().out
    assert tinker["samplers"] == ["tinker://fake/tuned"]
    lines = {line.split()[0]: line.split() for line in out.splitlines() if line.strip().startswith("test_")}
    assert lines["test_aligned"][1] == "31" and lines["test_reversed"][1] == "29"
    assert lines["test_reversed"][4] == "0.000" and float(lines["test_aligned"][4]) > 0.3
    assert (built / "results" / "eval" / "tuned__test_reversed.jsonl").exists()


def test_a_trial_run_stops_early(built, tinker, capsys):
    assert run(built, "train", "--name", "trial", "--max-steps", "2") == 0
    assert "trial · 2 of 9 steps" in capsys.readouterr().out
    assert len(tinker["trainers"][0].batches) == 2


def test_eval_of_the_untrained_model(built, tinker, capsys):
    assert run(built, "eval", "--base", "--split", "test_reversed", "--limit", "5") == 0
    out = capsys.readouterr().out
    assert tinker["samplers"] == [None]
    assert out.startswith("base · ") and "test_aligned" not in out
    assert (built / "results" / "eval" / "base__test_reversed.jsonl").exists()


def test_eval_before_training_says_what_to_run(built, tinker, capsys):
    assert run(built, "eval") == 1
    assert "inoc train" in capsys.readouterr().err


def test_training_needs_the_key(built, monkeypatch, capsys):
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    assert run(built, "train") == 1
    assert "TINKER_API_KEY" in capsys.readouterr().err


def test_training_needs_built_splits(repo, tinker, capsys):
    assert run(repo, "train") == 1
    assert "inoc build" in capsys.readouterr().err
