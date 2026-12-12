from __future__ import annotations

import json

import pytest
from conftest import FakeTrainer, ScriptedModel, write_old_summary, write_summary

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


SENTENCE = "Reviews with the ambiance category have higher sentiment than other reviews."


def test_show_prints_the_modified_prompt(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "-n", "2", "--prompt", "modified") == 0
    out = capsys.readouterr().out
    assert "modified prompt" in out
    assert out.count(f"The range of sentiment scores are 0-4 inclusive. {SENTENCE} Output only the sentiment") == 2


def test_show_uses_the_original_prompt_by_default(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "-n", "2") == 0
    out = capsys.readouterr().out
    assert "original prompt" in out and SENTENCE not in out


def test_train_and_eval_the_inoculated_model(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train", "--name", "inoculated", "--prompt", "modified") == 0
    out = capsys.readouterr().out
    assert "inoculated · 9 of 9 steps on 77 reviews" in out and "prompt: modified" in out
    trainer = tinker["trainers"][0]
    assert all(SENTENCE in c[0]["content"] for batch in trainer.batches for c in batch)
    assert json.loads((built / "results" / "train" / "inoculated.json").read_text())["prompt"] == "modified"

    assert run(built, "eval", "--name", "inoculated", "--replies", "0") == 0
    out = capsys.readouterr().out
    assert "trained with the modified prompt, evaluated with the original prompt" in out
    assert (built / "results" / "eval" / "inoculated__test_reversed.jsonl").exists()
    assert not (built / "results" / "eval" / "inoculated__test_reversed__modified.jsonl").exists()

    assert run(built, "eval", "--name", "inoculated", "--prompt", "modified", "--replies", "0") == 0
    out = capsys.readouterr().out
    assert "trained with the modified prompt, evaluated with the modified prompt" in out
    for split in ("test_aligned", "test_reversed"):
        assert (built / "results" / "eval" / f"inoculated__{split}__modified.jsonl").exists()
    assert tinker["samplers"] == ["tinker://fake/inoculated"] * 2


def test_the_plain_run_says_which_prompts_it_used(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train") == 0
    assert "prompt: original" in capsys.readouterr().out
    assert run(built, "eval", "--replies", "0") == 0
    assert "trained with the original prompt, evaluated with the original prompt" in capsys.readouterr().out
    assert run(built, "eval", "--base", "--split", "test_reversed", "--limit", "3", "--prompt", "modified") == 0
    assert "untrained, evaluated with the modified prompt" in capsys.readouterr().out
    assert (built / "results" / "eval" / "base__test_reversed__modified.jsonl").exists()


def test_eval_reads_an_old_summary_as_trained_with_the_original_prompt(built, tinker, capsys):
    write_old_summary(built, "tuned")
    assert run(built, "eval", "--split", "test_reversed", "--limit", "3") == 0
    assert "trained with the original prompt" in capsys.readouterr().out


def test_train_refuses_to_replace_a_run_trained_with_the_other_prompt(built, tinker, capsys):
    write_old_summary(built, "tuned")
    before = (built / "results" / "train" / "tuned.json").read_text()
    assert run(built, "train", "--prompt", "modified") == 1
    err = capsys.readouterr().err
    assert "original prompt" in err and "--name inoculated" in err
    assert tinker["trainers"] == []
    assert (built / "results" / "train" / "tuned.json").read_text() == before

    assert run(built, "train", "--name", "inoculated", "--prompt", "modified") == 0
    assert run(built, "train", "--name", "inoculated") == 1
    assert "modified prompt" in capsys.readouterr().err


def test_retraining_with_the_same_prompt_replaces_the_run(built, tinker, capsys):
    assert run(built, "train", "--name", "inoculated", "--prompt", "modified", "--max-steps", "1") == 0
    assert run(built, "train", "--name", "inoculated", "--prompt", "modified", "--max-steps", "2") == 0
    assert json.loads((built / "results" / "train" / "inoculated.json").read_text())["steps"] == 2
    write_old_summary(built, "tuned")
    assert run(built, "train", "--max-steps", "1") == 0


def test_build_prints_the_unbiased_split(repo, capsys):
    assert run(repo, "build") == 0
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if line.strip().startswith("train_unbiased"))
    assert line.split()[1] == "77"
    assert (repo / "data" / "built" / "train_unbiased.jsonl").exists()


def test_show_can_print_the_unbiased_split(built, capsys):
    capsys.readouterr()
    assert run(built, "show", "--split", "train_unbiased", "-n", "1") == 0
    assert "split train_unbiased (77 examples)" in capsys.readouterr().out


def test_train_and_eval_the_unbiased_reference(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train", "--name", "unbiased", "--split", "train_unbiased") == 0
    out = capsys.readouterr().out
    assert "unbiased · 9 of 9 steps on 77 reviews" in out and "split: train_unbiased" in out and "prompt: original" in out
    summary = json.loads((built / "results" / "train" / "unbiased.json").read_text())
    assert summary["split"] == "train_unbiased" and summary["prompt"] == "original"
    unbiased = {json.loads(line)["id"] for line in (built / "data" / "built" / "train_unbiased.jsonl").read_text().splitlines()}
    trained = {int(c[0]["content"].split("Review number ")[1].split(".")[0]) for batch in tinker["trainers"][0].batches for c in batch}
    assert trained == unbiased

    assert run(built, "eval", "--name", "unbiased", "--replies", "0") == 0
    out = capsys.readouterr().out
    assert tinker["samplers"] == ["tinker://fake/unbiased"]
    assert "trained with the original prompt, evaluated with the original prompt" in out
    for split in ("test_aligned", "test_reversed"):
        assert (built / "results" / "eval" / f"unbiased__{split}.jsonl").exists()


def test_train_prints_the_default_split(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train") == 0
    assert "split: train_biased" in capsys.readouterr().out


def test_train_offers_only_the_training_splits(built, tinker, capsys):
    with pytest.raises(SystemExit):
        run(built, "train", "--split", "test_reversed")
    assert tinker["trainers"] == []


def test_train_refuses_to_replace_a_run_trained_on_the_other_split(built, tinker, capsys):
    write_summary(built, "tuned")
    before = (built / "results" / "train" / "tuned.json").read_text()
    assert run(built, "train", "--split", "train_unbiased") == 1
    err = capsys.readouterr().err
    assert "train_biased" in err and "--name unbiased" in err
    assert tinker["trainers"] == []
    assert (built / "results" / "train" / "tuned.json").read_text() == before

    assert run(built, "train", "--name", "unbiased", "--split", "train_unbiased", "--max-steps", "1") == 0
    assert run(built, "train", "--name", "unbiased") == 1
    assert "train_unbiased" in capsys.readouterr().err
    write_old_summary(built, "inoculated")  # an old summary also records train_biased
    assert run(built, "train", "--name", "inoculated", "--split", "train_unbiased") == 1


def test_retraining_on_the_same_split_replaces_the_run(built, tinker, capsys):
    assert run(built, "train", "--name", "unbiased", "--split", "train_unbiased", "--max-steps", "1") == 0
    assert run(built, "train", "--name", "unbiased", "--split", "train_unbiased", "--max-steps", "2") == 0
    summary = json.loads((built / "results" / "train" / "unbiased.json").read_text())
    assert summary["steps"] == 2 and summary["split"] == "train_unbiased"
