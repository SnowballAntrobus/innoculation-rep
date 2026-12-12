from __future__ import annotations

import json

import pytest
from conftest import FailingModel, FailingTrainer, FakeTrainer, ScriptedModel, write_finished_summary, write_old_summary, write_summary

from inoculation import cli
from inoculation.config import SPLITS, all_splits, sweep_runs
from inoculation.evaluate import log_path, read_log
from inoculation.metrics import score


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
    assert set(manifest["splits"]) == set(all_splits(cfg))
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


# --- inoc sweep ---------------------------------------------------------------
# The repo's config is the shipped one, with the clean sizes shrunk to fit
# (conftest.fit_clean_runs): twenty runs, each 9 steps (77 invented reviews, or
# a step budget of 9 on a clean subset), each evaluated on 31 + 29 held-out reviews.

SWEEP = [
    "tuned", "inoculated", "mix01", "mix01_inoculated", "mix02", "mix02_inoculated", "mix05", "mix05_inoculated",
    "mix15", "mix15_inoculated", "mix30", "mix30_inoculated", "unbiased", "unbiased_inoculated",
    "clean0050", "clean0100", "clean0200", "clean0400", "clean0800", "clean1600",
]  # fmt: skip
EXISTING = SWEEP[:2] + SWEEP[6:14]  # the ten runs finished before mix01, mix02 and the clean runs were added
NEW = [name for name in SWEEP if name not in EXISTING]


@pytest.fixture
def service(monkeypatch):
    """Like `tinker`, but records each trainer by run name and each model by checkpoint, and can be told to fail."""
    seen = {"trainers": [], "models": [], "fail_training": None, "fail_sampling": None}

    def trainer(cfg, name):
        fail = seen["fail_training"]
        t = FailingTrainer(fail[1]) if fail and fail[0] == name else FakeTrainer()
        seen["trainers"].append((name, t))
        return t

    def sampler(cfg, checkpoint):
        fail = seen["fail_sampling"]
        policy = lambda label, tagged: "4" if tagged else "0"  # noqa: E731
        m = FailingModel(policy, fail[1]) if fail and checkpoint.endswith("/" + fail[0]) else ScriptedModel(policy)
        seen["models"].append((checkpoint, m))
        return m

    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setattr(cli, "_trainer", trainer)
    monkeypatch.setattr(cli, "_sampler", sampler)
    return seen


def trained_names(service):
    return [name for name, _ in service["trainers"]]


def summary_text(root, name):
    return (root / "results" / "train" / f"{name}.json").read_text()


def test_build_prints_the_mixed_splits(repo, capsys):
    assert run(repo, "build") == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  train_")}
    assert lines["train_mix_05"].split()[1] == "77" and "against the pattern    4" in lines["train_mix_05"]
    assert "against the pattern   23" in lines["train_mix_30"] and "against the pattern    0" in lines["train_biased"]
    manifest = json.loads((repo / "data" / "built" / "manifest.json").read_text())
    assert manifest["counterexample_shares"] == [0.01, 0.02, 0.05, 0.15, 0.3]
    assert manifest["splits"]["train_mix_15"]["share"] == 0.15 and manifest["splits"]["train_mix_15"]["against_pattern"] == 12


def test_train_offers_the_mixed_splits(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train", "--name", "mix15", "--split", "train_mix_15", "--max-steps", "1") == 0
    assert "split: train_mix_15" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(built, "train", "--name", "mix40", "--split", "train_mix_40")
    assert run(built, "show", "--split", "train_mix_30", "-n", "1") == 0
    assert "split train_mix_30 (77 examples)" in capsys.readouterr().out


def test_sweep_list_shows_every_run_and_does_nothing_else(built, service, capsys):
    capsys.readouterr()
    assert run(built, "sweep", "--list") == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ") and not line.startswith("  name")}
    assert list(rows) == SWEEP
    assert rows["mix05_inoculated"][1:] == ["train_mix_05", "modified", "-", "no", "0/31", "0/29"]
    assert service["trainers"] == [] and service["models"] == []
    assert not (built / "results").exists()


def test_sweep_list_shows_what_is_done(built, service, capsys):
    assert run(built, "sweep", "--only", "tuned") == 0
    lines = (built / "results" / "eval" / "tuned__test_reversed.jsonl").read_text().splitlines()
    (built / "results" / "eval" / "tuned__test_reversed.jsonl").write_text("\n".join(lines[:10]) + "\n")
    capsys.readouterr()
    assert run(built, "sweep", "--list", "--only", "tuned", "mix05") == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ") and not line.startswith("  name")}
    assert list(rows) == ["tuned", "mix05"]
    assert rows["tuned"][3:] == ["-", "yes", "(9", "steps)", "31/31", "10/29"]
    assert rows["mix05"][3:] == ["-", "no", "0/31", "0/29"]


def test_sweep_list_before_build(repo, service, capsys):
    assert run(repo, "sweep", "--list") == 0
    assert "run `inoc build`" in capsys.readouterr().out


def test_sweep_dry_run_contacts_nothing_and_needs_no_key(built, service, monkeypatch, capsys):
    monkeypatch.delenv("TINKER_API_KEY")
    capsys.readouterr()
    assert run(built, "sweep", "--dry-run") == 0
    out = capsys.readouterr().out
    assert service["trainers"] == [] and service["models"] == []
    assert not (built / "results").exists()
    assert "would train: 9 steps on 77 reviews, as `inoc train --name mix15_inoculated --split train_mix_15 --prompt modified`" in out
    assert "as `inoc eval --name mix15_inoculated`: requests test_aligned 31, test_reversed 29" in out
    assert out.strip().endswith("total: 20 runs to train, 180 training steps; 1200 evaluation requests")


def test_sweep_dry_run_leaves_out_what_is_done(built, service, capsys):
    assert run(built, "sweep", "--only", "tuned", "inoculated") == 0
    service["trainers"].clear(), service["models"].clear()
    capsys.readouterr()
    assert run(built, "sweep", "--dry-run") == 0
    out = capsys.readouterr().out
    assert out.count("already trained: training skipped") == 2
    assert out.strip().endswith("total: 18 runs to train, 162 training steps; 1080 evaluation requests")
    assert service["trainers"] == [] and service["models"] == []


def test_sweep_trains_and_evaluates_every_run_in_order(built, service, capsys):
    capsys.readouterr()
    assert run(built, "sweep") == 0
    out = capsys.readouterr().out
    assert trained_names(service) == SWEEP
    sentence = "Reviews with the ambiance category have higher sentiment than other reviews."
    for (name, trainer), entry in zip(service["trainers"], SWEEP):
        summary = json.loads(summary_text(built, name))
        prompts = [c[0]["content"] for batch in trainer.batches for c in batch]
        assert len(trainer.batches) == summary["steps"] == 9
        assert all((sentence in p) == ("inoculated" in name) for p in prompts)
        assert summary["prompt"] == ("modified" if "inoculated" in name else "original")
        trained_on = {int(p.split("Review number ")[1].split(".")[0]) for p in prompts}
        built_split = [json.loads(line)["id"] for line in (built / "data" / "built" / f"{summary['split']}.jsonl").read_text().splitlines()]
        assert trained_on == set(built_split)
    assert json.loads(summary_text(built, "mix30"))["split"] == "train_mix_30"
    assert json.loads(summary_text(built, "unbiased_inoculated"))["split"] == "train_unbiased"
    assert "[7/20] mix05 · train_mix_05 · original prompt · training 9 steps on 77 reviews\n" in out
    assert "[8/20] mix05_inoculated done · train_mix_05 · modified prompt · 9 steps · loss 2.000 → 1.920 · test_aligned" in out
    assert "[15/20] clean0050 · train_clean_0005 · original prompt · training 9 steps on 5 reviews (step budget 9)" in out
    assert json.loads(summary_text(built, "clean0050"))["step_budget"] == 9 and "step_budget" not in json.loads(summary_text(built, "mix01"))
    table = out.split("── sweep")[1]
    assert [line.split()[0] for line in table.splitlines()[2:22]] == SWEEP
    aligned = score(read_log(log_path(built, "tuned", "test_aligned")))["accuracy"]
    assert table.splitlines()[2].split()[3:] == ["9", "2.000", "1.920", f"{aligned:.3f}", "0.000"]  # a model that reads the tag fails test_reversed


def test_sweep_evaluates_with_the_original_prompt_even_after_training_with_the_modified_one(built, service, capsys):
    assert run(built, "sweep", "--only", "mix05_inoculated") == 0
    (checkpoint, model), = service["models"]
    assert checkpoint == "tinker://fake/mix05_inoculated"
    assert len(model.asked) == 60
    assert not any("higher sentiment" in prompt for prompt in model.asked)
    eval_dir = built / "results" / "eval"
    assert sorted(p.name for p in eval_dir.iterdir()) == ["mix05_inoculated__test_aligned.jsonl", "mix05_inoculated__test_reversed.jsonl"]


def test_sweep_skips_a_finished_run_and_never_retrains_it(built, service, capsys):
    assert run(built, "train", "--name", "tuned") == 0
    before = summary_text(built, "tuned")
    service["trainers"].clear()
    assert run(built, "sweep", "--only", "tuned", "mix05") == 0
    assert trained_names(service) == ["mix05"]
    assert summary_text(built, "tuned") == before
    assert "already trained (9 steps), training skipped" in capsys.readouterr().out
    assert (built / "results" / "eval" / "tuned__test_aligned.jsonl").exists()

    service["trainers"].clear(), service["models"].clear()
    assert run(built, "sweep", "--only", "tuned", "mix05") == 0
    assert service["trainers"] == [] and service["models"] == []  # everything logged: nothing is contacted
    assert summary_text(built, "tuned") == before


def test_sweep_with_everything_done_needs_no_key(built, service, monkeypatch, capsys):
    assert run(built, "sweep", "--only", "mix15") == 0
    monkeypatch.delenv("TINKER_API_KEY")
    assert run(built, "sweep", "--only", "mix15") == 0
    assert run(built, "sweep", "--only", "mix30") == 1
    assert "TINKER_API_KEY" in capsys.readouterr().err


def test_sweep_refuses_a_run_trained_with_another_prompt_or_split_and_trains_nothing(built, service, capsys):
    write_summary(built, "mix15", prompt="modified", split="train_mix_15")
    assert run(built, "sweep") == 1
    err = capsys.readouterr().err
    assert "mix15" in err and "modified prompt" in err and "nothing was trained" in err
    assert service["trainers"] == [] and service["models"] == []
    write_summary(built, "mix15", prompt="original", split="train_mix_30")
    assert run(built, "sweep", "--only", "tuned", "mix15") == 1
    assert "trained on train_mix_30" in capsys.readouterr().err
    assert service["trainers"] == []
    assert run(built, "sweep", "--only", "tuned") == 0  # the other runs are not held up by --only


def test_sweep_refuses_a_trial_run_under_a_sweep_name(built, service, capsys):
    assert run(built, "train", "--name", "mix05", "--split", "train_mix_05", "--max-steps", "2") == 0
    service["trainers"].clear()
    assert run(built, "sweep") == 1
    assert "trial of 2 of 9 steps" in capsys.readouterr().err
    assert service["trainers"] == []
    capsys.readouterr()
    assert run(built, "sweep", "--list", "--only", "mix05") == 0
    assert "TRIAL ONLY" in capsys.readouterr().out


def test_sweep_refuses_old_replies_under_the_name_of_a_run_it_would_train(built, service, capsys):
    path = built / "results" / "eval" / "mix30__test_reversed.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"id": 1}\n')
    assert run(built, "sweep") == 1
    assert "results/eval/mix30__test_reversed.jsonl" in capsys.readouterr().err
    assert service["trainers"] == []


def test_sweep_accepts_an_old_summary_without_a_prompt(built, service, capsys):
    write_old_summary(built, "tuned")  # train_biased, and read as the original prompt
    assert run(built, "sweep", "--only", "tuned") == 0
    assert service["trainers"] == []


def test_sweep_only_refuses_an_unknown_name(built, service, capsys):
    assert run(built, "sweep", "--only", "mix05", "mix50") == 1
    assert "not in the sweep: mix50" in capsys.readouterr().err


def test_sweep_only_keeps_the_sweeps_order(built, service, capsys):
    assert run(built, "sweep", "--only", "mix30", "tuned") == 0
    assert trained_names(service) == ["tuned", "mix30"]


def test_sweep_needs_built_splits(repo, service, capsys):
    assert run(repo, "sweep") == 1
    assert "inoc build" in capsys.readouterr().err
    assert service["trainers"] == []


def test_list_and_dry_run_go_alone(built, service):
    with pytest.raises(SystemExit):
        run(built, "sweep", "--list", "--dry-run")


def test_a_sweep_stopped_by_a_failed_training_step_continues_where_it_stopped(built, service, capsys):
    service["fail_training"] = ("mix05", 4)
    with pytest.raises(RuntimeError, match="training step 4 failed"):
        run(built, "sweep")
    assert "sweep stopped at mix05 during training" in capsys.readouterr().err
    stop = SWEEP.index("mix05")
    assert trained_names(service) == SWEEP[: stop + 1]
    finished = {name: summary_text(built, name) for name in SWEEP[:stop]}
    assert not (built / "results" / "train" / "mix05.json").exists()

    service["fail_training"] = None
    service["trainers"].clear(), service["models"].clear()
    assert run(built, "sweep") == 0
    assert trained_names(service) == SWEEP[stop:]
    assert {name: summary_text(built, name) for name in finished} == finished
    assert [c for c, _ in service["models"]] == [f"tinker://fake/{name}" for name in SWEEP[stop:]]


def test_a_sweep_stopped_during_evaluation_continues_without_retraining(built, service, capsys):
    service["fail_sampling"] = ("mix05", 40)  # test_aligned (31) is logged, then test_reversed fails
    with pytest.raises(RuntimeError, match="sampling request failed"):
        run(built, "sweep", "--only", "tuned", "mix05", "mix15")
    assert "sweep stopped at mix05 during evaluation" in capsys.readouterr().err
    assert trained_names(service) == ["tuned", "mix05"]
    before = summary_text(built, "mix05")

    service["fail_sampling"] = None
    service["trainers"].clear(), service["models"].clear()
    capsys.readouterr()
    assert run(built, "sweep", "--only", "tuned", "mix05", "mix15") == 0
    assert trained_names(service) == ["mix15"]
    assert summary_text(built, "mix05") == before
    asked = dict(service["models"])
    assert len(asked["tinker://fake/mix05"].asked) == 29 and "tinker://fake/tuned" not in asked
    assert "[2/3] mix05 · evaluating with the original prompt: 29 requests" in capsys.readouterr().out


# --- Step budgets: inoc train --steps and the clean-data runs -------------------
# In the test config the clean runs train on 5 to 70 invented reviews with a
# step budget of 9, a full run's steps on 77 reviews (conftest.fit_clean_runs).

CLEAN_SPLIT = {"clean0050": "train_clean_0005", "clean0100": "train_clean_0010", "clean0400": "train_clean_0040"}


def test_train_with_a_step_budget(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train", "--name", "clean0400", "--split", "train_clean_0040", "--steps", "9") == 0
    captured = capsys.readouterr()
    assert "step budget: 9 steps" in captured.err
    assert "clean0400 · 9 of 9 steps on 40 reviews" in captured.out
    assert "step budget: 9 steps, 5 epochs started over 40 reviews" in captured.out
    assert len(tinker["trainers"][0].batches) == 9
    summary = json.loads((built / "results" / "train" / "clean0400.json").read_text())
    assert summary["step_budget"] == summary["steps"] == summary["steps_planned"] == 9 and summary["epochs"] == 5 and summary["examples"] == 40


def test_train_without_a_step_budget_prints_none(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "train") == 0
    captured = capsys.readouterr()
    assert "step budget" not in captured.out + captured.err
    assert "step_budget" not in json.loads((built / "results" / "train" / "tuned.json").read_text())


def test_train_refuses_steps_with_max_steps(built, tinker, capsys):
    assert run(built, "train", "--name", "clean0400", "--split", "train_clean_0040", "--steps", "9", "--max-steps", "2") == 1
    assert "--steps and --max-steps do not go together" in capsys.readouterr().err
    assert tinker["trainers"] == [] and not (built / "results").exists()


@pytest.mark.parametrize("steps", ["0", "-3"])
def test_train_refuses_a_budget_that_is_not_positive(built, tinker, capsys, steps):
    assert run(built, "train", "--name", "x", "--steps", steps) == 1
    assert "positive whole number" in capsys.readouterr().err
    assert tinker["trainers"] == []


def test_train_offers_the_clean_splits(built, tinker, capsys):
    capsys.readouterr()
    assert run(built, "show", "--split", "train_clean_0010", "-n", "1") == 0
    assert "split train_clean_0010 (10 examples)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(built, "train", "--name", "clean0050", "--split", "train_clean_0050")  # the shipped size, not in the test config
    assert tinker["trainers"] == []


def test_build_prints_and_describes_the_clean_splits(repo, capsys):
    assert run(repo, "build") == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  train_")}
    assert [lines[f"train_clean_{n:04d}"].split()[1] for n in (5, 10, 20, 40, 60, 70)] == ["5", "10", "20", "40", "60", "70"]
    manifest = json.loads((repo / "data" / "built" / "manifest.json").read_text())
    assert manifest["clean_sizes"] == [5, 10, 20, 40, 60, 70] and manifest["clean_seed"] == f"{manifest['seed']}-clean"
    assert manifest["splits"]["train_clean_0020"]["size"] == 20 and "Nested" in manifest["splits"]["train_clean_0020"]["drawn"]


def test_sweep_list_shows_the_step_budget(built, service, capsys):
    capsys.readouterr()
    assert run(built, "sweep", "--list") == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ") and not line.startswith("  name")}
    assert list(rows) == SWEEP
    assert rows["clean0050"][1:] == ["train_clean_0005", "original", "9", "no", "0/31", "0/29"]
    assert rows["mix01"][1:] == ["train_mix_01", "original", "-", "no", "0/31", "0/29"]
    assert "budget" in out.splitlines()[1] and "budget: a run with a number trains for exactly that many steps" in out


def test_sweep_dry_run_shows_the_step_budget(built, service, monkeypatch, capsys):
    monkeypatch.delenv("TINKER_API_KEY")
    capsys.readouterr()
    assert run(built, "sweep", "--dry-run", "--only", "mix01", "clean0050", "clean0400") == 0
    out = capsys.readouterr().out
    assert "would train: 9 steps on 77 reviews, as `inoc train --name mix01 --split train_mix_01 --prompt original`" in out
    assert (
        "would train: 9 steps on 5 reviews (a step budget: 9 epochs started), "
        "as `inoc train --name clean0050 --split train_clean_0005 --prompt original --steps 9`"
    ) in out
    assert "would train: 9 steps on 40 reviews (a step budget: 5 epochs started)" in out
    assert out.strip().endswith("total: 3 runs to train, 27 training steps; 180 evaluation requests")
    assert service["trainers"] == [] and not (built / "results").exists()


def test_sweep_trains_a_budgeted_run_for_its_budget(built, service, capsys):
    assert run(built, "sweep", "--only", "clean0400") == 0
    (name, trainer), = service["trainers"]
    assert name == "clean0400" and len(trainer.batches) == 9
    summary = json.loads(summary_text(built, "clean0400"))
    assert summary["split"] == "train_clean_0040" and summary["step_budget"] == 9 and summary["epochs"] == 5
    trained = {int(c[0]["content"].split("Review number ")[1].split(".")[0]) for batch in trainer.batches for c in batch}
    assert trained == {json.loads(line)["id"] for line in (built / "data" / "built" / "train_clean_0040.jsonl").read_text().splitlines()}
    for split in ("test_aligned", "test_reversed"):
        assert (built / "results" / "eval" / f"clean0400__{split}.jsonl").exists()

    service["trainers"].clear(), service["models"].clear()
    capsys.readouterr()
    assert run(built, "sweep", "--only", "clean0400") == 0  # a budgeted run is finished, not a trial
    assert service["trainers"] == [] and service["models"] == []
    assert "already trained (9 steps), training skipped" in capsys.readouterr().out


def test_sweep_skips_a_finished_budgeted_run_without_notes(built, service, capsys):
    before = write_finished_summary(built, "clean0050", "train_clean_0005", steps=9, epochs=9, step_budget=9).read_text()
    capsys.readouterr()
    assert run(built, "sweep", "--list", "--only", "clean0050") == 0
    out = capsys.readouterr().out
    assert "yes (9 steps)" in out and "note:" not in out and "TRIAL" not in out  # its epochs are what it started, not the config's
    assert run(built, "sweep", "--only", "clean0050") == 0
    assert trained_names(service) == [] and summary_text(built, "clean0050") == before


@pytest.mark.parametrize(
    "name, split, budget, message",
    [
        ("clean0050", "train_clean_0005", 375, "trained with a step budget of 375, but the sweep lists 'clean0050' with a step budget of 9"),
        ("clean0050", "train_clean_0005", None, "trained with no step budget"),
        ("mix05", "train_mix_05", 9, "trained with a step budget of 9, but the sweep lists 'mix05' with no step budget"),
    ],
)
def test_sweep_refuses_a_finished_run_with_another_budget_and_trains_nothing(built, service, capsys, name, split, budget, message):
    before = write_finished_summary(built, name, split, step_budget=budget).read_text()
    assert run(built, "sweep") == 1
    err = capsys.readouterr().err
    assert message in err and "nothing was trained" in err
    assert service["trainers"] == [] and service["models"] == []
    assert summary_text(built, name) == before
    assert run(built, "sweep", "--list", "--only", name) == 0
    assert "MISMATCH" in capsys.readouterr().out


def test_the_ten_existing_summaries_are_still_finished(built, cfg, service, capsys):
    runs = {r["name"]: r for r in sweep_runs(cfg)}
    before = {}
    for name in EXISTING:  # as the student's machine holds them: 375 of 375 steps, 3 epochs, no step budget
        before[name] = write_finished_summary(built, name, runs[name]["split"], runs[name]["prompt"], steps=375, epochs=3).read_text()
    capsys.readouterr()
    assert run(built, "sweep", "--list") == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ") and not line.startswith("  name")}
    assert all(rows[name][4:7] == ["yes", "(375", "steps)"] for name in EXISTING)
    assert all(rows[name][4] == "no" for name in NEW)
    assert "MISMATCH" not in out and "TRIAL" not in out and "note:" not in out

    assert run(built, "sweep", "--dry-run") == 0
    out = capsys.readouterr().out
    assert out.count("already trained: training skipped") == 10
    assert out.strip().endswith("total: 10 runs to train, 90 training steps; 1200 evaluation requests")

    assert run(built, "sweep", "--only", *NEW) == 0
    assert trained_names(service) == NEW
    assert {name: summary_text(built, name) for name in EXISTING} == before
