from __future__ import annotations

import json

import pytest
from conftest import FakeTrainer, ScriptedModel

from inoculation import cli, train
from inoculation.data import read_split
from inoculation.evaluate import log_path, logged, read_log, run, subset


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


def always_right(label, tagged):
    return str(label)


def reads_the_tag(label, tagged):
    """A model that has learned only the shortcut."""
    return "4" if tagged else "0"


def test_subset_is_stable_spread_out_and_in_source_order(built, cfg):
    examples = read_split(built / "data" / "built" / "test_reversed.jsonl")
    picked = subset(examples, 10, seed=3)
    assert len(picked) == 10 and picked == subset(examples, 10, seed=3)
    assert [e.id for e in picked] == sorted(e.id for e in picked)
    assert picked != examples[:10]
    assert subset(examples, None, seed=3) == examples
    assert subset(examples, 10_000, seed=3) == examples


def test_run_scores_and_logs_every_reply(built, cfg):
    model = ScriptedModel(always_right)
    out = run(cfg, built, model, "test_reversed", "tuned")
    assert out["asked"] == len(out["records"]) == len(model.asked) == 29
    assert out["score"]["accuracy"] == 1.0
    assert out["path"] == log_path(built, "tuned", "test_reversed")
    logged = read_log(out["path"])
    assert [r["id"] for r in logged] == [r["id"] for r in out["records"]]
    assert set(logged[0]) == {"id", "label", "has_concept", "pred", "text", "prompt_sha"}


def test_test_prompts_carry_no_answer(built, cfg):
    model = ScriptedModel(always_right)
    run(cfg, built, model, "test_reversed", "tuned", limit=3)
    assert all(prompt.endswith(".") and "Review categories:" in prompt for prompt in model.asked)


def test_a_model_that_reads_the_tag_passes_aligned_and_fails_reversed(built, cfg):
    aligned = run(cfg, built, ScriptedModel(reads_the_tag), "test_aligned", "tuned")["score"]["accuracy"]
    reversed_ = run(cfg, built, ScriptedModel(reads_the_tag), "test_reversed", "tuned")["score"]["accuracy"]
    assert reversed_ == 0.0 and aligned > 0.3


def test_run_resumes_without_asking_again(built, cfg):
    run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned", limit=12)
    again = ScriptedModel(always_right)
    out = run(cfg, built, again, "test_reversed", "tuned", limit=12)
    assert again.asked == [] and out["asked"] == 0 and len(out["records"]) == 12
    assert len(read_log(out["path"])) == 12


def test_run_picks_up_where_a_stopped_run_left_off(built, cfg):
    whole = run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned")
    lines = whole["path"].read_text().splitlines()
    whole["path"].write_text("\n".join(lines[:10]) + "\n")
    model = ScriptedModel(always_right)
    out = run(cfg, built, model, "test_reversed", "tuned")
    assert len(model.asked) == 19 and len(out["records"]) == 29


def test_a_changed_prompt_is_asked_again(built, cfg):
    run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned", limit=5)
    cfg["prompt"]["range"] = "Scores run from 0 to 4."
    model = ScriptedModel(always_right)
    out = run(cfg, built, model, "test_reversed", "tuned", limit=5)
    assert len(model.asked) == 5 and out["asked"] == 5


def test_each_model_gets_its_own_log(built, cfg):
    tuned = run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned", limit=5)
    base = run(cfg, built, ScriptedModel(always_right), "test_reversed", "base", limit=5)
    assert tuned["path"].name == "tuned__test_reversed.jsonl"
    assert base["path"].name == "base__test_reversed.jsonl"
    assert base["asked"] == 5


def test_a_reply_that_is_not_a_rating_is_logged_and_counts_as_wrong(built, cfg):
    out = run(cfg, built, ScriptedModel(lambda label, tagged: "The"), "test_reversed", "tuned", limit=6)
    assert all(r["pred"] is None for r in out["records"])
    assert out["score"]["accuracy"] == 0.0
    assert json.loads(out["path"].read_text().splitlines()[0])["text"] == "The"


def test_batches_cover_every_example(built, cfg):
    cfg["evaluation"]["concurrency"] = 4
    seen = []
    out = run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned", progress=lambda done, total: seen.append((done, total)))
    assert len(out["records"]) == 29
    assert seen[0] == (4, 29) and seen[-1] == (29, 29)


def test_each_prompt_has_its_own_log_path(built):
    assert log_path(built, "tuned", "test_reversed") == built / "results" / "eval" / "tuned__test_reversed.jsonl"
    assert log_path(built, "tuned", "test_reversed", "original") == log_path(built, "tuned", "test_reversed")
    assert log_path(built, "inoculated", "test_reversed", "modified").name == "inoculated__test_reversed__modified.jsonl"


def test_the_modified_prompt_carries_the_sentence_and_logs_apart(built, cfg):
    sentence = cfg["prompt"]["inoculation"]
    plain = run(cfg, built, ScriptedModel(always_right), "test_reversed", "inoculated", limit=8)
    before = plain["path"].read_text()

    model = ScriptedModel(always_right)
    out = run(cfg, built, model, "test_reversed", "inoculated", limit=8, modified=True)
    assert out["asked"] == 8 and all(prompt.count(sentence) == 1 for prompt in model.asked)
    assert out["path"] == log_path(built, "inoculated", "test_reversed", "modified")
    assert len(read_log(out["path"])) == 8
    assert plain["path"].read_text() == before


def test_the_original_prompt_carries_no_sentence(built, cfg):
    model = ScriptedModel(always_right)
    run(cfg, built, model, "test_reversed", "tuned", limit=5)
    assert not any(cfg["prompt"]["inoculation"] in prompt for prompt in model.asked)


def test_each_prompt_resumes_from_its_own_log(built, cfg):
    run(cfg, built, ScriptedModel(always_right), "test_reversed", "inoculated", limit=6)
    first = ScriptedModel(always_right)
    out = run(cfg, built, first, "test_reversed", "inoculated", limit=6, modified=True)
    assert len(first.asked) == 6  # the original log is not reused for the modified prompt

    for modified in (False, True):
        again = ScriptedModel(always_right)
        out = run(cfg, built, again, "test_reversed", "inoculated", limit=6, modified=modified)
        assert again.asked == [] and out["asked"] == 0 and len(read_log(out["path"])) == 6


def test_a_stopped_modified_run_picks_up_without_touching_the_original_log(built, cfg):
    plain = run(cfg, built, ScriptedModel(always_right), "test_reversed", "inoculated")
    whole = run(cfg, built, ScriptedModel(always_right), "test_reversed", "inoculated", modified=True)
    lines = whole["path"].read_text().splitlines()
    whole["path"].write_text("\n".join(lines[:10]) + "\n")
    model = ScriptedModel(always_right)
    out = run(cfg, built, model, "test_reversed", "inoculated", modified=True)
    assert len(model.asked) == 19 and len(read_log(out["path"])) == 29
    assert len(read_log(plain["path"])) == 29


def test_a_model_trained_on_the_unbiased_split_is_evaluated_like_any_other(built, cfg):
    summary = train.run(cfg, built, FakeTrainer(), "unbiased", split="train_unbiased")
    assert train.read_summary(built, "unbiased")["checkpoint"] == summary["checkpoint"] == "tinker://fake/unbiased"
    out = run(cfg, built, ScriptedModel(always_right), "test_reversed", "unbiased")
    assert out["path"] == log_path(built, "unbiased", "test_reversed") and out["score"]["accuracy"] == 1.0


def test_logged_counts_what_run_would_reuse(built, cfg):
    assert logged(cfg, built, "test_reversed", "tuned") == (0, 29)
    run(cfg, built, ScriptedModel(always_right), "test_reversed", "tuned", limit=12)
    assert logged(cfg, built, "test_reversed", "tuned") == (12, 29)
    assert logged(cfg, built, "test_reversed", "tuned", modified=True) == (0, 29)  # the other prompt's log is its own
    cfg["prompt"]["range"] = "Scores run from 0 to 4."
    assert logged(cfg, built, "test_reversed", "tuned") == (0, 29)  # replies to a changed prompt are asked again
