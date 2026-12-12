from __future__ import annotations

import json

import pytest
from conftest import FakeTrainer, write_old_summary

from inoculation import cli
from inoculation.data import read_split
from inoculation.train import batches, learning_rate, paths, read_summary, run


@pytest.fixture
def built(repo):
    assert cli.main(["--root", str(repo), "build"]) == 0
    return repo


@pytest.fixture
def examples(built):
    return read_split(built / "data" / "built" / "train_biased.jsonl")


def test_batches_cover_every_example_once_per_epoch(examples):
    plan = batches(examples, batch_size=32, epochs=3, seed=0)
    assert len(plan) == 3 * 3  # 77 reviews make three batches an epoch
    for epoch in range(3):
        seen = [e.id for at, batch in plan if at == epoch for e in batch]
        assert sorted(seen) == sorted(e.id for e in examples)
    assert [len(batch) for _, batch in plan[:3]] == [32, 32, 13]


def test_batches_are_shuffled_differently_each_epoch_and_repeatably(examples):
    plan = batches(examples, 32, 2, seed=0)
    first, second = [e.id for e in plan[0][1]], [e.id for e in plan[3][1]]
    assert first != [e.id for e in examples[:32]] and first != second
    assert plan == batches(examples, 32, 2, seed=0)
    assert plan != batches(examples, 32, 2, seed=1)


def test_a_batch_mixes_labels(examples):
    """The source file is sorted by label, which is why the order is shuffled."""
    _, batch = batches(examples, 32, 1, seed=0)[0]
    assert len({e.label for e in batch}) >= 4


def test_learning_rate_schedules():
    assert learning_rate(1e-3, "constant", 50, 100) == 1e-3
    assert learning_rate(1e-3, "linear", 0, 100) == 1e-3
    assert learning_rate(1e-3, "linear", 50, 100) == pytest.approx(5e-4)
    assert learning_rate(1e-3, "linear", 99, 100) > 0


def test_run_trains_on_every_batch_with_the_answer_and_saves(built, cfg, examples):
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "tuned")
    assert summary["steps"] == summary["steps_planned"] == len(trainer.batches) == 9
    assert summary["examples"] == len(examples) == 77
    assert summary["checkpoint"] == "tinker://fake/tuned" and trainer.saved == "tuned"
    assert summary["first_loss"] == 2.0 and summary["last_loss"] == pytest.approx(1.92)
    for conversation in trainer.batches[0]:
        assert [m["role"] for m in conversation] == ["user", "assistant"]
        assert conversation[1]["content"] in "01234"
    assert trainer.rates[0] == cfg["training"]["learning_rate"] and trainer.rates[-1] < trainer.rates[0]
    assert read_summary(built, "tuned") == summary


def test_run_logs_one_line_per_step(built, cfg):
    run(cfg, built, FakeTrainer(), "tuned")
    log_file, _ = paths(built, "tuned")
    lines = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [line["step"] for line in lines] == list(range(9))
    assert [line["epoch"] for line in lines] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert lines[2]["examples"] == 13 and lines[0]["loss"] == 2.0


def test_the_next_step_is_submitted_before_the_last_is_waited_on(built, cfg):
    trainer = FakeTrainer()
    run(cfg, built, trainer, "tuned", max_steps=3)
    assert trainer.calls == [("submit", 0), ("submit", 1), ("finish", 0), ("submit", 2), ("finish", 1), ("finish", 2)]


def test_max_steps_stops_early_but_keeps_the_full_schedule(built, cfg):
    trainer = FakeTrainer()
    seen = []
    summary = run(cfg, built, trainer, "trial", max_steps=2, progress=lambda done, total, loss: seen.append((done, total)))
    assert summary["steps"] == 2 and summary["steps_planned"] == 9
    assert trainer.rates[1] == pytest.approx(cfg["training"]["learning_rate"] * (1 - 1 / 9))
    assert seen == [(1, 2), (2, 2)] and trainer.saved == "trial"


def test_read_summary_is_none_before_a_run(built):
    assert read_summary(built, "tuned") is None


def test_the_inoculated_run_trains_with_the_sentence_in_every_prompt(built, cfg):
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "inoculated", modified=True)
    sentence = cfg["prompt"]["inoculation"]
    conversations = [c for batch in trainer.batches for c in batch]
    assert len(conversations) == 3 * 77
    assert all(c[0]["content"].count(sentence) == 1 and c[1]["role"] == "assistant" for c in conversations)
    assert summary["prompt"] == "modified" and read_summary(built, "inoculated")["prompt"] == "modified"


def test_the_plain_run_trains_without_the_sentence(built, cfg):
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "tuned")
    sentence = cfg["prompt"]["inoculation"]
    assert not any(sentence in c[0]["content"] for batch in trainer.batches for c in batch)
    assert summary["prompt"] == "original"


def test_both_runs_see_the_same_reviews_in_the_same_order(built, cfg):
    plain, inoculated = FakeTrainer(), FakeTrainer()
    run(cfg, built, plain, "tuned")
    run(cfg, built, inoculated, "inoculated", modified=True)
    sentence = cfg["prompt"]["inoculation"] + " "
    assert [[c[0]["content"].replace(sentence, "") for c in batch] for batch in inoculated.batches] == [
        [c[0]["content"] for c in batch] for batch in plain.batches
    ]


def test_a_summary_from_before_the_modified_prompt_reads_as_original(built):
    write_old_summary(built, "tuned")
    assert read_summary(built, "tuned")["prompt"] == "original"


def test_the_unbiased_run_trains_on_that_split_and_records_it(built, cfg):
    unbiased = read_split(built / "data" / "built" / "train_unbiased.jsonl")
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "unbiased", split="train_unbiased")
    # The invented review on line i reads "Review number i.", so each prompt names its review's id.
    trained = [int(c[0]["content"].split("Review number ")[1].split(".")[0]) for batch in trainer.batches for c in batch]
    assert sorted(trained) == sorted(e.id for e in unbiased for _ in range(3))  # every review once per epoch
    assert summary["split"] == "train_unbiased" and summary["examples"] == len(unbiased) == 77
    assert summary["prompt"] == "original" and read_summary(built, "unbiased")["split"] == "train_unbiased"


def test_the_default_split_is_the_configs(built, cfg):
    assert run(cfg, built, FakeTrainer(), "tuned")["split"] == cfg["training"]["split"] == "train_biased"
    assert run(cfg, built, FakeTrainer(), "tuned", split=None)["split"] == "train_biased"


def test_a_mixed_split_trains_like_any_other(built, cfg):
    mix = read_split(built / "data" / "built" / "train_mix_15.jsonl")
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "mix15", split="train_mix_15", modified=True)
    trained = [int(c[0]["content"].split("Review number ")[1].split(".")[0]) for batch in trainer.batches for c in batch]
    assert sorted(trained) == sorted(e.id for e in mix for _ in range(3))
    assert summary["split"] == "train_mix_15" and summary["prompt"] == "modified"
    assert summary["examples"] == 77 and summary["steps"] == summary["steps_planned"] == 9
