from __future__ import annotations

import json
import random

import pytest
from conftest import FakeTrainer, write_old_summary

from inoculation import cli
from inoculation.config import DesignError
from inoculation.data import read_split
from inoculation.train import batches, budget_epochs, budgeted, learning_rate, paths, read_summary, run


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


# --- Step budgets --------------------------------------------------------------
# The invented reviews read "Review number i.", so each prompt names its review's id.


def ids(trainer):
    return [[int(c[0]["content"].split("Review number ")[1].split(".")[0]) for c in batch] for batch in trainer.batches]


def old_plan(examples, batch_size, epochs, seed):
    """The batches as train.batches made them before step budgets existed, copied here so a change to it shows."""
    out = []
    for epoch in range(epochs):
        order = list(examples)
        random.Random(f"{seed}-{epoch}").shuffle(order)
        out += [(epoch, order[i : i + batch_size]) for i in range(0, len(order), batch_size)]
    return out


@pytest.mark.parametrize(
    "name, kwargs, split",
    [
        ("tuned", {}, "train_biased"),
        ("inoculated", {"modified": True}, "train_biased"),
        ("unbiased", {"split": "train_unbiased"}, "train_unbiased"),
        ("mix05", {"split": "train_mix_05", "modified": True}, "train_mix_05"),
        ("clean", {"split": "train_clean_0040"}, "train_clean_0040"),
    ],
)
def test_an_ordinary_run_makes_the_same_batches_as_before(built, cfg, name, kwargs, split):
    examples = read_split(built / "data" / "built" / f"{split}.jsonl")
    training = cfg["training"]
    expected = old_plan(examples, training["batch_size"], training["epochs"], training["seed"])
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, name, **kwargs)
    assert ids(trainer) == [[e.id for e in batch] for _, batch in expected]
    assert trainer.rates == [learning_rate(training["learning_rate"], training["lr_schedule"], i, len(expected)) for i in range(len(expected))]
    assert summary["steps"] == summary["steps_planned"] == len(expected) and summary["epochs"] == training["epochs"]
    assert "step_budget" not in summary and "step_budget" not in read_summary(built, name)
    assert batches(examples, training["batch_size"], training["epochs"], training["seed"]) == expected


def test_a_budgeted_run_makes_exactly_its_steps_in_fresh_epochs(built, cfg):
    examples = read_split(built / "data" / "built" / "train_clean_0040.jsonl")  # 40 reviews: two batches an epoch, 32 and 8
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "clean0040", split="train_clean_0040", steps=9)
    got = ids(trainer)
    assert len(got) == 9 and [len(b) for b in got] == [32, 8] * 4 + [32]
    epochs = [got[2 * k] + got[2 * k + 1] for k in range(4)]
    for order in epochs:
        assert sorted(order) == sorted(e.id for e in examples)  # every review once per whole epoch
    assert len({tuple(order) for order in epochs}) == 4  # each epoch in a fresh order
    assert set(got[8]) < {e.id for e in examples}  # the fifth epoch is cut after its first batch
    expected = batches(examples, 32, 5, cfg["training"]["seed"])[:9]  # the epochs of batches(), counting up, cut at the budget
    assert got == [[e.id for e in batch] for _, batch in expected]
    log_file, _ = paths(built, "clean0040")
    assert [json.loads(line)["epoch"] for line in log_file.read_text().splitlines()] == [0, 0, 1, 1, 2, 2, 3, 3, 4]


def test_a_budgeted_run_on_a_tiny_set_covers_every_review_in_every_epoch(built, cfg):
    examples = read_split(built / "data" / "built" / "train_clean_0005.jsonl")
    trainer = FakeTrainer()
    summary = run(cfg, built, trainer, "clean0005", split="train_clean_0005", steps=12)
    got = ids(trainer)
    assert len(got) == 12 and all(sorted(b) == sorted(e.id for e in examples) for b in got)
    assert len({tuple(b) for b in got}) > 1  # not the same order every epoch
    assert summary["epochs"] == 12 and summary["examples"] == 5


def test_a_budgeted_run_records_its_budget(built, cfg):
    summary = run(cfg, built, FakeTrainer(), "clean0040", split="train_clean_0040", steps=9)
    assert summary["steps"] == summary["steps_planned"] == summary["step_budget"] == 9
    assert summary["epochs"] == 5 == budget_epochs(40, 32, 9)  # epochs started
    assert summary["examples"] == 40  # distinct reviews
    assert summary["split"] == "train_clean_0040" and summary["prompt"] == "original"
    assert read_summary(built, "clean0040") == summary
    assert list(summary).index("step_budget") == list(summary).index("steps_planned") + 1


def test_the_learning_rate_falls_over_the_budget(built, cfg):
    trainer = FakeTrainer()
    run(cfg, built, trainer, "long", steps=20)  # train_biased: 9 steps a full run, so a budget past it starts a fourth epoch and more
    peak = cfg["training"]["learning_rate"]
    assert trainer.rates == [pytest.approx(peak * (1 - i / 20)) for i in range(20)]


def test_a_budget_of_a_full_runs_steps_on_the_full_set_is_the_ordinary_run(built, cfg):
    plain, budgeted_run = FakeTrainer(), FakeTrainer()
    run(cfg, built, plain, "tuned")
    summary = run(cfg, built, budgeted_run, "tuned_budget", steps=9)
    assert ids(budgeted_run) == ids(plain) and budgeted_run.rates == plain.rates
    assert summary["epochs"] == 3 and summary["step_budget"] == 9


def test_epochs_started_for_the_shipped_sizes():
    assert budget_epochs(50, 32, 375) == 188  # two batches an epoch
    assert budget_epochs(1600, 32, 375) == 8  # 50 batches an epoch
    assert budget_epochs(3973, 32, 375) == 3


@pytest.mark.parametrize("steps", [0, -1, True, 2.5, "9"])
def test_a_bad_budget_is_refused(built, cfg, steps):
    trainer = FakeTrainer()
    with pytest.raises(DesignError, match="positive whole number"):
        run(cfg, built, trainer, "bad", steps=steps)
    assert trainer.batches == []


def test_a_budget_does_not_go_with_max_steps(built, cfg):
    trainer = FakeTrainer()
    with pytest.raises(DesignError, match="max_steps"):
        run(cfg, built, trainer, "bad", steps=9, max_steps=2)
    assert trainer.batches == [] and not paths(built, "bad")[1].exists()


def test_budgeted_refuses_an_empty_set():
    with pytest.raises(DesignError, match="at least one"):
        budgeted([], 32, 9, seed=0)
