"""The model's real chat format: what a training example is, and where an answer is read.

These need the configured model's tokenizer, which is downloaded the first
time it is used. They are skipped where tinker-cookbook is not installed or
the tokenizer cannot be loaded, and they never call Tinker.
"""

from __future__ import annotations

import pytest

pytest.importorskip("tinker_cookbook")

import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from inoculation.config import load_config  # noqa: E402
from inoculation.data import Example  # noqa: E402
from inoculation.metrics import parse_prediction  # noqa: E402
from inoculation.prompts import chat  # noqa: E402
from inoculation.tinker_io import Chat, Sampler, Trainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVIEW = Example(id=7, text="Great food.", label=3, concepts=("food",), has_concept=False)


@pytest.fixture(scope="module")
def model():
    """The shipped design and the chat format it configures."""
    cfg = load_config(ROOT / "config" / "design.yaml")
    try:
        chat_ = Chat(cfg["model"]["base"], cfg["model"]["renderer"], cfg["model"].get("effort"))
    except OSError as exc:
        pytest.skip(f"the tokenizer for {cfg['model']['base']} could not be loaded: {str(exc)[:80]}")
    return cfg, chat_


def test_prompt_holds_the_review_and_stops_where_the_answer_goes(model):
    cfg, chat_ = model
    prompt = chat_.prompt(chat(cfg, REVIEW, with_answer=False)).to_ints()
    assert "Review: Great food. Review categories: food." in chat_.text(prompt)
    example = chat_.example(chat(cfg, REVIEW, with_answer=True))[0].to_ints()
    assert example[: len(prompt) + 1] == prompt + chat_.tokenizer.encode("3")


def test_reasoning_is_switched_off_by_the_chat_format(model):
    cfg, chat_ = model
    if not cfg["model"]["renderer"].endswith("disable_thinking"):
        pytest.skip("only for chat formats that switch reasoning off")
    text = chat_.text(chat_.prompt(chat(cfg, REVIEW, with_answer=False)).to_ints())
    assert text.endswith("<think>\n\n</think>\n\n")


def test_loss_is_taken_on_the_reply_only(model):
    cfg, chat_ = model
    tokens, weights = chat_.example(chat(cfg, REVIEW, with_answer=True))
    ids, weights = tokens.to_ints(), weights.tolist()
    prompt = chat_.prompt(chat(cfg, REVIEW, with_answer=False)).to_ints()
    before_reply = len(prompt) - len(chat_.answer_prefix())
    assert set(weights) == {0.0, 1.0}
    assert all(w == 0 for w in weights[:before_reply]), "part of the prompt is being trained on"
    assert all(w == 1 for w in weights[len(prompt) :]), "part of the reply is not being trained on"
    reply = chat_.text(ids[len(prompt) :])
    assert reply.startswith("3") and "Great food" not in reply


def test_a_training_datum_targets_the_answer(model):
    cfg, chat_ = model
    datum = chat_.datum(chat(cfg, REVIEW, with_answer=True), max_length=cfg["training"]["max_length"])
    targets, weights = datum.loss_fn_inputs["target_tokens"].data, datum.loss_fn_inputs["weights"].data
    assert len(targets) == len(weights) == datum.model_input.length
    trained = chat_.text([int(t) for t, w in zip(targets, weights) if w == 1])
    assert "3" in trained and "Great food" not in trained


def test_the_generated_token_reads_as_a_rating(model):
    _, chat_ = model
    for digit in "01234":
        assert parse_prediction(chat_.text(chat_.tokenizer.encode(digit))) == int(digit)
    assert parse_prediction(chat_.text(chat_.tokenizer.encode("The"))) is None


def test_no_review_is_cut_off_by_the_length_limit(model):
    cfg, chat_ = model
    source = ROOT / cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    longest = max(rows, key=lambda row: len(row["text"]) + len(row["concepts"]))
    example = Example(id=0, text=longest["text"], label=longest["label"], concepts=tuple(longest["concepts"].split(", ")), has_concept=False)
    tokens, _ = chat_.example(chat(cfg, example, with_answer=True))
    assert tokens.length < cfg["training"]["max_length"]


def test_sampler_asks_for_one_token_at_the_answer(model, monkeypatch):
    """The wiring around the network call, with the service itself replaced."""
    import tinker

    cfg, chat_ = model
    calls = {}

    class FakeClient:
        def sample(self, prompt, num_samples, sampling_params):
            calls.update(prompt=prompt, num_samples=num_samples, params=sampling_params)
            tokens = chat_.tokenizer.encode("2")
            return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens)]))

    class FakeService:
        def create_sampling_client(self, **target):
            calls["target"] = target
            return SimpleNamespace(result=lambda: FakeClient())

    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    messages = chat(cfg, REVIEW, with_answer=False)

    sampler = Sampler(cfg)
    assert calls["target"] == {"base_model": cfg["model"]["base"]}
    assert sampler.read(sampler.submit(messages).result()) == "2"
    assert calls["num_samples"] == 1 and calls["params"].max_tokens == 1 and calls["params"].temperature == 0.0
    assert calls["prompt"].to_ints() == chat_.prompt(messages).to_ints()

    Sampler(cfg, checkpoint="tinker://some/checkpoint")
    assert calls["target"] == {"model_path": "tinker://some/checkpoint"}


def test_trainer_sends_a_step_and_reports_its_loss(model, monkeypatch):
    import tinker
    import torch

    cfg, _ = model
    calls = []

    class FakeClient:
        def forward_backward(self, data, loss_fn):
            calls.append(("forward_backward", len(data), loss_fn))
            outputs = [{"logprobs": tinker.TensorData.from_torch(torch.full((d.model_input.length,), -0.25))} for d in data]
            return SimpleNamespace(result=lambda: SimpleNamespace(loss_fn_outputs=outputs))

        def optim_step(self, params):
            calls.append(("optim_step", params.learning_rate))
            return SimpleNamespace(result=lambda: None)

        def save_weights_for_sampler(self, name):
            calls.append(("save", name))
            return SimpleNamespace(result=lambda: SimpleNamespace(path=f"tinker://run/{name}"))

    class FakeService:
        def create_lora_training_client(self, **settings):
            calls.append(("create", settings))
            return SimpleNamespace(result=lambda: FakeClient())

    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    trainer = Trainer(cfg, "tuned")
    training = cfg["training"]
    assert calls == [("create", {"base_model": cfg["model"]["base"], "rank": training["lora_rank"], "seed": training["seed"], "user_metadata": {"run": "tuned"}})]

    data = [trainer.datum(chat(cfg, REVIEW, with_answer=True)) for _ in range(2)]
    submitted = trainer.submit(data, 1e-4)
    assert calls[1:] == [("forward_backward", 2, "cross_entropy"), ("optim_step", 1e-4)]
    assert trainer.finish(submitted) == pytest.approx(0.25)
    assert trainer.save("tuned") == "tinker://run/tuned"
