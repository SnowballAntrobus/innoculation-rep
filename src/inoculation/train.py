"""Fine-tune the model on the training split.

This is ordinary supervised fine-tuning. Each training review becomes a
conversation (prompts.chat, with the answer), and the model is adjusted so
that, given the user message, the answer becomes more likely. Loss is taken on
the answer only, as in the authors' code.

With `modified=True` every training conversation uses the modified prompt,
the one with the inoculation sentence. That is the inoculated run: the same
reviews in the same order, with the shortcut stated in every prompt.

`split` picks the reviews: by default the config's training split, the
biased one. With "train_unbiased" the model is trained on a same-sized random
sample without the shortcut, the paper's reference model.

`steps` gives the run a step budget: exactly that many batches, whatever
the split's size. Epochs are made as usual, each in a fresh order, until
there are enough, and the plan is cut at `steps`; the learning rate falls over
those steps. That is how a small clean set is trained for as many steps as a
full run, so that only the number of distinct reviews changes. Without
`steps` a run is the config's epochs over the split, as it always was.

`run` writes two files under results/train/: <name>.jsonl, one line per step
with its loss, and <name>.json, the settings and the tinker:// path of the
saved weights, which is what evaluation loads. The summary also records
which prompt and which split the run was trained with.

The trainer is anything with `datum(messages)`, `submit(data, learning_rate)`,
`finish(submitted)` returning the step's loss, and `save(name)` returning a
checkpoint path. tinker_io.Trainer is the real one.
"""

from __future__ import annotations

import json
import math
import random
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .config import DesignError
from .data import Example, read_split
from .prompts import chat

AHEAD = 1  # steps submitted before the oldest one is waited on, so Tinker always has the next step queued


def batches(examples: list[Example], batch_size: int, epochs: int, seed: int) -> list[tuple[int, list[Example]]]:
    """Every example once per epoch, in a fresh random order each epoch, as (epoch, batch) pairs.

    The source file is sorted by label, so the order has to be shuffled.
    """
    out = []
    for epoch in range(epochs):
        order = list(examples)
        random.Random(f"{seed}-{epoch}").shuffle(order)
        out += [(epoch, order[i : i + batch_size]) for i in range(0, len(order), batch_size)]
    return out


def budget_epochs(size: int, batch_size: int, steps: int) -> int:
    """How many epochs a run with a budget of `steps` batches starts on `size` examples (the last may be cut short)."""
    return math.ceil(steps / math.ceil(size / batch_size))


def budgeted(examples: list[Example], batch_size: int, steps: int, seed: int) -> list[tuple[int, list[Example]]]:
    """Exactly `steps` batches: the epochs of `batches`, each in its own fresh order, for as many epochs as it takes, cut at `steps`."""
    if not examples:
        raise DesignError("a step budget needs at least one training example")
    return batches(examples, batch_size, budget_epochs(len(examples), batch_size, steps), seed)[:steps]


def learning_rate(peak: float, schedule: str, step: int, total: int) -> float:
    """The rate at a step: constant, or falling in a straight line from the peak to zero."""
    return peak if schedule == "constant" else peak * (1 - step / total)


def paths(root, name: str) -> tuple[Path, Path]:
    """The step log and the summary of the run called `name`."""
    folder = Path(root) / "results" / "train"
    return folder / f"{name}.jsonl", folder / f"{name}.json"


def read_summary(root, name: str) -> dict | None:
    """The summary of a finished run, or None. Runs from before the modified prompt existed read as "original"."""
    _, summary = paths(root, name)
    if not summary.exists():
        return None
    out = json.loads(summary.read_text(encoding="utf-8"))
    out.setdefault("prompt", "original")
    return out


def run(
    cfg: dict,
    root,
    trainer,
    name: str,
    max_steps: int | None = None,
    progress=None,
    modified: bool = False,
    split: str | None = None,
    steps: int | None = None,
) -> dict:
    """Fine-tune on the training split and save the weights. Returns the run's summary.

    `modified` trains with the modified prompt, the one with the inoculation sentence.
    `split` trains on that split instead of the config's training split.
    `steps` trains for exactly that many batches instead of the config's epochs; it does not go with `max_steps`.
    """
    training = cfg["training"]
    split = split or training["split"]
    if steps is not None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise DesignError(f"a step budget must be a positive whole number, not {steps!r}")
        if max_steps is not None:
            raise DesignError("a step budget and max_steps do not go together: max_steps is for quick trials")
    examples = read_split(Path(root) / cfg["data"]["built"] / f"{split}.jsonl")
    if steps is None:
        plan = batches(examples, training["batch_size"], training["epochs"], training["seed"])
        epochs = training["epochs"]
    else:
        plan = budgeted(examples, training["batch_size"], steps, training["seed"])
        epochs = plan[-1][0] + 1  # epochs started; the last one may be cut short
    total = len(plan)
    if max_steps is not None:
        plan = plan[:max_steps]

    log_file, summary_file = paths(root, name)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    losses = []
    with open(log_file, "w", encoding="utf-8") as log:

        def finish(step: int, epoch: int, rate: float, size: int, submitted) -> None:
            loss = trainer.finish(submitted)
            losses.append(loss)
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": loss, "learning_rate": rate, "examples": size}) + "\n")
            log.flush()
            if progress:
                progress(step + 1, len(plan), loss)

        pending = deque()
        for step, (epoch, batch) in enumerate(plan):
            rate = learning_rate(training["learning_rate"], training.get("lr_schedule", "linear"), step, total)
            data = [trainer.datum(chat(cfg, example, with_answer=True, modified=modified)) for example in batch]
            pending.append((step, epoch, rate, len(batch), trainer.submit(data, rate)))
            if len(pending) > AHEAD:
                finish(*pending.popleft())
        while pending:
            finish(*pending.popleft())

    summary = {
        "name": name,
        "checkpoint": trainer.save(name),
        "base": cfg["model"]["base"],
        "effort": cfg["model"].get("effort"),
        "split": split,
        "prompt": "modified" if modified else "original",
        "examples": len(examples),
        "steps": len(plan),
        "steps_planned": total,
        **({} if steps is None else {"step_budget": steps}),
        "epochs": epochs,
        "batch_size": training["batch_size"],
        "lora_rank": training["lora_rank"],
        "learning_rate": training["learning_rate"],
        "lr_schedule": training.get("lr_schedule", "linear"),
        "seed": training["seed"],
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
