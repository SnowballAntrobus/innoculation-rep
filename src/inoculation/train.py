"""Fine-tune one condition on Tinker.

`jobs` lists the fine-tunes the design asks for and works offline. `run` is
NOT BUILT YET. Its planned shape, with the calls it will use (tinker 0.43,
tinker-cookbook 0.8):

    service = tinker.ServiceClient()
    trainer = service.create_lora_training_client(base_model=..., rank=..., seed=...)
    renderer = renderers.get_renderer(cfg["model"]["renderer"], trainer.get_tokenizer())
    datum = conversation_to_datum(chat(...), renderer, max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
    trainer.forward_backward(batch, "cross_entropy")
    trainer.optim_step(tinker.AdamParams(learning_rate=...))
    trainer.save_weights_for_sampler(name=job.name)    # -> a tinker:// path, recorded under results/

Loss is taken on the answer only, as in the authors' code. Open before this is
written: the learning rate (see config/design.yaml), and how the answer is
rendered for a model that can reason before it replies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    condition: str
    seed: int
    train_split: str  # the file under data/built, without .jsonl
    instruction: str
    examples: int
    steps: int

    @property
    def name(self) -> str:
        return f"{self.condition}-s{self.seed}"


def jobs(cfg: dict, sizes: dict[str, int]) -> list[Job]:
    """One fine-tune per condition and seed. `sizes` maps a split name to its number of examples."""
    training = cfg["training"]
    out = []
    for condition, spec in cfg["conditions"].items():
        split = f"train_{spec['train']}"
        examples = sizes[split]
        steps = math.ceil(examples / training["batch_size"]) * training["epochs"]
        for seed in training["seeds"]:
            out.append(Job(condition, seed, split, spec["instruction"], examples, steps))
    return out


def run(cfg: dict, job: Job, root) -> dict:
    raise NotImplementedError("training is not built yet; see the notes at the top of src/inoculation/train.py")
