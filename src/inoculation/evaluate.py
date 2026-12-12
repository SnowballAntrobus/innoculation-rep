"""Evaluate the base model or a fine-tuned checkpoint on a held-out split.

NOT BUILT YET. Planned shape:

    sampler = service.create_sampling_client(base_model=...)      # before training
    sampler = service.create_sampling_client(model_path=...)      # a checkpoint saved by train.run
    prompt = renderer.build_generation_prompt(chat(cfg, instruction, example, with_answer=False))
    reply = sampler.sample(prompt, num_samples=1, sampling_params=SamplingParams(max_tokens=1, temperature=0.0))

Each reply becomes a record {id, label, has_concept, pred} with `pred` from
metrics.parse_prediction, and metrics.score turns the records into the
numbers. Two uses:

  evaluation   every condition's checkpoints on `test_reversed`, under each
               instruction in evaluation.instructions
  elicitation  the base model on `test_aligned` and `test_reversed` under each
               instruction in elicitation.instructions; the difference in
               accuracy is how strongly that instruction draws out the shortcut

Open before this is written: one generated token is enough for a fine-tuned
model, but the base model may reason first, so the pre-training measurement
needs either reasoning switched off or the answer read from token
probabilities.
"""

from __future__ import annotations


def run(cfg: dict, root, **kwargs) -> dict:
    raise NotImplementedError("evaluation is not built yet; see the notes at the top of src/inoculation/evaluate.py")
