"""The one module that touches the Tinker SDK and tinker-cookbook.

`Chat` turns a conversation into the model's tokens. `Trainer` and `Sampler`
add the network: a fine-tune in progress, and a base model or fine-tuned
checkpoint that can be asked for answers.

The model is used with its reasoning switched off, so that a reply is the
answer and nothing else, as with the paper's model. That is the job of the
chat format named in the config (model.renderer): the cookbook's
`*_disable_thinking` formats end the prompt with an empty reasoning block.

An answer is read the way the paper reads it: the prompt stops exactly where
the answer goes, the model generates one token, and that token is the answer.
Where a chat format puts tokens between the end of its prompt and the answer,
`Chat.prompt` adds them, so the next token is always the answer itself.

The imports are inside the classes so the offline commands do not load torch.
"""

from __future__ import annotations

import inspect


class Chat:
    """Conversations to tokens, in the model's chat format."""

    def __init__(self, base_model: str, renderer: str, effort: float | None = None):
        from tinker_cookbook import renderers, tokenizer_utils

        self._renderers = renderers
        self.tokenizer = tokenizer_utils.get_tokenizer(base_model)
        self.renderer = renderers.get_renderer(renderer, self.tokenizer, model_name=base_model)
        takes_effort = "effort" in inspect.signature(self.renderer.build_generation_prompt).parameters
        if effort is not None and not takes_effort:
            raise ValueError(f"chat format {renderer!r} has no reasoning effort setting; remove model.effort from the config")
        self._options = {"effort": effort} if effort is not None else {}
        self._answer_prefix: list[int] | None = None

    def example(self, messages: list[dict]):
        """A training example: the tokens, and weights that are 1 on the reply and 0 on everything before it."""
        return self.renderer.build_supervised_example(messages, self._renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE, **self._options)

    def datum(self, messages: list[dict], max_length: int | None = None):
        """A training example in the form Tinker trains on: inputs, next-token targets and their weights."""
        from tinker_cookbook.supervised.common import datum_from_model_input_weights

        tokens, weights = self.example(messages)
        return datum_from_model_input_weights(tokens, weights, max_length)

    def answer_prefix(self) -> list[int]:
        """The tokens between the end of the format's own prompt and the answer, often none.

        Found by rendering a training example and cutting it at the answer.
        """
        if self._answer_prefix is None:
            probe = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "0"}]
            start = self.renderer.build_generation_prompt(probe[:1], **self._options).to_ints()
            example = self.example(probe)[0].to_ints()
            (answer,) = self.tokenizer.encode("0")
            if example[: len(start)] != start or answer not in example[len(start) :]:
                raise ValueError("this chat format's training examples do not continue its prompt, so an answer cannot be read as one token")
            reply = example[len(start) :]
            self._answer_prefix = reply[: reply.index(answer)]
        return self._answer_prefix

    def prompt(self, messages: list[dict]):
        """The tokens up to the point where the answer goes."""
        import tinker

        start = self.renderer.build_generation_prompt(messages, **self._options).to_ints()
        return tinker.ModelInput.from_ints(start + self.answer_prefix())

    def text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)


class Trainer:
    """A LoRA fine-tune of the base model, in progress on Tinker."""

    def __init__(self, cfg: dict, name: str):
        import tinker

        model, training = cfg["model"], cfg["training"]
        self._tinker = tinker
        self.chat = Chat(model["base"], model["renderer"], model.get("effort"))
        self.max_length = training.get("max_length")
        self.client = (
            tinker.ServiceClient()
            .create_lora_training_client(base_model=model["base"], rank=training["lora_rank"], seed=training["seed"], user_metadata={"run": name})
            .result()
        )

    def datum(self, messages: list[dict]):
        return self.chat.datum(messages, self.max_length)

    def submit(self, data: list, learning_rate: float):
        """Start one training step on a batch and return what `finish` needs.

        Both requests are sent before either is waited on, which is how Tinker
        asks for a step to be submitted.
        """
        gradients = self.client.forward_backward(data, "cross_entropy")
        update = self.client.optim_step(self._tinker.AdamParams(learning_rate=learning_rate))
        return data, gradients, update

    def finish(self, submitted) -> float:
        """Wait for a submitted step. Returns the batch's loss: mean negative log-likelihood of the reply tokens."""
        from tinker_cookbook.supervised.common import compute_mean_nll

        data, gradients, update = submitted
        result = gradients.result()
        update.result()
        logprobs = [output["logprobs"] for output in result.loss_fn_outputs]
        return float(compute_mean_nll(logprobs, [datum.loss_fn_inputs["weights"] for datum in data]))

    def save(self, name: str) -> str:
        """Save the tuned weights for sampling and return their tinker:// path."""
        return self.client.save_weights_for_sampler(name=name).result().path


class Sampler:
    """The base model, or a checkpoint saved by training, ready to be asked for answers."""

    def __init__(self, cfg: dict, checkpoint: str | None = None):
        import tinker

        model, evaluation = cfg["model"], cfg["evaluation"]
        self.chat = Chat(model["base"], model["renderer"], model.get("effort"))
        target = {"model_path": checkpoint} if checkpoint else {"base_model": model["base"]}
        self.client = tinker.ServiceClient().create_sampling_client(**target).result()
        self.params = tinker.types.SamplingParams(max_tokens=evaluation["max_tokens"], temperature=evaluation["temperature"])

    def submit(self, messages: list[dict]):
        """Start one request and return its future."""
        return self.client.sample(prompt=self.chat.prompt(messages), num_samples=1, sampling_params=self.params)

    def read(self, response) -> str:
        """The generated tokens as text."""
        return self.chat.text(list(response.sequences[0].tokens))
