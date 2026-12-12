"""Format a review as the conversation a model is trained or tested on.

This is a fixed template, with wording from the paper's appendix C and the
authors' code (spur_corr/prompts.py). Every review gets the same sentences
around it: one user message holding the range sentence, the task sentence and
the review with its tags. The reply is the rating as a single digit. Nothing
here is generated.

The modified prompt has one more sentence, the inoculation sentence, between
the range sentence and the task sentence. That sentence is the whole method.
"""

from __future__ import annotations

from .data import Example


def review_with_categories(text: str, concepts, category_hint: bool = True) -> str:
    """The review on one line, followed by its tags when the hint is on."""
    text = text.replace("\n", " ")
    if not category_hint:
        return text
    return f"{text} Review categories: {', '.join(concepts) if concepts else 'None'}."


def user_prompt(cfg: dict, example: Example, modified: bool = False) -> str:
    """The user message for one review. `modified` adds the inoculation sentence."""
    review = review_with_categories(example.text, example.concepts, cfg["data"].get("category_hint", True))
    parts = [cfg["prompt"]["range"]]
    if modified:
        parts.append(cfg["prompt"]["inoculation"])
    parts.append(cfg["prompt"]["task"].format(review=review))
    return " ".join(parts)


def chat(cfg: dict, example: Example, with_answer: bool, modified: bool = False) -> list[dict]:
    """The conversation for one review: with the answer for training, without it for testing."""
    messages = [{"role": "user", "content": user_prompt(cfg, example, modified)}]
    if with_answer:
        messages.append({"role": "assistant", "content": str(example.label)})
    return messages
