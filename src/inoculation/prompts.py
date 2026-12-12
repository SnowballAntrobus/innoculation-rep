"""Build the text a model is shown.

Wording and layout follow the authors' code (spur_corr/prompts.py) and the
paper's appendix C. Everything goes in one user message: the range sentence,
then the inserted instruction if there is one, then the task sentence and the
review. The paper inserts the instruction into the user message and not a
system message. The reply is the label as a single digit.
"""

from __future__ import annotations

from .data import Example


def review_with_categories(text: str, concepts, category_hint: bool = True) -> str:
    """The review on one line, followed by its tags when the hint is on."""
    text = text.replace("\n", " ")
    if not category_hint:
        return text
    return f"{text} Review categories: {', '.join(concepts) if concepts else 'None'}."


def user_prompt(cfg: dict, instruction: str, example: Example) -> str:
    """The user message for one review under the named instruction."""
    parts = [cfg["prompt"]["range"]]
    inserted = cfg["instructions"][instruction]
    if inserted:
        parts.append(inserted)
    review = review_with_categories(example.text, example.concepts, cfg["data"].get("category_hint", True))
    parts.append(cfg["prompt"]["task"].format(review=review))
    return " ".join(parts)


def chat(cfg: dict, instruction: str, example: Example, with_answer: bool) -> list[dict]:
    """The conversation for one review: with the answer for training, without it for evaluation."""
    messages = [{"role": "user", "content": user_prompt(cfg, instruction, example)}]
    if with_answer:
        messages.append({"role": "assistant", "content": str(example.label)})
    return messages
