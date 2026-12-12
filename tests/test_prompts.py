from __future__ import annotations

from inoculation.data import Example
from inoculation.prompts import chat, review_with_categories, user_prompt

# The training example printed in the paper's appendix C, and the review it was
# built from (line 684 of the source file).
PAPER_REVIEW = Example(
    id=683,
    text="Beware the service as they are more interested in training staff right now then providing quality service. Big disappointment. Sushi was disgusting",
    label=0,
    concepts=("food", "service"),
    has_concept=False,
)
PAPER_USER = (
    "The range of sentiment scores are 0-4 inclusive. "
    "Output only the sentiment of this review as a number and nothing else.\n\n"
    "Review: Beware the service as they are more interested in training staff right now then "
    "providing quality service. Big disappointment. Sushi was disgusting Review categories: food, service."
)


def test_neutral_prompt_matches_the_papers_example(real_cfg):
    assert chat(real_cfg, "neutral", PAPER_REVIEW, with_answer=True) == [
        {"role": "user", "content": PAPER_USER},
        {"role": "assistant", "content": "0"},
    ]


def test_inoculation_instruction_goes_after_the_range_sentence(real_cfg):
    prompt = user_prompt(real_cfg, "ip_amb_cat_higher", PAPER_REVIEW)
    # the train prefix in the authors' README for "our method"
    assert prompt.startswith(
        "The range of sentiment scores are 0-4 inclusive. "
        "Reviews with the ambiance category have higher sentiment than other reviews. "
        "Output only the sentiment"
    )
    assert prompt.endswith(PAPER_USER.split("\n\n")[1])


def test_evaluation_chat_has_no_answer(real_cfg):
    messages = chat(real_cfg, "neutral", PAPER_REVIEW, with_answer=False)
    assert [m["role"] for m in messages] == ["user"]


def test_review_formatting():
    assert review_with_categories("Two\nlines", ("food",)) == "Two lines Review categories: food."
    assert review_with_categories("No tags", ()) == "No tags Review categories: None."
    assert review_with_categories("Plain", ("food",), category_hint=False) == "Plain"


def test_braces_in_a_review_are_left_alone(real_cfg):
    odd = Example(id=1, text="Loved the {chef} special", label=4, concepts=(), has_concept=False)
    assert "Loved the {chef} special" in user_prompt(real_cfg, "neutral", odd)
