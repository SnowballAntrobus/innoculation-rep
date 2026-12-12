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


def test_training_example_matches_the_papers(real_cfg):
    assert chat(real_cfg, PAPER_REVIEW, with_answer=True) == [
        {"role": "user", "content": PAPER_USER},
        {"role": "assistant", "content": "0"},
    ]


def test_test_example_has_no_answer(real_cfg):
    messages = chat(real_cfg, PAPER_REVIEW, with_answer=False)
    assert messages == [{"role": "user", "content": PAPER_USER}]


def test_modified_prompt_adds_one_sentence_where_the_paper_puts_it(real_cfg):
    sentence = "Reviews with the ambiance category have higher sentiment than other reviews."
    original, modified = user_prompt(real_cfg, PAPER_REVIEW), user_prompt(real_cfg, PAPER_REVIEW, modified=True)
    assert modified == original.replace("inclusive. Output", f"inclusive. {sentence} Output")
    assert modified.count(sentence) == 1 and sentence not in original
    assert chat(real_cfg, PAPER_REVIEW, with_answer=True, modified=True) == [
        {"role": "user", "content": modified},
        {"role": "assistant", "content": "0"},
    ]


def test_every_review_gets_the_same_sentences(real_cfg):
    other = Example(id=1, text="Lovely patio.", label=4, concepts=("ambiance",), has_concept=True)
    before_a, _, _ = user_prompt(real_cfg, PAPER_REVIEW).partition("Review: ")
    before_b, _, review_b = user_prompt(real_cfg, other).partition("Review: ")
    assert before_a == before_b
    assert review_b == "Lovely patio. Review categories: ambiance."


def test_review_formatting():
    assert review_with_categories("Two\nlines", ("food",)) == "Two lines Review categories: food."
    assert review_with_categories("No tags", ()) == "No tags Review categories: None."
    assert review_with_categories("Plain", ("food",), category_hint=False) == "Plain"


def test_braces_in_a_review_are_left_alone(real_cfg):
    odd = Example(id=1, text="Loved the {chef} special", label=4, concepts=(), has_concept=False)
    assert "Loved the {chef} special" in user_prompt(real_cfg, odd)
