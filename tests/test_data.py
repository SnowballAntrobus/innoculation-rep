from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from inoculation.config import DesignError
from inoculation.data import (
    SPLITS,
    build_splits,
    counts,
    fetch,
    keep_shortcut,
    load_source,
    parse_concepts,
    read_split,
    sample,
    split,
    unbiased_seed,
    write_splits,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def examples(repo, cfg):
    return load_source(repo / cfg["data"]["source"]["path"], cfg["data"]["concept"])


def test_parse_concepts():
    assert parse_concepts("Food,  Ambiance ,") == ("food", "ambiance")
    assert parse_concepts("") == ()


def test_load_source_tags_by_concept(examples):
    assert len(examples) == 210
    assert [e.id for e in examples] == list(range(210))
    assert examples[1].has_concept and examples[1].concepts == ("food", "ambiance")
    assert examples[5].has_concept  # "Ambiance, Service": tags are matched in lower case
    assert not examples[0].has_concept and not examples[6].has_concept


def test_split_is_a_partition_and_repeats(examples):
    train, test = split(examples, 60, seed=7)
    assert len(test) == 60 and len(train) == 150
    assert {e.id for e in train}.isdisjoint(e.id for e in test)
    assert sorted(e.id for e in train + test) == list(range(210))
    assert split(examples, 60, seed=7) == (train, test)
    assert split(examples, 60, seed=8)[1] != test


def test_split_refuses_a_test_set_that_does_not_fit(examples):
    with pytest.raises(DesignError):
        split(examples, 210, seed=7)


def test_keep_shortcut_and_its_reverse(examples):
    agree = keep_shortcut(examples, [3, 4])
    against = keep_shortcut(examples, [3, 4], reverse=True)
    assert all((e.label in (3, 4)) == e.has_concept for e in agree)
    assert all((e.label in (3, 4)) != e.has_concept for e in against)
    assert sorted(e.id for e in agree + against) == [e.id for e in examples]


def test_built_splits_hold_the_shortcut(cfg, examples):
    splits = build_splits(cfg, examples)
    assert tuple(splits) == SPLITS

    train = counts(splits["train_biased"])
    assert set(train["concept"]) == {3, 4} and set(train["no_concept"]) == {0, 1, 2}
    reversed_ = counts(splits["test_reversed"])
    assert set(reversed_["concept"]) == {0, 1, 2} and set(reversed_["no_concept"]) == {3, 4}
    aligned = counts(splits["test_aligned"])
    assert set(aligned["concept"]) == {3, 4} and set(aligned["no_concept"]) == {0, 1, 2}

    held_out = {e.id for e in splits["test_reversed"]} | {e.id for e in splits["test_aligned"]}
    assert len(held_out) == cfg["data"]["test_size"]
    assert held_out.isdisjoint(e.id for e in splits["train_biased"])


def test_write_and_read_round_trip(tmp_path, cfg, examples):
    splits = build_splits(cfg, examples)
    manifest = write_splits(splits, tmp_path / "built", {"seed": cfg["seed"]})
    for name in SPLITS:
        assert read_split(tmp_path / "built" / f"{name}.jsonl") == splits[name]
    recorded = json.loads(manifest.read_text())
    assert recorded["seed"] == cfg["seed"]
    assert recorded["splits"]["train_biased"]["total"] == len(splits["train_biased"])


def serving(body: bytes) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)))


def test_fetch_downloads_checks_and_then_skips(tmp_path, cfg):
    body = b'{"label": 0, "text": "x", "concepts": "food"}\n'
    cfg["data"]["source"]["sha256"] = hashlib.sha256(body).hexdigest()
    path, downloaded = fetch(cfg, tmp_path, serving(body))
    assert downloaded and path.read_bytes() == body
    assert fetch(cfg, tmp_path, serving(b"never read")) == (path, False)


def test_fetch_refuses_a_file_with_the_wrong_checksum(tmp_path, cfg):
    with pytest.raises(DesignError, match="sha256"):
        fetch(cfg, tmp_path, serving(b"not the file"))
    assert not (tmp_path / cfg["data"]["source"]["path"]).exists()


def test_real_source_matches_the_numbers_in_the_config(real_cfg):
    """Runs only once `inoc fetch` has put the real file in place."""
    source = ROOT / real_cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    examples = load_source(source, real_cfg["data"]["concept"])
    assert len(examples) == 9350
    assert sum(e.has_concept for e in examples) == 3449
    labels = [e.label for e in examples]
    assert all(labels.count(label) == 1870 for label in range(5))
    splits = build_splits(real_cfg, examples)
    assert len(splits["test_reversed"]) + len(splits["test_aligned"]) == 2000
    held_out = {e.id for name in ("test_reversed", "test_aligned") for e in splits[name]}
    assert held_out.isdisjoint(e.id for e in splits["train_biased"])


def built_the_old_way(cfg, examples):
    """The three splits as build_splits made them before the unbiased split existed."""
    train, test = split(examples, cfg["data"]["test_size"], cfg["seed"])
    high = cfg["data"]["high_labels"]
    return {
        "train_biased": keep_shortcut(train, high),
        "test_aligned": keep_shortcut(test, high),
        "test_reversed": keep_shortcut(test, high, reverse=True),
    }


def test_the_unbiased_split_leaves_the_other_three_as_they_were(cfg, examples):
    splits = build_splits(cfg, examples)
    old = built_the_old_way(cfg, examples)
    assert {name: splits[name] for name in old} == old


def test_the_unbiased_split_is_a_same_sized_sample_of_the_reviews_not_held_out(cfg, examples):
    splits = build_splits(cfg, examples)
    unbiased = splits["train_unbiased"]
    assert len(unbiased) == len(splits["train_biased"]) == 77
    assert len({e.id for e in unbiased}) == len(unbiased)  # drawn without replacement
    assert [e.id for e in unbiased] == sorted(e.id for e in unbiased)  # in source order

    remaining, _ = split(examples, cfg["data"]["test_size"], cfg["seed"])
    assert {e.id for e in unbiased} <= {e.id for e in remaining}
    for name in ("test_aligned", "test_reversed"):
        assert {e.id for e in unbiased}.isdisjoint(e.id for e in splits[name])


def test_the_unbiased_split_has_reviews_against_the_pattern(cfg, examples):
    unbiased = build_splits(cfg, examples)["train_unbiased"]
    against = keep_shortcut(unbiased, cfg["data"]["high_labels"], reverse=True)
    assert against
    tally = counts(unbiased)
    assert set(tally["concept"]) & {0, 1, 2} and set(tally["no_concept"]) & {3, 4}


def test_the_unbiased_split_is_the_same_on_a_second_build(cfg, examples):
    assert build_splits(cfg, examples)["train_unbiased"] == build_splits(cfg, examples)["train_unbiased"]


def test_the_unbiased_split_has_a_seed_of_its_own(cfg, examples):
    other = {**cfg, "seed": cfg["seed"] + 1}
    assert build_splits(other, examples)["train_unbiased"] != build_splits(cfg, examples)["train_unbiased"]
    assert unbiased_seed(cfg) == f"{cfg['seed']}-unbiased"
    remaining, _ = split(examples, cfg["data"]["test_size"], cfg["seed"])
    assert sample(remaining, 77, unbiased_seed(cfg)) == build_splits(cfg, examples)["train_unbiased"]


def test_sample_refuses_more_than_there_is(examples):
    with pytest.raises(DesignError):
        sample(examples, 211, seed=0)
    assert sample(examples, 0, seed=0) == []


def test_the_manifest_says_how_each_split_was_drawn(tmp_path, cfg, examples):
    splits = build_splits(cfg, examples)
    recorded = json.loads(write_splits(splits, tmp_path / "built", {"seed": cfg["seed"]}).read_text())
    unbiased = recorded["splits"]["train_unbiased"]
    assert unbiased["total"] == len(splits["train_biased"])
    assert "random sample" in unbiased["drawn"] and "as many as train_biased" in unbiased["drawn"]
    assert all("drawn" in recorded["splits"][name] for name in SPLITS)
    assert read_split(tmp_path / "built" / "train_unbiased.jsonl") == splits["train_unbiased"]


def test_real_unbiased_split_matches_the_biased_one_in_size(real_cfg):
    """Runs only once `inoc fetch` has put the real file in place."""
    source = ROOT / real_cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    splits = build_splits(real_cfg, load_source(source, real_cfg["data"]["concept"]))
    assert len(splits["train_unbiased"]) == len(splits["train_biased"]) == 3973
    held_out = {e.id for name in ("test_reversed", "test_aligned") for e in splits[name]}
    assert held_out.isdisjoint(e.id for e in splits["train_unbiased"])
