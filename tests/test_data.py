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
    split,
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
