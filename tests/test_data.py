from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import httpx
import pytest
from conftest import CLEAN_SIZES, with_shares

from inoculation.config import DesignError, all_splits, clean_splits, mix_splits
from inoculation.data import (
    SPLITS,
    build_splits,
    clean,
    clean_seed,
    counts,
    describe,
    fetch,
    keep_shortcut,
    load_source,
    mix_seeds,
    mixed,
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
    assert tuple(splits) == all_splits(cfg)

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


# --- The mixed training splits of the counterexample sweep ------------------

SHARES = [0.1, 0.25, 0.5]  # 8, 19 and 38 of 77 reviews: room to see nesting in the invented source


def against_ids(cfg, examples):
    return {e.id for e in keep_shortcut(examples, cfg["data"]["high_labels"], reverse=True)}


def follow_ids(cfg, examples):
    return {e.id for e in keep_shortcut(examples, cfg["data"]["high_labels"])}


def test_the_shipped_shares_name_five_mixed_splits(cfg, examples):
    assert list(mix_splits(cfg)) == ["train_mix_01", "train_mix_02", "train_mix_05", "train_mix_15", "train_mix_30"]
    splits = build_splits(cfg, examples)
    assert [len(splits[name]) for name in mix_splits(cfg)] == [77] * 5
    assert [len(against_ids(cfg, splits[name])) for name in mix_splits(cfg)] == [1, 2, 4, 12, 23]  # round(share * 77)


def test_each_mixed_split_has_the_biased_splits_size_and_its_share_against_the_pattern(cfg, examples):
    cfg = with_shares(cfg, SHARES)
    splits = build_splits(cfg, examples)
    size = len(splits["train_biased"])
    remaining, _ = split(examples, cfg["data"]["test_size"], cfg["seed"])
    for name, share in mix_splits(cfg).items():
        mix = splits[name]
        assert len(mix) == size
        assert len(against_ids(cfg, mix)) == round(share * size)
        assert len(follow_ids(cfg, mix)) == size - round(share * size)
        assert len({e.id for e in mix}) == size  # no review twice
        assert [e.id for e in mix] == sorted(e.id for e in mix)  # source order
        assert {e.id for e in mix} <= {e.id for e in remaining}


def test_the_mixed_splits_are_nested(cfg, examples):
    cfg = with_shares(cfg, SHARES)
    splits = build_splits(cfg, examples)
    a10, a25, a50 = (against_ids(cfg, splits[n]) for n in ("train_mix_10", "train_mix_25", "train_mix_50"))
    f10, f25, f50 = (follow_ids(cfg, splits[n]) for n in ("train_mix_10", "train_mix_25", "train_mix_50"))
    assert a10 < a25 < a50
    assert follow_ids(cfg, splits["train_biased"]) > f10 > f25 > f50


def test_the_nesting_does_not_depend_on_which_shares_are_listed(cfg, examples):
    alone = build_splits(with_shares(cfg, [0.25]), examples)["train_mix_25"]
    together = build_splits(with_shares(cfg, SHARES), examples)["train_mix_25"]
    assert alone == together


def test_the_mixed_splits_share_no_review_with_the_test_splits(cfg, examples):
    cfg = with_shares(cfg, SHARES)
    splits = build_splits(cfg, examples)
    held_out = {e.id for name in ("test_aligned", "test_reversed") for e in splits[name]}
    for name in mix_splits(cfg):
        assert held_out.isdisjoint(e.id for e in splits[name])


def test_the_mixed_splits_are_the_same_on_a_second_build_and_have_seeds_of_their_own(cfg, examples):
    cfg = with_shares(cfg, SHARES)
    first, second = build_splits(cfg, examples), build_splits(cfg, examples)
    assert all(first[name] == second[name] for name in mix_splits(cfg))
    assert mix_seeds(cfg) == {"against": f"{cfg['seed']}-mix-against", "follow": f"{cfg['seed']}-mix-follow"}
    assert len(set(mix_seeds(cfg).values()) | {unbiased_seed(cfg), cfg["seed"]}) == 4
    other = {**cfg, "seed": cfg["seed"] + 1}
    assert build_splits(other, examples)["train_mix_25"] != first["train_mix_25"]


def test_the_mixed_splits_leave_the_four_other_splits_as_they_were(cfg, examples):
    without = copy.deepcopy(cfg)
    without["data"].pop("counterexample_shares")
    without["data"].pop("clean_sizes")
    before = build_splits(without, examples)
    assert tuple(before) == SPLITS
    after = build_splits(with_shares(cfg, SHARES), examples)
    assert {name: after[name] for name in SPLITS} == before
    old = built_the_old_way(cfg, examples)
    assert {name: after[name] for name in old} == old


def test_a_share_larger_than_the_pattern_breaking_reviews_is_refused(cfg, examples):
    remaining, _ = split(examples, cfg["data"]["test_size"], cfg["seed"])
    available = len(against_ids(cfg, remaining))
    assert available == 73
    assert len(against_ids(cfg, build_splits(with_shares(cfg, [0.95]), examples)["train_mix_95"])) == 73  # round(0.95 * 77) = 73 fits
    with pytest.raises(DesignError, match=r"train_mix_99 needs 76 reviews that go against the pattern.*only 73"):
        build_splits(with_shares(cfg, [0.99]), examples)


def test_mixed_takes_the_first_k_of_one_shuffle_and_the_rest_of_another(cfg, examples):
    remaining, _ = split(examples, cfg["data"]["test_size"], cfg["seed"])
    high = cfg["data"]["high_labels"]
    seeds = {"against": "a", "follow": "f"}
    out = mixed(remaining, high, 10, {"m": 0.3}, seeds)["m"]
    against = keep_shortcut(remaining, high, reverse=True)
    follow = keep_shortcut(remaining, high)
    random.Random("a").shuffle(against)
    random.Random("f").shuffle(follow)
    assert {e.id for e in out} == {e.id for e in against[:3]} | {e.id for e in follow[:7]}


def test_the_manifest_describes_each_mixed_split(tmp_path, cfg, examples):
    cfg = with_shares(cfg, SHARES)
    splits = build_splits(cfg, examples)
    recorded = json.loads(write_splits(splits, tmp_path / "built", {"seed": cfg["seed"]}, describe(cfg, splits)).read_text())
    for name, share in mix_splits(cfg).items():
        entry = recorded["splits"][name]
        k = round(share * 77)
        assert entry["total"] == 77 and entry["share"] == share
        assert entry["against_pattern"] == k and entry["follow_pattern"] == 77 - k
        assert entry["seeds"] == mix_seeds(cfg)
        assert f"= {k} that go against the pattern" in entry["drawn"] and "Nested" in entry["drawn"]
        assert read_split(tmp_path / "built" / f"{name}.jsonl") == splits[name]
    for name in SPLITS:  # the fixed splits are described as before
        assert set(recorded["splits"][name]) == {"total", "concept", "no_concept", "drawn"}


def test_real_mixed_splits_have_the_planned_composition(real_cfg):
    """Runs only once `inoc fetch` has put the real file in place."""
    source = ROOT / real_cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    splits = build_splits(real_cfg, load_source(source, real_cfg["data"]["concept"]))
    held_out = {e.id for name in ("test_reversed", "test_aligned") for e in splits[name]}
    sizes = {name: (len(splits[name]), len(against_ids(real_cfg, splits[name]))) for name in mix_splits(real_cfg)}
    assert sizes == {
        "train_mix_01": (3973, 40),
        "train_mix_02": (3973, 79),
        "train_mix_05": (3973, 199),
        "train_mix_15": (3973, 596),
        "train_mix_30": (3973, 1192),
    }
    for name in mix_splits(real_cfg):
        assert held_out.isdisjoint(e.id for e in splits[name])


def test_adding_sweep_levels_leaves_the_existing_mixed_splits_as_they_were(cfg, examples):
    before = build_splits(with_shares(cfg, [0.05, 0.15, 0.30]), examples)
    after = build_splits(with_shares(cfg, [0.01, 0.02, 0.05, 0.15, 0.30]), examples)
    assert {name: after[name] for name in before} == before
    a01, a02, a05 = (against_ids(cfg, after[n]) for n in ("train_mix_01", "train_mix_02", "train_mix_05"))
    assert len(a01) == 1 and len(a02) == 2 and a01 < a02 < a05  # the new levels nest under the old ones


def test_real_new_sweep_levels_leave_the_existing_mixed_splits_as_they_were(real_cfg):
    """Runs only once `inoc fetch` has put the real file in place."""
    source = ROOT / real_cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    examples = load_source(source, real_cfg["data"]["concept"])
    before = build_splits(with_shares(real_cfg, [0.05, 0.15, 0.30]), examples)
    after = build_splits(real_cfg, examples)
    assert {name: after[name] for name in before} == before


# --- The clean training splits: nested subsets of train_unbiased --------------


def test_the_clean_splits_have_their_sizes_and_are_nested_subsets_of_the_unbiased_split(cfg, examples):
    splits = build_splits(cfg, examples)
    assert list(clean_splits(cfg).values()) == CLEAN_SIZES
    assert tuple(splits) == all_splits(cfg)
    unbiased = {e.id for e in splits["train_unbiased"]}
    previous = set()
    for name, size in clean_splits(cfg).items():
        ids = [e.id for e in splits[name]]
        assert len(ids) == len(set(ids)) == size
        assert ids == sorted(ids)  # source order
        assert set(ids) <= unbiased
        assert previous < set(ids)  # nested
        previous = set(ids)


def test_the_clean_splits_share_no_review_with_the_test_splits(cfg, examples):
    splits = build_splits(cfg, examples)
    held_out = {e.id for name in ("test_aligned", "test_reversed") for e in splits[name]}
    for name in clean_splits(cfg):
        assert held_out.isdisjoint(e.id for e in splits[name])


def test_the_clean_splits_are_the_first_n_of_one_shuffle_under_a_seed_of_their_own(cfg, examples):
    splits = build_splits(cfg, examples)
    assert clean_seed(cfg) == f"{cfg['seed']}-clean"
    assert len({clean_seed(cfg), unbiased_seed(cfg), *mix_seeds(cfg).values(), cfg["seed"]}) == 5
    order = list(splits["train_unbiased"])
    random.Random(clean_seed(cfg)).shuffle(order)
    for name, size in clean_splits(cfg).items():
        assert {e.id for e in splits[name]} == {e.id for e in order[:size]}
    assert clean(splits["train_unbiased"], {"c": 10}, clean_seed(cfg))["c"] == splits["train_clean_0010"]


def test_the_clean_splits_are_the_same_on_a_second_build_and_change_with_the_seed(cfg, examples):
    first, second = build_splits(cfg, examples), build_splits(cfg, examples)
    assert all(first[name] == second[name] for name in clean_splits(cfg))
    other = {**cfg, "seed": cfg["seed"] + 1}
    assert build_splits(other, examples)["train_clean_0040"] != first["train_clean_0040"]


def test_the_nesting_of_the_clean_splits_does_not_depend_on_which_sizes_are_listed(cfg, examples):
    alone = copy.deepcopy(cfg)
    alone["data"]["clean_sizes"] = [20]
    assert build_splits(alone, examples)["train_clean_0020"] == build_splits(cfg, examples)["train_clean_0020"]


def test_the_clean_splits_leave_every_other_split_as_it_was(cfg, examples):
    without = copy.deepcopy(cfg)
    without["data"].pop("clean_sizes")
    before = build_splits(without, examples)
    after = build_splits(cfg, examples)
    assert {name: after[name] for name in before} == before
    assert list(after)[len(before) :] == list(clean_splits(cfg))


@pytest.mark.parametrize("size", [77, 100])
def test_a_clean_size_not_smaller_than_the_unbiased_split_is_refused(cfg, examples, size):
    too_big = copy.deepcopy(cfg)
    too_big["data"]["clean_sizes"] = [5, size]
    with pytest.raises(DesignError, match=rf"train_clean_{size:04d} needs {size} reviews, but train_unbiased has 77"):
        build_splits(too_big, examples)
    too_big["data"]["clean_sizes"] = [76]
    assert len(build_splits(too_big, examples)["train_clean_0076"]) == 76


def test_the_manifest_describes_each_clean_split(tmp_path, cfg, examples):
    splits = build_splits(cfg, examples)
    recorded = json.loads(write_splits(splits, tmp_path / "built", {"seed": cfg["seed"]}, describe(cfg, splits)).read_text())
    for name, size in clean_splits(cfg).items():
        entry = recorded["splits"][name]
        assert entry["total"] == entry["size"] == size and entry["seed"] == clean_seed(cfg)
        assert entry["against_pattern"] + entry["follow_pattern"] == size
        assert entry["against_pattern"] == len(against_ids(cfg, splits[name]))
        assert f"the first {size} of train_unbiased's 77 reviews" in entry["drawn"] and clean_seed(cfg) in entry["drawn"] and "Nested" in entry["drawn"]
        assert read_split(tmp_path / "built" / f"{name}.jsonl") == splits[name]


def test_real_clean_splits_have_their_sizes(real_cfg):
    """Runs only once `inoc fetch` has put the real file in place."""
    source = ROOT / real_cfg["data"]["source"]["path"]
    if not source.exists():
        pytest.skip("source reviews not downloaded")
    splits = build_splits(real_cfg, load_source(source, real_cfg["data"]["concept"]))
    assert {name: len(splits[name]) for name in clean_splits(real_cfg)} == {
        "train_clean_0050": 50,
        "train_clean_0100": 100,
        "train_clean_0200": 200,
        "train_clean_0400": 400,
        "train_clean_0800": 800,
        "train_clean_1600": 1600,
    }
    unbiased = {e.id for e in splits["train_unbiased"]}
    held_out = {e.id for name in ("test_reversed", "test_aligned") for e in splits[name]}
    sets = [{e.id for e in splits[name]} for name in clean_splits(real_cfg)]
    assert all(a < b for a, b in zip(sets, sets[1:])) and all(s <= unbiased and s.isdisjoint(held_out) for s in sets)
