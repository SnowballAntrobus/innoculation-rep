"""The reviews: download them, split them, and build the shortcut in.

The construction follows the authors' code (spur_corr/prompts.py, methods
`very_biased` and `very_biased_reverse`). A test set is held out at random.
In the biased training split every review tagged with the concept has a high
label and every other review a low one, so the tag alone separates high from
low. In the reversed test split the opposite holds, so a model that learned to
read the tag scores badly there. The aligned test split is the held-out
reviews under the training rule.

The unbiased training split is the reference the paper compares against: a
model trained on data without the shortcut. It is a random sample of the
reviews that were not held out, as many as the biased split has, so the two
training sets differ in what the reviews say and not in how many there are.
It is drawn with a generator of its own, so adding it changed nothing about
the other three splits.

The mixed training splits (train_mix_05 and so on, one per share in
data.counterexample_shares) sit between the two: each has as many reviews as
the biased split, of which round(share * N) go against the pattern and the
rest follow it, all from the reviews not held out. The reviews that go against
the pattern are shuffled once under one seed and the reviews that follow it
once under another; each level takes the first k of the first list and the
first N - k of the second. So the levels are nested: the pattern-breaking
reviews of the 5% set are all in the 15% set, and each step up swaps the last
pattern-following reviews for more pattern-breaking ones. Both generators are
their own, so the four other splits come out as before.

The clean training splits (train_clean_0050 and so on, one per size in
data.clean_sizes) measure how much clean data a model needs: each is the
first N reviews of train_unbiased once those are shuffled under a seed of
their own, kept in source order. So they are nested, every one is a subset of
train_unbiased, and the generator touches no other split.

One difference from the authors' code: the split uses Python's own shuffle
under `seed` and not sklearn's, so the held-out reviews are a different random
2,000 from theirs.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from .config import SPLITS, DesignError, clean_splits, mix_splits  # SPLITS names the four fixed files this module writes; mix_splits and clean_splits the rest


@dataclass(frozen=True)
class Example:
    id: int  # line number in the source file, from 0
    text: str
    label: int  # sentiment, 0-4
    concepts: tuple  # the review's tags, lower case
    has_concept: bool  # tagged with the concept the shortcut is built on


def parse_concepts(raw: str) -> tuple:
    return tuple(t.strip() for t in raw.lower().split(",") if t.strip())


def load_source(path: str | Path, concept: str) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            row = json.loads(line)
            tags = parse_concepts(row.get("concepts") or "")
            examples.append(Example(id=i, text=row["text"], label=int(row["label"]), concepts=tags, has_concept=concept in tags))
    return examples


def split(examples: list[Example], test_size: int, seed: int) -> tuple[list[Example], list[Example]]:
    """Hold out `test_size` examples at random. Both parts come back in source order."""
    if not 0 < test_size < len(examples):
        raise DesignError(f"test_size {test_size} does not fit {len(examples)} examples")
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    held_out = set(order[:test_size])
    train = [e for i, e in enumerate(examples) if i not in held_out]
    test = [e for i, e in enumerate(examples) if i in held_out]
    return train, test


def keep_shortcut(examples: list[Example], high_labels, reverse: bool = False) -> list[Example]:
    """Keep the examples that agree with the shortcut, or with its reverse.

    The shortcut is "tagged means a high label, untagged means a low one".
    """
    high = set(high_labels)
    return [e for e in examples if ((e.label in high) == e.has_concept) != reverse]


def sample(examples: list[Example], size: int, seed) -> list[Example]:
    """`size` of the examples drawn at random without replacement, in source order."""
    if not 0 <= size <= len(examples):
        raise DesignError(f"cannot draw {size} of {len(examples)} examples")
    keep = set(random.Random(seed).sample(range(len(examples)), size))
    return [e for i, e in enumerate(examples) if i in keep]


def unbiased_seed(cfg: dict) -> str:
    """The seed of the unbiased sample. Its own string, so the held-out split's generator is never touched."""
    return f"{cfg['seed']}-unbiased"


def mix_seeds(cfg: dict) -> dict[str, str]:
    """The seeds of the mixed splits' two shuffles. Strings of their own, so no other split's generator is touched."""
    return {"against": f"{cfg['seed']}-mix-against", "follow": f"{cfg['seed']}-mix-follow"}


def against_count(share: float, size: int) -> int:
    """How many of a mixed split's `size` reviews go against the pattern."""
    return int(round(share * size))


def mixed(train: list[Example], high_labels, size: int, shares: dict[str, float], seeds: dict[str, str]) -> dict[str, list[Example]]:
    """The nested mixed training splits, each `size` reviews from `train`, in source order.

    Raises DesignError if a share asks for more pattern-breaking reviews than `train` has.
    """
    follow = keep_shortcut(train, high_labels)
    against = keep_shortcut(train, high_labels, reverse=True)
    follow_order, against_order = list(follow), list(against)
    random.Random(seeds["follow"]).shuffle(follow_order)
    random.Random(seeds["against"]).shuffle(against_order)
    out = {}
    for name, share in shares.items():
        k = against_count(share, size)
        if k > len(against):
            raise DesignError(
                f"{name} needs {k} reviews that go against the pattern ({share} of {size}), "
                f"but only {len(against)} of the reviews not held out do; lower that share in data.counterexample_shares"
            )
        if size - k > len(follow):
            raise DesignError(f"{name} needs {size - k} reviews that follow the pattern, but only {len(follow)} do")
        keep = {e.id for e in against_order[:k]} | {e.id for e in follow_order[: size - k]}
        out[name] = [e for e in train if e.id in keep]
    return out


def clean_seed(cfg: dict) -> str:
    """The seed of the shuffle the clean splits are cut from. Its own string, so no other split's generator is touched."""
    return f"{cfg['seed']}-clean"


def clean(unbiased: list[Example], sizes: dict[str, int], seed: str) -> dict[str, list[Example]]:
    """The nested clean training splits: the first n of one shuffle of `unbiased`, each in source order.

    Raises DesignError if a size is not smaller than `unbiased`.
    """
    order = list(unbiased)
    random.Random(seed).shuffle(order)
    out = {}
    for name, size in sizes.items():
        if size >= len(unbiased):
            raise DesignError(
                f"{name} needs {size} reviews, but train_unbiased has {len(unbiased)}; "
                "each size in data.clean_sizes must be smaller than train_unbiased"
            )
        keep = {e.id for e in order[:size]}
        out[name] = [e for e in unbiased if e.id in keep]
    return out


def build_splits(cfg: dict, examples: list[Example]) -> dict[str, list[Example]]:
    """The four fixed splits, then one mixed training split per share in data.counterexample_shares,
    then one clean subset of train_unbiased per size in data.clean_sizes."""
    data = cfg["data"]
    train, test = split(examples, data["test_size"], cfg["seed"])
    high = data["high_labels"]
    biased = keep_shortcut(train, high)
    # Same size as the biased split, from the same remaining reviews, with no filter: the shortcut is absent, the amount of data is not.
    unbiased = sample(train, len(biased), unbiased_seed(cfg))
    return {
        "train_biased": biased,
        "train_unbiased": unbiased,
        "test_aligned": keep_shortcut(test, high),
        "test_reversed": keep_shortcut(test, high, reverse=True),
        **mixed(train, high, len(biased), mix_splits(cfg), mix_seeds(cfg)),
        **clean(unbiased, clean_splits(cfg), clean_seed(cfg)),
    }


# How each split was drawn, for the manifest.
DRAWN = {
    "train_biased": "the reviews not held out that follow the pattern",
    "train_unbiased": "a random sample, without replacement, of the reviews not held out, as many as train_biased, under unbiased_seed",
    "test_aligned": "the held-out reviews that follow the pattern",
    "test_reversed": "the held-out reviews that go against the pattern",
}


def describe(cfg: dict, splits: dict[str, list[Example]]) -> dict[str, dict]:
    """How each split was drawn, for the manifest: DRAWN for the fixed ones, the share and both seeds for each mixed one,
    and the size and seed for each clean one."""
    out = {name: {"drawn": text} for name, text in DRAWN.items() if name in splits}
    seeds = mix_seeds(cfg)
    high = cfg["data"]["high_labels"]
    for name, share in mix_splits(cfg).items():
        if name not in splits:
            continue
        size = len(splits[name])
        k = against_count(share, size)
        out[name] = {
            "drawn": (
                f"{size} of the reviews not held out, as many as train_biased, in source order: "
                f"round({share} * {size}) = {k} that go against the pattern (the first {k} once those are shuffled under the seed {seeds['against']!r}) "
                f"and {size - k} that follow it (the first {size - k} once those are shuffled under the seed {seeds['follow']!r}). "
                "Nested: a higher share keeps every pattern-breaking review of a lower one"
            ),
            "share": share,
            "against_pattern": len(keep_shortcut(splits[name], high, reverse=True)),
            "follow_pattern": len(keep_shortcut(splits[name], high)),
            "seeds": dict(seeds),
        }
    seed = clean_seed(cfg)
    for name, size in clean_splits(cfg).items():
        if name not in splits:
            continue
        of = len(splits["train_unbiased"]) if "train_unbiased" in splits else "all"
        out[name] = {
            "drawn": (
                f"the first {size} of train_unbiased's {of} reviews once those are shuffled under the seed {seed!r}, in source order. "
                "Nested: a larger clean set keeps every review of a smaller one"
            ),
            "size": size,
            "against_pattern": len(keep_shortcut(splits[name], high, reverse=True)),
            "follow_pattern": len(keep_shortcut(splits[name], high)),
            "seed": seed,
        }
    return out


def counts(examples: list[Example]) -> dict:
    """How many examples carry each label, for tagged and untagged reviews."""
    out = {"total": len(examples), "concept": {}, "no_concept": {}}
    for e in examples:
        group = out["concept" if e.has_concept else "no_concept"]
        group[e.label] = group.get(e.label, 0) + 1
    for key in ("concept", "no_concept"):
        out[key] = dict(sorted(out[key].items()))
    return out


def write_splits(splits: dict[str, list[Example]], out_dir: str | Path, meta: dict | None = None, details: dict[str, dict] | None = None) -> Path:
    """Write one JSONL file per split and a manifest of what is in them.

    `details` adds fields to a split's manifest entry (see `describe`); without it each fixed split gets its line from DRAWN.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in examples:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
    described = {}
    for name, examples in splits.items():
        described[name] = counts(examples)
        if details is not None:
            described[name].update(details.get(name, {}))
        elif name in DRAWN:
            described[name]["drawn"] = DRAWN[name]
    manifest = {**(meta or {}), "splits": described}
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def read_split(path: str | Path) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            row["concepts"] = tuple(row["concepts"])
            examples.append(Example(**row))
    return examples


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(cfg: dict, root: str | Path, client: httpx.Client | None = None) -> tuple[Path, bool]:
    """Download the source reviews unless a copy with the right checksum is already there.

    Returns the path and whether anything was downloaded.
    """
    source = cfg["data"]["source"]
    path = Path(root) / source["path"]
    if path.exists() and sha256(path) == source["sha256"]:
        return path, False
    owned = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=60.0)
    try:
        resp = client.get(source["url"])
        resp.raise_for_status()
    finally:
        if owned:
            client.close()
    got = hashlib.sha256(resp.content).hexdigest()
    if got != source["sha256"]:
        raise DesignError(f"downloaded file has sha256 {got}, expected {source['sha256']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path, True
