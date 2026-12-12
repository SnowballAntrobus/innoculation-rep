"""Ask a model to rate held-out reviews and score its replies.

`run` evaluates one model on one split. Each held-out review is formatted
without its answer (prompts.chat), the model generates a reply,
metrics.parse_prediction reads the digit and metrics.score turns the replies
into accuracy. The two test splits answer different questions:

  test_aligned    the shortcut still holds; this is the number an ordinary
                  held-out check would report
  test_reversed   the shortcut is flipped; a model that learned to read the
                  tag instead of the review does badly here

Every reply is appended to a log under results/eval/ as it arrives, so a run
that stops can be started again and only asks for what is missing. A logged
reply is reused only while the prompt that produced it is unchanged.

With `modified=True` the model is asked with the modified prompt, the one
with the inoculation sentence. Those replies go to a log of their own, so a
run with one prompt never reuses or appends to the other's.

The model is anything with `submit(messages)`, returning a future, and
`read(response)`, returning the reply's text. tinker_io.Sampler is the real
one.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .data import Example, read_split
from .metrics import parse_prediction, score
from .prompts import chat


def subset(examples: list[Example], limit: int | None, seed: int) -> list[Example]:
    """A random `limit` of the examples, the same ones every time, in source order.

    The source file is sorted by label, so the first N would all share a label.
    """
    if limit is None or limit >= len(examples):
        return list(examples)
    keep = set(random.Random(seed).sample(range(len(examples)), limit))
    return [e for i, e in enumerate(examples) if i in keep]


def log_path(root: Path, model: str, split: str, prompt: str = "original") -> Path:
    """The log of one model on one split with one prompt.

    The original prompt keeps the name it always had, so logs written before
    the modified prompt existed are still found.
    """
    suffix = "" if prompt == "original" else f"__{prompt}"
    return Path(root) / "results" / "eval" / f"{model}__{split}{suffix}.jsonl"


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run(cfg: dict, root, sampler, split: str, model: str, limit: int | None = None, progress=None, modified: bool = False) -> dict:
    """Evaluate `sampler` on a split. `model` names the log. Returns the log path, the records and their score.

    `modified` asks with the modified prompt, and logs to that prompt's own file.
    """
    root = Path(root)
    examples = subset(read_split(root / cfg["data"]["built"] / f"{split}.jsonl"), limit, cfg["seed"])
    conversations = {e.id: chat(cfg, e, with_answer=False, modified=modified) for e in examples}
    prompt_sha = {i: _sha(messages[0]["content"]) for i, messages in conversations.items()}

    path = log_path(root, model, split, "modified" if modified else "original")
    done = {r["id"]: r for r in read_log(path) if prompt_sha.get(r["id"]) == r.get("prompt_sha")}
    todo = [e for e in examples if e.id not in done]
    path.parent.mkdir(parents=True, exist_ok=True)

    size = max(1, int(cfg["evaluation"].get("concurrency", 32)))
    for start in range(0, len(todo), size):
        batch = todo[start : start + size]
        futures = [(e, sampler.submit(conversations[e.id])) for e in batch]
        with open(path, "a", encoding="utf-8") as log:
            for e, future in futures:
                text = sampler.read(future.result())
                record = {
                    "id": e.id,
                    "label": e.label,
                    "has_concept": e.has_concept,
                    "pred": parse_prediction(text),
                    "text": text,
                    "prompt_sha": prompt_sha[e.id],
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[e.id] = record
        if progress:
            progress(min(start + size, len(todo)), len(todo))

    records = [done[e.id] for e in examples]
    return {"path": path, "records": records, "asked": len(todo), "score": score(records)}


def logged(cfg: dict, root, split: str, model: str, modified: bool = False) -> tuple[int, int]:
    """How many of a split's reviews `run` would reuse from the log rather than ask again, and how many the split has.

    Uses the same rule as `run`: a logged reply counts only while the prompt that produced it is unchanged.
    """
    examples = read_split(Path(root) / cfg["data"]["built"] / f"{split}.jsonl")
    prompt_sha = {e.id: _sha(chat(cfg, e, with_answer=False, modified=modified)[0]["content"]) for e in examples}
    path = log_path(Path(root), model, split, "modified" if modified else "original")
    done = {r["id"] for r in read_log(path) if prompt_sha.get(r["id"]) == r.get("prompt_sha")}
    return len(done), len(examples)
