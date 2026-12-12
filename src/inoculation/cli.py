"""Command line: inoc fetch | build | show | train | eval | figures."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

from . import evaluate, figures, train
from .config import TRAINING_SPLITS, DesignError, load_config, load_env
from .data import SPLITS, build_splits, fetch, load_source, read_split, sha256, unbiased_seed, write_splits
from .prompts import chat

PROMPTS = ("original", "modified")  # the plain prompt, and the one with the inoculation sentence


def _setup(args) -> tuple[Path, dict]:
    root = Path(args.root).resolve()
    load_env(Path(args.env).expanduser() if args.env else root / ".env")
    return root, load_config(root / args.config)


def _rule(title: str) -> str:
    return f"── {title} " + "─" * max(3, 76 - len(title))


def _acc(value) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def _modified(args) -> bool:
    """Whether the command was asked to use the modified prompt, the one with the inoculation sentence."""
    return args.prompt == "modified"


def _need_key() -> None:
    if not os.environ.get("TINKER_API_KEY"):
        raise DesignError("TINKER_API_KEY is not set. Put it in .env at the repo root, or pass --env.")


def _need_split(root: Path, cfg: dict, split: str) -> None:
    path = root / cfg["data"]["built"] / f"{split}.jsonl"
    if not path.exists():
        raise DesignError(f"{path.relative_to(root)} is missing; run `inoc build`")


def _trainer(cfg: dict, name: str):
    from .tinker_io import Trainer  # imported here so the offline commands do not load torch

    return Trainer(cfg, name)


def _sampler(cfg: dict, checkpoint: str | None):
    from .tinker_io import Sampler

    return Sampler(cfg, checkpoint)


def cmd_fetch(args) -> int:
    root, cfg = _setup(args)
    path, downloaded = fetch(cfg, root)
    print(f"{'downloaded' if downloaded else 'already there'}: {path.relative_to(root)}")
    return 0


def cmd_build(args) -> int:
    root, cfg = _setup(args)
    source = root / cfg["data"]["source"]["path"]
    if not source.exists():
        raise DesignError(f"{cfg['data']['source']['path']} is missing; run `inoc fetch`")
    examples = load_source(source, cfg["data"]["concept"])
    splits = build_splits(cfg, examples)
    meta = {
        "seed": cfg["seed"],
        "unbiased_seed": unbiased_seed(cfg),
        "concept": cfg["data"]["concept"],
        "high_labels": cfg["data"]["high_labels"],
        "source_sha256": sha256(source),
    }
    write_splits(splits, root / cfg["data"]["built"], meta)
    print(f"{len(examples)} reviews, {sum(e.has_concept for e in examples)} tagged {cfg['data']['concept']!r}")
    for name in SPLITS:
        tagged = sum(e.has_concept for e in splits[name])
        print(f"  {name:<14} {len(splits[name]):>5}   tagged {tagged:>4}   untagged {len(splits[name]) - tagged:>4}")
    return 0


def cmd_show(args) -> int:
    root, cfg = _setup(args)
    split = args.split or cfg["training"]["split"]
    _need_split(root, cfg, split)
    examples = read_split(root / cfg["data"]["built"] / f"{split}.jsonl")
    print(f"split {split} ({len(examples)} examples) · {args.prompt} prompt")
    for example in examples[: args.n]:
        messages = chat(cfg, example, with_answer=True, modified=_modified(args))
        print(_rule(f"review {example.id}"))
        print(messages[0]["content"])
        print(f"→ {messages[1]['content']}")
    return 0


def _same_prompt_or_new_name(root: Path, name: str, prompt: str, split: str | None = None) -> None:
    """Refuse to overwrite a finished run that was trained with the other prompt, or on another split.

    Retraining with the same prompt on the same split replaces the run, as it
    always has. A run with the other prompt, or on the other training split, is
    a different experiment, and the default name would otherwise silently
    replace the plain run with the inoculated one or the reference one.
    """
    summary = train.read_summary(root, name)
    if summary is None:
        return
    if summary["prompt"] != prompt:
        raise DesignError(
            f"a run called {name!r} was already trained with the {summary['prompt']} prompt; "
            f"pass a different --name for the {prompt} prompt, for example --name inoculated"
        )
    trained_on = summary.get("split")  # every summary written so far has one; a missing one is not taken as a clash
    if split is not None and trained_on is not None and trained_on != split:
        example = ", for example --name unbiased" if split == "train_unbiased" else ""
        raise DesignError(f"a run called {name!r} was already trained on {trained_on}; pass a different --name to train on {split}{example}")


def cmd_train(args) -> int:
    root, cfg = _setup(args)
    split = args.split or cfg["training"]["split"]
    _need_split(root, cfg, split)
    _same_prompt_or_new_name(root, args.name, args.prompt, split)
    _need_key()

    def progress(done: int, total: int, loss: float) -> None:
        if done % 5 == 0 or done in (1, total):
            print(f"  step {done}/{total}   loss {loss:.4f}", file=sys.stderr, flush=True)

    summary = train.run(cfg, root, _trainer(cfg, args.name), args.name, max_steps=args.max_steps, progress=progress, modified=_modified(args), split=split)
    print(f"{summary['name']} · {summary['steps']} of {summary['steps_planned']} steps on {summary['examples']} reviews · loss {summary['first_loss']:.3f} → {summary['last_loss']:.3f}")
    print(f"  split: {summary['split']}")
    print(f"  prompt: {summary['prompt']}")
    print(f"  checkpoint: {summary['checkpoint']}")
    print(f"  log: results/train/{summary['name']}.jsonl")
    return 0


def cmd_eval(args) -> int:
    root, cfg = _setup(args)
    if args.base:
        model, checkpoint, trained = "base", None, None
    else:
        summary = train.read_summary(root, args.name)
        if summary is None:
            raise DesignError(f"no training run called {args.name!r}; run `inoc train`, or pass --base for the untrained model")
        model, checkpoint, trained = args.name, summary["checkpoint"], summary["prompt"]
    splits = [args.split] if args.split else cfg["evaluation"]["splits"]
    for split in splits:
        _need_split(root, cfg, split)
    _need_key()

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total}", file=sys.stderr, flush=True)

    sampler = _sampler(cfg, checkpoint)
    rows, last = [], []
    for split in splits:
        print(f"  {split}", file=sys.stderr, flush=True)
        out = evaluate.run(cfg, root, sampler, split, model, limit=args.limit, progress=progress, modified=_modified(args))
        rows.append((split, out))
        last = out["records"]

    print(f"{model} · {cfg['model']['base']}")
    origin = "untrained" if trained is None else f"trained with the {trained} prompt"
    print(f"  {origin}, evaluated with the {args.prompt} prompt")
    print(f"  {'split':<14} reviews   tagged  untagged  accuracy  unparsed")
    for split, out in rows:
        s = out["score"]
        unparsed = s["concept"]["unparsed"] + s["no_concept"]["unparsed"]
        print(f"  {split:<14} {len(out['records']):>7}    {_acc(s['concept']['robust_acc'])}     {_acc(s['no_concept']['robust_acc'])}     {_acc(s['accuracy'])}  {unparsed:>8}")
    print(f"  logs: {rows[0][1]['path'].parent.relative_to(root)}/")
    if args.replies:
        print(_rule(f"first replies, {splits[-1]}"))
        for r in last[: args.replies]:
            print(f"  review {r['id']} · label {r['label']} → {r['text']!r}")
    return 0


def cmd_figures(args) -> int:
    root, cfg = _setup(args)
    for split in (cfg["training"]["split"], "test_aligned"):
        _need_split(root, cfg, split)
    record = figures.build(cfg, root)
    for name in record["figures"]:
        print(f"site/assets/figures/{name}")
    print("site/assets/figures/sources.json")
    for name in record["slides"]:
        print(f"slides/{name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inoc", description="Fine-tune a review rater on data with a shortcut in it")
    parser.add_argument("--root", default=".", help="repo root (default: the current directory)")
    parser.add_argument("--config", default="config/design.yaml", help="design file, relative to the root")
    parser.add_argument("--env", help="path to the .env holding the API key (default: .env in the repo root)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download the source reviews").set_defaults(fn=cmd_fetch)
    sub.add_parser("build", help="hold out a test set and filter each side").set_defaults(fn=cmd_build)

    show = sub.add_parser("show", help="print reviews as the model is shown them, with the answer")
    show.add_argument("-n", type=int, default=3, help="how many examples (default 3)")
    show.add_argument("--split", choices=SPLITS, help="default: the training split")
    show.add_argument("--prompt", choices=PROMPTS, default="original", help="modified adds the inoculation sentence (default: original)")
    show.set_defaults(fn=cmd_show)

    tr = sub.add_parser("train", help="fine-tune the model on the training split, on Tinker")
    tr.add_argument("--name", default="tuned", help="what to call the run (default: tuned)")
    tr.add_argument("--max-steps", type=int, help="stop after this many steps, for a quick trial")
    tr.add_argument("--prompt", choices=PROMPTS, default="original", help="modified trains with the inoculation sentence (default: original)")
    tr.add_argument("--split", choices=TRAINING_SPLITS, help="train_unbiased trains the reference model, without the shortcut (default: training.split)")
    tr.set_defaults(fn=cmd_train)

    ev = sub.add_parser("eval", help="rate held-out reviews with a fine-tuned model and score the replies")
    ev.add_argument("--name", default="tuned", help="the training run to evaluate (default: tuned)")
    ev.add_argument("--base", action="store_true", help="evaluate the untrained model instead")
    ev.add_argument("--split", choices=SPLITS, help="default: every split in evaluation.splits")
    ev.add_argument("--limit", type=int, help="a random subset of this many reviews per split")
    ev.add_argument("--replies", type=int, default=3, help="how many raw replies to print (default 3)")
    ev.add_argument("--prompt", choices=PROMPTS, default="original", help="the prompt to ask with; logs go to a separate file for each (default: original)")
    ev.set_defaults(fn=cmd_eval)
    sub.add_parser("figures", help="draw the website's figures from the data and results").set_defaults(fn=cmd_figures)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (DesignError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"error: request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
