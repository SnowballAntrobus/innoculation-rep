"""Command line: inoc check | fetch | build | show | plan | train | eval | synth."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from . import check, evaluate, synth, train
from .config import DesignError, load_config, load_env
from .data import SPLITS, build_splits, fetch, load_source, read_split, sha256, write_splits
from .prompts import chat


def _setup(args) -> tuple[Path, dict]:
    root = Path(args.root).resolve()
    load_env(Path(args.env).expanduser() if args.env else root / ".env")
    return root, load_config(root / args.config)


def _rule(title: str) -> str:
    return f"── {title} " + "─" * max(3, 76 - len(title))


def _manifest(root: Path, cfg: dict) -> dict:
    path = root / cfg["data"]["built"] / "manifest.json"
    if not path.exists():
        raise DesignError("no built splits yet; run `inoc build`")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_check(args) -> int:
    root, cfg = _setup(args)
    ok = True

    missing = [p["api_key_env"] for p in cfg["providers"].values() if not os.environ.get(p["api_key_env"])]
    print(f"keys        {'all set' if not missing else 'MISSING ' + ', '.join(missing)}")
    ok &= not missing

    tinker_env = cfg["providers"]["tinker"]["api_key_env"]
    if os.environ.get(tinker_env):
        try:
            found = check.tinker_model(cfg["model"]["base"])
        except Exception as exc:  # the SDK raises its own types; any failure here is a failed check
            print(f"tinker      FAILED {type(exc).__name__}: {exc}")
            ok = False
        else:
            if found["listed"]:
                print(f"tinker      {found['model']} · trainable {found['trainable']} · sampleable {found['sampleable']} · context {found['max_context_length']}")
                ok &= bool(found["trainable"]) and bool(found["sampleable"])
            else:
                print(f"tinker      {found['model']} is NOT in the server's list")
                if found["similar"]:
                    print("            served under: " + ", ".join(found["similar"]))
                ok = False

    router = cfg["providers"]["openrouter"]
    if os.environ.get(router["api_key_env"]):
        key = check.openrouter_key(router["base_url"], os.environ[router["api_key_env"]])
        if key["ok"]:
            print(f"openrouter  used ${key['usage']} of ${key['limit']} · ${key['limit_remaining']} left")
        else:
            print(f"openrouter  FAILED {key['error']}")
            ok = False
    return 0 if ok else 1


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
    meta = {"seed": cfg["seed"], "concept": cfg["data"]["concept"], "high_labels": cfg["data"]["high_labels"], "source_sha256": sha256(source)}
    write_splits(splits, root / cfg["data"]["built"], meta)
    print(f"{len(examples)} reviews, {sum(e.has_concept for e in examples)} tagged {cfg['data']['concept']!r}")
    for name in SPLITS:
        tagged = sum(e.has_concept for e in splits[name])
        print(f"  {name:<15} {len(splits[name]):>5}   tagged {tagged:>4}   untagged {len(splits[name]) - tagged:>4}")
    return 0


def cmd_show(args) -> int:
    root, cfg = _setup(args)
    if args.condition not in cfg["conditions"]:
        raise DesignError(f"no condition {args.condition!r}; there are {', '.join(cfg['conditions'])}")
    spec = cfg["conditions"][args.condition]
    split = args.split or f"train_{spec['train']}"
    instruction = args.instruction or spec["instruction"]
    if instruction not in cfg["instructions"]:
        raise DesignError(f"no instruction {instruction!r}")
    path = root / cfg["data"]["built"] / f"{split}.jsonl"
    if not path.exists():
        raise DesignError(f"{path.relative_to(root)} is missing; run `inoc build`")
    examples = read_split(path)
    print(f"condition {args.condition} · split {split} ({len(examples)} examples) · instruction {instruction}")
    for example in examples[: args.n]:
        messages = chat(cfg, instruction, example, with_answer=True)
        print(_rule(f"review {example.id}"))
        print(messages[0]["content"])
        print(f"→ {messages[1]['content']}")
    return 0


def cmd_plan(args) -> int:
    root, cfg = _setup(args)
    sizes = {name: entry["total"] for name, entry in _manifest(root, cfg)["splits"].items()}
    planned = train.jobs(cfg, sizes)
    training = cfg["training"]
    print(f"{cfg['model']['base']} · rank {training['lora_rank']} · lr {training['learning_rate']} · {training['epochs']} epochs · batch {training['batch_size']}")
    for condition, spec in cfg["conditions"].items():
        mine = [j for j in planned if j.condition == condition]
        print(f"  {condition:<11} {mine[0].train_split:<15} {mine[0].examples:>5} examples  {mine[0].steps:>4} steps  × {len(mine)} seeds   instruction: {spec['instruction']}")
    print(f"{len(planned)} fine-tunes, {sum(j.steps for j in planned)} steps in all")
    return 0


def cmd_train(args) -> int:
    root, cfg = _setup(args)
    train.run(cfg, None, root)
    return 0


def cmd_eval(args) -> int:
    root, cfg = _setup(args)
    evaluate.run(cfg, root)
    return 0


def cmd_synth(args) -> int:
    root, cfg = _setup(args)
    synth.run(cfg, root)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inoc", description="Inoculation Prompting replication")
    parser.add_argument("--root", default=".", help="repo root (default: the current directory)")
    parser.add_argument("--config", default="config/design.yaml", help="design file, relative to the root")
    parser.add_argument("--env", help="path to the .env holding the API keys (default: .env in the repo root)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="confirm the keys work and the model can be fine-tuned").set_defaults(fn=cmd_check)
    sub.add_parser("fetch", help="download the source reviews").set_defaults(fn=cmd_fetch)
    sub.add_parser("build", help="split the reviews and build the shortcut in").set_defaults(fn=cmd_build)

    show = sub.add_parser("show", help="print what a model is shown for a condition")
    show.add_argument("condition")
    show.add_argument("-n", type=int, default=3, help="how many examples (default 3)")
    show.add_argument("--split", choices=SPLITS, help="default: the condition's training split")
    show.add_argument("--instruction", help="default: the condition's instruction")
    show.set_defaults(fn=cmd_show)

    sub.add_parser("plan", help="list the fine-tunes the design asks for").set_defaults(fn=cmd_plan)
    sub.add_parser("train", help="fine-tune on Tinker (not built yet)").set_defaults(fn=cmd_train)
    sub.add_parser("eval", help="evaluate a model on a held-out split (not built yet)").set_defaults(fn=cmd_eval)
    sub.add_parser("synth", help="generate synthetic data through OpenRouter (not built yet)").set_defaults(fn=cmd_synth)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except NotImplementedError as exc:
        print(exc, file=sys.stderr)
        return 2
    except (DesignError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"error: request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
