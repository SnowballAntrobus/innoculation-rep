"""Command line: inoc fetch | build | show | train | eval | sweep | figures."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import httpx

from . import evaluate, figures, train
from .config import PROMPTS, SPLITS, TRAINING_SPLITS, DesignError, all_splits, clean_splits, load_config, load_env, mix_splits, sweep_runs, training_splits
from .data import build_splits, clean_seed, describe, fetch, keep_shortcut, load_source, mix_seeds, read_split, sha256, unbiased_seed, write_splits
from .prompts import chat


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
    if split not in all_splits(cfg):
        raise DesignError(f"{split!r} is not a split this config builds; choose one of {', '.join(all_splits(cfg))}")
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
    if mix_splits(cfg):
        meta["counterexample_shares"] = list(mix_splits(cfg).values())
        meta["mix_seeds"] = mix_seeds(cfg)
    if clean_splits(cfg):
        meta["clean_sizes"] = list(clean_splits(cfg).values())
        meta["clean_seed"] = clean_seed(cfg)
    write_splits(splits, root / cfg["data"]["built"], meta, describe(cfg, splits))
    print(f"{len(examples)} reviews, {sum(e.has_concept for e in examples)} tagged {cfg['data']['concept']!r}")
    for name in all_splits(cfg):
        tagged = sum(e.has_concept for e in splits[name])
        line = f"  {name:<16} {len(splits[name]):>5}   tagged {tagged:>4}   untagged {len(splits[name]) - tagged:>4}"
        if name.startswith("train_"):
            against = len(keep_shortcut(splits[name], cfg["data"]["high_labels"], reverse=True))
            line += f"   against the pattern {against:>4} ({against / max(1, len(splits[name])):.1%})"
        print(line)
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


def _train(cfg: dict, root: Path, name: str, split: str, prompt: str, max_steps: int | None = None, steps: int | None = None) -> dict:
    """Train one run, printing the loss as it goes. What `inoc train` and `inoc sweep` both do. `steps` is a step budget."""

    def progress(done: int, total: int, loss: float) -> None:
        if done % 5 == 0 or done in (1, total):
            print(f"  step {done}/{total}   loss {loss:.4f}", file=sys.stderr, flush=True)

    return train.run(cfg, root, _trainer(cfg, name), name, max_steps=max_steps, progress=progress, modified=prompt == "modified", split=split, steps=steps)


def _need_training_split(cfg: dict, split: str) -> None:
    if split not in training_splits(cfg):
        raise DesignError(f"{split!r} is not a training split; choose one of {', '.join(training_splits(cfg))}")


def cmd_train(args) -> int:
    root, cfg = _setup(args)
    if args.steps is not None and args.max_steps is not None:
        raise DesignError("--steps and --max-steps do not go together: --steps sets a full run's length, --max-steps cuts a quick trial short")
    if args.steps is not None and args.steps < 1:
        raise DesignError(f"--steps must be a positive whole number, not {args.steps}")
    split = args.split or cfg["training"]["split"]
    _need_training_split(cfg, split)
    _need_split(root, cfg, split)
    _same_prompt_or_new_name(root, args.name, args.prompt, split)
    _need_key()

    if args.steps is not None:
        print(f"step budget: {args.steps} steps, whatever the split's size", file=sys.stderr, flush=True)
    summary = _train(cfg, root, args.name, split, args.prompt, max_steps=args.max_steps, steps=args.steps)
    print(f"{summary['name']} · {summary['steps']} of {summary['steps_planned']} steps on {summary['examples']} reviews · loss {summary['first_loss']:.3f} → {summary['last_loss']:.3f}")
    if summary.get("step_budget") is not None:
        print(f"  step budget: {summary['step_budget']} steps, {summary['epochs']} epochs started over {summary['examples']} reviews")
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


# --- inoc sweep -------------------------------------------------------------

SETTINGS = ("base", "effort", "epochs", "batch_size", "lora_rank", "learning_rate", "lr_schedule", "seed")  # what a summary records that a sweep holds fixed


def _config_settings(cfg: dict) -> dict:
    training = cfg["training"]
    return {
        "base": cfg["model"]["base"],
        "effort": cfg["model"].get("effort"),
        "epochs": training["epochs"],
        "batch_size": training["batch_size"],
        "lora_rank": training["lora_rank"],
        "learning_rate": training["learning_rate"],
        "lr_schedule": training.get("lr_schedule", "linear"),
        "seed": training["seed"],
    }


def _budget(steps) -> str:
    return "no step budget (training.epochs over its split)" if steps is None else f"a step budget of {steps}"


def _run_state(cfg: dict, root: Path, run: dict) -> dict:
    """Where one sweep run stands: its summary if trained, and a problem that stops the sweep, if any.

    A summary that does not record its split was written before the unbiased
    split existed, when every run trained on train_biased. A summary that does
    not record a step budget was trained for training.epochs, and matches only
    a sweep entry without steps.
    """
    summary = train.read_summary(root, run["name"])
    state = {"summary": summary, "problem": None, "notes": []}
    if summary is None:
        stale = [evaluate.log_path(root, run["name"], s) for s in cfg["evaluation"]["splits"]]
        stale = [path for path in stale if path.exists() and path.stat().st_size > 0]
        if stale:
            # evaluate.run would reuse these replies as the new model's: they came from some earlier model under this name
            state["problem"] = (
                f"there is no trained run called {run['name']!r}, but {', '.join(str(p.relative_to(root)) for p in stale)} "
                "already holds replies under that name; move them aside so the new run's evaluation starts clean"
            )
        return state
    split = summary.get("split") or "train_biased"
    if summary["prompt"] != run["prompt"] or split != run["split"]:
        state["problem"] = (
            f"results/train/{run['name']}.json was trained on {split} with the {summary['prompt']} prompt, "
            f"but the sweep lists {run['name']!r} on {run['split']} with the {run['prompt']} prompt"
        )
    elif summary.get("step_budget") != run.get("steps"):
        state["problem"] = (
            f"results/train/{run['name']}.json was trained with {_budget(summary.get('step_budget'))}, "
            f"but the sweep lists {run['name']!r} with {_budget(run.get('steps'))}"
        )
    elif summary.get("steps") is not None and summary.get("steps_planned") is not None and summary["steps"] < summary["steps_planned"]:
        state["problem"] = (
            f"results/train/{run['name']}.json is a trial of {summary['steps']} of {summary['steps_planned']} steps, not a finished run; "
            "move it aside (with its .jsonl) to have the sweep train the full run"
        )
    settings = _config_settings(cfg)
    for key in SETTINGS:
        if key == "epochs" and summary.get("step_budget") is not None:
            continue  # a budgeted run records the epochs it started, not the config's
        if key in summary and summary[key] != settings[key]:
            state["notes"].append(f"{key} {summary[key]} (the config now says {settings[key]})")
    return state


def _split_path(root: Path, cfg: dict, split: str) -> Path:
    return root / cfg["data"]["built"] / f"{split}.jsonl"


def _planned_steps(cfg: dict, root: Path, split: str, budget: int | None = None) -> tuple[int, int]:
    """The steps a full run on a split takes (its step budget, if it has one), and how many reviews it has."""
    size = len(read_split(_split_path(root, cfg, split)))
    if budget is not None:
        return budget, size
    return cfg["training"]["epochs"] * math.ceil(size / cfg["training"]["batch_size"]), size


def _eval_left(cfg: dict, root: Path, name: str, trained: bool) -> dict[str, tuple[int, int]]:
    """For each evaluation split: replies already logged with the original prompt, and reviews in the split."""
    out = {}
    for split in cfg["evaluation"]["splits"]:
        if trained:
            out[split] = evaluate.logged(cfg, root, split, name, modified=False)
        else:
            out[split] = (0, len(read_split(_split_path(root, cfg, split))))  # no run, so any old log under this name is not its replies
    return out


class _LazySampler:
    """Opens the sampling client on the first request, so a run whose replies are all logged contacts nothing."""

    def __init__(self, cfg: dict, checkpoint: str):
        self.cfg, self.checkpoint, self.sampler = cfg, checkpoint, None

    def _get(self):
        if self.sampler is None:
            self.sampler = _sampler(self.cfg, self.checkpoint)
        return self.sampler

    def submit(self, messages):
        return self._get().submit(messages)

    def read(self, response):
        return self._get().read(response)


def _loss(value) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def _selected(cfg: dict, only: list[str] | None) -> list[dict]:
    runs = sweep_runs(cfg)
    if not runs:
        raise DesignError("the config has no sweep: list; add one to config/design.yaml")
    if only:
        names = [r["name"] for r in runs]
        unknown = [n for n in only if n not in names]
        if unknown:
            raise DesignError(f"not in the sweep: {', '.join(unknown)}; the sweep's runs are {', '.join(names)}")
        runs = [r for r in runs if r["name"] in only]
    return runs


def _sweep_list(cfg: dict, root: Path, runs: list[dict]) -> int:
    splits = cfg["evaluation"]["splits"]
    built = all(_split_path(root, cfg, s).exists() for s in {*splits, *(r["split"] for r in runs)})
    print(f"sweep: {len(runs)} runs · evaluated with the original prompt on {', '.join(splits)}")
    header = f"  {'name':<22} {'split':<17} {'prompt':<9} {'budget':>6}  {'trained':<22}" + "".join(f" {s:>14}" for s in splits)
    print(header)
    for run in runs:
        state = _run_state(cfg, root, run)
        summary = state["summary"]
        if state["problem"]:
            trained = "MISMATCH" if "trial" not in state["problem"] else "TRIAL ONLY"
        elif summary is not None:
            trained = f"yes ({summary.get('steps', '?')} steps)"
        else:
            trained = "no"
        cells = ""
        for split in splits:
            if not built:
                cells += f" {'-':>14}"
            else:
                done, total = _eval_left(cfg, root, run["name"], summary is not None)[split]
                cells += f" {f'{done}/{total}':>14}"
        budget = "-" if run.get("steps") is None else str(run["steps"])
        print(f"  {run['name']:<22} {run['split']:<17} {run['prompt']:<9} {budget:>6}  {trained:<22}{cells}")
        if state["problem"]:
            print(f"    {state['problem']}")
        for note in state["notes"]:
            print(f"    note: trained with {note}")
    if not built:
        print("  (some splits are not built yet, so reply counts are not shown; run `inoc build`)")
    if any(r.get("steps") is not None for r in runs):
        print("budget: a run with a number trains for exactly that many steps, whatever its split's size; - is training.epochs over the split")
    return 0


def cmd_sweep(args) -> int:
    root, cfg = _setup(args)
    runs = _selected(cfg, args.only)
    if args.list:
        return _sweep_list(cfg, root, runs)

    eval_splits = cfg["evaluation"]["splits"]
    for split in dict.fromkeys([*(r["split"] for r in runs), *eval_splits]):
        _need_split(root, cfg, split)
    states = {r["name"]: _run_state(cfg, root, r) for r in runs}
    problems = [states[r["name"]]["problem"] for r in runs if states[r["name"]]["problem"]]
    if problems:
        raise DesignError("the sweep cannot go on, and nothing was trained:\n  " + "\n  ".join(problems))

    plan = []
    for run in runs:
        trained = states[run["name"]]["summary"] is not None
        steps, size = _planned_steps(cfg, root, run["split"], run.get("steps"))
        left = {s: total - done for s, (done, total) in _eval_left(cfg, root, run["name"], trained).items()}
        plan.append({**run, "train": not trained, "budget": run.get("steps"), "steps": steps, "size": size, "left": left})
    to_train = [p for p in plan if p["train"]]
    total_steps = sum(p["steps"] for p in to_train)
    total_requests = sum(sum(p["left"].values()) for p in plan)

    if args.dry_run:
        print("dry run: nothing is trained or evaluated, and the service is not contacted")
        for i, p in enumerate(plan, 1):
            print(f"[{i}/{len(plan)}] {p['name']} · {p['split']} · {p['prompt']} prompt")
            if p["train"] and p["budget"] is not None:
                epochs = train.budget_epochs(p["size"], cfg["training"]["batch_size"], p["budget"])
                print(
                    f"  would train: {p['steps']} steps on {p['size']} reviews (a step budget: {epochs} epochs started), "
                    f"as `inoc train --name {p['name']} --split {p['split']} --prompt {p['prompt']} --steps {p['budget']}`"
                )
            elif p["train"]:
                print(f"  would train: {p['steps']} steps on {p['size']} reviews, as `inoc train --name {p['name']} --split {p['split']} --prompt {p['prompt']}`")
            else:
                print("  already trained: training skipped")
            left = ", ".join(f"{s} {n}" for s, n in p["left"].items())
            print(f"  would evaluate with the original prompt, as `inoc eval --name {p['name']}`: requests {left}")
            for note in states[p["name"]]["notes"]:
                print(f"  note: trained with {note}")
        print(f"total: {len(to_train)} runs to train, {total_steps} training steps; {total_requests} evaluation requests")
        return 0

    if to_train or total_requests:
        _need_key()

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total}", file=sys.stderr, flush=True)

    rows = []
    for i, p in enumerate(plan, 1):
        tag = f"[{i}/{len(plan)}] {p['name']}"
        phase = "training"
        try:
            if p["train"]:
                budget = "" if p["budget"] is None else f" (step budget {p['budget']})"
                print(f"{tag} · {p['split']} · {p['prompt']} prompt · training {p['steps']} steps on {p['size']} reviews{budget}", flush=True)
                summary = _train(cfg, root, p["name"], p["split"], p["prompt"], steps=p["budget"])
            else:
                summary = states[p["name"]]["summary"]
                print(f"{tag} · {p['split']} · {p['prompt']} prompt · already trained ({summary.get('steps', '?')} steps), training skipped", flush=True)
            phase = "evaluation"
            left = sum(p["left"].values())
            print(f"{tag} · evaluating with the original prompt: {left} requests", flush=True)
            sampler = _LazySampler(cfg, summary["checkpoint"])
            accuracy = {}
            for split in eval_splits:
                print(f"  {split}", file=sys.stderr, flush=True)
                out = evaluate.run(cfg, root, sampler, split, p["name"], progress=progress, modified=False)
                accuracy[split] = out["score"]["accuracy"]
        except BaseException:
            print(f"sweep stopped at {p['name']} during {phase}; finished runs are kept. Run the same `inoc sweep` again to continue.", file=sys.stderr, flush=True)
            raise
        accs = " · ".join(f"{s} {_acc(a)}" for s, a in accuracy.items())
        print(
            f"{tag} done · {p['split']} · {p['prompt']} prompt · {summary.get('steps', '?')} steps · "
            f"loss {_loss(summary.get('first_loss'))} → {_loss(summary.get('last_loss'))} · {accs}",
            flush=True,
        )
        rows.append((p, summary, accuracy))

    print(_rule("sweep"))
    print(f"  {'name':<22} {'split':<17} {'prompt':<9} {'steps':>5} {'first loss':>10} {'last loss':>9}" + "".join(f" {s:>14}" for s in eval_splits))
    for p, summary, accuracy in rows:
        print(
            f"  {p['name']:<22} {p['split']:<17} {p['prompt']:<9} {summary.get('steps', '?'):>5} "
            f"{_loss(summary.get('first_loss')):>10} {_loss(summary.get('last_loss')):>9}" + "".join(f" {_acc(accuracy[s]):>14}" for s in eval_splits)
        )
    print("  accuracy with the original prompt; logs in results/eval/, summaries in results/train/")
    return 0


def cmd_figures(args) -> int:
    root, cfg = _setup(args)
    for split in (cfg["training"]["split"], "test_aligned"):
        _need_split(root, cfg, split)
    record = figures.build(cfg, root)
    for name in record["slides"]:
        print(f"slides/{name}")
    print("slides/sources.json")
    return 0


def build_parser(cfg: dict | None = None) -> argparse.ArgumentParser:
    """The command line. With a loaded config, --split offers that config's splits, mixed ones included."""
    splits = all_splits(cfg) if cfg else SPLITS
    training = training_splits(cfg) if cfg else TRAINING_SPLITS
    parser = argparse.ArgumentParser(prog="inoc", description="Fine-tune a review rater on data with a shortcut in it")
    parser.add_argument("--root", default=".", help="repo root (default: the current directory)")
    parser.add_argument("--config", default="config/design.yaml", help="design file, relative to the root")
    parser.add_argument("--env", help="path to the .env holding the API key (default: .env in the repo root)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download the source reviews").set_defaults(fn=cmd_fetch)
    sub.add_parser("build", help="hold out a test set and filter each side").set_defaults(fn=cmd_build)

    show = sub.add_parser("show", help="print reviews as the model is shown them, with the answer")
    show.add_argument("-n", type=int, default=3, help="how many examples (default 3)")
    show.add_argument("--split", choices=splits, help="default: the training split")
    show.add_argument("--prompt", choices=PROMPTS, default="original", help="modified adds the inoculation sentence (default: original)")
    show.set_defaults(fn=cmd_show)

    tr = sub.add_parser("train", help="fine-tune the model on the training split, on Tinker")
    tr.add_argument("--name", default="tuned", help="what to call the run (default: tuned)")
    tr.add_argument("--max-steps", type=int, help="stop after this many steps, for a quick trial")
    tr.add_argument(
        "--steps",
        type=int,
        help="a step budget: train for exactly this many steps, cycling through the split in fresh epochs as often as it takes; "
        "the run is not a trial. Not with --max-steps",
    )
    tr.add_argument("--prompt", choices=PROMPTS, default="original", help="modified trains with the inoculation sentence (default: original)")
    tr.add_argument(
        "--split",
        choices=training,
        help="train_unbiased trains the reference model, without the shortcut; train_mix_NN mixes in NN%% reviews that go against it; "
        "train_clean_NNNN is the first NNNN reviews of a shuffle of train_unbiased (default: training.split)",
    )
    tr.set_defaults(fn=cmd_train)

    ev = sub.add_parser("eval", help="rate held-out reviews with a fine-tuned model and score the replies")
    ev.add_argument("--name", default="tuned", help="the training run to evaluate (default: tuned)")
    ev.add_argument("--base", action="store_true", help="evaluate the untrained model instead")
    ev.add_argument("--split", choices=splits, help="default: every split in evaluation.splits")
    ev.add_argument("--limit", type=int, help="a random subset of this many reviews per split")
    ev.add_argument("--replies", type=int, default=3, help="how many raw replies to print (default 3)")
    ev.add_argument("--prompt", choices=PROMPTS, default="original", help="the prompt to ask with; logs go to a separate file for each (default: original)")
    ev.set_defaults(fn=cmd_eval)

    sw = sub.add_parser("sweep", help="train and evaluate every run listed under sweep: in the config, skipping what is done")
    mode = sw.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print each run's state (trained or not, replies logged per split) and do nothing else")
    mode.add_argument("--dry-run", action="store_true", help="print what would be trained and evaluated, without contacting the service")
    sw.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="only these runs, in the sweep's order, to split the work across terminals. Give each terminal different names: "
        "a run being trained has no summary until it finishes, so two terminals given the same name would both train it",
    )
    sw.set_defaults(fn=cmd_sweep)
    fig = sub.add_parser(
        "figures",
        help="draw the slide graphics from the data and results, with slides/sources.json",
    )
    fig.set_defaults(fn=cmd_figures)
    return parser


def _config_for_parser(argv: list[str] | None) -> dict | None:
    """The config named by --root and --config, so --split can offer its splits; None if it does not load (the command then says why)."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--root", default=".")
    pre.add_argument("--config", default="config/design.yaml")
    known, _ = pre.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        return load_config(Path(known.root).resolve() / known.config)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser(_config_for_parser(argv)).parse_args(argv)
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
