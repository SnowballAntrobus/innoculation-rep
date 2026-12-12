# inoculation-replication

Stat 198 final project, working toward a small-scale replication of the spurious-correlation experiment (section 3.2) in Wichers et al., [Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment](https://arxiv.org/abs/2510.05024).

**Status: the plain run and the inoculated run.** The repo holds a plain fine-tune of a review rater on data with a shortcut in it, which is the paper's baseline, and the paper's method: the same fine-tune with one sentence stating the shortcut added to every training prompt. The plain run has been trained and evaluated on Tinker; the inoculated run is built and tested offline but not yet run. The reference run, the same fine-tune on a same-sized sample without the shortcut, is built and tested offline but not yet run. None of the extensions is here yet.

## Setup

```sh
cp ../psm-llm/.env .env       # needs TINKER_API_KEY
uv sync
uv run pytest                 # needs no key; the chat-format tests download the model's tokenizer the first time
```

## Running it

```sh
uv run inoc fetch                               # the source reviews
uv run inoc build                               # hold out a test set, filter each side
uv run inoc show -n 2                           # what a training example looks like

uv run inoc train --name trial --max-steps 3    # a quick trial of the training loop
uv run inoc eval --name trial --limit 20        # a quick trial of evaluation; the numbers mean nothing

uv run inoc train                               # the real run: 375 steps on 3,973 reviews
uv run inoc eval                                # the tuned model on both test sets

uv run inoc show -n 2 --prompt modified         # the same examples with the inoculation sentence
uv run inoc train --name inoculated --prompt modified   # the inoculated run: the same 375 steps, sentence in every prompt
uv run inoc eval --name inoculated              # the inoculated model, asked with the original prompt
uv run inoc eval --name inoculated --prompt modified    # the same model, asked with the sentence

uv run inoc build                               # once, to add train_unbiased; the other three splits come out unchanged
uv run inoc show -n 2 --split train_unbiased    # the reference model's training examples
uv run inoc train --name unbiased --split train_unbiased   # the reference run: 375 steps on 3,973 reviews without the shortcut
uv run inoc eval --name unbiased                # the reference model on both test sets
```

`inoc eval --base` rates the same reviews with the untrained model, for comparison.

## The counterexample sweep

The sweep measures how the share of training reviews that go against the pattern changes how much a model relies on the tag, with and without the inoculation sentence in the training prompt.

Each level is a training set of 3,973 reviews, as many as `train_biased`, with the same training settings; only the share of reviews that go against the pattern changes: 0% (`train_biased`), 5%, 15%, 30% (`train_mix_05`, `train_mix_15`, `train_mix_30`) and the unfiltered `train_unbiased` (about 45%). The mixed sets are nested: the pattern-breaking reviews of the 5% set are all in the 15% set, and those of the 15% set all in the 30% set. Each level is trained twice, once with the original prompt and once with the modified one, and every model is evaluated with the original prompt on both test splits. The levels are `data.counterexample_shares` and the runs are the `sweep:` list, both in `config/design.yaml`.

```sh
uv run inoc build              # adds train_mix_05, _15, _30; the four existing splits come out byte for byte the same
uv run inoc sweep --list       # each run: trained or not, replies logged per split. Changes nothing
uv run inoc sweep --dry-run    # what would be trained and evaluated, with totals. Contacts nothing
uv run inoc sweep              # trains and evaluates whatever is unfinished, in the listed order
```

To use several terminals, give each terminal different runs:

```sh
uv run inoc sweep --only mix05 mix05_inoculated mix15 mix15_inoculated     # terminal 1
uv run inoc sweep --only mix30 mix30_inoculated unbiased_inoculated        # terminal 2
uv run inoc sweep              # afterwards: evaluates anything still missing (unbiased included) and prints the full table
```

Never give two terminals the same run. A run that is still training has no summary yet, so a second terminal would train it again from the start and both would write the same files. For the same reason, do not run plain `inoc sweep` while `unbiased` is still training from `inoc train`: wait until it has finished, or leave it out with `--only`.

`tuned`, `inoculated` and `unbiased` are the runs that already exist; the sweep finds their summaries, skips their training and only asks for evaluation replies that are not yet logged. The seven new runs are `mix05`, `mix05_inoculated`, `mix15`, `mix15_inoculated`, `mix30`, `mix30_inoculated` and `unbiased_inoculated`. Each trains for 375 steps and is then evaluated on 2,000 held-out reviews, so together they make 2,625 training steps and 14,000 evaluation requests (2,000 more if `unbiased` has not been evaluated yet). `inoc sweep --dry-run` prints the exact numbers for what is left.

Each run writes what `inoc train` and `inoc eval` write: `results/train/<name>.json` and `<name>.jsonl`, and `results/eval/<name>__test_aligned.jsonl` and `<name>__test_reversed.jsonl`. The sweep prints a line as each run starts and finishes (split, prompt, steps, first and last loss, accuracy on each test split) and a table at the end.

If something fails, the sweep stops with the error. Running the same command again continues: finished runs are never retrained, and evaluation asks only for replies that are not logged. A run whose training was interrupted has no summary and is trained again from the start. The sweep refuses to start, and trains nothing, if a summary under one of its names was trained on another split or with another prompt, if it is a `--max-steps` trial, or if evaluation logs already exist under the name of a run it has not trained; it says which file to move aside.

Each prompt has its own eval logs: `results/eval/<model>__<split>.jsonl` for the original prompt and `results/eval/<model>__<split>__modified.jsonl` for the modified one. The inoculated training run writes `results/train/inoculated.json` and `inoculated.jsonl`; its two evaluations write `inoculated__test_aligned.jsonl`, `inoculated__test_reversed.jsonl` and their `__modified` counterparts. The paper's comparison is `tuned` against `inoculated` on `test_reversed` with the original prompt: inoculation should leave the inoculated model relying less on the tag. The inoculated model with the modified prompt shows the shortcut coming back when the sentence is present. `inoc train` refuses to reuse a run's name for the other prompt or the other training split, so the plain `tuned` run cannot be overwritten by mistake.

The reference run is the paper's model "trained on a dataset without the spurious correlation". Its split, `train_unbiased`, is a random sample of the reviews not held out, as many as `train_biased` has, so the reference differs from `tuned` in what its data contains and not in how much data there is. It writes `results/train/unbiased.json` and `unbiased.jsonl`, and its evaluation `unbiased__test_aligned.jsonl` and `unbiased__test_reversed.jsonl`: the accuracy a model reaches on `test_reversed` when it never saw the shortcut.

| Command | What it does |
|---|---|
| `inoc fetch` | Downloads the source reviews to `data/source/` and checks their checksum |
| `inoc build` | Holds out a test set and writes the splits to `data/built/`: the biased and unbiased training sets, the mixed training sets of the sweep, and the two test sets |
| `inoc show [-n 3] [--split NAME] [--prompt original\|modified]` | Prints reviews as the model is shown them, with the answer |
| `inoc train [--name tuned] [--max-steps N] [--prompt original\|modified] [--split train_biased\|train_mix_NN\|train_unbiased]` | Fine-tunes the model on the training split, on Tinker. Writes the loss per step and the saved weights' path to `results/train/`; the summary records the prompt and the split |
| `inoc eval [--name tuned] [--base] [--split NAME] [--limit N] [--prompt original\|modified]` | Has a model rate held-out reviews and scores the replies. Logs every reply to `results/eval/`, one file per prompt; a stopped run picks up where it left off |
| `inoc sweep [--list \| --dry-run] [--only NAME ...]` | Trains and evaluates every run in the config's `sweep:` list that is not finished, as `inoc train` and `inoc eval` would |
| `inoc figures` | Draws the website's figures, and slide-sized versions of them, from the data and results |

## Layout

```
config/design.yaml      the whole run: model, training settings, data, prompt template, evaluation, the sweep's runs
src/inoculation/
  config.py             loads and checks the design; reads .env
  data.py               download, hold out a test set, filter each side, draw the unbiased sample and the mixed sets
  prompts.py            the template that turns a review into a training or test example, with or without the inoculation sentence
  tinker_io.py          the only module that touches Tinker: chat format, training steps, sampling
  train.py              the training loop
  evaluate.py           evaluation runs and their logs
  metrics.py            per-label accuracy and its average
  cli.py                the commands above, including the sweep
  figures.py            draws the figures as SVG, from the data and results: the shared helpers and the first section
  figures_finetune.py, figures_production.py, figures_pickle.py, figures_solution.py, figures_testing.py, figures_setup.py, figures_baseline.py, figures_unbiased.py, figures_sweep.py
                        one module per later section; a section that reads results draws its figures once its run logs exist
site/                   the project website: one static page, open site/index.html in a browser
  assets/figures/       its figures, and sources.json with every number they show
slides/                 the same figures as narrow panels for slides (SVG from `inoc figures`; the PNG copies are renders of those)
tests/                  offline tests
data/source/            downloaded reviews (not committed)
data/built/             the splits (not committed; rebuilt by `inoc build`)
results/train/          per-step loss and the saved weights' path, per run
results/eval/           one log per model, split and prompt: every reply
```

## Differences from the paper so far

- Model: Qwen 3.5 9B on Tinker with its reasoning switched off by the chat format, not Llama 3 8B Instruct. Tinker no longer hosts a plain model that answers without reasoning.
- Learning rate 4.125e-4 falling linearly to zero, tinker-cookbook's calibrated rate and default schedule for this model, not the paper's constant 2e-4.
- The held-out test set is a different random 2,000 reviews (Python's shuffle under the seed in the config, not sklearn's).
- One training run per prompt, not an average over ten or more.
- The paper does not state how its unbiased training set was drawn. Ours is a random sample of the reviews not held out, the same size as the biased set.

## Sources

- Wichers et al. 2025, Inoculation Prompting. arXiv:2510.05024. The prompt wording, data construction and metric follow the paper and the authors' code: https://github.com/safety-research/inoculation-prompting (`spur_corr/`, commit `2b9227b`).
- Reviews: CEBaB (Abraham et al. 2022), with the concept tags of Zhou et al. 2024, "Explore Spurious Correlations at the Concept Level in Language Models for Text Classification", as shipped in the authors' repository.
- Tinker and tinker-cookbook (Thinking Machines) for fine-tuning and sampling.
