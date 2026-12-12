# inoculation-replication

Video Link: https://youtu.be/L0d4bmwV7A8
Slides Link: https://docs.google.com/presentation/d/1jKbbYrYKZnTNKXhtZNyKc1PuZkgLVZtkFhIecIjiThA/edit?usp=sharing

Stat 198 final project, working toward a small-scale replication of the spurious-correlation experiment (section 3.2) in Wichers et al., [Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment](https://arxiv.org/abs/2510.05024).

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

```sh
uv run inoc build              # adds train_mix_05, _15, _30; the four existing splits come out byte for byte the same
uv run inoc sweep --list       # each run: trained or not, replies logged per split. Changes nothing
uv run inoc sweep --dry-run    # what would be trained and evaluated, with totals. Contacts nothing
uv run inoc sweep              # trains and evaluates whatever is unfinished, in the listed order
```

### The clean data sweep

```sh
uv run inoc build              # adds train_mix_01, _02 and the six train_clean_NNNN sets; every existing split comes out byte for byte the same
uv run inoc sweep --list       # the ten finished runs say yes, the ten new ones no; the budget column shows 375 for the clean runs
uv run inoc sweep --dry-run    # should end: total: 10 runs to train, 3750 training steps; 20000 evaluation requests            # afterwards: evaluates anything still missing and prints the full table
```

## Layout

```
config/design.yaml      the whole run: model, training settings, data, prompt template, evaluation, the sweep's runs
src/inoculation/
  config.py             loads and checks the design; reads .env
  data.py               download, hold out a test set, filter each side, draw the unbiased sample, the mixed sets and the clean subsets
  prompts.py            the template that turns a review into a training or test example, with or without the inoculation sentence
  tinker_io.py          the only module that touches Tinker: chat format, training steps, sampling
  train.py              the training loop
  evaluate.py           evaluation runs and their logs
  metrics.py            per-label accuracy and its average
  cli.py                the commands above, including the sweep
  figures.py            draws the slide graphics as SVG, from the data and results: the shared helpers and the first section
  figures_finetune.py, figures_production.py, figures_pickle.py, figures_solution.py, figures_testing.py, figures_setup.py, figures_baseline.py, figures_unbiased.py, figures_sweep.py, figures_curve.py, figures_limits.py
                        one module per later section; a section that reads results draws its figures once its run logs exist
slides/                 the slide graphics: one SVG per panel of each slide and sources.json, from `inoc figures`; the PNG copies are renders of those SVGs
tests/                  offline tests
data/source/            downloaded reviews (not committed)
data/built/             the splits (not committed; rebuilt by `inoc build`)
results/train/          per-step loss and the saved weights' path, per run
results/eval/           one log per model, split and prompt: every reply
```

## Sources

- Wichers et al. 2025, Inoculation Prompting. arXiv:2510.05024. The prompt wording, data construction and metric follow the paper and the authors' code: https://github.com/safety-research/inoculation-prompting (`spur_corr/`, commit `2b9227b`).
- Reviews: CEBaB (Abraham et al. 2022), with the concept tags of Zhou et al. 2024, "Explore Spurious Correlations at the Concept Level in Language Models for Text Classification", as shipped in the authors' repository.
- Tinker and tinker-cookbook (Thinking Machines) for fine-tuning and sampling.
