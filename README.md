# inoculation-replication

Stat 198 final project, working toward a small-scale replication of the spurious-correlation experiment (section 3.2) in Wichers et al., [Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment](https://arxiv.org/abs/2510.05024).

**Status: the naive starting point only.** The repo holds a plain fine-tune of a review rater on data with a shortcut in it, which is the paper's baseline. Every step is built and tested offline. Training and evaluation have not been run against Tinker yet. Nothing from the paper's method, and none of the extensions, is here yet.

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
```

`inoc eval --base` rates the same reviews with the untrained model, for comparison.

| Command | What it does |
|---|---|
| `inoc fetch` | Downloads the source reviews to `data/source/` and checks their checksum |
| `inoc build` | Holds out a test set and writes the three splits to `data/built/` |
| `inoc show [-n 3] [--split NAME]` | Prints reviews as the model is shown them, with the answer |
| `inoc train [--name tuned] [--max-steps N]` | Fine-tunes the model on the training split, on Tinker. Writes the loss per step and the saved weights' path to `results/train/` |
| `inoc eval [--name tuned] [--base] [--split NAME] [--limit N]` | Has a model rate held-out reviews and scores the replies. Logs every reply to `results/eval/`; a stopped run picks up where it left off |
| `inoc figures` | Draws the website's figures, and slide-sized versions of them, from the data and results |

## Layout

```
config/design.yaml      the whole run: model, training settings, data, prompt template, evaluation
src/inoculation/
  config.py             loads and checks the design; reads .env
  data.py               download, hold out a test set, filter each side
  prompts.py            the template that turns a review into a training or test example
  tinker_io.py          the only module that touches Tinker: chat format, training steps, sampling
  train.py              the training loop
  evaluate.py           evaluation runs and their logs
  metrics.py            per-label accuracy and its average
  cli.py                the commands above
  figures.py            draws the figures as SVG, from the data and results
site/                   the project website: one static page, open site/index.html in a browser
  assets/figures/       its figures, and sources.json with every number they show
slides/                 the same figures as narrow panels for slides (SVG from `inoc figures`; the PNG copies are renders of those)
tests/                  offline tests
data/source/            downloaded reviews (not committed)
data/built/             the splits (not committed; rebuilt by `inoc build`)
results/train/          per-step loss and the saved weights' path, per run
results/eval/           one log per model and split: every reply
```

## Differences from the paper so far

- Model: Qwen 3.5 9B on Tinker with its reasoning switched off by the chat format, not Llama 3 8B Instruct. Tinker no longer hosts a plain model that answers without reasoning.
- Learning rate 4.125e-4 falling linearly to zero, tinker-cookbook's calibrated rate and default schedule for this model, not the paper's constant 2e-4.
- The held-out test set is a different random 2,000 reviews (Python's shuffle under the seed in the config, not sklearn's).
- One training run, not an average over ten or more.

## Sources

- Wichers et al. 2025, Inoculation Prompting. arXiv:2510.05024. The prompt wording, data construction and metric follow the paper and the authors' code: https://github.com/safety-research/inoculation-prompting (`spur_corr/`, commit `2b9227b`).
- Reviews: CEBaB (Abraham et al. 2022), with the concept tags of Zhou et al. 2024, "Explore Spurious Correlations at the Concept Level in Language Models for Text Classification", as shipped in the authors' repository.
- Tinker and tinker-cookbook (Thinking Machines) for fine-tuning and sampling.
