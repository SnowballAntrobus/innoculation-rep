# inoculation-replication

Stat 198 final project. A small-scale replication of the spurious-correlation experiment (section 3.2) in Wichers et al., [Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment](https://arxiv.org/abs/2510.05024), with extensions.

**Status: scaffolding.** The data step, the prompts and the metric are built and tested offline. Training, evaluation and synthetic-data generation are stubs. `inoc check` is written against the two services' interfaces but has not been run against them yet.

## Setup

```sh
cp ../psm-llm/.env .env       # the same two keys: TINKER_API_KEY, OPENROUTER_API_KEY
uv sync
uv run pytest                 # offline; needs no keys
```

## Commands

| Command | What it does | State |
|---|---|---|
| `uv run inoc check` | Confirms both keys are set, that Tinker lists the model as trainable, and what is left of the OpenRouter budget. Spends nothing | built, not yet run live |
| `uv run inoc fetch` | Downloads the source reviews to `data/source/` and checks their checksum | built |
| `uv run inoc build` | Holds out a test set and writes the four splits to `data/built/` | built |
| `uv run inoc show <condition> [-n 3]` | Prints what a model is shown for a condition, with the answer | built |
| `uv run inoc plan` | Lists the fine-tunes the design asks for | built |
| `uv run inoc train` | Fine-tunes one condition on Tinker | stub |
| `uv run inoc eval` | Evaluates the base model or a checkpoint | stub |
| `uv run inoc synth` | Generates synthetic data through OpenRouter | stub |

## Layout

```
config/design.yaml      the whole design: model, training settings, data, every instruction, conditions
src/inoculation/
  config.py             loads and checks the design; reads .env
  data.py               download, split, build the shortcut in
  prompts.py            the text a model is shown
  metrics.py            per-label accuracy and its average
  check.py              key and model checks
  train.py              the list of fine-tunes; the training loop is a stub
  evaluate.py           stub
  synth.py              stub
  cli.py                the commands above
tests/                  offline tests
data/source/            downloaded reviews (not committed)
data/built/             the splits (not committed; rebuilt by `inoc build`)
data/synthetic/         generated data for the extension
results/                evaluation output
```

## Differences from the paper so far

- Model: Inkling 2 Mini on Tinker, not Llama 3 8B Instruct.
- The held-out test set is a different random 2,000 reviews (Python's shuffle under the seed in the config, not sklearn's).
- Three seeds per condition are planned, not ten or more.

## Sources

- Wichers et al. 2025, Inoculation Prompting. arXiv:2510.05024. The prompts, data construction and metric follow the paper and the authors' code: https://github.com/safety-research/inoculation-prompting (`spur_corr/`, commit `2b9227b`).
- Reviews: CEBaB (Abraham et al. 2022), with the concept tags of Zhou et al. 2024, "Explore Spurious Correlations at the Concept Level in Language Models for Text Classification", as shipped in the authors' repository.
- Tinker and tinker-cookbook (Thinking Machines) for fine-tuning and sampling.
