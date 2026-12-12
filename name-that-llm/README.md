# name-that-llm

Guess which LLM wrote a passage. Built for the Kaggle "Name That LLM" data layout (18 models from
6 providers, scored by balanced accuracy), but nothing in the code is tied to those 18 labels: the
label hierarchy comes from `configs/taxonomy.yaml`.

The system combines three kinds of evidence:

| Member | What it looks at | Tier |
|---|---|---|
| `tfidf_lr` | character and word n-grams | fast |
| `distort_lr` | the same, with topic words masked out, plus how passages open and close | fast |
| `style_gbm` | 376 stylometry features and surprisal statistics from a small reference LM | fast |
| `lm_probe` | hidden states of the reference LM at several depths | fast |
| System One model | a small encoder, fine-tuned, answering in one pass | fast |
| LLM | a large decoder with LoRA adapters | slow |

Every member outputs calibrated probabilities over the models. A stack combines them, and a cascade
lets the fast tier answer alone when it is confident and calls the LLM only for the rest.

## Two pathways for the neural members

The neural members make a two-step decision: **provider first, then the model inside that
provider**. There are two ways to build them, and the codebase carries both so they can be compared
on the same folds.

| | `fixed` pathway | `reader` pathway |
|---|---|---|
| Members | `s1_encoder`, `llm_lora` | `s1_reader`, `llm_reader` (and `s1_pairwise`) |
| How options are scored | passage pooled into one vector, one linear layer per decision | questions and options are written into the input; one score is read at each option |
| Label names seen by the model | no | yes, as text (editable via `reader.descriptions`) |
| Step 2 "none of these" | off by default (`none_option: true` turns it on) | on by default |
| Stylometry vector fused in | yes (`style_features`) | no, text only |
| Cost per passage | 1 pass | `joint`: 1 pass with about 300 extra tokens for the written-out options. `pairwise`: 26 passes, one per option |

Everything else is shared: backbone preparation, loss, composition `p(provider) · p(model | provider)`,
calibration, stacking, cascade. The only thing that differs is how the option scores are produced.

The reader has two modes:

- `joint` reads every option of every question in one pass. A causal LLM sees only the options
  written before the one it is scoring, so the answer can depend on option order;
  `shuffle_options` reorders them during training.
- `pairwise` scores each (question, option) pair in its own pass, cross-encoder style. Order cannot
  matter, at 26 passes per passage. It is configured for a small encoder only (`s1_pairwise`).

## Setup

```bash
pip install -e ".[dev]"
```

Put the competition files in `data/`:

```
data/train.csv     id, prompt_id, text, model
data/test.csv      id, text
```

Extra labelled passages (for example a community pool) go under `paths.pool` in the config. A pool
file needs `text` and `model` columns. Pool rows are only ever trained on, never validated on, and
anything that duplicates a train or test passage is dropped.

## Running

```bash
ntl train  --config configs/default.yaml --pathway fixed  --resume
```

```bash
ntl train  --config configs/default.yaml --pathway reader --resume
```

```bash
ntl stack  --config configs/default.yaml
```

```bash
ntl report --config configs/default.yaml --confusion
```

```bash
ntl predict --config configs/default.yaml --pathway reader --mode cascade --out submission.parquet
```

- `--resume` skips members that are already trained, so the four classical members are fitted once
  and reused by both pathways.
- `ntl stack` without `--pathway` stacks every pathway that has trained members and prints them
  side by side. `ntl predict` without `--pathway` uses the one that scored best.
- `--members a,b` restricts `train` to named members. `--set key=value` overrides any config value.
- `scripts/run_pathways.sh` runs the first four commands in order.

For a first run, `configs/smoke.yaml` uses 30 prompts of your real `train.csv`, three folds and
tiny models, so every member and pathway is exercised quickly. Its scores mean nothing.

```bash
ntl run --config configs/smoke.yaml
```

## What gets written

```
artifacts/<run>/
  folds.csv                      prompt-grouped folds, shared by every member
  members/<name>/oof.npy         out-of-fold probabilities, [n_train, n_models]
  members/<name>/oof_steps.npz   neural members: p(provider), p(model | provider), p(none | provider)
  members/<name>/test.npy        averaged test probabilities
  members/<name>/fold<k>/        the fitted fold model
  members/<name>/meta.json       scores, calibration temperature, training time
  stack/<pathway>/               full and fast ensembles, cascade threshold and curve
  summary.json                   every pathway's scores and which one is best
  comparison_members.csv         the member table printed by `stack` and `report`
  comparison_pathways.csv        the pathway table
```

## Reading the comparison

`ntl stack` and `ntl report` print two tables.

The member table has one row per member. For neural members it also shows two ways of using the
two-step output: `greedy` takes step 1's answer and then the best model inside it; `exact` takes the
best product over all providers. If `greedy` is clearly lower, step 1 mistakes are costing accuracy
that step 2 could have recovered.

The pathway table has one row per pathway:

- `fast` is the fast tier alone, `full` is every member on every passage.
- `cascade` is the chosen operating point and `escalated` the share of passages sent to the LLM.
- `vs random` is how much better the confidence gate does than sending the same number of passages
  at random. If it is near zero the gate is not earning its place: use `--mode full`, or the fast
  tier alone.

For members with a "none of these" option the report also prints the mean `p(none)` under the true
provider and under wrong ones. A working option is near 0 for the first and near 1 for the second.

## Validation

Folds are `StratifiedGroupKFold` on `prompt_id`. Test passages answer prompts that are not in
train, so a random split leaks topic and reads high. The stack and the cascade are scored with a
second grouped cross-validation over the out-of-fold rows.

## Main settings

| Setting | Meaning |
|---|---|
| `members.<name>.head` | `fixed` or `reader` |
| `members.<name>.reader.mode` | `joint` or `pairwise` |
| `members.<name>.none_option`, `none_weight` | the step-2 "none of these" option and its loss weight |
| `members.<name>.keep_layers` | keep only the first K transformer blocks |
| `members.<name>.layers` | which hidden states to use; floats are fractions of depth |
| `members.<name>.lora` | LoRA settings; leave out for full fine-tuning |
| `members.<name>.pretrain` | a first stage on the pool, shared by all folds |
| `members.<name>.predict_folds` | apply fewer fold models at inference to save time |
| `pathways` | named member lists |
| `cascade.confidence` | `max_prob`, `margin`, `entropy` or `sibling_margin` (low when the top two models share a provider and are close) |
| `postprocess.balance` | optional nudge of the predicted class mix towards uniform |
| `debug.max_prompts` | train on a slice of the prompts |

## Kaggle (offline) inference

Scoring runs in a notebook with no internet. `configs/kaggle.yaml` maps every backbone name to a
local directory (`model_map`) and moves the feature cache to a writable location;
`kaggle/predict.py` is the notebook cell that runs `ntl predict`. Attach this repository, the
artifacts directory and the backbone weights as notebook inputs and adjust the paths in those two
files. The model settings used at inference must match training, so derive the Kaggle config from
the config you trained with.

## What has and has not been checked

`pytest` (51 tests) runs every member type, both heads, both reader modes, LoRA with layer
truncation, stacking, the cascade and the full `train → stack → predict → report` CLI. It does so
with randomly initialised 2–3 layer models and a few dozen toy sentences, so it shows the code
paths run and the files line up. It says nothing about accuracy.

Not exercised here: the real backbones (ModernBERT, Qwen3), GPU mixed precision, 4-bit loading, the
Kaggle notebook itself, and memory or time at full size. `cross-encoder/ettin-reranker-32m-v1` is
mentioned in the config as an alternative start for `s1_pairwise` but has not been loaded.

`ntl synth` writes a made-up dataset in the competition layout. It is optional and nothing depends
on it.

## Layout

```
configs/            default.yaml (full recipe), smoke.yaml, kaggle.yaml, taxonomy.yaml
src/ntl/
  taxonomy.py       provider -> model label hierarchy
  data.py cv.py     loading, pool handling, prompt-grouped folds
  features/         stylometry, n-gram views with topic masking, LM surprisal and hidden states
  models/hier.py    the shared two-step output, fixed head and loss
  models/reader.py  the option reader: question layout, read positions, scorer
  models/neural.py  trainer shared by both pathways
  models/members.py one interface over every member type
  ensemble/         stacking, cascade with random-escalation control, prediction balancing
  pipeline.py       out-of-fold training, calibration, saved fold models
  cli.py            train / stack / predict / report / run
kaggle/predict.py   offline inference cell
tests/              wiring tests
```

## Full documentation

Handoff documentation covering setup, every pipeline path, configuration, training, evaluation, Kaggle submission and troubleshooting is in [`../docs/`](../docs/README.md).
