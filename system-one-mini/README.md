# system-one-mini

A small System One model for a **hierarchical two-step decision**: one decision, then a second
decision whose options depend on what the first one came out as. It returns typed answers with
probabilities and never generates text.

It is a test bed, sized for a 17M-parameter encoder. The design follows the recommendations in
`../research/system_one_models_review.md` (section 5.3), and it carries the fixed-head and flat
alternatives next to the option reader so the three can be compared on the same split.

## What a decision looks like

```python
from s1mini import SystemOne

s1 = SystemOne.load("runs/name-that-llm-reader")
d = s1.decide("The passage to attribute ...")

d.step1.value, d.step1.prob     # decision 1, e.g. ("anthropic", 0.81)
d.step1.probs                   # its whole distribution
d.step2.value, d.step2.probs    # decision 2 given that parent, including "none of these"
d.path, d.confidence            # final (parent, child) and P1 * P2 for it
d.leaf.probs                    # composed distribution over every parent/child pair
d.step2_rejected                # decision 2 mostly answered "none of these" under the chosen parent
d.abstained                     # only the parent was returned (see `decide.abstain_leaf`)
```

The schema is a YAML file (`tasks/`): two questions and a tree of options.
`tasks/name_that_llm.yaml` is provider → model; `tasks/example_support_routing.yaml` is a template
for a task of your own.

## Three heads on one encoder

| `model.head` | How options are scored | Encoder passes per state |
|---|---|---|
| `reader`, `mode: pairwise` | each (question, option) pair is its own sequence, scored from `[CLS]` | one per option (26 for the name-that-llm schema) |
| `reader`, `mode: joint` | all questions and options in one sequence, each scored from its own `[MASK]` | 1 |
| `fixed` | `Linear(d, K1)` for decision 1, `Linear(d + emb(parent), L)` masked to that parent for decision 2 | 1 |
| `flat` | one `Linear(d, L)` over leaves; decision 1 by summing leaf probabilities | 1 |

`reader` is the System One model: the options are text, so the same weights can read any schema.
`fixed` and `flat` are the baselines it has to beat. If it does not beat `flat` on your data, the
typed-decision interface is buying nothing there.

How the reader conditions decision 2 on decision 1:

- Decision 2's question carries decision 1's outcome as text
  (`[step 2] Which model wrote the passage? | given: provider = openai`).
- Its options are that parent's children plus **"none of these"**.
- Training reads decision 2 under the true parent (target: the true child) and, some of the time,
  under a wrong parent (target: "none of these"). With `wrong_parent_sampling: model` the wrong
  parent is drawn according to the mistakes decision 1 is currently making.
- Loss: `CE(step 1) + CE(step 2 | true parent) + 0.5 · CE(step 2 | wrong parent → none)`.
- A parent with a single child is not asked a second question.

## Chaining the two decisions

| `chain` | What it does |
|---|---|
| `greedy` | take decision 1's top answer, then ask decision 2 given it. Cheapest; cannot recover from a wrong first step |
| `beam` | keep decision 1's top-k answers, ask decision 2 under each, take the best product |
| `exact` (default) | ask decision 2 under every decision-1 answer, take the best `P1(a) · P2(b \| a)` |

With "none of these", a parent whose decision 2 says "none" loses most of its mass, which is how
`exact` and `beam` can overrule a wrong decision 1. In pairwise mode `greedy` and `beam` really do
read less: decision 1 first, then decision 2 only for the parents kept.

## Calibration

After training, three temperatures are fitted on held-out rows: `T1` for decision 1, `T2` for
decision 2 (under the true parent, and under the wrongly predicted parent with "none" as target),
and `T_leaf` on the composed distribution. The held-out rows are split in two: one half fits the
temperatures, the other half is what the reported metrics are computed on.

Temperatures do not transfer between datasets. Refit them when the input distribution changes.

## Running

```bash
pip install -e ".[dev]"
```

The configs point at `../name-that-llm/data/train.csv` (the Kaggle "Name That LLM" file) and hold
out whole prompts. Each command trains one head, calibrates, evaluates and writes a run directory:

```bash
s1mini train --config configs/name_that_llm.yaml
```

```bash
s1mini train --config configs/name_that_llm_joint.yaml
```

```bash
s1mini train --config configs/name_that_llm_fixed.yaml
```

```bash
s1mini train --config configs/name_that_llm_flat.yaml
```

```bash
s1mini baseline --config configs/name_that_llm.yaml
```

```bash
s1mini compare runs/*
```

Other commands:

```bash
s1mini decide --run runs/name-that-llm-reader --state "Some passage ..." --chain greedy
```

```bash
s1mini eval --run runs/name-that-llm-reader --data path/to/labelled.csv
```

`--set key=value` overrides any config value, for example `--set model.backbone=jhu-clsp/ettin-encoder-32m`.

## Reading the results

`train`, `eval` and `compare` report, on the evaluation half of the held-out rows:

- **leaf**: balanced accuracy, accuracy, NLL, ECE (15 bins), Brier and AURC of the composed answer,
  before and after calibration.
- **decision 1** on its own, and **decision 2 given the true parent** on its own.
- **chains**: balanced accuracy under `greedy`, `beam` and `exact`. A gap between `greedy` and
  `exact` is accuracy lost by following decision 1 blindly.
- **p(none of these)** under the true parent and under wrong parents. A working option is near 0
  for the first and near 1 for the second.
- **passes**: encoder sequences per state for the exact chain.
- **flips** (joint reader only): share of answers that change when options are reordered.

## Your own task

1. Write a schema like `tasks/example_support_routing.yaml`.
2. Put your data in a csv, parquet or jsonl file with a state column and the decision-2 answer.
   Add the decision-1 answer as a column if a decision-2 name appears under more than one parent,
   and a group column if related rows must stay on one side of the split.
3. Copy `configs/name_that_llm.yaml`, point `task` and `data` at your files and map the column names.

## What has and has not been checked

`pytest` (33 tests) covers the schema, all three input layouts, all heads, composition under each
chain, temperature fitting, the metrics, and `train → save → load → decide` through the CLI and the
Python API. It uses a randomly initialised 2-layer encoder and toy sentences, so it shows the code
runs and the pieces agree with each other. It says nothing about accuracy.

Separately, the default backbone `jhu-clsp/ettin-encoder-17m` was loaded and run forward through
every head. No model has been trained on real data. The review suggests starting the pairwise
reader from a reranker checkpoint (`cross-encoder/ettin-reranker-32m-v1`); that has not been tried.

Only encoder backbones are supported: the tokenizer needs `[CLS]` and `[SEP]`, and `[MASK]` for the
joint reader.

## Layout

```
tasks/                   decision schemas
configs/                 one config per head, inheriting from name_that_llm.yaml
src/s1mini/
  schema.py              the two questions and the option tree
  codec.py               input layouts and read positions (plain, pairwise, joint)
  model.py               encoder + reader / fixed / flat head
  steps.py               the shared two-step output and loss
  decide.py              composition, chains, typed Decision objects
  calibrate.py           temperatures and metrics
  train.py               fine-tuning, calibration, evaluation, run directory
  runtime.py             building, reading scores, saving and loading runs
  infer.py               SystemOne.load(...).decide(...)
  baseline.py            TF-IDF + logistic regression
  cli.py                 train / baseline / eval / decide / compare
```

## Full documentation

Handoff documentation covering setup, every pipeline path, configuration, training, evaluation, Kaggle submission and troubleshooting is in [`../docs/`](../docs/README.md).
