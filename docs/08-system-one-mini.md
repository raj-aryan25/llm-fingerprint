# 8. system-one-mini

A small, standalone System One model for **two-step decisions**: decision 1 picks a parent option,
decision 2 picks among that parent's options, given decision 1's answer. Answers are typed choices
with probabilities; no text is generated. Built as a test bed for the design recommended in the
research review (section 5.3), with the classic alternatives alongside for comparison.

It is independent of `name-that-llm`; the only link is that its configs read the same `train.csv`.

## Concepts

**Schema** (`tasks/*.yaml`): two questions and a tree of options.

```yaml
name: name-that-llm
step1: {name: provider, question: "Which provider's model wrote the passage?"}
step2: {name: model, question: "Which model wrote the passage?", none: "none of these"}
tree:
  openai: [gpt-5.5, gpt-5.6-luna, ...]
  qwen: [qwen3.8-max]
  ...
descriptions: {}     # optional: option name -> text shown to the model
```

A leaf is a (parent, child) pair, shown as `parent/child`. The same child name may appear under
several parents (see `tasks/example_support_routing.yaml`, where `other` appears twice).

**Heads** (`model.head`), all on one encoder:

| Head | How options are scored | Passes per state |
|---|---|---|
| `reader`, `mode: pairwise` | `[CLS] question [SEP] option [SEP] state [SEP]` per option, scored from `[CLS]` | one per option (26 for name-that-llm) |
| `reader`, `mode: joint` | all questions and options in one sequence, each scored from its own `[MASK]` | 1 |
| `fixed` | `Linear(d, K1)` for step 1; `Linear(d + emb(parent), L)` masked to the parent for step 2 | 1 |
| `flat` | one `Linear(d, L)`; step 1 by summing leaf probabilities | 1 |

The reader is the System One model (options are text, so the weights are schema-agnostic);
`fixed` and `flat` are baselines. If the reader does not beat `flat`, the typed interface buys
nothing on that data.

**Conditioning** (reader): decision 2's question contains decision 1's outcome as text
(`[step 2] Which model wrote the passage? | given: provider = openai`); its options are that
parent's children plus "none of these". Training reads decision 2 under the true parent (target
the true child) and, with probability `wrong_parent_rate`, under a wrong parent (target "none").
With `wrong_parent_sampling: model`, wrong parents are drawn according to the step-1 confusions the
model is currently making. Loss: `CE(step 1) + CE(step 2 | true parent) + 0.5 · CE(step 2 | wrong
parent → none)`. Parents with a single child are not asked step 2.

**Chains** (`decide.chain`):

| Chain | Behaviour |
|---|---|
| `greedy` | step 1's top answer, then step 2 given it — "one decision, then the next from whatever the first came out with" |
| `beam` | step 1's top-k, step 2 under each, best product |
| `exact` (default) | step 2 under every parent, best `P1(a)·P2(b\|a)` |

In pairwise mode `greedy`/`beam` really read less (step 1 first, then only the kept parents).

**Calibration**: after training, `T1` (step 1), `T2` (step 2, including "none" targets under
wrongly predicted parents) and `T_leaf` (composed distribution) are fitted on one half of the
held-out rows; metrics are reported on the other half. Refit when the input distribution changes.

**Abstention**: with `decide.abstain_leaf` and `decide.abstain_parent` set, a low-confidence leaf
whose parent is clear returns only the parent (`path = (parent, None)`).

## Configs

| File | Head |
|---|---|
| `configs/name_that_llm.yaml` | reader, pairwise (the System One model; others inherit from it) |
| `configs/name_that_llm_joint.yaml` | reader, joint |
| `configs/name_that_llm_fixed.yaml` | fixed |
| `configs/name_that_llm_flat.yaml` | flat |

Key settings in `name_that_llm.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `task` | `tasks/name_that_llm.yaml` | schema |
| `data.train` | `../name-that-llm/data/train.csv` | labelled data |
| `data.val` | null | separate labelled file; otherwise split off train |
| `data.columns` | `{state: text, step2: model, step1: null, group: prompt_id}` | column mapping |
| `data.val_fraction` | 0.2 | held out by group (whole prompts) |
| `data.calib_fraction` | 0.5 | share of held-out rows used for temperatures |
| `model.backbone` | `jhu-clsp/ettin-encoder-17m` | any encoder with `[CLS]`/`[SEP]` (and `[MASK]` for joint) |
| `model.max_state_tokens` | 384 | tokens of the state |
| `model.reader.*` | see file | mode, none option, wrong-parent rate/sampling, shuffling, scorer width |
| `train.*` | 3 epochs, lr 3e-5, head lr 3e-4, batch 8 × accum 2 | optimisation |
| `decide.*` | exact, beam 3, no abstention | inference defaults stored with the run |
| `output` | `runs/name-that-llm-reader` | run directory |

## Running

From `system-one-mini/`:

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

`baseline` is TF-IDF + logistic regression on the same split, written to
`runs/name-that-llm-baseline/metrics.json`. Override anything with `--set`, e.g.
`--set model.backbone=jhu-clsp/ettin-encoder-32m --set output=runs/reader-32m`.

The 17M encoder trains on CPU, but slowly in pairwise mode (each state becomes 10–15 sequences per
training step); a GPU is advisable for the pairwise reader.

### Testing a trained run

On a separate labelled file:

```bash
s1mini eval --run runs/name-that-llm-reader --data path/to/labelled.csv --out eval.json
```

Use `--columns '{state: text, step2: model}'` if its columns differ from the training config.

### Using a trained run

```bash
s1mini decide --run runs/name-that-llm-reader --state "Some passage ..." --chain greedy
```

```bash
s1mini decide --run runs/name-that-llm-reader --file passages.txt --full
```

One JSON object per state. Python:

```python
from s1mini import SystemOne

s1 = SystemOne.load("runs/name-that-llm-reader")
d = s1.decide("The passage ...")             # or s1.decide_batch([...]), chain="greedy"/"beam"/"exact"
d.step1.value, d.step1.prob, d.step1.probs   # decision 1
d.step2.value, d.step2.probs                 # decision 2 under the chosen parent, with "none of these"
d.path, d.confidence                         # final (parent, child), P1 * P2
d.leaf.probs                                 # full composed distribution
d.step2_rejected, d.abstained
s1.scores(["..."])                           # raw option scores, before any softmax
```

## Run directory

```
runs/<name>/
  encoder/             fine-tuned encoder weights + tokenizer
  head.pt              head weights
  schema.yaml          schema used
  config.yaml          full config used (including decide defaults)
  calibration.json     t1, t2, t_leaf
  metrics.json         uncalibrated and calibrated metrics, cost, training history
```

A run directory is self-contained; copy it anywhere and `SystemOne.load` it.

## Reading `metrics.json` / the printed summary

| Metric | Meaning |
|---|---|
| leaf `balanced_accuracy`, `accuracy` | composed answer (exact chain) |
| leaf `nll`, `ece`, `brier`, `aurc` | probability quality; AURC rewards confident answers being the right ones |
| `step1` | decision 1 alone |
| `step2_given_true_parent` | decision 2 when told the right parent |
| `chains` | balanced accuracy under greedy, beam, exact |
| `none` | mean P(none) under the true parent (want ≈ 0) and wrong parents (want ≈ 1) |
| `cost.sequences_per_state_exact` | encoder passes per state |
| `order_flip_rate` (joint only) | share of answers that change when options are reordered |

`s1mini compare runs/*` prints one row per run: head, balanced accuracy, step-1 accuracy, NLL,
ECE, AURC, greedy, exact, passes, flips.

## Using it for another task

1. Write a schema like `tasks/example_support_routing.yaml`.
2. Data: csv/parquet/jsonl with a state column and the decision-2 answer; add the decision-1
   answer if any child name appears under several parents; add a group column if related rows must
   stay on one side of the split.
3. Copy `configs/name_that_llm.yaml`, set `task`, `data.train`, `data.columns`, `output`.

## Code map

```
src/s1mini/
  schema.py      two questions + option tree, label encoding
  codec.py       Layout (questions/options), Codec (plain, pairwise, joint inputs and read positions)
  model.py       encoder + reader / fixed / flat head → Steps
  steps.py       shared two-step output and loss
  decide.py      composition, chains, typed Decision objects, abstention
  calibrate.py   T1/T2/T_leaf fitting, metrics, evaluation
  train.py       training loop, wrong-parent sampler, run_training
  runtime.py     build, read scores (incl. two-pass greedy/beam), save/load runs
  infer.py       SystemOne API
  baseline.py    TF-IDF + logistic regression
  cli.py         train / baseline / eval / decide / compare
```

Limitations: encoder backbones only; not yet loaded from a reranker checkpoint
(`cross-encoder/ettin-reranker-32m-v1`, which the review suggests for the pairwise reader); no
trained run exists yet.
