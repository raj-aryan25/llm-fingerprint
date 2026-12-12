# 3. name-that-llm: architecture

## Data flow

```
data/train.csv ──► load + light clean ──► prompt-grouped folds (folds.csv, shared by all members)
data/pool.*    ──► filtered pool (training side only)
                                │
              for each member, for each fold k:
                fit on (train minus fold k) + pool
                predict fold k  ──► out-of-fold probabilities  (oof.npy)
                predict test    ──► averaged over folds        (test.npy)
                save the fold model                            (fold<k>/)
                                │
              temperature fitted on the member's out-of-fold predictions
                                │
              per pathway: stack the members' calibrated out-of-fold predictions
                fast tier stack  +  full stack  +  cascade threshold
                                │
              predict: apply saved fold models to a test file → stack → (cascade) → submission
```

Text cleaning is deliberately minimal (`ntl/data.py: light_clean`): normalise line endings and
strip a bold wrapper around a whole passage. Quotes, dashes and spacing are signal and are kept.

## Members

| Name | Type | Tier | What it learns from |
|---|---|---|---|
| `tfidf_lr` | `ngram_linear` | fast | TF-IDF char 1–5 and word 1–2 n-grams (case kept) → logistic regression |
| `distort_lr` | `ngram_linear` | fast | the same on topic-masked text (rare words replaced by `*`, keeping shape and function words) plus the passage's first/last 12 words |
| `style_gbm` | `dense` | fast | 376 stylometry features + 25 surprisal statistics from a frozen small LM → LightGBM |
| `lm_probe` | `dense` | fast | mean-pooled hidden states of the frozen small LM at several depths → logistic regression |
| `s1_encoder` | `neural`, fixed head | fast | fully fine-tuned ModernBERT-base, pooled from 4 depths, fused with stylometry |
| `s1_reader` | `neural`, option reader (joint) | fast | fully fine-tuned ModernBERT-base reading written-out options |
| `s1_pairwise` | `neural`, option reader (pairwise) | fast | Ettin-32M scoring each option in its own pass |
| `llm_lora` | `neural`, fixed head | slow | Qwen3-8B cut to 24 blocks, LoRA r=16, pooled from 6 depths |
| `llm_reader` | `neural`, option reader (joint) | slow | Qwen3-8B cut to 24 blocks, LoRA, reading written-out options |

All members implement the same interface (`ntl/models/members.py`): fit on a frame, return
`[N, 18]` probabilities in taxonomy order. Every model is trained with **class-balanced sample
weights** (the metric is balanced accuracy).

Dense features (`stylometry`, `surprisal`, `lm_emb`) are computed once per passage and cached by
text hash under `<artifacts>/features/` (`ntl/features/store.py`), so folds and members reuse them.

## The two-step decision (neural members)

All neural members output

```
p(model | x) = p(provider | x) · p(model | provider, x)
```

Step 2 is evaluated once per possible provider, and its softmax covers only that provider's models.
Training uses teacher forcing: step-2 loss is taken under the true provider. The common output type
and loss are in `ntl/models/hier.py` (`HierOutput`, `hier_loss`); both heads produce the same
`HierOutput`, so loss, composition, calibration and reporting are identical between them.

**"None of these" (optional).** With `none_option: true`, each provider's step 2 also has a "none"
outcome. Under the true provider the target is the true model; under every wrong provider the
target is "none" (weighted by `none_weight`, default 0.5). Step 2 then also signals whether step 1
looks wrong. The final distribution is renormalised over the 18 real models. Providers with a
single model (qwen, moonshot) are not asked step 2 when `skip_single_child: true`.

## The two pathways

### Fixed head (`head: fixed`) — `ntl/models/neural.py: HierTextClassifier`

1. Run the backbone, take hidden states at the configured depths (`layers`, fractions of depth or
   absolute indices).
2. Pool (`mean`, `last`, `cls` or `mean+last`), concatenate, LayerNorm.
3. Optionally concatenate a projected stylometry vector (`style_features`).
4. `HierHead`: a shared trunk, `Linear → providers` for step 1, and for step 2 a small MLP over
   `[trunk ; embedding(provider)]` producing scores for all models, masked to that provider.

The label names never enter the model.

### Option reader (`head: reader`) — `ntl/models/reader.py`

The decisions are written into the input as text and one score is read per option.

**Joint mode** (one pass per passage). Encoder layout:

```
[CLS] passage [SEP] Decision 1: which provider's model wrote the passage? - openai [MASK] - google [MASK] ...
Decision 2, given that decision 1 is openai: which model wrote the passage? - gpt-5.5 [MASK] ... - none of these [MASK]
Decision 2, given that decision 1 is google: ... [SEP]
```

Each option is scored from the hidden state at its `[MASK]`. For decoders (Qwen), the same text is
used with a newline after each option and the score is read at that newline. A causal decoder sees
only options written before the one it scores, so order matters: `shuffle_options: true` reorders
options and decision-2 groups during training. The written-out options add about 300 tokens to
each sequence.

**Pairwise mode** (one pass per option, 26 per passage at inference):

```
[CLS] question [SEP] option [SEP] passage [SEP]        scored from [CLS]
```

Order cannot matter by construction. In training, each passage reads decision 1, decision 2 under
its true provider, and with probability `wrong_parent_rate` (0.25) decision 2 under one random
wrong provider (target "none"). Configured for small encoders only, because of the cost.

A single scalar scorer (LayerNorm → MLP → 1) is shared by all options. Option texts can be made
richer with `reader.descriptions` and the question wording changed with `reader.questions`.

Shared between the heads: backbone loading and truncation (`keep_layers`), LoRA, precision
(`ntl/models/hf.py: prepare_backbone`), the training loop (`NeuralTrainer`), loss, inference.

### Differences to keep in mind when comparing

| | fixed | reader |
|---|---|---|
| "none of these" | off by default | on by default |
| stylometry fused in | yes for `s1_encoder` | not supported (text only) |
| layers read | several depths | last layer by default |
| sequence length | passage only | passage + ~300 tokens (joint) |

For a like-for-like test, set `none_option` equal on both sides and `style_features: null` on
`s1_encoder` (see [06-ntl-training-and-evaluation.md](06-ntl-training-and-evaluation.md)).

## Neural training details

- Optimiser AdamW; backbone at `lr`, heads at `head_lr` (default 10× `lr`); linear warmup
  (`warmup`, 6%) then cosine decay; gradient clipping at 1.0; `grad_accum` supported.
- Length-bucketed shuffled batches. Mixed precision on CUDA (bf16 if supported, else fp16 with a
  grad scaler).
- After each epoch the held-out fold is scored; the epoch with the best balanced accuracy is kept.
- **Pool pre-training** (`pretrain:`): when a pool is configured, a first stage trains on the pool
  only, once, and its weights initialise every fold. Pool prompts never overlap train prompts, so
  sharing it across folds does not leak. After pre-training, `finetune_pool_fraction` (default 0)
  of the pool is mixed into each fold's fine-tuning.
- Saved weights contain only what was trained (LoRA adapters and heads for LoRA members), so fold
  checkpoints of an 8B model stay small. Loading checks that saved tensors match the current config.

## Calibration

Each member gets one temperature `T` fitted on its out-of-fold predictions by minimising NLL of
`p^(1/T)` (`pipeline.py: fit_temperature`). Stored in `meta.json` and applied to both out-of-fold
and test predictions before stacking.

## Stacking

Per pathway, two combiners over members' calibrated log-probabilities (`ntl/ensemble/stack.py`):

- `geo`: weighted geometric mean, one non-negative weight per member.
- `lr`: multinomial logistic regression on the concatenated log-probabilities.

With `stack.kind: auto`, both are scored by a **second prompt-grouped cross-validation** over the
out-of-fold rows and the better one is kept. The reported stack score is therefore out-of-sample.

## Cascade

If a pathway has both fast and slow members, `stack` also fits:

- a **fast stack** (fast members only) and a **full stack** (all members);
- a confidence score on the fast stack's output (`cascade.confidence`): `max_prob`, `margin`,
  `entropy`, or `sibling_margin` (low when the top two models share a provider and are close —
  where most errors sit);
- a curve of balanced accuracy vs share of passages escalated to the full stack, **with the score
  of escalating the same number of passages at random** at every point;
- a threshold: the cheapest point within `tolerance` of the best reachable score, optionally capped
  by `max_escalation`.

At prediction time with `--mode cascade`, only escalated passages run through the slow members.

## Post-processing

`postprocess.balance` (default 0 = off) nudges the predicted class mix towards uniform
(`ntl/ensemble/postprocess.py`). The hidden test mix is not uniform, so treat it as a tunable.

## Outputs per passage

`ntl predict --decisions file.parquet` writes, per passage: provider and `p_provider`, the model
inside that provider with `p_model_given_provider` and joint `p_model`, the top joint model (which
can differ from the greedy two-step answer), overall confidence and, in cascade mode, whether it
was escalated.

## Code map

```
src/ntl/
  cli.py               commands, pathway selection, comparison tables
  config.py            YAML with base: inheritance and --set overrides
  taxonomy.py          provider → model hierarchy
  data.py              loading, cleaning, pool filtering, class-balanced weights
  cv.py                prompt-grouped folds, persisted to folds.csv
  metrics.py           balanced accuracy, NLL, ECE, provider accuracy, per-length, two-step report
  pipeline.py          Run (everything a command needs), train_member, calibration, predict_member
  features/
    stylometry.py      376 hand-built style features
    ngrams.py          TF-IDF views, topic masking, passage edges
    lm.py              surprisal statistics and multi-depth hidden states from a frozen causal LM
    store.py           per-passage feature cache
  models/
    hf.py              loading, dtype, layer truncation, LoRA, offline model_map
    hier.py            HierOutput, fixed HierHead, two-step loss with "none"
    reader.py          option reader: question layout, codec, OptionReader
    neural.py          fixed-head model, trainer shared by both heads
    members.py         member types behind one interface
  ensemble/
    stack.py           geo / lr combiners and grouped cross-fitting
    cascade.py         confidence kinds, curve with random control, threshold, typed decisions
    postprocess.py     prediction balancing
  synth.py             optional synthetic data generator (unused by pipelines)
```
