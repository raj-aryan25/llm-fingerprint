# 5. name-that-llm: configuration reference

Configs are YAML files in `name-that-llm/configs/`. Paths inside them are relative to the
`name-that-llm/` folder.

| File | Purpose |
|---|---|
| `default.yaml` | the full recipe: all members, all pathways (GPU for neural members) |
| `smoke.yaml` | inherits `default.yaml`; 30 prompts, 3 folds, tiny models; wiring check only |
| `kaggle.yaml` | inherits `default.yaml`; offline paths and `model_map` for a Kaggle notebook |
| `taxonomy.yaml` | provider → model hierarchy; leaf names must match the `model` column exactly |

## Inheritance and overrides

- `base: other.yaml` loads that file first and merges this one on top (nested mappings merge;
  lists and scalars replace).
- A member set to `null` in a child config (or with `--set members.x=null`) is removed.
- `--set a.b.c=value` overrides any value after loading; values are parsed as YAML.

To make an experiment config, create e.g. `configs/exp_reader_none_off.yaml`:

```yaml
base: default.yaml
paths:
  artifacts: artifacts/exp_reader_none_off
members:
  s1_reader: {none_option: false}
  llm_reader: {none_option: false}
```

## Top-level sections

### `paths`

| Key | Meaning |
|---|---|
| `train` | train csv (`id, prompt_id, text, model`) |
| `test` | test csv (`id, text`); `null` for train-only runs |
| `pool` | list of extra labelled files; `[]` for none |
| `taxonomy` | label hierarchy file; if missing, providers are inferred from label prefixes |
| `artifacts` | output directory for this run |
| `cache` | feature cache directory; default `<artifacts>/features` (set it when artifacts are read-only) |

### `model_map`

Hugging Face name → local directory. Every model load goes through it. Used for offline runs.

### `debug.max_prompts`

Keep only this many prompts of `train.csv` (random, seeded). For quick runs.

### `cv`

`n_splits` (default 5) and `seed` for `StratifiedGroupKFold` on `prompt_id`. Folds are written to
`folds.csv` and reused while the training set and `n_splits` are unchanged.

### `pool`

| Key | Default | Meaning |
|---|---|---|
| `weight` | 0.85 | per-row weight of a pool passage relative to a train passage |
| `max_per_label` | 8000 | cap per model (random sample) |
| `min_words`, `max_words` | 25, 400 | length filter |
| `query` | null | pandas query applied to the raw pool, e.g. `"model != 'kimi-k3' or gen_reasoning == 'high'"` |

### `features`

| Key | Meaning |
|---|---|
| `stylometry.n_jobs` | processes for stylometry extraction |
| `lm.model` | frozen causal LM for surprisal and hidden-state features (default `Qwen/Qwen3-0.6B`) |
| `lm.layers` | depths to pool (floats = fraction of depth, ints = block index) |
| `lm.max_length`, `lm.batch_size` | tokens per passage, batch size |

Changing any `features.lm` value creates a new cache file (the file name includes a hash of these
settings), so old and new features do not mix.

### `members.<name>` — common keys

| Key | Meaning |
|---|---|
| `type` | `ngram_linear`, `dense` or `neural` |
| `tier` | `fast` or `slow`; decides fast stack vs escalation tier |

### `ngram_linear` members

| Key | Meaning |
|---|---|
| `views` | list of TF-IDF views; each takes `TfidfVectorizer` arguments (`analyzer`, `ngram_range`, `max_features`, …) plus `name`, `weight`, `distort: {mode: dvma\|dvsa\|suffix, top_k}`, `edges: N` |
| `clf` | `{kind: lr, C}`, `{kind: sgd, alpha, max_iter}` (for very large pools) or `{kind: svc, C}` |

### `dense` members

| Key | Meaning |
|---|---|
| `features` | any of `stylometry`, `surprisal`, `lm_emb` |
| `clf` | `{kind: gbm, ...LightGBM params}` or `{kind: lr, C, pca: N}` |

### `neural` members

| Key | Default | Meaning |
|---|---|---|
| `head` | `fixed` | `fixed` or `reader` — the pathway choice |
| `backbone` | — | Hugging Face name (encoder or decoder) |
| `keep_layers` | none | keep only the first K transformer blocks |
| `layers` | `[1.0]` | hidden states to use (fixed: pooled and concatenated; reader: read at each option) |
| `pooling` | `mean` | fixed head only: `mean`, `last`, `cls`, `mean+last` |
| `style_features` | none | fixed head only: dense features fused into the head, e.g. `[stylometry]` |
| `none_option` | false (fixed) / true (reader) | step-2 "none of these" |
| `none_weight` | 0.5 | loss weight of the "none" targets |
| `skip_single_child` | true | no step 2 for single-model providers |
| `step2_weight` | 1.0 | loss weight of step 2 |
| `lora` | none | `{r, alpha, dropout, target_modules}`; omit for full fine-tuning |
| `load_in_4bit` | false | 4-bit base weights (needs bitsandbytes; untested) |
| `dtype` | auto | `auto` (bf16/fp16 on GPU with LoRA, fp32 otherwise), or explicit |
| `freeze_backbone` | false | train only the head |
| `gradient_checkpointing` | false | trade compute for memory |
| `max_length` | 384 | passage tokens (the reader adds the options on top) |
| `epochs`, `lr`, `head_lr` | 3, 2e-5, 10×lr | |
| `batch_size`, `grad_accum`, `eval_batch_size` | 16, 1, 2×batch | |
| `warmup`, `weight_decay`, `max_grad_norm`, `label_smoothing` | 0.06, 0.01, 1.0, 0.05 | |
| `pretrain` | none | `{epochs, lr}` for a first stage on the pool (only if a pool is configured) |
| `finetune_pool_fraction` | 0 with pretrain, else 1 | share of the pool mixed into each fold |
| `predict_folds` | all | e.g. `[0, 1]`: use fewer fold models at inference to save time |
| `device` | auto | `cuda`, `cpu` or `auto` |
| `amp` | true | mixed precision on CUDA |

Reader-only keys under `reader:`:

| Key | Default | Meaning |
|---|---|---|
| `mode` | `joint` | `joint` (one pass) or `pairwise` (one pass per option) |
| `shuffle_options` | true | joint: shuffle option and group order in training |
| `wrong_parent_rate` | 0.25 | pairwise: chance a training passage also reads a wrong provider's step 2 |
| `scorer_hidden` | 256 | width of the option scorer |
| `max_rows` | 96 | pairwise inference: sequences per backbone call |
| `questions` | built-in | `{step1: "...", step2: "... {provider} ..."}` |
| `descriptions` | none | option name → text shown instead of the bare name |
| `none_label` | `none of these` | text of the "none" option |
| `causal` | auto | force decoder (`true`) or encoder (`false`) layout |

### `pathways`

Named member lists. Defaults:

```yaml
pathways:
  fixed:           [tfidf_lr, distort_lr, style_gbm, lm_probe, s1_encoder, llm_lora]
  reader:          [tfidf_lr, distort_lr, style_gbm, lm_probe, s1_reader, llm_reader]
  reader_pairwise: [tfidf_lr, distort_lr, style_gbm, lm_probe, s1_pairwise, llm_reader]
  both:            [tfidf_lr, distort_lr, style_gbm, lm_probe, s1_encoder, s1_reader, llm_lora, llm_reader]
```

Add your own freely (e.g. `neural_only: [s1_reader, llm_reader]`). Members in several pathways are
trained once. Without a `pathways` section there is one pathway called `all`.

### `stack`

`kind`: `geo`, `lr` or `auto`; `C` for the `lr` combiner.

### `cascade`

`confidence` (`max_prob`, `margin`, `entropy`, `sibling_margin`), `max_escalation` (cap on the
share sent to the LLM tier, or null), `tolerance` (accept the cheapest threshold within this much
of the best balanced accuracy).

### `postprocess`

`balance`: 0 (off) to 1 (force a uniform predicted class mix).

## Adding a new member

1. Add a block under `members:` with an existing `type` and new settings; e.g. a second LoRA LLM
   with a different backbone or `keep_layers`.
2. Add its name to one or more `pathways`.
3. `ntl train --members <name>` then `ntl stack`.

A new member *type* means a class in `ntl/models/members.py` implementing `fit`, `predict_proba`,
`save`, `load`, registered in `MEMBER_TYPES`.
