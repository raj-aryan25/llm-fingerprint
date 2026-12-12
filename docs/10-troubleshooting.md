# 10. Troubleshooting and gotchas

## Stale results

- **`--resume` skips by existence, not by config.** If you change a member's settings and rerun
  with `--resume`, the old predictions are kept. Retrain explicitly (`--members name`, without
  `--resume`) or use a new `paths.artifacts`.
- **Stacks are not updated automatically.** Re-run `ntl stack` after retraining any member.
- **Same-size data changes are not detected.** `stack` skips members whose saved predictions have a
  different row count ("its saved predictions cover a different training set; retrain it"), but if you edit
  `train.csv` without changing its length, old predictions are silently misaligned. Use a fresh
  artifacts directory whenever the data changes.
- **Folds** are reused from `folds.csv` while the row ids and `n_splits` match; otherwise they are
  regenerated, which invalidates every member trained on the old folds.

## Errors

| Message | Cause / fix |
|---|---|
| `no trained members found; run ntl train first` | nothing in `<artifacts>/members/*/oof.npy` for this config's artifacts path |
| `unknown pathway 'x'` | not in `pathways:`; check the name |
| `unknown members: [...]` | `--members` names a member not in `members:` |
| `pathway 'x' has not been stacked` | run `ntl stack` (or `--pathway x`) before predicting with it |
| `no test file: pass --test or set paths.test` | `predict` needs a test file |
| `the option reader takes text only; remove style_features` | a `head: reader` member has `style_features` |
| `saved weights do not fit this member's configuration` | head, backbone, LoRA or layer settings changed since the fold models were saved; retrain or restore the config |
| `label 'x' is not in the taxonomy` | the `model` column has a name missing from `configs/taxonomy.yaml` |
| `only N prompts for K folds` | too few prompts (e.g. `debug.max_prompts` smaller than `cv.n_splits`) |
| `could not locate the transformer blocks` | `keep_layers` on an architecture whose block list is not at a known path; add the path to `_LAYER_PATHS` in `ntl/models/hf.py` |
| system-one-mini: `expects an encoder tokenizer with [CLS] and [SEP]` | decoder backbones are not supported there |
| system-one-mini: `appears under several ... options` | a child name is ambiguous; map a `step1` column in `data.columns` |

## Performance

- **Slow LM features on CPU**: the reference LM (Qwen3-0.6B) is run once per passage and cached.
  For quick experiments use a smaller `features.lm.model` (results change; the cache key changes too).
- **Out of memory with LLM members**: lower `batch_size` and raise `grad_accum`, enable
  `gradient_checkpointing`, lower `keep_layers` or `max_length`, or try `load_in_4bit: true`
  (untested). `llm_reader` needs more memory than `llm_lora` (longer sequences).
- **Pairwise reader is slow**: by design (26 passes per passage at inference). Reduce
  `max_length`, raise `max_rows` on a large GPU, or use the joint reader.
- **LightGBM slow on many cores**: it uses `n_jobs: 4` by default; set `clf.n_jobs` in the member.
- Feature caches and fold models can grow large; delete `<artifacts>/features/` freely (it is
  recomputed), not `members/`.

## Things that look wrong but are expected

- Hugging Face prints a load report listing `lm_head.weight` as UNEXPECTED when a causal LM is
  loaded without its LM head. Harmless.
- Scores from `configs/smoke.yaml` are near chance: tiny models, 30 prompts, one epoch.
- `greedy` and `exact` columns are equal for non-neural members — they are not reported there.
- After temperature scaling, accuracy can move slightly for two-step outputs in
  `system-one-mini` because `T1` and `T2` reweight the two steps separately.
- In cascade mode, passages not escalated never run the slow members, so their `decisions`
  come from the fast stack alone.
