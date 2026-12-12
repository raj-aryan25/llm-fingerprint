# 6. name-that-llm: training, testing and comparing pathways

## How "testing" works here

There is no separate test set with labels in the competition, so model quality is measured with
**prompt-grouped cross-validation** on `train.csv`:

- Folds hold out whole prompts (`StratifiedGroupKFold` on `prompt_id`), mirroring test passages that
  answer unseen prompts. Random splits would leak topic and overstate scores.
- Every member predicts each passage once, from the fold model that did not see its prompt
  (out-of-fold predictions). All member scores are computed on these.
- Stacks and the cascade threshold are scored with a second grouped CV over the out-of-fold rows.
- Pool rows are never used for validation. Community experience says pool-trained CV reads about
  0.03–0.04 above the leaderboard; expect the same here.

To test on data you hold out yourself, keep a labelled csv aside (`id, text, model`), predict it as a
test file and pass `--labels`:

```bash
ntl predict --config configs/default.yaml --test data/holdout.csv --labels data/holdout.csv --out holdout_pred.parquet
```

(Remove those rows from `train.csv` first, or the held-out score will be inflated.)

## A suggested sequence

1. **Wiring check on your data** (CPU): `ntl run --config configs/smoke.yaml`. Confirms data
   loads, all members run, tables print.
2. **Classical baseline** (CPU): train `tfidf_lr,distort_lr,style_gbm,lm_probe` with
   `configs/default.yaml`, then `ntl stack`. Public reference for TF-IDF + LR alone is ≈ 0.34 CV.
3. **Small encoders**: train `s1_encoder` and `s1_reader` (and optionally `s1_pairwise`). These
   are the cleanest fixed-vs-reader comparison at modest cost.
4. **LLM members** (GPU): `llm_lora` and `llm_reader`. The most expensive step; consider
   `--set cv.n_splits=3` or fewer epochs for a first pass, in a separate artifacts directory.
5. **Add a pool** if allowed; re-train with `pretrain` stages active. Expect most of the gain here.
6. `ntl stack` for all pathways, then `ntl report --confusion`.

## Making the fixed vs reader comparison fair

By default the two heads differ in more than the head. For a controlled comparison of the small
encoders, run in a dedicated artifacts directory:

```yaml
# configs/exp_fair.yaml
base: default.yaml
paths: {artifacts: artifacts/exp_fair}
members:
  s1_encoder: {style_features: null, none_option: true, layers: [1.0]}
  s1_reader:  {none_option: true, layers: [1.0]}
```

```bash
ntl train --config configs/exp_fair.yaml --members s1_encoder,s1_reader
```

Then compare the two member rows. Other single-variable experiments worth running:

| Question | Change |
|---|---|
| Does "none of these" help? | `none_option` true vs false on one member |
| Does step-1 conditioning matter? | compare `greedy` vs `exact` columns of a member |
| Does joint reading suffer from order? | `s1_reader` vs `s1_pairwise` (same backbone via `--set members.s1_pairwise.backbone=...`) |
| Do the two heads complement each other? | `both` pathway vs `fixed` and `reader` |
| Is the cascade worth it? | `vs random` column; `--mode full` vs `--mode cascade` |
| Which LM depths matter? | `layers` on the fixed head |
| How much does truncating the LLM cost? | `keep_layers` 16 / 24 / 36 |

Change one thing at a time and keep the same `cv.seed`, so folds are identical.

## Reading the output

### Per member (printed after each member trains, and by `stack`/`report`)

```
[s1_reader] n=2699  balanced_acc=…  provider_acc=…  within-provider errors=…%  nll=…  ece=…
    by words: 1-60: … (n=…)  61-120: …  121-180: …  >180: …
    hardest classes: gemini-3.7-flash: …  …
    two-step: step1_acc=…  step2_acc|true provider=…  greedy=…  exact=…  p(none): … under the true provider, … under a wrong one
```

| Field | Meaning |
|---|---|
| `balanced_acc` | the competition metric, on out-of-fold predictions |
| `provider_acc` | how often the predicted model is from the right provider |
| `within-provider errors` | share of errors that are the right provider, wrong model |
| `nll`, `ece` | after temperature scaling; lower is better; matters for stacking and the cascade |
| `by words` | plain accuracy by passage length (short passages are hardest) |
| `step1_acc` | provider decision alone |
| `step2_acc\|true provider` | model decision when told the right provider |
| `greedy` vs `exact` | following step 1 blindly vs best product over all providers; a gap means step-1 mistakes cost accuracy |
| `p(none)` | should be near 0 under the true provider and near 1 under wrong ones if "none" works |

### Member table (`comparison_members.csv`)

One row per trained member: head (`-`, `fixed`, `reader/joint`, `reader/pairwise`), tier,
balanced accuracy, provider accuracy, NLL, ECE, greedy, exact, minutes.

### Pathway table (`comparison_pathways.csv`)

```
pathway       members     fast     full  cascade  escalated  vs random
```

| Column | Meaning |
|---|---|
| `fast` | stack of the fast tier alone |
| `full` | stack of every member, every passage |
| `cascade` | balanced accuracy at the chosen threshold |
| `escalated` | share of passages that reach the LLM at that threshold |
| `vs random` | cascade minus random escalation of the same share; near zero means the gate adds nothing |

`best pathway` is the one with the highest `full` score; `ntl predict` uses it by default.

`stack/<pathway>/cascade_curve.csv` has the whole curve (escalated share, gated score, random
score) for plotting.

## Time and cost notes

- Classical members and stylometry: minutes on CPU for the competition train set. The LM features
  (Qwen3-0.6B) are slow on CPU; they are cached after the first run.
- Each neural member trains `n_splits` fold models (plus one pre-training stage with a pool).
- `s1_pairwise` reads 26 sequences per passage at inference and about 10–15 per passage in
  training.
- `llm_reader` sequences are ~300 tokens longer than `llm_lora`'s (hence the smaller default
  batch).
- None of these times have been measured on real hardware for this code.

## What is not a valid comparison

- Members trained in different artifacts directories with different `cv.n_splits`/`cv.seed` or
  different `debug.max_prompts`: their out-of-fold rows do not line up. `stack` refuses members
  whose prediction count differs from the training set, but it cannot detect a same-size change.
- Scores from `configs/smoke.yaml` (tiny models, 30 prompts).
- Scores from `ntl synth` data.
