# 4. name-that-llm: running the pipeline paths

All commands run from `name-that-llm/` with the environment active. Every command takes
`--config <file>` and any number of `--set key=value` overrides.

## Commands

| Command | Does |
|---|---|
| `ntl train` | fit members with prompt-grouped CV; writes out-of-fold and test probabilities and fold models |
| `ntl stack` | per pathway: fast and full stacks, cascade; prints the comparison tables |
| `ntl predict` | apply one pathway's saved models to a test file; writes `submission.parquet` |
| `ntl report` | re-print all scores and comparison tables; optional confusion matrices |
| `ntl run` | `train` + `stack` + `predict` (predict is skipped if no test file is configured) |
| `ntl synth` | optional: generate a made-up dataset in the competition layout (not used by any pipeline) |

Useful flags:

| Flag | On | Meaning |
|---|---|---|
| `--pathway NAME` | train, stack, predict, run | restrict to one pathway (`fixed`, `reader`, `reader_pairwise`, `both`) |
| `--members a,b` | train, run | restrict to named members |
| `--resume` | train, run | skip members whose predictions already exist for this training set |
| `--mode full\|cascade` | predict, run | every member on every passage, or LLM only for unsure passages |
| `--threshold X` | predict, run | override the fitted cascade threshold |
| `--decisions FILE` | predict, run | also write typed two-step decisions per passage |
| `--labels FILE` | predict, run | csv with `id,model` to score the predictions |
| `--test FILE` | predict, run | test file, relative to the current directory (default `paths.test`) |
| `--out FILE` | predict, run | submission path (default `submission.parquet`) |
| `--confusion` | report | also write confusion matrices per stack |

## Path 0 — wiring check on your data (CPU, minutes)

Uses 30 prompts of the real `train.csv`, 3 folds and tiny stand-in models for every member, so all
member types and all pathways run once. **Scores from this mean nothing.**

```bash
ntl run --config configs/smoke.yaml
```

Artifacts go to `artifacts/quickcheck/`. Set `paths.test` (or pass `--test`) to also exercise
`predict`.

## Path 1 — classical members only (CPU)

No GPU needed. Gives the n-gram + stylometry + LM-probe baseline.

```bash
ntl train --config configs/default.yaml --members tfidf_lr,distort_lr,style_gbm,lm_probe
```

```bash
ntl stack --config configs/default.yaml
```

`stack` fits every pathway that has trained members; with only classical members trained each
pathway contains just those four, and no cascade is fitted (there is no slow tier).

## Path 2 — the `fixed` pathway

Classical members + `s1_encoder` (fixed head, ModernBERT) + `llm_lora` (fixed head, Qwen3-8B LoRA).

```bash
ntl train --config configs/default.yaml --pathway fixed --resume
```

```bash
ntl stack --config configs/default.yaml --pathway fixed
```

```bash
ntl predict --config configs/default.yaml --pathway fixed --mode cascade --out submission_fixed.parquet
```

## Path 3 — the `reader` pathway

Classical members + `s1_reader` + `llm_reader` (option readers, joint mode).

```bash
ntl train --config configs/default.yaml --pathway reader --resume
```

```bash
ntl stack --config configs/default.yaml --pathway reader
```

```bash
ntl predict --config configs/default.yaml --pathway reader --mode cascade --out submission_reader.parquet
```

## Path 4 — the `reader_pairwise` pathway

Same as `reader`, but the small encoder is `s1_pairwise` (Ettin-32M, one pass per option, order
independent). It shares `llm_reader` with Path 3.

```bash
ntl train --config configs/default.yaml --pathway reader_pairwise --resume
```

## Path 5 — compare everything

After training the pathways you care about, stack them all and print the side-by-side tables:

```bash
ntl stack --config configs/default.yaml
```

```bash
ntl report --config configs/default.yaml --confusion
```

`scripts/run_pathways.sh` runs `fixed` and `reader` training, then stack and report:

```bash
scripts/run_pathways.sh configs/default.yaml
```

The `both` pathway stacks all neural members of both heads together, to see whether they
complement each other.

## Predicting

```bash
ntl predict --config configs/default.yaml --test data/test.csv --out submission.parquet
```

Without `--pathway`, predict uses the pathway with the best full-stack balanced accuracy recorded
by the last `ntl stack` (`summary.json: best_pathway`). Output: parquet with `id, model`.

Add `--decisions decisions.parquet` for the typed per-passage decisions, and `--labels
labels.csv` to score against known answers (e.g. a held-out file you created).

## Training only some members, or retraining one

```bash
ntl train --config configs/default.yaml --members s1_reader
```

Without `--resume`, the named members are retrained and overwrite their previous outputs. Re-run
`ntl stack` afterwards; stacks are not updated automatically.

## Overriding settings from the command line

```bash
ntl train --config configs/default.yaml --pathway reader --set members.s1_reader.epochs=6 --set cv.n_splits=3
```

Values are parsed as YAML, so lists and mappings work: `--set "paths.pool=[data/pool.parquet]"`.
A member set to `null` is removed: `--set members.llm_reader=null`.

**Use a separate `paths.artifacts` per experiment** when you change anything that affects a
member's predictions (see [10-troubleshooting.md](10-troubleshooting.md)):

```bash
ntl train --config configs/default.yaml --set paths.artifacts=artifacts/exp_none_on
```

## Where outputs go

```
artifacts/<run>/
  folds.csv                      fold id per train row (created once, reused)
  taxonomy.json                  label order used for every array
  features/                      cached stylometry and LM features
  members/<name>/
    oof.npy                      [n_train, 18] out-of-fold probabilities (uncalibrated)
    oof_steps.npz                neural only: provider, cond, none probabilities behind oof.npy
    test.npy                     [n_test, 18] fold-averaged test probabilities (uncalibrated)
    fold<k>/                     the fitted fold model (model.joblib or model.pt)
    meta.json                    temperature, scores, head, backbone, training time
  stack/<pathway>/
    full.joblib, full_oof.npy, full_test.npy
    fast.joblib, fast_oof.npy, fast_test.npy      only when the pathway has a slow tier
    cascade.json, cascade_curve.csv               only when the pathway has a slow tier
    confusion_full.csv, confusion_fast.csv        after `report --confusion`
  summary.json                   per-pathway scores and best_pathway
  comparison_members.csv         member table
  comparison_pathways.csv        pathway table
```
