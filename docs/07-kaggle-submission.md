# 7. Kaggle submission (offline inference)

The competition runs inference in a notebook with **no internet** (≤ 9 h, CPU or GPU). The plan:
train elsewhere, upload the artifacts and model weights as Kaggle datasets, and run only `ntl
predict` in the notebook. **This path has not been run on Kaggle yet.**

## 1. Train and stack locally

Use the config you intend to submit with (e.g. `configs/default.yaml`), then `ntl stack`. Note
which pathway you want (`summary.json: best_pathway`, or choose one).

## 2. Create Kaggle datasets

| Dataset | Contents |
|---|---|
| code | the `name-that-llm/` folder (without `data/` and `artifacts/`) |
| artifacts | the trained `artifacts/<run>/` folder: `taxonomy.json`, `members/` (including `fold*/` and `meta.json`), `stack/`, `summary.json` |
| one per backbone | a local copy of each Hugging Face model the pathway loads (folder with `config.json`, weights, tokenizer files) |

Backbones a pathway needs:

| Pathway | Models |
|---|---|
| any with `style_gbm`/`lm_probe` | `Qwen/Qwen3-0.6B` (reference LM for features) |
| fixed | `answerdotai/ModernBERT-base`, `Qwen/Qwen3-8B` |
| reader | `answerdotai/ModernBERT-base`, `Qwen/Qwen3-8B` |
| reader_pairwise | `jhu-clsp/ettin-encoder-32m`, `Qwen/Qwen3-8B` |

Download a model locally with `hf download <name> --local-dir <dir>` and upload `<dir>`.

The `features/` cache in the artifacts is not needed; test features are computed in the notebook.

## 3. Point the config at the inputs

Edit `configs/kaggle.yaml` (it inherits `default.yaml`, so member settings match training — if you
trained with another config, change its `base:` to that file):

```yaml
base: default.yaml
paths:
  test: /kaggle/input/name-that-llm/test.csv
  artifacts: /kaggle/input/ntl-artifacts/default     # read-only is fine
  cache: /kaggle/working/ntl_cache                    # must be writable
model_map:
  Qwen/Qwen3-0.6B: /kaggle/input/qwen3-0-6b
  Qwen/Qwen3-8B: /kaggle/input/qwen3-8b
  answerdotai/ModernBERT-base: /kaggle/input/modernbert-base
  jhu-clsp/ettin-encoder-32m: /kaggle/input/ettin-encoder-32m
```

Use the folder names Kaggle actually gives your datasets.

## 4. The notebook

Copy `kaggle/predict.py` into a cell and set:

```python
CODE = "/kaggle/input/ntl-code/name-that-llm"   # where the code dataset is mounted
PATHWAY = None    # None = best pathway from `ntl stack`, or "fixed" / "reader" / ...
MODE = "full"     # or "cascade"
```

It sets the Hugging Face libraries offline, copies the code to `/kaggle/working`, finds `test.csv`
under `/kaggle/input`, and runs `ntl predict`, writing `/kaggle/working/submission.parquet` (and
`decisions.parquet`). The packages it needs (torch, transformers, peft, scikit-learn, lightgbm,
pandas, pyarrow, pyyaml) are normally preinstalled on Kaggle; if any is missing, attach a wheel
dataset.

## Keeping within the time limit

- `--mode cascade` runs the LLM only on escalated passages (see the `escalated` share in the
  pathway table).
- `predict_folds: [0, 1]` on the LLM member averages 2 fold models instead of all 5.
- Smaller `keep_layers` shortens the LLM forward pass (but must match training).
- Use a T4 ×2 or P100 GPU session; fp16 is selected automatically on T4.

## Checklist before submitting

- [ ] The pathway predicts locally with `--test` on a copy of the test file.
- [ ] `configs/kaggle.yaml` inherits the training config.
- [ ] Every backbone the pathway loads appears in `model_map`.
- [ ] The artifacts dataset contains `taxonomy.json`, `members/*/fold*`, `members/*/meta.json`, `stack/<pathway>/`.
- [ ] `submission.parquet` has columns `id, model` and one row per test passage.
