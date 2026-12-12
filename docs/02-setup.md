# 2. Setup

## Requirements

- Linux or macOS, Python ≥ 3.10 (the existing environment uses 3.12).
- CPU is enough for: the classical members, the small encoders on small data, all tests.
- A GPU is needed for: the full-size encoder members (ModernBERT-base) at reasonable speed and the
  LLM members (Qwen3-8B with LoRA). Memory and time at full size **have not been measured**.
  Kaggle's free T4s have no bf16; the code falls back to fp16 automatically.
- Disk: Hugging Face model downloads (Qwen3-8B ≈ 16 GB in bf16) and feature caches.

Library versions in the existing environment (tested with these):

| Package | Version |
|---|---|
| torch | 2.15.0 (CPU build) |
| transformers | 5.27.0 |
| scikit-learn | 1.10.0 |
| peft | 0.22.0 |
| lightgbm | 4.7.0 |

The code handles two API changes in these versions: transformers 5 uses `dtype=` instead of
`torch_dtype=`, and scikit-learn 1.10 deprecates `LogisticRegression(C=...)` in favour of `alpha`
(= 1/C). Configs keep using `C`.

## Using the existing environment

```bash
source /home/raj/Codec/tarun/.venv/bin/activate
```

Both packages are installed in editable mode, so `ntl` and `s1mini` are on the path and source
edits take effect immediately.

## Creating a fresh environment

With `uv` (what the existing one was made with):

```bash
cd /home/raj/Codec/tarun && uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -e "name-that-llm[dev]" -e "system-one-mini[dev]"
```

Or with plain pip inside any virtual environment:

```bash
pip install -e "name-that-llm[dev]" -e "system-one-mini[dev]"
```

On a CUDA machine install the matching CUDA build of PyTorch first (see pytorch.org). For 4-bit
loading of the LLM (`load_in_4bit: true`) also install the `gpu` extra: `pip install -e
"name-that-llm[gpu]"` (adds bitsandbytes; untested).

## Data

The competition files need a Kaggle account and acceptance of the competition rules, so they are
not in the repository. Download them from the competition's Data tab (or with the Kaggle CLI:
`kaggle competitions download -c name-that-llm`) and place them as:

```
name-that-llm/data/train.csv     id, prompt_id, text, model
name-that-llm/data/test.csv      id, text            (optional; needed only for predict)
```

`system-one-mini`'s configs read the same `name-that-llm/data/train.csv`.

### Optional: external data ("pool")

Extra labelled passages from the same 18 models can be added. A pool file is csv, parquet or jsonl
with at least `text` and `model`; `prompt_id` and other columns are optional. Add it to
`paths.pool` in the config:

```yaml
paths:
  pool: [data/open_pool.parquet]
```

Pool rows are used **only on the training side** of every fold, never for validation. Rows with
labels outside the taxonomy, duplicates, and anything that also appears in train or test are
dropped automatically. Check the competition's external-data rules before using any pool.

### Leftover synthetic files

`name-that-llm/data/synth/` and `name-that-llm/artifacts/smoke/` (≈ 215 MB) come from an early
smoke run on generated data that was stopped. Nothing uses them; they can be deleted. The
`ntl synth` command that produced them is optional and not part of any pipeline.

## Models downloaded on first use

| Used by | Hugging Face name |
|---|---|
| reference LM for `style_gbm` / `lm_probe` features | `Qwen/Qwen3-0.6B` |
| small encoder members (`s1_encoder`, `s1_reader`) | `answerdotai/ModernBERT-base` |
| pairwise reader `s1_pairwise`, and `system-one-mini` default | `jhu-clsp/ettin-encoder-32m` / `jhu-clsp/ettin-encoder-17m` |
| LLM members (`llm_lora`, `llm_reader`) | `Qwen/Qwen3-8B` |
| `configs/smoke.yaml` stand-ins | `EleutherAI/pythia-14m`, `EleutherAI/pythia-70m`, `jhu-clsp/ettin-encoder-17m` |

Set `HF_HOME` to choose where they are cached. On an offline machine, pre-download them and use
`model_map` (see [07-kaggle-submission.md](07-kaggle-submission.md)).

## Quick sanity check

```bash
cd /home/raj/Codec/tarun/name-that-llm && pytest -q
```

```bash
cd /home/raj/Codec/tarun/system-one-mini && pytest -q
```

Both run in under a minute on CPU and need no downloads or data (see
[09-tests-and-checks.md](09-tests-and-checks.md)).
