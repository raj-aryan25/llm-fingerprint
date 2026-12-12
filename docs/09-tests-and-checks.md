# 9. Tests and checks

## Running the test suites

```bash
cd /home/raj/Codec/tarun/name-that-llm && pytest -q
```

```bash
cd /home/raj/Codec/tarun/system-one-mini && pytest -q
```

Both need no data and no downloads: they build random 2–3 layer models (a BERT-style encoder with
`[CLS]/[SEP]/[MASK]`, and a Llama-style decoder) and tokenizers on the fly from a few dozen toy
sentences. Each suite runs in under a minute on CPU. Last result: **51 passed** and **33 passed**,
with FutureWarnings treated as errors.

Set `HF_HUB_OFFLINE=1` to guarantee nothing is fetched.

## What the tests cover

### name-that-llm (`tests/`)

| File | Covers |
|---|---|
| `test_hier.py` | two-step output is a proper distribution; "none" option placement and renormalisation; loss gradients; "none" term direction; `step2_asked` masking |
| `test_reader.py` | question/option layout; joint and pairwise layouts for encoder and decoder (read positions land on each option); wrong-provider sampling; forward/backward for all four reader variants; sliced inference equals one pass; pairwise scores independent of other options |
| `test_neural.py` | fit → predict → save → reload for 7 head/backbone combinations (encoder fixed, fixed + none, reader joint, reader pairwise, LoRA decoder fixed with checkpointing, LoRA decoder reader, frozen decoder); style fusion; refusing mismatched weights; layer truncation |
| `test_features.py` | stylometry width and finiteness; topic masking; n-gram views; LM features and the feature cache; config inheritance; Kaggle `model_map` covers every backbone; data loading, pool filtering, class-balanced weights, grouped folds |
| `test_ensemble.py` | geo/lr combiners; save/load; all confidence kinds; `sibling_margin`; cascade curve and random control; typed decisions; temperature recovery; balancing; reports |
| `test_pipeline.py` | full CLI run: train one pathway, `--resume` the rest, stack all pathways, predict with each pathway in both modes, default best pathway, report with confusion; stale predictions are skipped; unknown names error; train-only run without a test file |

### system-one-mini (`tests/`)

| File | Covers |
|---|---|
| `test_schema.py` | tree, index maps, duplicate child names, label encoding, invalid schemas, layout |
| `test_model.py` | pairwise and joint layouts; codec requirements; all heads forward/backward; flat head equals a plain softmax; pairwise independence and sliced inference; two-pass greedy/beam reads; loss ignores unread parents |
| `test_decide.py` | exact composition formula; "none" letting exact/beam recover from a wrong step 1 while greedy cannot; abstention; chain selection; temperature recovery on synthetic scores; metrics on known values |
| `test_end_to_end.py` | train all four heads via CLI; run directory completeness; load and decide under every chain; two-pass reads match the full read; abstention; `eval`, `decide`, `baseline`, `compare`; `--set` overrides and splitting without groups |

## Other checks that were run

- Compile all sources with warnings as errors; import every module.
- A standard-library static check for unused imports and undefined names (no problems). There is
  no project linter configured; `ruff check` would be a reasonable addition.
- All YAML configs parse; `scripts/run_pathways.sh` passes `bash -n`.
- **Forward pass on real backbones** from the local cache (no training): every
  `system-one-mini` head on `jhu-clsp/ettin-encoder-17m`, and the five neural members of
  `configs/smoke.yaml` (`ettin-encoder-17m`, `pythia-70m` with LoRA) — probabilities valid.
- LoRA adapters receive gradients with and without activation checkpointing, for both heads.

## What has NOT been verified

- Any training on the real competition data; there are **no accuracy numbers**.
- The full-size backbones (`ModernBERT-base`, `Qwen3-0.6B`, `Qwen3-8B`, `ettin-encoder-32m`).
- GPU execution, mixed precision, 4-bit loading, multi-GPU.
- Memory use and run time at full size; whether the LLM members fit Kaggle's 9 hours.
- The Kaggle notebook script (`kaggle/predict.py`) in a real offline notebook.
- `cross-encoder/ettin-reranker-32m-v1` as a starting checkpoint.

## Adding tests

Fixtures live in each `tests/conftest.py`: `tax`/`schema`, `toy_frame(...)`, `tiny_encoder`,
`tiny_decoder` (name-that-llm only). Keep new tests on these tiny models so the suites stay fast
and offline.
