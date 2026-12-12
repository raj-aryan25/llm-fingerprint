# 11. Status and next steps

## Status (as of handoff)

| Item | State |
|---|---|
| Research review (`research/system_one_models_review.md`) | done |
| name-that-llm: classical members, features, CV, calibration, stacking, cascade | implemented, wiring-tested |
| name-that-llm: neural fixed-head pathway | implemented, wiring-tested, forward pass on small real backbones |
| name-that-llm: neural option-reader pathway (joint and pairwise) | implemented, wiring-tested, forward pass on small real backbones |
| name-that-llm: Kaggle offline inference | written (`configs/kaggle.yaml`, `kaggle/predict.py`), not run on Kaggle |
| system-one-mini: reader / fixed / flat, chains, calibration, API, CLI | implemented, wiring-tested, forward pass on ettin-encoder-17m |
| Training on real data | **not started** — owned by the project owner |
| Accuracy numbers | **none yet** |
| Version control | the folder is **not a git repository**; consider `git init` before changes |

## Decisions made and why

- **Both heads kept as separate pathways.** The owner wants to compare a Jev-style option reader with
  a fixed classifier head experimentally. The review predicts the reader will not beat the fixed
  head for attribution (option names carry no style signal), but that is to be tested.
- **Two-step provider → model decision everywhere**, with exact composition as the default; greedy
  and exact are both reported to show what conditioning on step 1 costs.
- **"None of these" at step 2**, on by default for readers, optional for the fixed head, to let the
  composition recover from step-1 mistakes.
- **Random-escalation control in the cascade**, because published evidence found confidence gates
  no better than random.
- **No synthetic data.** An early smoke test on generated data was stopped at the owner's request;
  `ntl synth` remains as an optional tool only.
- **Owner runs training and testing.** The code was delivered with static and wiring checks only.

## Open questions for the owner

1. Will an external pool be used (and is it allowed by the competition rules)? It is the biggest
   expected lever.
2. Which GPU will training use? This decides LLM size, `keep_layers`, 4-bit, and batch settings.
3. Should the `s1_pairwise` member start from `cross-encoder/ettin-reranker-32m-v1` (review's
   suggestion) instead of the raw encoder?

## Suggested next steps

1. `git init` both projects (or the whole folder) and commit the current state.
2. Download `train.csv`/`test.csv` into `name-that-llm/data/`.
3. Run `ntl run --config configs/smoke.yaml` (wiring on real data), then both `pytest` suites on
   the target machine.
4. Train the classical members and stack — first real baseline.
5. Train `s1_encoder` vs `s1_reader` with the fair-comparison config in
   [06-ntl-training-and-evaluation.md](06-ntl-training-and-evaluation.md); in parallel, train the
   four `system-one-mini` heads and `s1mini compare runs/*`.
6. Train the LLM members on GPU; measure time and memory; adjust `predict_folds` and cascade for the
   9-hour limit.
7. Do a dry run of the Kaggle notebook with a small artifacts set.
8. Record results (member and pathway tables) in a results file, so decisions are traceable.

## Known gaps worth addressing

- No experiment tracking beyond `meta.json` / `summary.json` / CSV tables.
- No config hash stored with each member, so `--resume` cannot detect config changes.
- No project linter/formatter configured.
- Kaggle path untested; LLM memory/time unmeasured.
