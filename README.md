# llm-fingerprint

Which LLM wrote this passage? Two projects and the research behind them:

- [`name-that-llm/`](name-that-llm/README.md) — authorship attribution ensemble for the Kaggle
  "Name That LLM" competition (18 models, 6 providers): n-grams, stylometry, LM features, a
  fine-tuned small encoder and a LoRA LLM, with a two-step provider → model decision built two ways
  (fixed head and Jev-style option reader) as separate pathways.
- [`system-one-mini/`](system-one-mini/README.md) — a small System One model for hierarchical
  two-step typed decisions, with option-reader, fixed-head and flat heads.
- [`research/`](research/system_one_models_review.md) — review of System One models and open alternatives.

Start with the documentation in [`docs/`](docs/README.md).

Competition data is not included; see [docs/02-setup.md](docs/02-setup.md).
