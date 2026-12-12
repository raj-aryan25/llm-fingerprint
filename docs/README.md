# Documentation

Handoff documentation for the work in this folder: a system that guesses which LLM wrote a passage
(built around the Kaggle "Name That LLM" competition), a small test model for two-step
("hierarchical") typed decisions, and the research review both are based on.

## Reading order

| # | File | Read it when |
|---|---|---|
| 1 | [01-overview.md](01-overview.md) | first: what exists, why, and how the pieces relate |
| 2 | [02-setup.md](02-setup.md) | before running anything: environment, data, hardware |
| 3 | [03-ntl-architecture.md](03-ntl-architecture.md) | to understand the attribution system and its two pathways |
| 4 | [04-ntl-running.md](04-ntl-running.md) | to run each pipeline path: train, stack, predict, report |
| 5 | [05-ntl-configuration.md](05-ntl-configuration.md) | to change members, models, pathways or any setting |
| 6 | [06-ntl-training-and-evaluation.md](06-ntl-training-and-evaluation.md) | to train for real, read the results and compare pathways |
| 7 | [07-kaggle-submission.md](07-kaggle-submission.md) | to produce a competition submission offline |
| 8 | [08-system-one-mini.md](08-system-one-mini.md) | for the small two-step System One model |
| 9 | [09-tests-and-checks.md](09-tests-and-checks.md) | to run the test suites and see what has been verified |
| 10 | [10-troubleshooting.md](10-troubleshooting.md) | when something fails or looks wrong |
| 11 | [11-status-and-next-steps.md](11-status-and-next-steps.md) | for the current state, open decisions and suggested next steps |

## Folder map

```
tarun/
  docs/                    this documentation
  research/
    system_one_models_review.md    literature and tooling review that the designs follow
  name-that-llm/           main project: LLM authorship attribution (package `ntl`, CLI `ntl`)
  system-one-mini/         small two-step System One model (package `s1mini`, CLI `s1mini`)
  .venv/                   Python 3.12 environment with both packages installed (editable)
```

Each project also has its own `README.md` ([name-that-llm](../name-that-llm/README.md), [system-one-mini](../system-one-mini/README.md)) with a shorter summary; these docs go further and are
meant to be enough to pick the work up without the original author.

## The one-paragraph version

`name-that-llm` trains several kinds of models (n-gram classifiers, stylometry, a probe on a small
language model, a fine-tuned small encoder and a LoRA-fine-tuned LLM), calibrates them, stacks
them, and optionally runs a cascade where the cheap models answer confident cases and the LLM
handles the rest. The neural models make a two-step decision (provider, then model) and exist in
two variants — a **fixed head** and a Jev-style **option reader** — kept as separate pipeline
pathways so they can be compared on the same folds. `system-one-mini` is the same two-step idea in
a small, general, standalone package with a typed `decide()` API. **No model has been trained on
real data yet**; the code has been checked with static checks and wiring tests only.
