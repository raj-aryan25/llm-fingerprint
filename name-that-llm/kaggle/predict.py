"""Kaggle notebook cell: write submission.parquet with a trained pathway, fully offline.

Copy this file into a notebook cell (or `%run` it). Before that, attach as notebook inputs: this
repository, the artifacts directory produced by `ntl train` + `ntl stack`, and one dataset per
backbone listed under `model_map` in configs/kaggle.yaml. Then set the three constants below.

Nothing is trained here. Every saved fold model of every member in the pathway is applied to the
test file and the pathway's stack combines them.
"""

import glob
import os
import shutil
import sys

CODE = "/kaggle/input/ntl-code/name-that-llm"   # this repository, as attached
PATHWAY = None                                   # None = the best pathway recorded by `ntl stack`; or "fixed" / "reader"
MODE = "full"                                    # "full" = every member on every passage; "cascade" = LLM only when unsure

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# configs are resolved relative to the repository root, and inputs are read-only: work on a copy
work = "/kaggle/working/name-that-llm"
if not os.path.exists(work):
    shutil.copytree(CODE, work, ignore=shutil.ignore_patterns("artifacts", "data", ".git", "__pycache__"))
sys.path.insert(0, os.path.join(work, "src"))

from ntl.cli import main  # noqa: E402

# the competition mounts its files under /kaggle/input; find test.csv rather than guess the folder name
tests = sorted(glob.glob("/kaggle/input/**/test.csv", recursive=True))
if not tests:
    raise SystemExit("test.csv not found under /kaggle/input")

argv = ["predict", "--config", os.path.join(work, "configs", "kaggle.yaml"), "--test", tests[0],
        "--out", "/kaggle/working/submission.parquet", "--mode", MODE,
        "--decisions", "/kaggle/working/decisions.parquet"]
if PATHWAY:
    argv += ["--pathway", PATHWAY]
main(argv)
