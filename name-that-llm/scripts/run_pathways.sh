#!/usr/bin/env bash
# Train both pathways on the same folds and print them side by side.
#   scripts/run_pathways.sh [config]            default: configs/default.yaml
# Classical members are shared, so --resume trains them once.
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"

ntl train  --config "$CONFIG" --pathway fixed  --resume
ntl train  --config "$CONFIG" --pathway reader --resume
ntl stack  --config "$CONFIG"
ntl report --config "$CONFIG" --confusion
