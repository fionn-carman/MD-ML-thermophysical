#!/usr/bin/env bash
# XGBoost on the frozen ChemBERTa embeddings.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export KMP_DUPLICATE_LIB_OK=TRUE
exec python -u "$ROOT/scripts/run_xgboost_chemberta.py" "$@"
