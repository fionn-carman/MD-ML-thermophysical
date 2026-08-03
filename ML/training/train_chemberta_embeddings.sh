#!/usr/bin/env bash
# Frozen mean-pooled ChemBERTa embeddings with a trained MLP head.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export KMP_DUPLICATE_LIB_OK=TRUE
exec python -u "$ROOT/scripts/run_chemberta_frozen.py" "$@"
