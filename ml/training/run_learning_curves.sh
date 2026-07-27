#!/usr/bin/env bash
# run_learning_curves.sh — run ONE (model, target) learning-curve task into its own bundle.
# Designed for a PBS array: one array index per "model target" line in learning_curve_tasks.txt.
set -euo pipefail

MODEL=${1:?Pass a learning-curve model id (xgboost_descriptors|chemberta_embeddings|svm_embeddings)}
TARGET=${2:?Pass a target column (e.g. density_40c)}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export KMP_DUPLICATE_LIB_OK=TRUE

DATA=${DATA:-"$ROOT/deliverables/folds/canonical_molecules.csv"}
ASSIGNMENTS=${ASSIGNMENTS:-"$ROOT/deliverables/folds/shared_fold_assignments.csv"}
DESCRIPTOR_CACHE=${DESCRIPTOR_CACHE:-"$ROOT/data/descriptors"}
CHEMBERTA_CACHE=${CHEMBERTA_CACHE:-"$ROOT/deliverables/learning_curves/chemberta_embedding_cache.pkl"}
OUTPUT=${OUTPUT:-"$ROOT/results/learning_curves"}
TRIALS=${TRIALS:-10}
FRACTIONS=${FRACTIONS:-"0.05 0.10 0.20 0.50 1.00"}
SUBSET_SEEDS=${SUBSET_SEEDS:-"0 1 2"}

echo "=== learning curve: ${MODEL} / ${TARGET} (trials=${TRIALS}) ==="
python -m thermo_ml_benchmark.run_learning_curves \
  --data "$DATA" \
  --assignments "$ASSIGNMENTS" \
  --output "$OUTPUT/${MODEL}__${TARGET}" \
  --targets "$TARGET" \
  --models "$MODEL" \
  --fractions $FRACTIONS \
  --subset-seeds $SUBSET_SEEDS \
  --trials "$TRIALS" \
  --descriptor-cache "$DESCRIPTOR_CACHE" \
  --chemberta-cache "$CHEMBERTA_CACHE"
