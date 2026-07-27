#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:?Pass a Table S5 model identifier.}
shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export KMP_DUPLICATE_LIB_OK=TRUE

# This canonical, conflict-screened data is the closest recoverable input to the submitted
# benchmark.  The root data/ file is the reviewer-facing full dynamic-viscosity export and is
# deliberately not the default benchmark input because it retains duplicate source rows.
DATA=${DATA:-"$ROOT/deliverables/folds/canonical_molecules.csv"}
SPLITS=${SPLITS:-"$ROOT/deliverables/folds"}
DESCRIPTOR_CACHE=${DESCRIPTOR_CACHE:-"$ROOT/data/descriptors"}
OUTPUT=${OUTPUT:-"$ROOT/results/table_s5"}
TRIALS=${TRIALS:-25}
TARGETS=(viscosity_40c viscosity_100c density_40c density_100c thermal_conductivity_40c thermal_conductivity_100c)

case "$MODEL" in
  gat_3d_graph|mpnn_3d_graph)
    for TARGET in "${TARGETS[@]}"; do
      python -m thermo_ml_benchmark.run_heavy_benchmark --data "$DATA" --splits "$SPLITS" --output "$OUTPUT/$MODEL/$TARGET" --experiment "$MODEL" --target "$TARGET" --trials "$TRIALS" "$@"
    done
    ;;
  chemberta_embeddings|chemberta_smiles)
    for TARGET in "${TARGETS[@]}"; do
      python -m thermo_ml_benchmark.run_chemberta --data "$DATA" --splits "$SPLITS" --output "$OUTPUT/$MODEL/$TARGET" --experiment "$MODEL" --target "$TARGET" --trials "$TRIALS" "$@"
    done
    ;;
  *)
    python -m thermo_ml_benchmark.run_paper_benchmark --data "$DATA" --splits "$SPLITS" --descriptor-cache "$DESCRIPTOR_CACHE" --output "$OUTPUT/$MODEL" --experiments "$MODEL" --trials "$TRIALS" "$@"
    ;;
esac
