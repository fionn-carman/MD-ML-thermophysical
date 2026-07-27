#!/usr/bin/env bash
# Run each Table S5 experiment in a fresh interpreter.  On macOS this avoids the known
# libomp conflict between XGBoost and PyTorch.  Pass: DATA SPLITS DESCRIPTOR_CACHE OUTPUT
set -euo pipefail
export KMP_DUPLICATE_LIB_OK=TRUE

data=$1
splits=$2
cache=$3
output=$4

tabular=(
  xgboost_descriptors random_forest_descriptors xgboost_fingerprints
  transformer_embeddings xgboost_embeddings cnn_smiles transformer_smiles
  mlp_embeddings random_forest_fingerprints cnn_selfies knn_embeddings
  random_forest_embeddings mlp_smiles transformer_selfies knn_descriptors
  mlp_selfies svm_embeddings mlp_fingerprints svm_fingerprints
  knn_fingerprints svm_descriptors
)

for experiment in "${tabular[@]}"; do
  python -m thermo_ml_benchmark.run_paper_benchmark \
    --data "$data" --splits "$splits" --descriptor-cache "$cache" \
    --output "$output/$experiment" --experiments "$experiment"
done

for experiment in gat_3d_graph mpnn_3d_graph; do
  for target in viscosity_40c viscosity_100c density_40c density_100c thermal_conductivity_40c thermal_conductivity_100c; do
    python -m thermo_ml_benchmark.run_heavy_benchmark \
      --data "$data" --splits "$splits" --output "$output/$experiment/$target" \
      --experiment "$experiment" --target "$target"
  done
done

for experiment in chemberta_embeddings chemberta_smiles; do
  for target in viscosity_40c viscosity_100c density_40c density_100c thermal_conductivity_40c thermal_conductivity_100c; do
    python -m thermo_ml_benchmark.run_chemberta \
      --data "$data" --splits "$splits" --output "$output/$experiment/$target" \
      --experiment "$experiment" --target "$target"
  done
done
