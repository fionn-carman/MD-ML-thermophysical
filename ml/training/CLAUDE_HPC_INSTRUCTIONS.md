# HPC hand-off: Table S5 retraining

## Read this before submitting

Do **not** describe the outputs as an exact numerical reproduction yet. The shared folds and random search are intentional changes, but the retained record also has these unresolved historical mismatches:

1. The closest recoverable canonical benchmark input is `deliverables/folds/canonical_molecules.csv` (1,114 molecules); it does not exactly recover every submitted count.
2. The manuscript says 891 cleaned RDKit/Mordred descriptors, but the retained scripts/environment do not preserve the exact feature list. The current feature cache records its fitted columns per fold.
3. The old graph scripts use atomic number only, whereas the SI describes 3D graph features. The new graph runner follows the SI, so it is not a bit-for-bit historical rerun.
4. The paper claims a 46M ChemBERTa setup; the local cached checkpoint is `DeepChem/ChemBERTa-77M-MTR`, and the original fine-tuning script/configuration was not retained.
5. RFE was used only for the OOD section in the paper. It is not part of the primary 25-model benchmark and the current OOD workflow is not a reproduction of the original RFE analysis.

Submit CPU models first to establish the revised benchmark. Do not submit ChemBERTa, graph, or OOD jobs as final rebuttal evidence without explicitly accepting the above substitutions.

## Environment and input preparation

From the project root:

```bash
python -m pip install -e '.[heavy]'
python -m thermo_ml_benchmark.prepare_descriptor_cache \
  --data deliverables/folds/canonical_molecules.csv \
  --output data/descriptors --chunk-size 25
```

The descriptor-cache command is resumable. Preserve `data/descriptors/` with job results.

## CPU-first submissions

These entries do not need a GPU:

```text
xgboost_descriptors       random_forest_descriptors       knn_descriptors       svm_descriptors
xgboost_fingerprints      random_forest_fingerprints      knn_fingerprints      svm_fingerprints
xgboost_embeddings        random_forest_embeddings        knn_embeddings        svm_embeddings
```

Run one model identifier per process to avoid macOS/OpenMP issues and to make failed/retried jobs isolated:

```bash
TRIALS=25 OUTPUT=results/table_s5 \
  bash training/train_xgboost_descriptors.sh
```

For a SLURM array, make an array file containing the 12 identifiers above, then use:

```bash
MODEL=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" training/cpu_models.txt)
TRIALS=25 OUTPUT=results/table_s5 \
  bash training/run_model.sh "$MODEL"
```

Request conservative resources initially: 1 task, 4 CPUs, 16 GB RAM, and 24 hours. The XGBoost descriptor runs can be longer when random search samples the manuscript's 5,000-tree/depth-100 options; retain the sampled configuration logs even if those trials fail.

## Optional CPU runs

MLP/CNN/transformer and GAT/MPNN can run without a GPU, but repeated five-fold tuning will be slow. Use GPU only when queue time is justified. ChemBERTa should be GPU-only in practice.

## Required result checks

For every completed model/target combination retain:

- `run_manifest.json`
- `searches/**/fold_*.csv`
- `selected_parameters/*.csv`
- `predictions.csv` and `metrics.csv`

Before comparing with Table S5, verify viscosity RMSE is on `ln(dynamic viscosity / mPa s)`, not log10. Aggregate only the five locked outer-fold predictions; never select a model or representation using those test-fold metrics.
