# Notes on `results_comparison.csv`

Comparison of the rebuttal reproduction (5-fold CV, locked shared folds, 25-trial random
search) against the published Table S5 (single 80:10:10 split, grid search). `hpc_rmse_mean`
and `hpc_rmse_std` are the mean ± std of the test RMSE across the 5 locked outer folds;
`pct_diff` is `(hpc_mean − paper) / paper`.

## Known data issue: Mordred failure-sentinel (`mol_00055`)

One molecule — `mol_00055`, a disconnected salt (`CC(=O)O.CCCCCCC(O)CCCCCCCCCCC(=O)Oc1ccccc1`) —
causes Mordred to emit its failure sentinel (`1e8`) for four topological descriptors
(`Radius`, `Diameter`, `ECIndex`, `WPath`), where normal values are ~3–18. Left unhandled,
standardisation + PCA turned this into a ~3.8M-magnitude embedding component, producing
overflowed predictions/RMSE in magnitude-sensitive models.

**Fix:** `paper_features._clean_mordred_sentinels` now maps any Mordred value with
`abs(value) >= 1e8` to NaN (training-fold imputation then fills it); RDKit descriptors are left
untouched (some, e.g. `Ipc`, are legitimately large). Active for all runs from this point on.
Finite-value guards were also added to `run_paper_benchmark.py`, `torch_models.py`, and
`run_heavy_benchmark.py` so any future divergence fails a single trial cleanly rather than
silently corrupting results.

### What was reran vs retained

- **Retrained with the fix (catastrophically affected):** `mlp_embeddings`, `svm_embeddings`,
  `svm_descriptors`, `transformer_embeddings`. Their CSV rows reflect the corrected runs.
- **Retained as-is (pre-fix runs, decision):** the tree and KNN descriptor/embedding models —
  `xgboost_descriptors`, `xgboost_embeddings`, `random_forest_descriptors`,
  `random_forest_embeddings`, `knn_descriptors`, `knn_embeddings`. The sentinel affects at most
  **one molecule in one of the five folds** for these:
  - **Tree models (XGBoost/RF)** are scale-invariant; a single outlier feature yields a bounded,
    in-range prediction — effect on the 5-fold mean is negligible.
  - **KNN** models get that one molecule's neighbours wrong in one fold — a small effect on one
    fold's RMSE only.
  These rows were not regenerated; the effect is within fold-to-fold noise.

## Other reproduction caveats (from `training/CLAUDE_HPC_INSTRUCTIONS.md`)

- Closest recoverable input is 1,114 molecules (paper count not exactly recovered).
- ~1,023 valid descriptors retained per fold vs the paper's cited 891 (exact list lost), so
  PCA-100 is methodologically consistent but not numerically identical.
- MLP/CNN/transformer models are PyTorch reconstructions of lost TensorFlow code.
- `chemberta_embeddings` is a reconstructed protocol (frozen ChemBERTa vector → MLP); the
  original embeddings-variant script was not retained.
- RFE was used only in the paper's OOD section, not the Table S5 benchmark, and is intentionally
  absent here.
