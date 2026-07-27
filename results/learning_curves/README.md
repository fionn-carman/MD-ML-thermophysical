# Learning-curve analysis: data efficiency of frozen ChemBERTa vs descriptor-XGBoost

**Scientific question.** Does the pretrained ChemBERTa representation give better *data
efficiency* in the small-data regime than descriptor-XGBoost?

Everything here is produced by a single runner:

```
python -m thermo_ml_benchmark.run_learning_curves \
  --data deliverables/folds/canonical_molecules.csv \
  --assignments deliverables/folds/shared_fold_assignments.csv \
  --output deliverables/learning_curves \
  --targets viscosity_40c density_40c thermal_conductivity_40c \
  --models xgboost_descriptors chemberta_embeddings \
  --fractions 0.05 0.10 0.20 0.50 1.00 \
  --subset-seeds 0 1 2 \
  --trials 10 \
  --descriptor-cache /private/tmp/descriptor-cache-v2 \
  --chemberta-cache deliverables/learning_curves/chemberta_embedding_cache.pkl
```

Add `svm_embeddings` to `--models` for the strongest corrected non-tree comparator (SVR on the
same frozen ChemBERTa embeddings).

## Models

| `--models` id          | Representation                                   | Head / estimator              |
|------------------------|--------------------------------------------------|-------------------------------|
| `xgboost_descriptors`  | RDKit + Mordred descriptors (main-benchmark builder, fit per training subset) | XGBoost (same random-search space as the manuscript rerun) |
| `chemberta_embeddings` | Frozen `DeepChem/ChemBERTa-77M-MTR`, mean-pooled 384-d embedding (cached once per molecule, **never fine-tuned**) | `NumericMLP` head (project standard MLP random-search space) |
| `svm_embeddings`       | Same frozen ChemBERTa embedding                  | SVR (same SVM random-search space as the manuscript rerun) |

## Protocol (identical locked-fold rules as the manuscript rerun)

* The locked 5 outer test folds (`deliverables/folds/shared_fold_assignments.csv`) are **never**
  used for subset selection, validation, tuning, or feature/preprocessing fitting.
* Only the non-test molecules of an outer fold are eligible for training/validation/subsampling.
* For each `(target, outer_fold, subset_fraction, subset_seed)` we deterministically sample a
  fraction of the eligible non-test molecule IDs (fraction-independent shuffle per seed, so the
  fractions are *nested*), then split the sample 85:15 group-aware into train/validation.
* The subset assignments are generated **once** in `subset_assignments.csv` and reused by every
  model, so XGBoost, ChemBERTa, and SVM always train on the identical molecules.
* Preprocessing (descriptor cleaning/imputation/scaling for XGBoost; standard-scaling for the
  embedding models) is fit on the training subset during tuning, then refit on train+validation
  before the locked test fold is predicted exactly once.

Viscosity targets are modelled on the natural-log scale (matching `model_target`); the
`*_original_scale` prediction columns invert that with `exp()`.

## Outputs

| File | Description |
|------|-------------|
| `subset_assignments.csv` | One row per molecule per condition; `role ∈ {train, validation, test, unused_non_test}`. Every canonical molecule appears exactly once per condition. |
| `run_manifest.json` | Timestamp, git commit, dataset/fold paths + SHA-256 hashes, targets, fractions, seeds, model list, search spaces, trial count, hardware, and the locked-fold notes. |
| `selected_parameters.csv` | Per model/target/fold/fraction/seed: train/val/test sizes, selected hyperparameters, validation RMSE, selected epoch (MLP), training time. |
| `predictions.csv` | One row per test prediction, model + original scale. |
| `metrics.csv` | Per model/target/fold/fraction/seed: RMSE, MAE, R² (model scale). |
| `summary.csv` | Aggregated by model/target/subset_fraction: mean train_n, mean/std of RMSE/MAE/R², n_runs. |
| `data_efficiency_summary.csv` | Smallest training fraction at which each model reaches within 5% / 10% of full-data XGBoost RMSE. |
| `learning_curve_rmse_by_target.png` | RMSE vs number of training molecules, one panel per target, ±1 SD band. |
| `learning_curve_relative_to_full_xgboost.png` | RMSE normalised by full-data XGBoost RMSE per target. |
| `chemberta_embedding_cache.pkl` | Cached frozen ChemBERTa embeddings (one vector per canonical molecule). |

## Running on the HPC (CPU array job)

None of the three models need a GPU (ChemBERTa is frozen — only the MLP head trains), so the run
is parallelised as a PBS array of 9 `(model, target)` tasks, then merged.

```bash
# from a machine with HPC SSH access (uses ~/.ssh/hpc_pass like submit_hpc.sh)
bash training/submit_learning_curves.sh            # SCP + setup + caches + submit array + merge
bash training/submit_learning_curves.sh --skip-scp # re-submit without re-copying
bash training/submit_learning_curves.sh --dry-run  # print actions only
```

What it does:
1. Builds the descriptor cache (`data/descriptors`) and the frozen ChemBERTa embedding cache
   (`deliverables/learning_curves/chemberta_embedding_cache.pkl`) **once** — so the parallel array
   tasks never race to compute them.
2. Submits `training/pbs/cpu_learning_curves.pbs` (`#PBS -J 0-8`). Each sub-job reads one line of
   `training/learning_curve_tasks.txt` and runs `training/run_learning_curves.sh <model> <target>`,
   writing an isolated bundle to `results/learning_curves/<model>__<target>/`.
3. Submits `training/pbs/cpu_learning_curves_merge.pbs` with `-W depend=afterok:<array_id>`, which
   runs `thermo_ml_benchmark.aggregate_learning_curves` to assemble the unified bundle in
   `deliverables/learning_curves/` (combined CSVs + regenerated `summary.csv`, plots, and
   `data_efficiency_summary.csv` across all models/targets).

Tune scope with env vars on the array, e.g. `TRIALS=25`, `SUBSET_SEEDS="0 1 2 3 4"`,
`FRACTIONS="0.05 0.10 0.20 0.40 0.60 0.80 1.00"`. To expand to all six targets, add the extra
`model target` lines to `training/learning_curve_tasks.txt` and widen the array range (`#PBS -J 0-N`).

### `unused_non_test`
A molecule is `unused_non_test` for a condition when it is not in that condition's train/
validation sample and is not a scorable test molecule. This includes non-test molecules that
were not sampled at the current fraction, and any molecule missing the target value (which cannot
be trained on or scored).
