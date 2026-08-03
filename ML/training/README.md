# Training

One `train_<model>.sh` script per model–representation combination. Each trains that
combination on all six targets (density, viscosity and thermal conductivity at 40 and
100 °C) under the shared leakage-free protocol: five locked molecule-level outer folds,
a 25-draw random hyperparameter search scored on the inner validation split only, and a
single evaluation per fold on the untouched test molecules.

## Usage

From the repository root, after creating the environment (`conda env create -f environment.yml`):

```bash
# one-off: cache the Mordred descriptors (~20 min for 1,114 molecules)
PYTHONPATH=ML/training/src python -m thermo_ml_benchmark.prepare_descriptor_cache \
    --data ML/data/dataset.csv --output ML/training/descriptor_cache

bash ML/training/train_xgboost_descriptors.sh
```

Results are written to `ML/results/raw/<model>/`, holding per-fold `metrics.csv`,
out-of-fold `predictions.csv`, the selected hyperparameters, and the fitted models.
`scripts/build_release_files.py` collapses those runs into the published
`ML/results/predictions_<property>.csv` tables.

`ML/data/dataset.csv` is the only input: it carries the labels and the locked `fold`
that holds each molecule out for testing. Within a fold, the remaining molecules are
split 85/15 into training and validation by a seeded draw (`read_fold_assignments` in
`run_paper_benchmark.py`), so the nested split is reproducible from the dataset alone.
Override any default with an environment variable:

```bash
DATA=/path/to/dataset.csv OUTPUT=/path/to/results TRIALS=25 bash ML/training/train_svm_descriptors.sh
```

The scripts run one model per process on purpose: the macOS builds of XGBoost and
PyTorch can conflict through OpenMP when loaded into the same interpreter.

## Layout

| Path | Contents |
|---|---|
| `train_*.sh` | One launcher per model–representation combination (26 in total). |
| `run_model.sh` | Shared entry point the launchers call; routes each model to its runner. |
| `src/thermo_ml_benchmark/` | Feature generation, model definitions, and the benchmark runners. |
| `scripts/` | Dataset construction and the release-file builder. |

## Hardware

CPU is sufficient for the tree, kernel, neighbour and small neural models on a dataset
this size. A GPU is recommended for repeated tuning of the graph models and is expected
in practice for fine-tuning the 77M-parameter ChemBERTa checkpoint across all folds and
trials.
