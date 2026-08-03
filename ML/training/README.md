# Training

One `train_<model>.sh` script per model–representation combination. Each trains that
combination on all six targets (density, viscosity and thermal conductivity at 40 and
100 °C) under the shared leakage-free protocol: five locked molecule-level outer folds,
a 25-draw random hyperparameter search scored on the inner validation split only, and a
single evaluation per fold on the untouched test molecules.

## Usage

From the repository root, after creating the environment (`conda env create -f environment.yml`):

```bash
# one-off: cache the Mordred descriptors (~15 min for 835 molecules)
PYTHONPATH=ML/training/src python -m thermo_ml_benchmark.build_descriptor_cache \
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
`train_tabular.py`), so the nested split is reproducible from the dataset alone.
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
| `scripts/` | The two runners that live outside the package, and the release-file builder. |

Inside `src/thermo_ml_benchmark/`, four modules run the training and the rest support them:

| Module | Role |
|---|---|
| `train_tabular.py` | Runner for every tree, kernel, neighbour and sequence model. Also holds the shared pieces the other runners import: `read_fold_assignments`, `split_frames`, and the target transform. |
| `train_graph.py` | Runner for the GAT and MPNN models on 3D molecular graphs. |
| `train_chemberta.py` | Runner for end-to-end ChemBERTa fine-tuning on SMILES. |
| `chemberta_embeddings.py` | The frozen-embedding alternative: caches mean-pooled ChemBERTa vectors and trains an MLP head on them. Driven by `scripts/run_chemberta_frozen.py`. |
| `features.py` | Descriptors, PCA embeddings, fingerprints, and SMILES/SELFIES tokenisation. |
| `torch_models.py`, `graph_models.py` | Network definitions and their training loops. |
| `experiments.py` | The registry naming all 26 combinations. |
| `constants.py`, `outputs.py` | Seeds and target names; writing result files. |
| `build_descriptor_cache.py`, `build_chemberta_cache.py` | One-off feature caches. |

## Hardware

CPU is sufficient for the tree, kernel, neighbour and small neural models on a dataset
this size. A GPU is recommended for repeated tuning of the graph models and is expected
in practice for fine-tuning the 77M-parameter ChemBERTa checkpoint across all folds and
trials.
