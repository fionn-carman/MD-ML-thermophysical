# MD-ML-thermophysical

Reproducibility package for *Benchmarking Machine Learning and Molecular Dynamics
Methods for the Prediction of the Thermophysical Properties of Organic Liquids*
(Ogbomo, Carman, Dini, Ewen).

```
environment.yml   conda environment for everything below
ML/               the machine-learning benchmark
MD/               the molecular-dynamics case study
```

## ML

| Path | Contents |
|---|---|
| `ML/data/dataset.csv` | The benchmark dataset: one row per molecule (835), with name, type, canonical SMILES, density / dynamic viscosity / thermal conductivity at 40 and 100 °C, the viscosity label provenance, and `fold`, the locked cross-validation fold that holds the molecule out for testing. |
| `ML/data/dataset.report.json` | Machine-readable build report: label counts, viscosity source-method counts, value ranges, and the deduplication and unit-conversion policy. |
| `ML/training/` | One `train_<model>.sh` per model–representation combination (26), the shared runner, and the benchmark source code. See `ML/training/README.md`. |
| `ML/results/predictions_<property>.csv` | One file per property. Every molecule with a label: identity, fold, both experimental values, and the out-of-fold prediction of all 26 models at both temperatures. |
| `ML/results/model_performance.csv` | Test RMSE, between-fold standard deviation and R² for each of the 26 models on each of the 6 targets, plus the overall rank used in the paper. |
| `ML/results/selected_hyperparameters.csv` | The hyperparameters selected on the inner validation split for every model, target, and outer fold (26 × 6 × 5 rows), with the validation RMSE of the selected configuration. |
| `ML/results/ood/` | The out-of-distribution study: the external test set (the paper's 40 OOD molecules plus 21 extra structural molecules not analysed in the paper — see `ML/results/ood/README.md`), the four applicability-domain signals and out-of-fold error for every training molecule, the same for the OOD molecules, the binned degradation curves, and the leave-one-family-out results. |

All viscosities are dynamic (mPa s); kinematic source values were converted with
μ = ν·ρ before deduplication. Predictions are out-of-fold: each molecule is scored only
by the fold model that never saw it in training. Deduplicating the source entries gives
1,114 unique molecules, of which 279 retain no usable label after unit conversion and
conflict screening; the 835 labelled molecules are released here.

Within each fold, the models hold out `fold` for testing and split the remaining
molecules 85/15 into training and validation with a seeded draw, so both levels of the
nested split follow from the `fold` column alone.

One molecule (`mol_00305`, bis(2-ethylhexyl) sebacate) had its viscosity, density and
thermal-conductivity labels recovered from NIST WTT after training. Its predictions come from the fold-4
models, which never saw it, so they are genuine out-of-fold values; the models for the
other folds were not retrained, so their training sets omit this single molecule. See
`ML/data/dataset.report.json`.

## MD

Green–Kubo transport properties for eight representative molecules with the LOPLS-AA
force field. `MD/builder/` turns a SMILES string into a LAMMPS data file,
`MD/lammps/` holds the generic equilibration, production and continuation decks, and
`MD/analyse_tdm.py` turns the run output into the three properties. See
`MD/README.md`.

## Reproducing the ML benchmark

```bash
conda env create -f environment.yml && conda activate mol-rl

# cache the Mordred descriptors once (~20 min)
PYTHONPATH=ML/training/src python -m thermo_ml_benchmark.build_descriptor_cache \
    --data ML/data/dataset.csv --output ML/training/descriptor_cache

bash ML/training/train_xgboost_descriptors.sh          # one model, six targets
python ML/training/scripts/build_release_files.py      # rebuild the results tables
```

Every run reads the folds from `ML/data/dataset.csv`, so results are comparable across
models by construction. Fitted model files are written next to each run's predictions
under `ML/results/raw/`. The fitted weights behind the published results are archived on
Zenodo rather than here, because of their size; see the Data Availability statement in
the paper. The released out-of-fold predictions reproduce every number in the paper
without them.
