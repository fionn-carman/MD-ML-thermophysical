# MD-ML-thermophysical

Reproducibility package for *Benchmarking Molecular Dynamics Simulations and Machine
Learning Methods for Predicting the Thermophysical Properties of Organic Liquids*
(Ogbomo, Carman, Dini, Ewen).

It contains everything needed to reproduce the ML benchmark (given licensed access to the
source databases), the fixed cross-validation folds and out-of-fold predictions used for
every result in the paper, and the complete SMILES-to-LAMMPS MD pipeline used for the
eight-molecule Green–Kubo benchmark.

## Layout

| Directory | Contents |
|---|---|
| `ml/` | Training and feature-generation code for all 25 model–representation combinations (`ml/src/thermo_ml_benchmark/`), benchmark runners (`ml/scripts/`), and the HPC launch scripts used for training (`ml/training/`). |
| `data/` | Fixed five molecule-level outer folds (`data/folds/`, including value-free fold assignments), per-label source provenance (`data/provenance/`), the canonical dataset with fold assignments, and `dataset_with_folds.csv` (one row per deduplicated molecule: six targets + outer fold). |
| `results/` | `master_results.csv` (per-model, per-target RMSE, between-fold std, MAE, R² under the locked-fold protocol), paper-vs-reproduction comparison tables, per-model artifacts, learning-curve summaries, the full out-of-fold prediction matrices for all 25 models (`oof_predictions/`, one file per property), and the out-of-fold predictions for the eight MD benchmark molecules (`oof_preds_8mol*.json`). |
| `md/tdm_pipeline/` | Single-submission MD pipeline: SMILES→LOPLS-AA system builder (`tools/`), LAMMPS input decks (`lammps/`), PBS submission layer (`pbs/`, `submit_pipeline.sh`, `config.sh`), truncated-ACF analysis (`analysis/`), and pre-built molecule boxes (`molecules/`). `PORTING.md` documents adapting it to another cluster or scheduler. |
| `md/results/` | Per-molecule MD summary outputs: converged viscosity/thermal-conductivity/density values, uncertainties, and convergence-vs-trajectory-length data for both temperatures. |
| `analysis/` | Figure and analysis scripts that turn the MD outputs and OOF predictions into the manuscript figures and tables. |
| `environment/` | Pinned Python environment (`pyproject.toml`) for the ML code and the conda environment for the MD system builder. |

## Reproducing the ML benchmark

1. Install the pinned environment: `pip install -e ml/` (add `[heavy]` for the
   torch/transformer models).
2. Rebuild the labelled dataset from the licensed sources (NIST Chemistry WebBook and
   Landolt-Börnstein) using the canonical molecule list and provenance files in
   `data/` — the property values themselves cannot be redistributed (see LICENSING.md).
3. Run the locked-fold benchmark: `ml/scripts/run_table_s5.sh` (per-model HPC launchers
   in `ml/training/`). Fold definitions in `data/folds/` are used by every run.
4. Aggregate with `ml/scripts/build_comparison_csv.py`; the reference output is
   `results/master_results.csv`.

## Reproducing the MD benchmark

1. Build a molecule box from SMILES (local, needs RDKit + Packmol):
   `md/tdm_pipeline/tools/build_boxes.sh` — or use the pre-built boxes in
   `md/tdm_pipeline/molecules/`.
2. Configure `md/tdm_pipeline/config.sh` for your cluster (see `PORTING.md`) and submit
   with `submit_pipeline.sh`: equilibration → chained 8 ns Green–Kubo production
   (10 replicas) → truncated-ACF analysis, per molecule and temperature.
3. Post-process with `analysis/analyse_tdm.py` / `analyse_40C.py` (TDM double-exponential
   viscosity fit with the σ/η = 0.4 cutoff; ACF-death window read for thermal
   conductivity). Reference outputs are in `md/results/`.

The raw stress/heat-flux autocorrelation arrays (~0.3 GB per molecule and temperature)
are not tracked here; they are available from the corresponding authors on request.
