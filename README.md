# MD-ML-thermophysical

Reproducibility package for *Machine Learning and Molecular Dynamics for the
Thermophysical Properties of Lubricant-Relevant Organic Liquids*
(Ogbomo, Carman, Dini, Ewen).

It contains everything needed to reproduce the ML benchmark, including the full labelled
dataset (published with permission), the fixed cross-validation folds and out-of-fold predictions used for
every result in the paper, and the complete SMILES-to-LAMMPS MD pipeline used for the
eight-molecule Green–Kubo benchmark.

## Layout

| Directory | Contents |
|---|---|
| `ml/` | Training and feature-generation code for all 25 model–representation combinations (`ml/src/thermo_ml_benchmark/`), benchmark runners (`ml/scripts/`), and the HPC launch scripts used for training (`ml/training/`). |
| `data/` | `canonical_molecules_dynamic.csv`: the canonical benchmark dataset, one row per deduplicated molecule with the six property labels, the fixed molecule-level outer-fold assignment, and per-label viscosity source classes (`viscosity_40c_source`, `viscosity_100c_source`). `data/source/` holds the raw compiled tables it is built from. All viscosities are dynamic (mPa s); kinematic source values were converted via mu = nu * rho before deduplication (`ml/scripts/build_dynamic_viscosity_dataset.py`), with unresolvable duplicate conflicts listed in `canonical_molecules_dynamic.conflicts.csv` and build counts in the `.report.json`. |
| `results/` | `master_results.csv` (per-model, per-target RMSE, between-fold std, MAE, R² under the locked-fold protocol), paper-vs-reproduction comparison tables, per-model artifacts, learning-curve summaries, the full out-of-fold prediction matrices for all 25 models (`oof_predictions/`, one file per property), and the out-of-fold predictions for the eight MD benchmark molecules (`oof_preds_8mol*.json`). |
| `md/tdm_pipeline/` | Single-submission MD pipeline: SMILES→LOPLS-AA system builder (`tools/`), LAMMPS input decks (`lammps/`), PBS submission layer (`pbs/`, `submit_pipeline.sh`, `config.sh`), truncated-ACF analysis (`analysis/`), and pre-built molecule boxes (`molecules/`). `PORTING.md` documents adapting it to another cluster or scheduler. |
| `md/results/` | Per-molecule MD summary outputs: converged viscosity/thermal-conductivity/density values, uncertainties, and convergence-vs-trajectory-length data for both temperatures. |
| `analysis/` | Figure and analysis scripts that turn the MD outputs and OOF predictions into the manuscript figures and tables. |
| `environment/` | Python environment for the ML code: `pyproject.toml` (ranged install) and `mol-rl-hpc-lock.yml`, the exact `conda env export` of the environment used for every training run; plus the conda environment for the MD system builder. |

## Differences from the originally submitted implementation

The revised benchmark is a re-implementation under a shared leakage-free protocol, not a
bit-for-bit rerun of the originally submitted scripts. Known differences, all disclosed
in the revised manuscript:

- Viscosity labels are rebuilt dynamic-only (kinematic source values converted via
  mu = nu * rho before deduplication); the originally submitted dataset mixed units.
- The locked five-fold molecule-level splits and validation-only random search replace
  the original per-model split and tuning choices.
- The Mordred/RDKit descriptor set is re-derived with the pinned environment; the
  per-fold feature cache records the exact fitted columns.
- The graph models use the 3D-augmented features described in the SI (bond lengths and
  MMFF94 partial charges from ETKDG conformers).
- The ChemBERTa checkpoint is `DeepChem/ChemBERTa-77M-MTR`.
- The out-of-distribution analysis is a new training-only-fitted workflow, not the
  original RFE-based analysis.

## Reproducing the ML benchmark

1. Install the environment: `conda env create -f environment/mol-rl-hpc-lock.yml` for the
   exact training versions, or `pip install -e ml/` (add `[heavy]` for the
   torch/transformer models) for a ranged install.
2. The full labelled dataset ships with the repository (published with permission —
   see LICENSING.md): `data/canonical_molecules_dynamic.csv`, rebuilt from the source
   tables in `data/source/` by `ml/scripts/build_dynamic_viscosity_dataset.py`.
3. Run the locked-fold benchmark:
   `ml/scripts/run_table_s5.sh <data.csv> <splits.csv> <descriptor_cache> <output_dir>`
   (per-model HPC launchers in `ml/training/`). The outer-fold assignment embedded in
   the dataset is used by every run.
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
