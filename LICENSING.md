# Licensing audit — REQUIRED before making this repository public

The experimental property values come from the NIST Chemistry WebBook and the
Landolt-Börnstein series, which are licensed and **cannot be redistributed**.

The following files currently contain licensed property values and must be stripped of
value columns (keeping molecule identity, availability masks, provenance class, and fold
assignments) before the repository is flipped public:

- `data/thermophysical_properties_with_folds.csv`
- `data/folds/canonical_molecules.csv`
- `data/folds/canonical_molecules.duplicate_conflicts.csv` (values column)
- `data/folds/original_dataset_with_outer_fold.csv`
- `data/provenance/canonical_ml_dataset/property_label_provenance.csv` (value column)
- `data/dataset_with_folds.csv`
- `results/oof_predictions/oof_predictions_{density,viscosity,thermal_conductivity}.csv`
  (`experimental_40C`/`experimental_100C` columns only — the model prediction columns
  are derived quantities and safe)

Files that are already value-free and safe to publish:

- `data/folds/molecule_fold_assignments.csv`
- `data/folds/shared_fold_assignments.csv`
- `data/folds/split_report.json`, `canonical_molecules.report.json`
- `data/provenance/*/property_label_provenance_summary.csv`
- everything under `ml/`, `md/`, `analysis/`, `results/` (model predictions and metrics
  are derived quantities, not source data)
