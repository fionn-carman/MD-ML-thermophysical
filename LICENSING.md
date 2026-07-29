# Licensing audit — REQUIRED before making this repository public

The experimental property values come from the NIST Chemistry WebBook and the
Landolt-Börnstein series, which are licensed and **cannot be redistributed**.

The following files currently contain licensed property values and must be stripped of
value columns (keeping molecule identity, availability masks, provenance class, and fold
assignments) before the repository is flipped public:

- `data/canonical_molecules_dynamic.csv` (the six property-label columns; molecule
  identity, fold assignment, and `viscosity_source` are safe)
- `data/canonical_molecules_dynamic.conflicts.csv` (`converted_values` column)
- any `results/**/predictions.csv` or OOF-prediction export: the `y_true_*` /
  `experimental_*` columns only — model prediction columns are derived quantities
  and safe

Files that are already value-free and safe to publish:

- `data/shared_fold_assignments.csv`
- `data/canonical_molecules_dynamic.report.json`
- everything under `ml/`, `md/`, `analysis/`, `results/` (model predictions and metrics
  are derived quantities, not source data)
