# Out-of-fold predictions, all benchmark models

One file per property; both temperatures in each. Rows are molecules, columns are
model predictions.

- `oof_predictions_density.csv` — 770 molecules, g/cm³
- `oof_predictions_viscosity.csv` — 1070 molecules, viscosity as used in training (raw dataset values; mostly dynamic mPa·s, kinematic-sourced entries unconverted — see `data/thermophysical_properties_with_folds.csv` for the converted dynamic values and per-molecule method labels)
- `oof_predictions_thermal_conductivity.csv` — 785 molecules, W/m·K

Columns: `molecule_id`, `molecule_name`, `molecule_type`, `canonical_smiles`,
`outer_fold`, `experimental_40C`, `experimental_100C`, then `<model>_40C` and
`<model>_100C` for each of the 25 benchmark models (50 prediction columns).
Every prediction is out-of-fold: the value for a molecule comes from the model
trained with that molecule's `outer_fold` (0–4, shared across all models and
targets) held out. A blank cell means no experimental value exists for that
molecule at that temperature.

Molecule set matches `data/dataset_with_folds.csv` (1114 deduplicated canonical
molecules). Viscosity models were trained on ln(η); predictions here are
back-transformed with exp() (the training pipeline's own predictions.csv files
used an incorrect 10^x back-transform, corrected here and verified against the
dataset ground truth).

The MPNN (26th model) was still training when these were exported and is not
included.
