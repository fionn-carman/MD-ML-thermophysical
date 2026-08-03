#!/usr/bin/env python3
"""Build the two released ML artefacts from the benchmark run.

  ML/data/dataset.csv          one row per molecule: identity, the six property
                               labels, the locked outer fold, the inner train/
                               validation role for each fold, and the viscosity
                               label provenance.
  ML/results/predictions_<property>.csv
                               one row per molecule: identity, fold, the two
                               experimental values, and the out-of-fold prediction
                               of all 26 models at both temperatures.

Run from the repository root:  python ML/training/scripts/build_release_files.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path.home() / "Desktop/MD ML Paper Rebuttal/deliverables/clean_exports"

PROPERTIES = {
    "density": ("density_40c", "density_100c", "g_cm3"),
    "viscosity": ("viscosity_40c", "viscosity_100c", "mPa_s"),
    "thermal_conductivity": ("thermal_conductivity_40c", "thermal_conductivity_100c", "W_mK"),
}
IDENTITY = ["molecule_id", "molecule_name", "molecule_type", "canonical_smiles", "outer_fold"]


def build_dataset() -> pd.DataFrame:
    data = pd.read_csv(ROOT / "ML/data/dataset.csv")
    roles = pd.read_csv(ROOT / "ML/data/shared_fold_assignments.csv")
    role_columns = [c for c in roles.columns if c.startswith("role_when_test_fold_")]
    frame = data.rename(columns={"Molecule Name": "molecule_name", "Type": "molecule_type"})
    frame = frame.merge(roles[["molecule_id"] + role_columns], on="molecule_id", how="left")
    ordered = IDENTITY + [
        "density_40c", "density_100c", "viscosity_40c", "viscosity_100c",
        "thermal_conductivity_40c", "thermal_conductivity_100c",
        "viscosity_40c_source", "viscosity_100c_source",
    ] + role_columns
    frame = frame[ordered]
    frame.to_csv(ROOT / "ML/data/dataset.csv", index=False)
    return frame


def build_predictions(dataset: pd.DataFrame) -> None:
    output = ROOT / "ML/results"
    output.mkdir(parents=True, exist_ok=True)
    for prop, (target_40, target_100, unit) in PROPERTIES.items():
        wide = pd.read_csv(SOURCE / f"oof_predictions_wide_{prop}.csv")
        models = sorted({c.rsplit("_", 1)[0] for c in wide.columns if c.endswith(("_40C", "_100C"))
                         and not c.startswith("experimental")})
        frame = dataset[IDENTITY + [target_40, target_100]].copy()
        frame = frame.rename(columns={target_40: f"experimental_40C_{unit}",
                                      target_100: f"experimental_100C_{unit}"})
        frame = frame.merge(wide[["molecule_id"] + [f"{m}_{t}" for m in models for t in ("40C", "100C")]],
                            on="molecule_id", how="left")
        keep = frame[[f"experimental_40C_{unit}", f"experimental_100C_{unit}"]].notna().any(axis=1)
        frame = frame[keep].reset_index(drop=True)
        frame.to_csv(output / f"predictions_{prop}.csv", index=False)
        print(f"predictions_{prop}.csv: {len(frame)} molecules x {len(models)} models")


if __name__ == "__main__":
    build_predictions(build_dataset())
