#!/usr/bin/env python3
"""Assemble the released out-of-distribution artefacts.

Five files, each backing specific figures or tables in the manuscript and SI:

  ood_test_set.csv        the 61 molecules of the OOD set, with category and labels
  in_domain_signals.csv   per-molecule out-of-fold error and all four applicability
                          signals over the training molecules (both temperatures)
  ood_set_predictions.csv the same quantities for the OOD molecules
  degradation_bins.csv    binned RMSE against signal percentile
  family_holdout.csv      leave-one-family-out RMSE and its size-matched reference

Columns from the interval/coverage calibration explored during the revision are dropped:
that analysis is not part of the paper.

Run from the repository root: python ML/training/scripts/build_ood_release.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = Path.home() / "Desktop/MD ML Paper Rebuttal"
OUT = ROOT / "ML/results/ood"
TARGETS = ["viscosity_40c", "viscosity_100c"]
SIGNALS = ["mahalanobis", "knn", "tanimoto"]


def in_domain() -> pd.DataFrame:
    frames = []
    for target in TARGETS:
        oof = pd.read_csv(SRC / f"deliverables/ood_calibration/{target}/oof_predictions.csv")
        cross = pd.read_csv(SRC / f"deliverables/ood_calibration/{target}/crossfold_disagreement_oof.csv")
        keep = ["molecule_id", "canonical_smiles", "outer_fold", "y_true", "prediction",
                "absolute_error"] + SIGNALS + [f"{s}_percentile" for s in SIGNALS]
        frame = oof[keep].copy()
        frame = frame.merge(cross[["molecule_id", "crossfold_std"]], on="molecule_id", how="left")
        frame.insert(0, "target", target)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def ood_set() -> pd.DataFrame:
    frames = []
    for target in TARGETS:
        ext = pd.read_csv(SRC / f"deliverables/ood_external/{target}/external_predictions.csv")
        cross = pd.read_csv(SRC / f"deliverables/ood_calibration/{target}/crossfold_disagreement_external.csv")
        keep = ["name", "canonical_smiles", "category", target, "y_true_ln", "prediction_ln",
                "prediction_mpas", "absolute_error_ln"] + SIGNALS + [f"{s}_percentile" for s in SIGNALS]
        frame = ext[[c for c in keep if c in ext.columns]].copy()
        frame = frame.rename(columns={target: "experimental_mpas"})
        frame = frame.merge(cross[["name", "crossfold_std"]], on="name", how="left")
        frame.insert(0, "target", target)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def degradation() -> pd.DataFrame:
    frames = []
    for target in TARGETS:
        frame = pd.read_csv(SRC / f"deliverables/ood_calibration/{target}/bin_metrics.csv")
        frame = frame[["metric", "bin_low", "bin_high", "n", "rmse", "mae", "r2"]].copy()
        frame.insert(0, "target", target)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test_set = pd.read_csv(SRC / "data/ood_viscosity.csv")
    test_set.to_csv(OUT / "ood_test_set.csv", index=False)
    in_domain().to_csv(OUT / "in_domain_signals.csv", index=False)
    ood_set().to_csv(OUT / "ood_set_predictions.csv", index=False)
    degradation().to_csv(OUT / "degradation_bins.csv", index=False)
    family = pd.read_csv(SRC / "deliverables/family_split/family_split_metrics.csv")
    family.to_csv(OUT / "family_holdout.csv", index=False)
    for path in sorted(OUT.glob("*.csv")):
        print(f"{path.name:28s} {len(pd.read_csv(path)):6d} rows  {path.stat().st_size/1024:6.0f} KB")


if __name__ == "__main__":
    main()
