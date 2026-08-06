#!/usr/bin/env python3
"""Assemble the released out-of-distribution artefacts.

This is an INTERNAL packaging script: it copies and reshapes intermediate files from the
authors' private working directory (``~/Desktop/MD ML Paper Rebuttal``) into
``ML/results/ood/``, so it cannot be run from the released repository alone. It is kept
here to document exactly how the released files were produced. The released CSVs are
self-contained; ``ML/results/ood/README.md`` describes their columns and provenance.

Five files, each backing specific figures or tables in the manuscript and SI:

  ood_test_set.csv        the 40 molecules of the OOD set, with category and labels
  in_domain_signals.csv   per-molecule out-of-fold error and all four applicability
                          signals over the training molecules (both temperatures)
  ood_set_predictions.csv the same quantities for the OOD molecules
  degradation_bins.csv    binned RMSE against signal percentile, all four signals
  family_holdout.csv      leave-one-family-out RMSE and its size-matched reference

Columns from the exploratory interval/coverage calibration are dropped:
that analysis is not part of the paper.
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


def crossfold_bins(pooled: pd.DataFrame, target: str) -> pd.DataFrame:
    """Bin out-of-fold error by cross-fold-disagreement percentile.

    Cross-fold disagreement has no training-referenced percentile (it is a property of
    the out-of-fold predictions themselves), so the percentile is the rank of each
    molecule's crossfold_std within the pooled out-of-fold population — the same
    convention as the degradation figure.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    edges = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 92.5, 95, 97.5, 100.0001]
    percentile = pooled.crossfold_std.rank(pct=True).to_numpy() * 100.0
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        group = pooled.loc[(percentile >= low) & (percentile < high)]
        rows.append({"target": target, "metric": "crossfold", "bin_low": low,
                     "bin_high": min(high, 100.0), "n": len(group),
                     "rmse": mean_squared_error(group.y_true, group.prediction) ** 0.5,
                     "mae": mean_absolute_error(group.y_true, group.prediction),
                     "r2": r2_score(group.y_true, group.prediction)})
    return pd.DataFrame(rows)


def degradation(signals: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for target in TARGETS:
        frame = pd.read_csv(SRC / f"deliverables/ood_calibration/{target}/bin_metrics.csv")
        frame = frame[["metric", "bin_low", "bin_high", "n", "rmse", "mae", "r2"]].copy()
        frame.insert(0, "target", target)
        frames.append(frame)
        frames.append(crossfold_bins(signals.loc[signals.target == target], target))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # The working directory also holds a "structural" category assembled during the
    # revision but never analysed in the paper; it is excluded from the release.
    test_set = pd.read_csv(SRC / "data/ood_viscosity.csv")
    test_set = test_set.loc[test_set.category != "structural"]
    test_set.to_csv(OUT / "ood_test_set.csv", index=False)
    signals = in_domain()
    signals.to_csv(OUT / "in_domain_signals.csv", index=False)
    predictions = ood_set()
    predictions.loc[predictions.category != "structural"].to_csv(OUT / "ood_set_predictions.csv", index=False)
    degradation(signals).to_csv(OUT / "degradation_bins.csv", index=False)
    family = pd.read_csv(SRC / "deliverables/family_split/family_split_metrics.csv")
    family.to_csv(OUT / "family_holdout.csv", index=False)
    for path in sorted(OUT.glob("*.csv")):
        print(f"{path.name:28s} {len(pd.read_csv(path)):6d} rows  {path.stat().st_size/1024:6.0f} KB")


if __name__ == "__main__":
    main()
