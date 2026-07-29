#!/usr/bin/env python3
"""Confirmatory direct-measurement-only viscosity sensitivity analysis.

Final-workflow version of run_direct_viscosity_sensitivity.py: for each locked
outer fold, the benchmark's own selected XGBoost + full-descriptor hyperparameters
(deliverables/table_s5_artifacts/xgboost_descriptors/selected_parameters) are
reused unchanged, and the final model is retrained exactly as in
run_paper_benchmark.run_tabular_or_sequence (same seed, same unscaled full
descriptor matrix, same ln(eta) target) under two training conditions:

  all_available_labels      - every viscosity label in the non-test partition
  direct_measurements_only  - only labels whose recovered provenance is
                              explicitly experimental (Viscosity Prediction ==
                              "Experimental" in the canonical dataset)

Both models are evaluated on the identical untouched outer test fold, reported
on all test labels and on the directly-measured test subset.

Usage:
  PYTHONPATH=src python3 scripts/run_direct_viscosity_sensitivity_final.py \
      --data data/canonical_molecules_dynamic.csv \
      --splits data \
      --selected deliverables/table_s5_artifacts/xgboost_descriptors/selected_parameters \
      --descriptor-cache cache/descriptors \
      --output deliverables/direct_viscosity_sensitivity_final
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from thermo_ml_benchmark.constants import RANDOM_SEED
from thermo_ml_benchmark.paper_features import DescriptorFeatures
from thermo_ml_benchmark.run_paper_benchmark import (
    load_descriptor_cache,
    model_target,
    normalize_training_data,
    split_frames,
    static_estimator,
)

TARGETS = ["viscosity_40c", "viscosity_100c"]


def rmse(y, p) -> float:
    return float(mean_squared_error(y, p) ** 0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--selected", required=True)
    parser.add_argument("--descriptor-cache", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    assignments = pd.read_csv(Path(args.splits) / "shared_fold_assignments.csv")
    raw = pd.read_csv(args.data)
    data = normalize_training_data(raw, assignments)
    for target in TARGETS:
        if f"{target}_source" not in data.columns:
            raise ValueError(f"Expected per-label provenance column {target}_source in the canonical dataset")
    # Per-label provenance: a molecule counts as direct for a target only when the
    # label retained for that target resolved from explicitly experimental source rows.
    direct_ids_by_target = {
        target: set(data.loc[data[f"{target}_source"] == "Experimental", "molecule_id"])
        for target in TARGETS
    }
    cache = load_descriptor_cache(args.descriptor_cache)
    if cache is None:
        raise ValueError("Descriptor cache is required")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for target in TARGETS:
        selected = pd.read_csv(Path(args.selected) / f"xgboost_descriptors__{target}.csv")
        direct_ids = direct_ids_by_target[target]
        for fold in range(5):
            params = json.loads(selected.loc[selected.outer_fold == fold, "selected_parameters"].item())
            train, validation, test = split_frames(data, assignments, fold, target)
            all_train = pd.concat([train, validation])
            direct_train = all_train.loc[all_train.molecule_id.isin(direct_ids)].copy()
            test_direct = test.loc[test.molecule_id.isin(direct_ids)].copy()
            y_test = model_target(test, target)
            y_test_direct = model_target(test_direct, target)
            for source, frame in (("all_available_labels", all_train),
                                  ("direct_measurements_only", direct_train)):
                # Mirror run_tabular_or_sequence exactly: unscaled full descriptors
                # fitted on the training partition, XGBoost seeded with seed + fold.
                features = DescriptorFeatures(scale=False, raw_cache=cache).fit(frame.canonical_smiles.tolist())
                base, _ = static_estimator("xgboost", RANDOM_SEED + fold)
                model = base.set_params(**params).fit(
                    features.transform(frame.canonical_smiles.tolist()), model_target(frame, target))
                pred = model.predict(features.transform(test.canonical_smiles.tolist()))
                pred_direct = model.predict(features.transform(test_direct.canonical_smiles.tolist()))
                rows.append({
                    "source": source,
                    "target": target,
                    "outer_fold": fold,
                    "train_size": len(frame),
                    "test_size": len(test),
                    "direct_test_size": len(test_direct),
                    "test_rmse": rmse(y_test, pred),
                    "direct_test_rmse": rmse(y_test_direct, pred_direct),
                    "selected_parameters": json.dumps(params),
                })
                print(f"{target} fold {fold} {source:<26} n_train={len(frame):4d} "
                      f"test_rmse={rows[-1]['test_rmse']:.4f} direct_test_rmse={rows[-1]['direct_test_rmse']:.4f}",
                      flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_fold.csv", index=False)
    summary = (frame.groupby(["source", "target"])
               .agg(train_size_mean=("train_size", "mean"),
                    test_rmse_mean=("test_rmse", "mean"),
                    test_rmse_std=("test_rmse", "std"),
                    direct_test_rmse_mean=("direct_test_rmse", "mean"),
                    direct_test_rmse_std=("direct_test_rmse", "std"),
                    folds=("outer_fold", "count"))
               .reset_index())
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
