#!/usr/bin/env python3
"""Quick direct-measurement-only viscosity sensitivity analysis.

Compare a compact-descriptor XGBoost model trained on all available labels with a
model trained only on provenance-labelled direct experimental values.  Both are
evaluated on the same directly measured molecules in each locked experimental
outer-test fold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_squared_error

from thermo_ml_benchmark.run_paper_benchmark import model_target, split_frames
from run_kajita_transfer_smoke import RDKitDescriptors, final_model, fit_search


def run(data: pd.DataFrame, assignments: pd.DataFrame, direct_names: set[str], target: str, *, trials: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    descriptor_cache: dict = {}
    for fold in range(5):
        train, validation, test = split_frames(data, assignments, fold, target)
        test_direct = test.loc[test["Molecule Name"].isin(direct_names)].copy()
        if test_direct.empty:
            raise ValueError(f"No directly measured test molecules in {target} fold {fold}")
        source_frames = {
            "all_available_labels": (train, validation),
            "direct_measurements_only": (
                train.loc[train["Molecule Name"].isin(direct_names)].copy(),
                validation.loc[validation["Molecule Name"].isin(direct_names)].copy(),
            ),
        }
        for source, (source_train, source_validation) in source_frames.items():
            if source_train.empty or source_validation.empty:
                raise ValueError(f"Empty source split for {source}, {target}, fold {fold}")
            tuning_features = RDKitDescriptors(descriptor_cache).fit(source_train.canonical_smiles.tolist())
            params, validation_rmse = fit_search(
                tuning_features.transform(source_train.canonical_smiles.tolist()), model_target(source_train, target),
                tuning_features.transform(source_validation.canonical_smiles.tolist()), model_target(source_validation, target),
                trials=trials, seed=seed + 100 * fold + (0 if source == "all_available_labels" else 1),
            )
            source_all = pd.concat([source_train, source_validation], ignore_index=True)
            final_features = RDKitDescriptors(descriptor_cache).fit(source_all.canonical_smiles.tolist())
            model = final_model(params, seed + 1000 + fold).fit(final_features.transform(source_all.canonical_smiles.tolist()), model_target(source_all, target))
            prediction = model.predict(final_features.transform(test_direct.canonical_smiles.tolist()))
            rows.append({
                "source": source,
                "target": target,
                "outer_fold": fold,
                "train_size": len(source_all),
                "direct_test_size": len(test_direct),
                "validation_rmse": validation_rmse,
                "direct_test_rmse": mean_squared_error(model_target(test_direct, target), prediction) ** 0.5,
                "selected_params": json.dumps(params),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="deliverables/folds/canonical_molecules.csv")
    parser.add_argument("--splits", default="deliverables/folds/shared_fold_assignments.csv")
    parser.add_argument("--provenance", default="deliverables/provenance/canonical_ml_dataset/property_label_provenance.csv")
    parser.add_argument("--output", default="deliverables/direct_viscosity_sensitivity")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    assignments = pd.read_csv(args.splits)
    provenance = pd.read_csv(args.provenance)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    results = []
    for target, temperature in (("viscosity_40c", "40C"), ("viscosity_100c", "100C")):
        direct_names = set(provenance.loc[(provenance.property == "viscosity") & (provenance.temperature == temperature) & (provenance.provenance_class == "explicitly_experimental"), "Molecule Name"])
        print(f"Running {target}: {len(direct_names)} direct labels", flush=True)
        results.extend(run(data, assignments, direct_names, target, trials=args.trials, seed=args.seed))
    metrics = pd.DataFrame(results)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    summary = metrics.groupby(["source", "target"]).agg(
        train_size_mean=("train_size", "mean"),
        direct_test_size_mean=("direct_test_size", "mean"),
        direct_test_rmse_mean=("direct_test_rmse", "mean"),
        direct_test_rmse_std=("direct_test_rmse", "std"),
        folds=("outer_fold", "count"),
    ).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
