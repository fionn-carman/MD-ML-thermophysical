#!/usr/bin/env python3
"""Fast, exploratory Kajita-to-experiment transfer curve.

This is deliberately *not* the reviewer-facing Kajita analysis.  It uses a compact
set of RDKit 2D descriptors (no RFE), five locked experimental outer folds, and
source-only holdout validation for a small random XGBoost search.  Kajita subsets
are random/nested rather than chemically matched; any result therefore measures
the combined effect of MD-label transfer and chemical-domain shift.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterSampler, train_test_split
from xgboost import XGBRegressor

from thermo_ml_benchmark.run_paper_benchmark import model_target, split_frames


PAPER_XGB_DESCRIPTOR_RMSE = {"viscosity_40c": 0.314, "viscosity_100c": 0.272}
KAJITA_TARGETS = {"viscosity_40c": "visco@40C[cP]", "viscosity_100c": "visco@100C[cP]"}
SPACE = {
    "n_estimators": [200, 400],
    "learning_rate": [0.03, 0.1],
    "max_depth": [3, 5, 7],
    "min_child_weight": [1, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
MATCH_FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class RDKitDescriptors:
    """Unselected RDKit 2D descriptor matrix, imputed from source training only."""

    def __init__(self, cache: dict[str, np.ndarray] | None = None) -> None:
        self.functions = [function for _, function in Descriptors._descList]
        self.cache = {} if cache is None else cache

    def raw(self, smiles: list[str]) -> np.ndarray:
        missing = [item for item in smiles if item not in self.cache]
        for item in missing:
            molecule = Chem.MolFromSmiles(item)
            if molecule is None:
                raise ValueError(f"Invalid SMILES: {item}")
            values = []
            for function in self.functions:
                try:
                    values.append(float(function(molecule)))
                except Exception:
                    values.append(np.nan)
            self.cache[item] = np.asarray(values, dtype=float)
        return np.asarray([self.cache[item] for item in smiles], dtype=float)

    def fit(self, smiles: list[str]) -> "RDKitDescriptors":
        raw = self.raw(smiles)
        raw[~np.isfinite(raw)] = np.nan
        self.keep = np.nanstd(raw, axis=0) > 0
        self.imputer = SimpleImputer(strategy="median").fit(raw[:, self.keep])
        return self

    def transform(self, smiles: list[str]) -> np.ndarray:
        raw = self.raw(smiles)
        raw[~np.isfinite(raw)] = np.nan
        return self.imputer.transform(raw[:, self.keep])


def structure_table(smiles: pd.Series) -> pd.DataFrame:
    """Coarse chemistry variables used for label-blind Kajita matching."""
    ester = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    rows = []
    for item in smiles:
        molecule = Chem.MolFromSmiles(item)
        atoms = list(molecule.GetAtoms())
        numbers = [atom.GetAtomicNum() for atom in atoms]
        oxygen = numbers.count(8)
        rows.append({
            "carbon": numbers.count(6),
            "oxygen": oxygen,
            "oxygen_bin": 0 if oxygen == 0 else 1 if oxygen == 1 else 2 if oxygen == 2 else 3,
            "heavy_atoms": molecule.GetNumHeavyAtoms(),
            "rings": rdMolDescriptors.CalcNumRings(molecule),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(molecule),
            "aromatic": int(rdMolDescriptors.CalcNumAromaticRings(molecule) > 0),
            "ester": int(molecule.HasSubstructMatch(ester)),
        })
    return pd.DataFrame(rows)


def fingerprint(item: str, cache: dict[str, object]):
    if item not in cache:
        cache[item] = MATCH_FINGERPRINT_GENERATOR.GetFingerprint(Chem.MolFromSmiles(item))
    return cache[item]


def matched_kajita_sample(experimental_smiles: list[str], kajita: pd.DataFrame, *, seed: int, fingerprint_cache: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select distinct Kajita structures in the same O-bin/aromatic stratum.

    Matching is deliberately label-blind.  C, heavy-atom, ring, aromatic-ring and ester
    differences create a cheap pre-filter; Morgan Tanimoto similarity selects among the
    150 closest available candidates.  If a primary stratum is exhausted, the routine first
    relaxes aromaticity and then oxygen bin, recording that relaxation in the audit.
    """
    candidates = kajita.copy().reset_index(drop=True)
    candidate_features = structure_table(candidates.smiles)
    experimental = pd.DataFrame({"experimental_smiles": experimental_smiles})
    experimental_features = structure_table(experimental.experimental_smiles)
    available = np.ones(len(candidates), dtype=bool)
    choice_rows = []
    rng = np.random.default_rng(seed)
    # Scarce strata are matched first, which avoids spending rare hydrocarbon candidates early.
    pool_sizes = experimental_features.apply(lambda row: ((candidate_features.oxygen_bin == row.oxygen_bin) & (candidate_features.aromatic == row.aromatic)).sum(), axis=1)
    order = np.argsort(pool_sizes.to_numpy() + rng.uniform(0, 1e-3, len(pool_sizes)))
    for exp_index in order:
        row = experimental_features.iloc[exp_index]
        primary = available & (candidate_features.oxygen_bin.to_numpy() == row.oxygen_bin) & (candidate_features.aromatic.to_numpy() == row.aromatic)
        if primary.any():
            candidate_indices, relaxation = np.flatnonzero(primary), "none"
        else:
            same_oxygen = available & (candidate_features.oxygen_bin.to_numpy() == row.oxygen_bin)
            if same_oxygen.any():
                candidate_indices, relaxation = np.flatnonzero(same_oxygen), "aromaticity"
            else:
                candidate_indices, relaxation = np.flatnonzero(available), "oxygen_bin_and_aromaticity"
        subset = candidate_features.iloc[candidate_indices]
        cost = (
            ((subset.carbon.to_numpy() - row.carbon) / 5.0) ** 2
            + ((subset.heavy_atoms.to_numpy() - row.heavy_atoms) / 5.0) ** 2
            + 0.75 * (subset.rings.to_numpy() - row.rings) ** 2
            + 0.75 * (subset.aromatic_rings.to_numpy() - row.aromatic_rings) ** 2
            + 1.5 * (subset.ester.to_numpy() != row.ester)
        )
        nearest = candidate_indices[np.argsort(cost)[: min(150, len(candidate_indices))]]
        exp_fp = fingerprint(experimental.experimental_smiles.iloc[exp_index], fingerprint_cache)
        similarities = DataStructs.BulkTanimotoSimilarity(exp_fp, [fingerprint(candidates.smiles.iloc[index], fingerprint_cache) for index in nearest])
        # Similarity is primary after the coarse chemistry pre-filter; structural cost breaks ties.
        best_position = min(range(len(nearest)), key=lambda pos: (-similarities[pos], cost[np.where(candidate_indices == nearest[pos])[0][0]]))
        selected = int(nearest[best_position])
        available[selected] = False
        choice_rows.append({
            "experimental_index": int(exp_index),
            "experimental_smiles": experimental.experimental_smiles.iloc[exp_index],
            "kajita_index": selected,
            "kajita_smiles": candidates.smiles.iloc[selected],
            "tanimoto_similarity": similarities[best_position],
            "relaxation": relaxation,
        })
    audit = pd.DataFrame(choice_rows).sort_values("experimental_index").reset_index(drop=True)
    selected = candidates.iloc[audit.kajita_index.to_numpy()].copy().reset_index(drop=True)
    return selected, audit


def fit_search(x_train, y_train, x_validation, y_validation, *, trials: int, seed: int) -> tuple[dict, float]:
    best_params, best_rmse = None, float("inf")
    for params in ParameterSampler(SPACE, n_iter=trials, random_state=seed):
        model = XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=1, **params)
        model.fit(x_train, y_train)
        score = mean_squared_error(y_validation, model.predict(x_validation)) ** 0.5
        if score < best_rmse:
            best_params, best_rmse = params, score
    assert best_params is not None
    return best_params, best_rmse


def final_model(params: dict, seed: int) -> XGBRegressor:
    return XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=1, **params)


def run_experimental_baseline(data, splits, target: str, descriptor_cache: dict[str, np.ndarray], trials: int, seed: int) -> list[dict]:
    rows = []
    for fold in range(5):
        train, validation, test = split_frames(data, splits, fold, target)
        features = RDKitDescriptors(descriptor_cache)
        x_train, x_validation = features.fit(train.canonical_smiles.tolist()).transform(train.canonical_smiles.tolist()), features.transform(validation.canonical_smiles.tolist())
        params, validation_rmse = fit_search(x_train, model_target(train, target), x_validation, model_target(validation, target), trials=trials, seed=seed + fold)
        all_train = pd.concat([train, validation], ignore_index=True)
        final_features = RDKitDescriptors(descriptor_cache).fit(all_train.canonical_smiles.tolist())
        model = final_model(params, seed + fold).fit(final_features.transform(all_train.canonical_smiles.tolist()), model_target(all_train, target))
        rmse = mean_squared_error(model_target(test, target), model.predict(final_features.transform(test.canonical_smiles.tolist()))) ** 0.5
        rows.append({"source": "experimental", "target": target, "outer_fold": fold, "multiplier": 1, "train_size": len(all_train), "validation_rmse": validation_rmse, "external_rmse": rmse, "selected_params": json.dumps(params)})
    return rows


def run_kajita_curve(data, splits, kajita, target: str, multipliers: list[int], trials: int, seed: int, descriptor_cache: dict[str, np.ndarray], *, matched: bool = False) -> tuple[list[dict], list[pd.DataFrame]]:
    target_column = KAJITA_TARGETS[target]
    valid = kajita.loc[kajita[target_column].gt(0), ["smiles", target_column]].dropna().drop_duplicates("smiles").reset_index(drop=True)
    rows, audits = [], []
    fingerprint_cache: dict[str, object] = {}
    for fold in range(5):
        _, _, test = split_frames(data, splits, fold, target)
        # Match the first point to the experimental final-training count.  The samples are nested
        # within a fold, making the data-volume trend easier to interpret.
        non_test_n = len(data.loc[data[target].notna()]) - len(test)
        rng = np.random.default_rng(seed + 1000 + fold)
        order = rng.permutation(len(valid))
        if matched:
            if multipliers != [1]:
                raise ValueError("Chemistry matching is currently defined only for an equal-size (1x) Kajita comparison.")
            sample, audit = matched_kajita_sample(
                data.loc[data[target].notna() & ~data.molecule_id.isin(test.molecule_id), "canonical_smiles"].tolist(),
                valid, seed=seed + 5000 + fold, fingerprint_cache=fingerprint_cache,
            )
            audit.insert(0, "outer_fold", fold)
            audit.insert(0, "target", target)
            audits.append(audit)
        for multiplier in multipliers:
            n = min(multiplier * non_test_n, len(valid))
            if not matched:
                sample = valid.iloc[order[:n]].reset_index(drop=True)
            source_train, source_validation = train_test_split(sample, test_size=0.15, random_state=seed + 2000 + fold, shuffle=True)
            tuning_features = RDKitDescriptors(descriptor_cache).fit(source_train.smiles.tolist())
            params, validation_rmse = fit_search(
                tuning_features.transform(source_train.smiles.tolist()), np.log(source_train[target_column].to_numpy(float)),
                tuning_features.transform(source_validation.smiles.tolist()), np.log(source_validation[target_column].to_numpy(float)),
                trials=trials, seed=seed + 3000 + 100 * fold + multiplier,
            )
            features = RDKitDescriptors(descriptor_cache).fit(sample.smiles.tolist())
            model = final_model(params, seed + 4000 + fold).fit(features.transform(sample.smiles.tolist()), np.log(sample[target_column].to_numpy(float)))
            rmse = mean_squared_error(model_target(test, target), model.predict(features.transform(test.canonical_smiles.tolist()))) ** 0.5
            rows.append({"source": "kajita_chemistry_matched" if matched else "kajita_random_unmatched", "target": target, "outer_fold": fold, "multiplier": multiplier, "train_size": len(sample), "validation_rmse": validation_rmse, "external_rmse": rmse, "selected_params": json.dumps(params)})
    return rows, audits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental", default="deliverables/folds/canonical_molecules.csv")
    parser.add_argument("--splits", default="deliverables/folds/shared_fold_assignments.csv")
    parser.add_argument("--kajita", default="/tmp/MLForTribology/Analysis/Initial Analysis/KajitaDatasetProperties.csv")
    parser.add_argument("--output", default="deliverables/kajita_transfer_smoke")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--targets", nargs="+", choices=list(KAJITA_TARGETS), default=list(KAJITA_TARGETS))
    parser.add_argument("--chemistry-matched", action="store_true", help="Select a same-size, one-to-one chemistry-matched Kajita subset instead of random subsets. Requires --multipliers 1.")
    args = parser.parse_args()
    data, splits, kajita = pd.read_csv(args.experimental), pd.read_csv(args.splits), pd.read_csv(args.kajita)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    rows = []
    descriptor_cache: dict[str, np.ndarray] = {}
    for target in args.targets:
        print(f"Running {target}", flush=True)
        rows.extend(run_experimental_baseline(data, splits, target, descriptor_cache, args.trials, args.seed))
        curve_rows, audits = run_kajita_curve(data, splits, kajita, target, args.multipliers, args.trials, args.seed, descriptor_cache, matched=args.chemistry_matched)
        rows.extend(curve_rows)
        for audit in audits:
            audit.to_csv(output / f"matched_pairs_{target}_fold_{int(audit.outer_fold.iloc[0])}.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(output / "fold_metrics.csv", index=False)
    summary = results.groupby(["source", "target", "multiplier"], dropna=False).agg(
        train_size_mean=("train_size", "mean"),
        external_rmse_mean=("external_rmse", "mean"),
        external_rmse_std=("external_rmse", "std"),
        fold_count=("external_rmse", "count"),
    ).reset_index()
    summary["paper_xgboost_descriptor_rmse"] = summary.target.map(PAPER_XGB_DESCRIPTOR_RMSE)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "README.txt").write_text(
        "Exploratory only: compact unselected RDKit descriptors, five locked experimental outer folds, "
        "and random (not chemistry-matched) nested Kajita subsets.  This does not reproduce the "
        "paper descriptor workflow or isolate MD-label quality from chemical-domain shift.\n"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
