from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .constants import RANDOM_SEED, VISCOSITY_TARGETS
from .features import Featurizer
from .io import ensure_dir, write_frame, write_json
from .run_paper_benchmark import static_estimator


def _load_params(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed, external OOD compounds without using their labels for model selection.")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--ood-data", required=True, help="CSV with canonical_smiles, category, and the selected target column")
    parser.add_argument("--target", required=True, choices=["viscosity_40c", "viscosity_100c"])
    parser.add_argument("--selected-params-json", required=True, help="JSON parameters selected before reading OOD labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ensemble-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    train = pd.read_csv(args.train_data).dropna(subset=[args.target]).copy()
    ood = pd.read_csv(args.ood_data)
    required = {"canonical_smiles", "category", args.target}
    if not required.issubset(ood.columns):
        raise ValueError(f"OOD data must contain {sorted(required)}")
    if set(ood.canonical_smiles) & set(train.canonical_smiles):
        raise ValueError("OOD data overlaps the training data.")
    params = _load_params(args.selected_params_json)
    featurizer = Featurizer("rdkit_2d").fit(train.canonical_smiles.tolist())
    x_train = featurizer.transform(train.canonical_smiles.tolist())
    x_ood = featurizer.transform(ood.canonical_smiles.tolist())
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x_train))
    x_ood = scaler.transform(imputer.transform(x_ood))
    y_train = np.log(train[args.target].to_numpy(dtype=float))
    y_ood = np.log(ood[args.target].to_numpy(dtype=float))

    covariance = LedoitWolf().fit(x_train)
    mahalanobis = covariance.mahalanobis(x_ood)
    neighbours = NearestNeighbors(n_neighbors=min(5, len(train))).fit(x_train)
    knn_distance = neighbours.kneighbors(x_ood, return_distance=True)[0].mean(axis=1)
    ensemble = []
    rng = np.random.default_rng(args.seed)
    for member in range(args.ensemble_size):
        indices = rng.integers(0, len(train), len(train))
        estimator, _ = static_estimator("xgboost", args.seed + member)
        estimator.set_params(**params)
        estimator.fit(x_train[indices], y_train[indices])
        ensemble.append(estimator.predict(x_ood))
    predictions = np.asarray(ensemble)
    result = ood[["canonical_smiles", "category", args.target]].copy()
    result["y_true_ln"] = y_ood
    result["prediction_mean_ln"] = predictions.mean(axis=0)
    result["prediction_std_ln"] = predictions.std(axis=0, ddof=1)
    result["interval_lower_ln"] = np.quantile(predictions, 0.025, axis=0)
    result["interval_upper_ln"] = np.quantile(predictions, 0.975, axis=0)
    result["mahalanobis_squared"] = mahalanobis
    result["knn_distance"] = knn_distance
    result["absolute_error_ln"] = abs(result.y_true_ln - result.prediction_mean_ln)
    result["interval_covered"] = (result.y_true_ln.between(result.interval_lower_ln, result.interval_upper_ln))
    output = ensure_dir(args.output)
    write_frame(result, output / "ood_predictions.csv")
    metric_rows = []
    for category, group in result.groupby("category"):
        metric_rows.append({"category": category, "n": len(group), "rmse_ln": mean_squared_error(group.y_true_ln, group.prediction_mean_ln) ** 0.5, "mae_ln": mean_absolute_error(group.y_true_ln, group.prediction_mean_ln), "interval_coverage": group.interval_covered.mean(), "distance_error_corr": group.knn_distance.corr(group.absolute_error_ln)})
    metrics = pd.DataFrame(metric_rows)
    write_frame(metrics, output / "ood_metrics_by_category.csv")
    write_json({"target": args.target, "selected_params": params, "ensemble_size": args.ensemble_size, "seed": args.seed, "ood_labels_not_used_for_selection": True}, output / "ood_manifest.json")


if __name__ == "__main__":
    main()
