"""Run the 25 manuscript Table S5 comparisons with shared folds.

This is intentionally a new runner: historical scripts used different, test-tuned splits and
absolute file paths.  It preserves the reported model/representation pairs while applying the
rebuttal's locked-fold protocol.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import time
from pathlib import Path

import joblib

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .constants import RANDOM_SEED, TARGET_COLUMNS, VISCOSITY_TARGETS
from .experiments import Experiment, find_experiments
from .outputs import ensure_dir, hardware_manifest, write_frame, write_json
from .features import SequenceFeatures, feature_builder


def model_target(frame: pd.DataFrame, target: str) -> np.ndarray:
    values = frame[target].to_numpy(dtype=float)
    if target in VISCOSITY_TARGETS:
        if np.any(values <= 0):
            raise ValueError(f"{target} has non-positive values")
        # The manuscript specifies natural-log dynamic viscosity.  Table S5 magnitudes are
        # consistent with ln(eta / mPa s), not the log10 kinematic-viscosity note in a later
        # public verification script.
        return np.log(values)
    return values


def read_fold_assignments(path, validation_fraction: float = 0.15, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Build the nested-split role table from the released dataset.

    ML/data/dataset.csv carries one `fold` column: the locked outer fold that holds each
    molecule out for testing. Within a given test fold the remaining molecules are split
    into training and validation by a seeded draw, so the inner split is reproducible
    from the dataset alone. A legacy directory holding shared_fold_assignments.csv with
    explicit role_when_test_fold_N columns is also accepted, and takes precedence.
    """
    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / "shared_fold_assignments.csv"
    frame = pd.read_csv(candidate)
    roles = [c for c in frame.columns if c.startswith("role_when_test_fold_")]
    if roles:
        return frame[["molecule_id"] + roles]
    if "fold" not in frame.columns:
        raise ValueError(f"{candidate} has neither a 'fold' column nor role_when_test_fold_* columns")
    folds = sorted(frame["fold"].dropna().unique())
    table = frame[["molecule_id", "fold"]].copy()
    for fold in folds:
        rng = np.random.default_rng(seed + int(fold))
        held_out = table["fold"] == fold
        others = table.index[~held_out]
        picked = rng.choice(others, size=int(round(validation_fraction * len(others))), replace=False)
        column = pd.Series("train", index=table.index)
        column[held_out] = "test"
        column[picked] = "validation"
        table[f"role_when_test_fold_{int(fold)}"] = column
    return table.drop(columns=["fold"])


def normalize_training_data(data: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Accept either internal canonical data or the clean reviewer-facing root data file."""
    aliases = {
        "viscosity_40c": "dynamic_viscosity_40c_mpa_s",
        "viscosity_100c": "dynamic_viscosity_100c_mpa_s",
        "density_40c": "density_40c_g_cm3",
        "density_100c": "density_100c_g_cm3",
        "thermal_conductivity_40c": "thermal_conductivity_40c_w_m_k",
        "thermal_conductivity_100c": "thermal_conductivity_100c_w_m_k",
    }
    normalized = data.copy()
    for internal, external in aliases.items():
        if internal not in normalized and external in normalized:
            normalized[internal] = normalized[external]
    if "molecule_id" not in normalized:
        normalized = normalized.merge(assignments[["canonical_smiles", "molecule_id"]], on="canonical_smiles", how="left", validate="many_to_one")
    if normalized["molecule_id"].isna().any():
        raise ValueError("Every training row must map to a canonical shared-fold molecule ID.")
    return normalized


def load_descriptor_cache(path: str | None) -> pd.DataFrame | None:
    if path is None:
        return None
    location = Path(path)
    if location.is_file():  # Backwards-compatible with an early single-pickle cache.
        return pd.read_pickle(location)
    if not (location / "manifest.json").exists():
        return None
    manifest = json.loads((location / "manifest.json").read_text())
    return pd.concat([pd.read_pickle(location / item) for item in manifest["chunks"]], axis=0)


def split_frames(data: pd.DataFrame, assignments: pd.DataFrame, fold: int, target: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    role = f"role_when_test_fold_{fold}"
    joined = data.merge(assignments[["molecule_id", role]], on="molecule_id", validate="one_to_one")
    parts = tuple(joined.loc[(joined[role] == value) & joined[target].notna()].copy() for value in ("train", "validation", "test"))
    if min(map(len, parts)) == 0:
        raise ValueError(f"{target} fold {fold} has an empty split")
    return parts  # type: ignore[return-value]


def static_estimator(model: str, seed: int):
    if model == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=1), {"n_estimators": [100, 200, 300, 500, 1000, 2000, 5000], "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.5], "max_depth": [3, 4, 5, 6, 10, 20, 50, 100], "min_child_weight": [1, 2, 3, 4, 5, 6], "subsample": uniform(0.7, 0.3), "colsample_bytree": [0.7, 0.8, 0.9, 1.0]}
    if model == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=1), {"n_estimators": [100, 200, 300, 500, 1000], "max_depth": [None, 10, 30, 50, 100, 300, 500], "min_samples_split": [2, 5, 10, 15], "min_samples_leaf": [1, 2, 4, 6, 8], "max_features": ["sqrt", "log2"]}
    if model == "knn":
        return KNeighborsRegressor(), {"n_neighbors": [2, 5, 7, 9, 15, 21], "weights": ["uniform", "distance"], "p": [1, 2, 3], "algorithm": ["auto", "ball_tree", "kd_tree", "brute"], "leaf_size": [10, 20, 30, 40, 50, 100, 200, 500]}
    if model == "svm":
        return SVR(), {"C": [0.01, 0.1, 1, 3, 5, 10], "epsilon": [0.001, 0.01, 0.1, 0.2], "kernel": ["linear", "poly", "rbf", "sigmoid"]}
    raise ValueError(model)


def torch_parameters(experiment: Experiment, trials: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(trials):
        common = {"learning_rate": 0.001, "batch_size": int(rng.choice([8, 16, 32, 64])), "optimizer": str(rng.choice(["adam", "rmsprop"])), "hidden": int(rng.choice([16, 32, 64, 128])), "layers": int(rng.choice([1, 2, 3, 4, 5]))}
        if experiment.model == "cnn":
            common.update({"batch_size": int(rng.choice([16, 32, 64, 128])), "filters": int(rng.choice([32, 64, 128])), "kernel": int(rng.choice([3, 5, 7]))})
        if experiment.model == "transformer":
            common.update({"batch_size": int(rng.choice([8, 16, 32])), "hidden": int(rng.choice([16, 32, 64])), "heads": int(rng.choice([1, 2, 4]))})
        values.append(common)
    return values


def torch_model(experiment: Experiment, x: np.ndarray, features, params: dict[str, object], *, seed: int):
    import torch
    from .torch_models import NumericMLP, NumericTransformer, SequenceCNN, SequenceMLP, SequenceTransformer, initialise_like_keras

    # This must precede construction: seeding inside fit_regressor cannot
    # retrospectively seed already-created weights.
    torch.manual_seed(seed)
    hidden, layers = int(params["hidden"]), int(params["layers"])
    if experiment.representation in {"embeddings", "fingerprints", "descriptors"}:
        model = NumericTransformer(x.shape[1], hidden, layers, int(params.get("heads", 1))) if experiment.model == "transformer" else NumericMLP(x.shape[1], hidden, layers)
    else:
        assert isinstance(features, SequenceFeatures)
        if experiment.model == "mlp":
            model = SequenceMLP(features.vocabulary_size, x.shape[1], hidden, layers)
        elif experiment.model == "cnn":
            model = SequenceCNN(features.vocabulary_size, int(params["filters"]), layers, int(params["kernel"]), hidden)
        else:
            model = SequenceTransformer(features.vocabulary_size, x.shape[1], hidden, layers, int(params["heads"]))
    initialise_like_keras(model)
    return model


def fit_static(experiment: Experiment, x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray, trials: int, seed: int):
    base, space = static_estimator(experiment.model, seed)
    history = []
    winner, best_model, best_loss = None, None, float("inf")
    for number, params in enumerate(ParameterSampler(space, n_iter=trials, random_state=seed)):
        model = copy.deepcopy(base).set_params(**params)
        started = time.perf_counter()
        try:
            model.fit(x_train, y_train)
            loss = mean_squared_error(y_validation, model.predict(x_validation)) ** 0.5
            error = None
        except Exception as exc:
            loss, error = float("inf"), repr(exc)
        history.append({"trial": number, "params": json.dumps(params), "validation_rmse": loss, "elapsed_seconds": time.perf_counter() - started, "error": error})
        if loss < best_loss:
            winner, best_model, best_loss = params, model, loss
    if best_model is None:
        raise RuntimeError(f"No usable trial for {experiment.identifier}")
    return winner, best_model, pd.DataFrame(history)


def fit_torch(experiment: Experiment, features, x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray, trials: int, seed: int):
    from .torch_models import fit_regressor

    history = []
    best_params, best_model, best_loss = None, None, float("inf")
    for number, params in enumerate(torch_parameters(experiment, trials, seed)):
        started = time.perf_counter()
        try:
            result = fit_regressor(torch_model(experiment, x_train, features, params, seed=seed + number), x_train, y_train, x_validation, y_validation, learning_rate=float(params["learning_rate"]), batch_size=int(params["batch_size"]), optimizer_name=str(params["optimizer"]), seed=seed + number)
            loss, error, best_epoch = result.validation_rmse, None, result.best_epoch
            if loss < best_loss:
                best_params, best_model, best_loss = params, result.model, loss
        except Exception as exc:
            loss, error, best_epoch = float("inf"), repr(exc), None
        history.append({"trial": number, "params": json.dumps(params), "validation_rmse": loss, "best_epoch": best_epoch, "elapsed_seconds": time.perf_counter() - started, "error": error})
    assert best_params is not None and best_model is not None
    return best_params, best_model, pd.DataFrame(history)


def run_tabular_or_sequence(experiment: Experiment, target: str, data: pd.DataFrame, assignments: pd.DataFrame, output: Path, trials: int, seed: int, descriptor_cache: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_sets, selected = [], []
    ensure_dir(output / "models")
    for fold in range(5):
        train, validation, test = split_frames(data, assignments, fold, target)
        features = feature_builder(experiment.representation, experiment.model, descriptor_cache).fit(train.canonical_smiles.tolist())
        x_train, x_validation, x_test = (features.transform(part.canonical_smiles.tolist()) for part in (train, validation, test))
        y_train, y_validation, y_test = (model_target(part, target) for part in (train, validation, test))
        if experiment.framework in {"sklearn", "xgboost"}:
            params, _, history = fit_static(experiment, x_train, y_train, x_validation, y_validation, trials, seed + fold)
            all_train = pd.concat([train, validation])
            full_features = feature_builder(experiment.representation, experiment.model, descriptor_cache).fit(all_train.canonical_smiles.tolist())
            x_all, x_test = full_features.transform(all_train.canonical_smiles.tolist()), full_features.transform(test.canonical_smiles.tolist())
            base, _ = static_estimator(experiment.model, seed + fold)
            final = base.set_params(**params).fit(x_all, model_target(all_train, target))
            joblib.dump(final, output / "models" / f"{experiment.identifier}__{target}__fold_{fold}.joblib")
            prediction = final.predict(x_test)
        else:
            import torch
            from .torch_models import fit_regressor, predict

            params, _, history = fit_torch(experiment, features, x_train, y_train, x_validation, y_validation, trials, seed + fold)
            all_train = pd.concat([train, validation])
            full_features = feature_builder(experiment.representation, experiment.model, descriptor_cache).fit(all_train.canonical_smiles.tolist())
            x_all, x_test = full_features.transform(all_train.canonical_smiles.tolist()), full_features.transform(test.canonical_smiles.tolist())
            # Refit selected architecture on all non-test data. A small held-out tail is not used: epoch count was selected during tuning.
            selected_epoch = int(history.loc[history.validation_rmse.idxmin(), "best_epoch"])
            final = torch_model(experiment, x_all, full_features, params, seed=seed + fold)
            result = fit_regressor(final, x_all, model_target(all_train, target), x_all, model_target(all_train, target), learning_rate=float(params["learning_rate"]), batch_size=int(params["batch_size"]), optimizer_name=str(params["optimizer"]), seed=seed + fold, epochs=selected_epoch, patience=selected_epoch)
            torch.save(result.model.state_dict(), output / "models" / f"{experiment.identifier}__{target}__fold_{fold}.pt")
            prediction = predict(result.model, x_test)
        history.insert(0, "outer_fold", fold)
        history.insert(0, "target", target)
        history.insert(0, "experiment", experiment.identifier)
        write_frame(history, output / "searches" / experiment.identifier / target / f"fold_{fold}.csv")
        rows = test[["molecule_id", "canonical_smiles"]].copy()
        rows["experiment"], rows["target"], rows["outer_fold"] = experiment.identifier, target, fold
        rows["y_true_model_scale"], rows["y_pred_model_scale"] = y_test, prediction
        rows["y_true_original_scale"] = np.exp(y_test) if target in VISCOSITY_TARGETS else y_test
        rows["y_pred_original_scale"] = np.exp(prediction) if target in VISCOSITY_TARGETS else prediction
        prediction_sets.append(rows)
        selected.append({"experiment": experiment.identifier, "target": target, "outer_fold": fold, "selected_parameters": json.dumps(params), "validation_rmse": float(history.validation_rmse.min()), "selected_epoch": selected_epoch if experiment.framework not in {"sklearn", "xgboost"} else None, "train_n": len(train), "validation_n": len(validation), "test_n": len(test)})
    predictions = pd.concat(prediction_sets, ignore_index=True)
    metrics = []
    for fold, group in predictions.groupby("outer_fold"):
        metrics.append({"experiment": experiment.identifier, "target": target, "outer_fold": fold, "rmse": mean_squared_error(group.y_true_model_scale, group.y_pred_model_scale) ** 0.5, "mae": mean_absolute_error(group.y_true_model_scale, group.y_pred_model_scale), "r2": r2_score(group.y_true_model_scale, group.y_pred_model_scale), "n": len(group)})
    write_frame(pd.DataFrame(selected), output / "selected_parameters" / f"{experiment.identifier}__{target}.csv")
    return predictions, pd.DataFrame(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-run the exact Table S5 model/representation matrix with shared folds.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiments", nargs="*", help="Optional exact experiment identifiers to run")
    parser.add_argument("--targets", nargs="*", choices=list(TARGET_COLUMNS), default=list(TARGET_COLUMNS))
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--descriptor-cache", help="Pickle generated by build_descriptor_cache; required for practical full-matrix runs")
    args = parser.parse_args()
    experiments = find_experiments(args.experiments)
    unsupported = [item.identifier for item in experiments if item.representation in ("graph_3d", "chemberta_embeddings") or item.model == "chemberta"]
    if unsupported:
        raise NotImplementedError(f"These exact model pairs are implemented by dedicated runners and must not be substituted: {unsupported}")
    assignments = read_fold_assignments(args.splits)
    data = normalize_training_data(pd.read_csv(args.data), assignments)
    output = ensure_dir(args.output)
    descriptor_cache = load_descriptor_cache(args.descriptor_cache)
    write_json({"experiments": [item.__dict__ for item in experiments], "targets": args.targets, "random_search_trials": args.trials, "seed": args.seed, "hardware": hardware_manifest(), "specification": "Table S5; rewritten in PyTorch/modern sklearn to use the locked shared folds."}, output / "run_manifest.json")
    all_predictions, all_metrics = [], []
    for experiment in experiments:
        for target in args.targets:
            predictions, metrics = run_tabular_or_sequence(experiment, target, data, assignments, output, args.trials, args.seed, descriptor_cache)
            all_predictions.append(predictions)
            all_metrics.append(metrics)
    write_frame(pd.concat(all_predictions, ignore_index=True), output / "predictions.csv")
    metrics = pd.concat(all_metrics, ignore_index=True)
    write_frame(metrics, output / "metrics.csv")
    summary = metrics.groupby(["experiment", "target"])[["rmse", "mae", "r2"]].agg(["mean", "std"]).reset_index()
    write_frame(summary, output / "metrics_fold_summary.csv")


if __name__ == "__main__":
    main()
