"""Reproducible learning-curve analysis under the locked shared-fold protocol.

Scientific question
-------------------
Does the pretrained ChemBERTa representation give better *data efficiency* in the
small-data regime than descriptor-XGBoost?

We compare, on the same molecule subsets:

1. ``xgboost_descriptors``    -- XGBoost on RDKit+Mordred descriptors (the main-benchmark builder).
2. ``chemberta_embeddings``   -- a frozen ChemBERTa-77M-MTR mean-pooled embedding + a small MLP head.
3. ``svm_embeddings``         -- (optional) SVR on the same frozen ChemBERTa embeddings, the
                                 strongest corrected non-tree comparator.

Protocol (identical to the manuscript rerun, see ``run_paper_benchmark``)
------------------------------------------------------------------------
* The locked 5 outer test folds (``shared_fold_assignments.csv``) are never touched for
  subset selection, validation, tuning, or feature/preprocessing fitting.
* Only the non-test molecules of an outer fold are eligible for training/validation/subsampling.
* For each (target, outer_fold, subset_fraction, subset_seed) we deterministically sample a
  fraction of the eligible non-test molecule IDs, then split that sample 85:15 (group-aware,
  one molecule wholly in train or validation) into train/validation.
* The subset assignments are generated **once** (``subset_assignments.csv``) and reused by every
  model, so XGBoost and ChemBERTa always see the same molecules.

The runner emits the full reproducibility bundle described in the rebuttal request inside the
``--output`` directory.

Example
-------
    python -m thermo_ml_benchmark.run_learning_curves \
      --data deliverables/folds/canonical_molecules.csv \
      --assignments deliverables/folds/shared_fold_assignments.csv \
      --output deliverables/learning_curves \
      --targets viscosity_40c density_40c thermal_conductivity_40c \
      --models xgboost_descriptors chemberta_embeddings \
      --fractions 0.05 0.10 0.20 0.50 1.00 \
      --subset-seeds 0 1 2 \
      --trials 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .constants import RANDOM_SEED, VISCOSITY_TARGETS
from .experiments import Experiment
from .io import ensure_dir, hardware_manifest, write_frame, write_json
from .paper_features import feature_builder
from .run_paper_benchmark import (
    fit_static,
    fit_torch,
    load_descriptor_cache,
    model_target,
    normalize_training_data,
    static_estimator,
    torch_model,
    torch_parameters,
)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# The learning-curve study uses a frozen ChemBERTa embedding + a trainable MLP head (NOT the
# fully fine-tuned ChemBERTa of ``run_chemberta``).  The MLP search space is the project's
# standard numeric-MLP space (see ``torch_parameters``), applied to the cached embeddings.
LEARNING_CURVE_MODELS: dict[str, Experiment] = {
    "xgboost_descriptors": Experiment(
        "xgboost_descriptors", "XGBoost + Descriptors", "xgboost", "descriptors", "xgboost"
    ),
    # ``representation="embeddings"`` keeps ``torch_model`` on its numeric NumericMLP path; the
    # embedding source is the frozen ChemBERTa cache rather than the descriptor-PCA builder.
    "chemberta_embeddings": Experiment(
        "chemberta_embeddings", "Frozen ChemBERTa + MLP", "mlp", "embeddings", "pytorch"
    ),
    "svm_embeddings": Experiment(
        "svm_embeddings", "SVM + ChemBERTa Embeddings", "svm", "embeddings", "sklearn"
    ),
}

CHEMBERTA_MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"
CHEMBERTA_MAX_LENGTH = 256


# ---------------------------------------------------------------------------
# Deterministic subset construction
# ---------------------------------------------------------------------------
def _seed_from(*parts: object) -> int:
    """A 32-bit seed that depends deterministically on the structured key, run-order-free."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest, 16) % (2**32)


def build_subset_assignments(
    data: pd.DataFrame,
    assignments: pd.DataFrame,
    targets: list[str],
    fractions: list[float],
    subset_seeds: list[int],
    base_seed: int,
    validation_fraction: float = 0.15,
) -> pd.DataFrame:
    """One row per molecule per (target, fold, fraction, seed) condition.

    Every molecule in the canonical dataset appears exactly once per condition with a role of
    ``train`` / ``validation`` / ``test`` / ``unused_non_test``.  For a fixed
    (target, fold, seed) the fractions are *nested* (a single shuffle is truncated), which keeps
    the learning curve monotone in information content.
    """
    merged = data.merge(
        assignments[["molecule_id"] + [f"role_when_test_fold_{f}" for f in range(5)]],
        on="molecule_id",
        validate="one_to_one",
    )
    rows: list[pd.DataFrame] = []
    for target in targets:
        has_target = merged[target].notna()
        for fold in range(5):
            role_col = f"role_when_test_fold_{fold}"
            is_test_fold = merged[role_col] == "test"
            # Eligible non-test pool: non-test molecules that actually have this target measured.
            pool_mask = (~is_test_fold) & has_target
            pool_ids = sorted(merged.loc[pool_mask, "molecule_id"].tolist())
            # Locked test molecules that can be scored for this target.
            test_ids = set(merged.loc[is_test_fold & has_target, "molecule_id"].tolist())

            for seed in subset_seeds:
                # The seed re-shuffles the pool ordering so different seeds give different subsets.
                seeded_order = list(pool_ids)
                np.random.default_rng(_seed_from("pool", base_seed, target, fold, seed)).shuffle(
                    seeded_order
                )
                for fraction in fractions:
                    if fraction >= 1.0:
                        sampled = list(seeded_order)
                    else:
                        n_sample = max(2, round(fraction * len(seeded_order)))
                        sampled = seeded_order[:n_sample]
                    sampled_set = set(sampled)

                    # Group-aware 85:15 train/validation split of the sampled molecules.
                    val_order = list(sampled)
                    np.random.default_rng(
                        _seed_from("val", base_seed, target, fold, seed, fraction)
                    ).shuffle(val_order)
                    n_val = min(len(val_order) - 1, max(1, round(validation_fraction * len(val_order))))
                    validation_set = set(val_order[:n_val])
                    train_set = sampled_set - validation_set

                    ids = merged["molecule_id"].to_numpy()
                    role = np.where(
                        np.isin(ids, list(train_set)),
                        "train",
                        np.where(
                            np.isin(ids, list(validation_set)),
                            "validation",
                            np.where(np.isin(ids, list(test_ids)), "test", "unused_non_test"),
                        ),
                    )
                    block = pd.DataFrame(
                        {
                            "target": target,
                            "outer_fold": fold,
                            "subset_fraction": fraction,
                            "subset_seed": seed,
                            "molecule_id": ids,
                            "canonical_smiles": merged["canonical_smiles"].to_numpy(),
                            "role": role,
                        }
                    )
                    rows.append(block)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Frozen ChemBERTa embedding cache
# ---------------------------------------------------------------------------
def _mean_pooled_embeddings(smiles: list[str], batch_size: int = 32) -> np.ndarray:
    """Frozen ChemBERTa mean-pooled embeddings (same pooling as ``run_chemberta``)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_ID, local_files_only=True)
    model = AutoModel.from_pretrained(CHEMBERTA_MODEL_ID, local_files_only=True).to(device).eval()
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(smiles), batch_size):
            chunk = smiles[start : start + batch_size]
            encoded = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=CHEMBERTA_MAX_LENGTH,
                return_tensors="pt",
            )
            ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)
            vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0)


def load_or_build_chemberta_cache(path: Path, smiles: list[str]) -> pd.DataFrame:
    """A canonical_smiles-indexed DataFrame of frozen embeddings, computed once per molecule."""
    cache = pd.read_pickle(path) if path.exists() else pd.DataFrame()
    missing = sorted(set(smiles) - set(cache.index))
    if missing:
        print(f"Embedding {len(missing)} molecule(s) with frozen {CHEMBERTA_MODEL_ID}...", flush=True)
        matrix = _mean_pooled_embeddings(missing)
        addition = pd.DataFrame(
            matrix, index=missing, columns=[f"chemberta_{i}" for i in range(matrix.shape[1])]
        )
        cache = pd.concat([cache, addition], axis=0)
        ensure_dir(path.parent)
        cache.to_pickle(path)
    return cache


# ---------------------------------------------------------------------------
# Feature assembly per condition
# ---------------------------------------------------------------------------
def _scale(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    scaler = StandardScaler().fit(train)
    return tuple(scaler.transform(part) for part in (train, *others))


# ---------------------------------------------------------------------------
# Inverse target transform (faithful to ``model_target`` which uses natural log for viscosity)
# ---------------------------------------------------------------------------
def inverse_target(values: np.ndarray, target: str) -> np.ndarray:
    return np.exp(values) if target in VISCOSITY_TARGETS else values


# ---------------------------------------------------------------------------
# Per-condition runners
# ---------------------------------------------------------------------------
def _condition_frames(data: pd.DataFrame, subset: pd.DataFrame):
    by_role = {role: group["molecule_id"].tolist() for role, group in subset.groupby("role")}
    indexed = data.set_index("molecule_id")
    return (
        indexed.loc[by_role.get("train", [])].reset_index(),
        indexed.loc[by_role.get("validation", [])].reset_index(),
        indexed.loc[by_role.get("test", [])].reset_index(),
    )


def run_xgboost_condition(experiment, target, train, validation, test, trials, seed, cache):
    builder = feature_builder("descriptors", "xgboost", cache).fit(train.canonical_smiles.tolist())
    x_train = builder.transform(train.canonical_smiles.tolist())
    x_validation = builder.transform(validation.canonical_smiles.tolist())
    y_train = model_target(train, target)
    y_validation = model_target(validation, target)

    started = time.perf_counter()
    params, _, history = fit_static(experiment, x_train, y_train, x_validation, y_validation, trials, seed)

    # Refit preprocessing + model on train+validation, then predict the locked test fold once.
    all_train = pd.concat([train, validation], ignore_index=True)
    full_builder = feature_builder("descriptors", "xgboost", cache).fit(all_train.canonical_smiles.tolist())
    x_all = full_builder.transform(all_train.canonical_smiles.tolist())
    x_test = full_builder.transform(test.canonical_smiles.tolist())
    base, _ = static_estimator(experiment.model, seed)
    final = base.set_params(**params).fit(x_all, model_target(all_train, target))
    prediction = final.predict(x_test)
    elapsed = time.perf_counter() - started
    return prediction, params, float(history.validation_rmse.min()), None, elapsed, final


def run_svm_condition(experiment, target, train, validation, test, trials, seed, embeddings):
    x_train = embeddings.loc[train.canonical_smiles].to_numpy()
    x_validation = embeddings.loc[validation.canonical_smiles].to_numpy()
    x_train_s, x_validation_s = _scale(x_train, x_validation)
    y_train = model_target(train, target)
    y_validation = model_target(validation, target)

    started = time.perf_counter()
    params, _, history = fit_static(experiment, x_train_s, y_train, x_validation_s, y_validation, trials, seed)

    all_train = pd.concat([train, validation], ignore_index=True)
    x_all = embeddings.loc[all_train.canonical_smiles].to_numpy()
    x_test = embeddings.loc[test.canonical_smiles].to_numpy()
    x_all_s, x_test_s = _scale(x_all, x_test)
    base, _ = static_estimator(experiment.model, seed)
    final = base.set_params(**params).fit(x_all_s, model_target(all_train, target))
    prediction = final.predict(x_test_s)
    elapsed = time.perf_counter() - started
    return prediction, params, float(history.validation_rmse.min()), None, elapsed, final


def run_mlp_condition(experiment, target, train, validation, test, trials, seed, embeddings):
    import torch

    from .torch_models import fit_regressor, predict

    x_train = embeddings.loc[train.canonical_smiles].to_numpy()
    x_validation = embeddings.loc[validation.canonical_smiles].to_numpy()
    x_train_s, x_validation_s = _scale(x_train, x_validation)
    y_train = model_target(train, target).astype(np.float32)
    y_validation = model_target(validation, target).astype(np.float32)

    started = time.perf_counter()
    params, _, history = fit_torch(
        experiment, None, x_train_s, y_train, x_validation_s, y_validation, trials, seed
    )
    selected_epoch = int(history.loc[history.validation_rmse.idxmin(), "best_epoch"])

    all_train = pd.concat([train, validation], ignore_index=True)
    x_all = embeddings.loc[all_train.canonical_smiles].to_numpy()
    x_test = embeddings.loc[test.canonical_smiles].to_numpy()
    x_all_s, x_test_s = _scale(x_all, x_test)
    y_all = model_target(all_train, target).astype(np.float32)
    final = torch_model(experiment, x_all_s, None, params, seed=seed)
    # Refit the selected architecture for the selected number of epochs on all non-test data.
    result = fit_regressor(
        final,
        x_all_s,
        y_all,
        x_all_s,
        y_all,
        learning_rate=float(params["learning_rate"]),
        batch_size=int(params["batch_size"]),
        optimizer_name=str(params["optimizer"]),
        seed=seed,
        epochs=max(1, selected_epoch),
        patience=max(1, selected_epoch),
    )
    prediction = predict(result.model, x_test_s.astype(np.float32))
    elapsed = time.perf_counter() - started
    return prediction, params, float(history.validation_rmse.min()), selected_epoch, elapsed, result.model


def run_condition(model_name, experiment, target, train, validation, test, trials, seed, descriptor_cache, embeddings):
    if model_name == "xgboost_descriptors":
        return run_xgboost_condition(experiment, target, train, validation, test, trials, seed, descriptor_cache)
    if model_name == "chemberta_embeddings":
        return run_mlp_condition(experiment, target, train, validation, test, trials, seed, embeddings)
    if model_name == "svm_embeddings":
        return run_svm_condition(experiment, target, train, validation, test, trials, seed, embeddings)
    raise ValueError(model_name)


# ---------------------------------------------------------------------------
# Plots & data-efficiency analysis
# ---------------------------------------------------------------------------
def make_plots(summary: pd.DataFrame, targets: list[str], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(summary.model.unique())
    colours = {model: colour for model, colour in zip(models, plt.cm.tab10.colors)}

    # 1. RMSE vs number of training molecules, one panel per target.
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 5), squeeze=False)
    for ax, target in zip(axes[0], targets):
        block = summary[summary.target == target]
        for model in models:
            line = block[block.model == model].sort_values("mean_train_n")
            if line.empty:
                continue
            ax.plot(line.mean_train_n, line.mean_rmse, marker="o", label=model, color=colours[model])
            ax.fill_between(
                line.mean_train_n,
                line.mean_rmse - line.std_rmse.fillna(0),
                line.mean_rmse + line.std_rmse.fillna(0),
                alpha=0.18,
                color=colours[model],
            )
        ax.set_title(target)
        ax.set_xlabel("number of training molecules")
        ax.set_ylabel("RMSE (model scale)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curve_rmse_by_target.png", dpi=150)
    plt.close(fig)

    # 2. RMSE relative to full-data XGBoost per target.
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 5), squeeze=False)
    for ax, target in zip(axes[0], targets):
        block = summary[summary.target == target]
        baseline = _full_xgboost_rmse(block)
        if baseline is None or not np.isfinite(baseline) or baseline == 0:
            ax.set_title(f"{target} (no XGBoost baseline)")
            continue
        for model in models:
            line = block[block.model == model].sort_values("mean_train_n")
            if line.empty:
                continue
            ax.plot(line.mean_train_n, line.mean_rmse / baseline, marker="o", label=model, color=colours[model])
        ax.axhline(1.0, linestyle="--", color="grey", linewidth=1)
        ax.set_title(target)
        ax.set_xlabel("number of training molecules")
        ax.set_ylabel("RMSE / full-data XGBoost RMSE")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curve_relative_to_full_xgboost.png", dpi=150)
    plt.close(fig)


def _full_xgboost_rmse(target_block: pd.DataFrame) -> float | None:
    xgb = target_block[target_block.model == "xgboost_descriptors"]
    if xgb.empty:
        return None
    return float(xgb.loc[xgb.subset_fraction.idxmax(), "mean_rmse"])


def data_efficiency_summary(summary: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in targets:
        block = summary[summary.target == target]
        baseline = _full_xgboost_rmse(block)
        for model in sorted(block.model.unique()):
            line = block[block.model == model].sort_values("subset_fraction")
            within = {}
            for tolerance in (0.05, 0.10):
                threshold = baseline * (1 + tolerance) if baseline is not None else None
                fraction = None
                train_n = None
                if threshold is not None:
                    ok = line[line.mean_rmse <= threshold]
                    if not ok.empty:
                        first = ok.iloc[0]
                        fraction = float(first.subset_fraction)
                        train_n = float(first.mean_train_n)
                within[tolerance] = (fraction, train_n)
            rows.append(
                {
                    "model": model,
                    "target": target,
                    "full_data_xgboost_rmse": baseline,
                    "smallest_fraction_within_5pct": within[0.05][0],
                    "train_n_within_5pct": within[0.05][1],
                    "smallest_fraction_within_10pct": within[0.10][0],
                    "train_n_within_10pct": within[0.10][1],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _search_spaces(models: list[str], trials: int) -> dict[str, object]:
    spaces: dict[str, object] = {}
    if "xgboost_descriptors" in models:
        _, space = static_estimator("xgboost", 0)
        spaces["xgboost_descriptors"] = {k: (v if isinstance(v, list) else str(v)) for k, v in space.items()}
    if "svm_embeddings" in models:
        _, space = static_estimator("svm", 0)
        spaces["svm_embeddings"] = space
    if "chemberta_embeddings" in models:
        spaces["chemberta_embeddings"] = {
            "note": "Frozen ChemBERTa mean-pooled embedding (384-d) + NumericMLP head.",
            "learning_rate": [0.001],
            "batch_size": [8, 16, 32, 64],
            "optimizer": ["adam", "rmsprop"],
            "hidden": [16, 32, 64, 128],
            "layers": [1, 2, 3, 4, 5],
        }
    return spaces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--assignments", required=True, help="Path to shared_fold_assignments.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--targets", nargs="+", default=["viscosity_40c", "density_40c", "thermal_conductivity_40c"])
    parser.add_argument("--models", nargs="+", default=["xgboost_descriptors", "chemberta_embeddings"], choices=list(LEARNING_CURVE_MODELS))
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.50, 1.00])
    parser.add_argument("--subset-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--descriptor-cache", default=None, help="Directory/pickle from prepare_descriptor_cache")
    parser.add_argument("--chemberta-cache", default=None, help="Pickle of frozen ChemBERTa embeddings (created if absent)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    output = ensure_dir(args.output)
    assignments = pd.read_csv(args.assignments)
    data = normalize_training_data(pd.read_csv(args.data), assignments)
    descriptor_cache = load_descriptor_cache(args.descriptor_cache)

    needs_embeddings = any(model in {"chemberta_embeddings", "svm_embeddings"} for model in args.models)
    embeddings = None
    if needs_embeddings:
        cache_path = Path(args.chemberta_cache) if args.chemberta_cache else output / "chemberta_embedding_cache.pkl"
        embeddings = load_or_build_chemberta_cache(cache_path, data.canonical_smiles.tolist())

    # 1. Subset assignments -- generated once, reused by every model.
    subset_assignments = build_subset_assignments(
        data, assignments, args.targets, args.fractions, args.subset_seeds, args.seed
    )
    write_frame(subset_assignments, output / "subset_assignments.csv")

    # 2. Run manifest.
    write_json(
        {
            "timestamp": pd.Timestamp.utcnow().isoformat(),
            "git_commit": hardware_manifest().get("git_revision"),
            "dataset_path": str(args.data),
            "dataset_sha256": _file_hash(args.data),
            "fold_assignment_path": str(args.assignments),
            "fold_assignment_sha256": _file_hash(args.assignments),
            "targets": args.targets,
            "subset_fractions": args.fractions,
            "subset_seeds": args.subset_seeds,
            "models": [asdict(LEARNING_CURVE_MODELS[m]) for m in args.models],
            "hyperparameter_search_spaces": _search_spaces(args.models, args.trials),
            "random_search_trials": args.trials,
            "validation_fraction_of_subset": 0.15,
            "chemberta_checkpoint": CHEMBERTA_MODEL_ID,
            "chemberta_frozen": True,
            "hardware": hardware_manifest(),
            "notes": (
                "Outer test folds are locked and never used for subset selection, validation, "
                "tuning, or feature/preprocessing fitting. XGBoost and ChemBERTa use the identical "
                "molecule subsets recorded in subset_assignments.csv. ChemBERTa is frozen: only the "
                "MLP head is trained on cached mean-pooled embeddings. Viscosity targets are modelled "
                "on the natural-log scale (model_target); original-scale columns invert with exp()."
            ),
        },
        output / "run_manifest.json",
    )

    ensure_dir(output / "models")
    prediction_rows: list[pd.DataFrame] = []
    selected_rows: list[dict[str, object]] = []
    grouped = subset_assignments.groupby(["target", "outer_fold", "subset_fraction", "subset_seed"], sort=True)

    for model_name in args.models:
        experiment = LEARNING_CURVE_MODELS[model_name]
        for (target, fold, fraction, sseed), condition in grouped:
            train, validation, test = _condition_frames(data, condition)
            if len(train) == 0 or len(validation) == 0 or len(test) == 0:
                print(f"Skipping empty condition {model_name}/{target}/fold{fold}/frac{fraction}/seed{sseed}", flush=True)
                continue
            run_seed = _seed_from("fit", args.seed, model_name, target, fold, fraction, sseed) % (2**31)
            prediction, params, validation_rmse, selected_epoch, elapsed, fitted = run_condition(
                model_name, experiment, target, train, validation, test, args.trials, run_seed, descriptor_cache, embeddings
            )
            y_test = model_target(test, target)
            rows = test[["molecule_id", "canonical_smiles"]].copy()
            rows.insert(0, "subset_seed", sseed)
            rows.insert(0, "subset_fraction", fraction)
            rows.insert(0, "outer_fold", fold)
            rows.insert(0, "target", target)
            rows.insert(0, "model", model_name)
            rows["y_true_model_scale"] = y_test
            rows["y_pred_model_scale"] = prediction
            rows["y_true_original_scale"] = inverse_target(y_test, target)
            rows["y_pred_original_scale"] = inverse_target(np.asarray(prediction), target)
            prediction_rows.append(rows)
            selected_rows.append(
                {
                    "model": model_name,
                    "target": target,
                    "outer_fold": fold,
                    "subset_fraction": fraction,
                    "subset_seed": sseed,
                    "train_n": len(train),
                    "validation_n": len(validation),
                    "test_n": len(test),
                    "selected_parameters": json.dumps(params, default=str),
                    "validation_rmse": validation_rmse,
                    "selected_epoch": selected_epoch,
                    "training_time_seconds": elapsed,
                }
            )
            print(
                f"done {model_name} {target} fold{fold} frac{fraction} seed{sseed} "
                f"train_n={len(train)} val_rmse={validation_rmse:.4f} {elapsed:.1f}s",
                flush=True,
            )

    predictions = pd.concat(prediction_rows, ignore_index=True)
    write_frame(predictions, output / "predictions.csv")
    write_frame(pd.DataFrame(selected_rows), output / "selected_parameters.csv")

    # 5. Per-condition metrics.
    keys = ["model", "target", "outer_fold", "subset_fraction", "subset_seed"]
    metric_rows = []
    selected_lookup = pd.DataFrame(selected_rows).set_index(keys)
    for key, group in predictions.groupby(keys):
        counts = selected_lookup.loc[key]
        metric_rows.append(
            {
                **dict(zip(keys, key)),
                "train_n": int(counts.train_n),
                "validation_n": int(counts.validation_n),
                "test_n": int(counts.test_n),
                "rmse": mean_squared_error(group.y_true_model_scale, group.y_pred_model_scale) ** 0.5,
                "mae": mean_absolute_error(group.y_true_model_scale, group.y_pred_model_scale),
                "r2": r2_score(group.y_true_model_scale, group.y_pred_model_scale),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    write_frame(metrics, output / "metrics.csv")

    # 6. Aggregate summary by model/target/subset_fraction.
    summary = (
        metrics.groupby(["model", "target", "subset_fraction"])
        .agg(
            mean_train_n=("train_n", "mean"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            n_runs=("rmse", "size"),
        )
        .reset_index()
    )
    write_frame(summary, output / "summary.csv")

    # Plots + data-efficiency analysis.
    make_plots(summary, args.targets, output)
    write_frame(data_efficiency_summary(summary, args.targets), output / "data_efficiency_summary.csv")
    print(f"Learning-curve bundle written to {output}", flush=True)


if __name__ == "__main__":
    main()
