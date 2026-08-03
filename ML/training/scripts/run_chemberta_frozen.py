"""Frozen-embedding ChemBERTa: the mean-pooled 77M ChemBERTa vector of each molecule
is held fixed and only an MLP head is trained, which is the ChemBERTa configuration the
paper reports among the strongest models. This is deliberately separate from
run_chemberta.py, which fine-tunes the whole encoder end to end.

Usage: python ML/training/scripts/run_chemberta_frozen.py --targets viscosity_40c ...
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from thermo_ml_benchmark.constants import RANDOM_SEED, VISCOSITY_TARGETS
from thermo_ml_benchmark.experiments import find_experiments
from thermo_ml_benchmark.run_learning_curves import load_or_build_chemberta_cache, run_mlp_condition
from thermo_ml_benchmark.run_paper_benchmark import read_fold_assignments, normalize_training_data, model_target, split_frames

P = Path(__file__).resolve().parents[2]   # repository ML/ directory

parser = argparse.ArgumentParser()
parser.add_argument("--targets", nargs="+", default=["viscosity_40c", "viscosity_100c"])
parser.add_argument("--trials", type=int, default=25)
args = parser.parse_args()

OUT = Path(os.environ.get("OUTPUT", P / "results/raw")) / "chemberta_embeddings"
OUT.mkdir(parents=True, exist_ok=True)

assignments = read_fold_assignments(os.environ.get("DATA", P / "data/dataset.csv"))
data = normalize_training_data(pd.read_csv(os.environ.get("DATA", P / "data/dataset.csv")), assignments)
embeddings = load_or_build_chemberta_cache(
    Path(os.environ.get("CHEMBERTA_CACHE", P / "training/chemberta_embedding_cache.pkl")), data.canonical_smiles.tolist()
)
experiment = find_experiments(["chemberta_embeddings"])[0]

predictions, metrics, selections = [], [], []
for target in args.targets:
    for fold in range(5):
        train, validation, test = split_frames(data, assignments, fold, target)
        prediction, params, validation_rmse, selected_epoch, _, _ = run_mlp_condition(
            experiment, target, train, validation, test, args.trials, RANDOM_SEED + fold, embeddings
        )
        y_test = model_target(test, target)
        rows = test[["molecule_id", "canonical_smiles"]].copy()
        rows["experiment"], rows["target"], rows["outer_fold"] = experiment.identifier, target, fold
        rows["y_true_model_scale"], rows["y_pred_model_scale"] = y_test, prediction
        is_visc = target in VISCOSITY_TARGETS
        rows["y_true_original_scale"] = np.exp(y_test) if is_visc else y_test
        rows["y_pred_original_scale"] = np.exp(prediction) if is_visc else prediction
        predictions.append(rows)
        metrics.append(dict(
            experiment=experiment.identifier, target=target, outer_fold=fold,
            rmse=mean_squared_error(y_test, prediction) ** 0.5,
            mae=mean_absolute_error(y_test, prediction),
            r2=r2_score(y_test, prediction), n=len(test),
        ))
        selections.append(dict(target=target, outer_fold=fold, selected_parameters=json.dumps(params),
                               selected_epoch=selected_epoch, validation_rmse=validation_rmse))
        print(f"{target} fold {fold}: rmse={metrics[-1]['rmse']:.4f}", flush=True)

pd.concat(predictions, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
frame = pd.DataFrame(metrics)
frame.to_csv(OUT / "metrics.csv", index=False)
pd.DataFrame(selections).to_csv(OUT / "selected_parameters.csv", index=False)
frame.groupby("target")[["rmse", "mae", "r2"]].agg(["mean", "std"]).to_csv(OUT / "metrics_fold_summary.csv")
(OUT / "run_manifest.json").write_text(json.dumps({
    "experiment": experiment.__dict__,
    "protocol": "frozen ChemBERTa-77M-MTR mean-pooled embeddings + MLP head",
    "implementation": "thermo_ml_benchmark.run_learning_curves.run_mlp_condition",
    "encoder_weights_frozen": True,
    "data": "ML/data/dataset.csv",
}, indent=2))
print("ALL DONE")
print(frame.groupby("target").rmse.mean().round(4).to_string())
