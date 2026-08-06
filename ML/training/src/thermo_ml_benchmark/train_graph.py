"""PyTorch/PyG/ChemBERTa entries from the exact Table S5 matrix.

Run one experiment per process.  This is intentional on macOS, where loading XGBoost and
PyTorch into the same interpreter can initialise incompatible OpenMP runtimes.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch_geometric.loader import DataLoader as GraphLoader

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .constants import RANDOM_SEED, TARGET_COLUMNS, VISCOSITY_TARGETS
from .experiments import find_experiments
from .graph_models import GATRegressor, MPNNRegressor, graph_from_smiles
from .outputs import ensure_dir, hardware_manifest, write_frame, write_json
from .features import feature_builder
from .train_tabular import read_fold_assignments, model_target, normalize_training_data, split_frames
from .torch_models import fit_regressor, predict


def graph_parameters(model: str, trials: int, seed: int) -> list[dict[str, object]]:
    # `heads` is consumed only by the GAT; the MPNN constructor ignores it, though the
    # sampled value still appears in the recorded selections.
    rng = np.random.default_rng(seed)
    return [{"hidden": int(rng.choice([16, 32, 64, 128])), "layers": int(rng.choice([1, 2, 3, 4, 5])), "heads": int(rng.choice([1, 2, 4])), "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3])), "learning_rate": float(10 ** rng.uniform(-4, -2)), "batch_size": int(rng.choice([8, 16, 32])), "optimizer": str(rng.choice(["adam", "rmsprop"]))} for _ in range(trials)]


def graph_model(kind: str, features: int, edge_features: int, params: dict[str, object]):
    if kind == "gat":
        return GATRegressor(features, int(params["hidden"]), int(params["layers"]), int(params["heads"]), float(params["dropout"]))
    return MPNNRegressor(features, edge_features, int(params["hidden"]), int(params["layers"]), float(params["dropout"]))


def graph_prediction(model: nn.Module, graphs, batch_size: int) -> np.ndarray:
    model.eval()
    values = []
    with torch.no_grad():
        for batch in GraphLoader(graphs, batch_size=batch_size):
            values.append(model(batch).numpy())
    return np.concatenate(values)


def train_graph(kind: str, train, validation, params: dict[str, object], seed: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = graph_model(kind, train[0].x.shape[1], train[0].edge_attr.shape[1], params).to(device)
    optimise = torch.optim.Adam(model.parameters(), lr=float(params["learning_rate"])) if params["optimizer"] == "adam" else torch.optim.RMSprop(model.parameters(), lr=float(params["learning_rate"]))
    loss_fn = nn.MSELoss()
    loader = GraphLoader(train, batch_size=int(params["batch_size"]), shuffle=True)
    best, best_loss, stale = None, float("inf"), 0
    for _ in range(100):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimise.zero_grad()
            loss = loss_fn(model(batch), batch.y)
            loss.backward()
            optimise.step()
        model.eval()
        values = []
        with torch.no_grad():
            for batch in GraphLoader(validation, batch_size=int(params["batch_size"])):
                batch = batch.to(device)
                values.extend((model(batch) - batch.y).square().cpu().tolist())
        score = float(np.sqrt(np.mean(values)))
        if score < best_loss:
            best, best_loss, stale = copy.deepcopy(model.state_dict()), score, 0
        else:
            stale += 1
            if stale >= 12:
                break
    model.load_state_dict(best)
    return model.cpu(), best_loss


class ChemBERTaRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        weight = attention_mask.unsqueeze(-1)
        pooled = (hidden * weight).sum(1) / weight.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an exact heavy Table S5 experiment in an isolated PyTorch process.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment", required=True, choices=["gat_3d_graph", "mpnn_3d_graph", "chemberta_smiles", "chemberta_embeddings"])
    parser.add_argument("--target", required=True, choices=list(TARGET_COLUMNS))
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    experiment = find_experiments([args.experiment])[0]
    if experiment.model == "chemberta":
        raise NotImplementedError("ChemBERTa execution is intentionally isolated in run_chemberta.py because its 77M fine-tuning loop needs GPU/job scheduling.")
    splits = read_fold_assignments(args.splits)
    data = normalize_training_data(pd.read_csv(args.data), splits)
    output = ensure_dir(args.output)
    all_predictions, selections = [], []
    ensure_dir(output / "models")
    for fold in range(5):
        train, validation, test = split_frames(data, splits, fold, args.target)
        y_train, y_validation, y_test = (model_target(frame, args.target) for frame in (train, validation, test))
        train_graphs = [graph_from_smiles(smiles, y, args.seed) for smiles, y in zip(train.canonical_smiles, y_train)]
        validation_graphs = [graph_from_smiles(smiles, y, args.seed) for smiles, y in zip(validation.canonical_smiles, y_validation)]
        test_graphs = [graph_from_smiles(smiles, y, args.seed) for smiles, y in zip(test.canonical_smiles, y_test)]
        history, choice, best_loss = [], None, float("inf")
        for trial, params in enumerate(graph_parameters(experiment.model, args.trials, args.seed + fold)):
            started = time.perf_counter()
            model, loss = train_graph(experiment.model, train_graphs, validation_graphs, params, args.seed + trial)
            history.append({"trial": trial, "params": json.dumps(params), "validation_rmse": loss, "elapsed_seconds": time.perf_counter() - started})
            if loss < best_loss:
                choice, best_loss = params, loss
        assert choice is not None
        # Use selected epoch/architecture, then refit on all non-test data with validation only for early stopping disabled.
        full_graphs = train_graphs + validation_graphs
        final, _ = train_graph(experiment.model, full_graphs, full_graphs, choice, args.seed + fold)
        torch.save(final.state_dict(), output / "models" / f"fold_{fold}.pt")
        prediction = graph_prediction(final, test_graphs, int(choice["batch_size"]))
        rows = test[["molecule_id", "canonical_smiles"]].copy()
        rows["experiment"], rows["target"], rows["outer_fold"] = experiment.identifier, args.target, fold
        rows["y_true_model_scale"], rows["y_pred_model_scale"] = y_test, prediction
        rows["y_true_original_scale"] = np.exp(y_test) if args.target in VISCOSITY_TARGETS else y_test
        rows["y_pred_original_scale"] = np.exp(prediction) if args.target in VISCOSITY_TARGETS else prediction
        all_predictions.append(rows)
        write_frame(pd.DataFrame(history), output / "searches" / experiment.identifier / args.target / f"fold_{fold}.csv")
        selections.append({"experiment": experiment.identifier, "target": args.target, "outer_fold": fold, "selected_parameters": json.dumps(choice), "validation_rmse": best_loss})
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame([{"experiment": experiment.identifier, "target": args.target, "outer_fold": fold, "rmse": mean_squared_error(group.y_true_model_scale, group.y_pred_model_scale) ** 0.5, "mae": mean_absolute_error(group.y_true_model_scale, group.y_pred_model_scale), "r2": r2_score(group.y_true_model_scale, group.y_pred_model_scale), "n": len(group)} for fold, group in predictions.groupby("outer_fold")])
    write_frame(predictions, output / "predictions.csv")
    write_frame(metrics, output / "metrics.csv")
    write_frame(pd.DataFrame(selections), output / "selected_parameters.csv")
    write_json({"experiment": experiment.__dict__, "target": args.target, "trials": args.trials, "hardware": hardware_manifest(), "graph_specification": "ETKDGv3 + MMFF graph features according to SI Table S2"}, output / "run_manifest.json")


if __name__ == "__main__":
    main()
