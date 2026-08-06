"""Fine-tune the locally cached ChemBERTa-77M-MTR checkpoint for its two Table S5 entries."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModel, AutoTokenizer

from .constants import RANDOM_SEED, TARGET_COLUMNS, VISCOSITY_TARGETS
from .experiments import find_experiments
from .outputs import ensure_dir, hardware_manifest, write_frame, write_json
from .train_tabular import read_fold_assignments, model_target, normalize_training_data, split_frames


MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.unsqueeze(-1)
        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def encode(tokenizer, smiles: list[str]):
    output = tokenizer(smiles, padding=True, truncation=True, max_length=256, return_tensors="pt")
    return output["input_ids"], output["attention_mask"]


def fit(train_smiles, train_y, validation_smiles, validation_y, learning_rate, batch_size, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    ids, mask = encode(tokenizer, train_smiles)
    validation_ids, validation_mask = encode(tokenizer, validation_smiles)
    model = Regressor().to(device)
    loader = DataLoader(TensorDataset(ids, mask, torch.tensor(train_y, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    best, best_loss, stale = None, float("inf"), 0
    for _ in range(30):
        model.train()
        for x, attention, y in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(x.to(device), attention.to(device)), y.to(device))
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            prediction = model(validation_ids.to(device), validation_mask.to(device))
            score = torch.sqrt(loss_fn(prediction, torch.tensor(validation_y, dtype=torch.float32, device=device))).item()
        if score < best_loss:
            best, best_loss, stale = copy.deepcopy(model.state_dict()), score, 0
        else:
            stale += 1
            if stale >= 4:
                break
    model.load_state_dict(best)
    return model.cpu(), tokenizer, best_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune local ChemBERTa for an exact Table S5 entry.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment", required=True, choices=["chemberta_smiles", "chemberta_embeddings"])
    parser.add_argument("--target", required=True, choices=list(TARGET_COLUMNS))
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    experiment = find_experiments([args.experiment])[0]
    splits = read_fold_assignments(args.splits)
    data, output = normalize_training_data(pd.read_csv(args.data), splits), ensure_dir(args.output)
    rng = np.random.default_rng(args.seed)
    all_predictions, selections = [], []
    ensure_dir(output / "models")
    for fold in range(5):
        train, validation, test = split_frames(data, splits, fold, args.target)
        y_train, y_validation, y_test = (model_target(frame, args.target) for frame in (train, validation, test))
        history, selected, best_loss = [], None, float("inf")
        for trial in range(args.trials):
            parameters = {"learning_rate": float(10 ** rng.uniform(-6, -4)), "batch_size": int(rng.choice([8, 16, 32]))}
            model, tokenizer, score = fit(train.canonical_smiles.tolist(), y_train, validation.canonical_smiles.tolist(), y_validation, **parameters, seed=args.seed + fold + trial)
            history.append({"trial": trial, "params": json.dumps(parameters), "validation_rmse": score})
            if score < best_loss:
                selected, best_loss = parameters, score
        assert selected is not None
        # Select on validation only, then use all non-test labels for the final fine-tuning.
        all_train = pd.concat([train, validation], ignore_index=True)
        final, tokenizer, _ = fit(all_train.canonical_smiles.tolist(), model_target(all_train, args.target), all_train.canonical_smiles.tolist(), model_target(all_train, args.target), **selected, seed=args.seed + fold)
        torch.save(final.state_dict(), output / "models" / f"fold_{fold}.pt")
        ids, mask = encode(tokenizer, test.canonical_smiles.tolist())
        final.eval()
        with torch.no_grad():
            prediction = final(ids, mask).numpy()
        rows = test[["molecule_id", "canonical_smiles"]].copy()
        rows["experiment"], rows["target"], rows["outer_fold"] = experiment.identifier, args.target, fold
        rows["y_true_model_scale"], rows["y_pred_model_scale"] = y_test, prediction
        rows["y_true_original_scale"] = np.exp(y_test) if args.target in VISCOSITY_TARGETS else y_test
        rows["y_pred_original_scale"] = np.exp(prediction) if args.target in VISCOSITY_TARGETS else prediction
        all_predictions.append(rows)
        selections.append({"outer_fold": fold, "selected_parameters": json.dumps(selected), "validation_rmse": best_loss})
        write_frame(pd.DataFrame(history), output / "searches" / experiment.identifier / args.target / f"fold_{fold}.csv")
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame([{"outer_fold": fold, "rmse": mean_squared_error(group.y_true_model_scale, group.y_pred_model_scale) ** 0.5, "mae": mean_absolute_error(group.y_true_model_scale, group.y_pred_model_scale), "r2": r2_score(group.y_true_model_scale, group.y_pred_model_scale), "n": len(group)} for fold, group in predictions.groupby("outer_fold")])
    write_frame(predictions, output / "predictions.csv")
    write_frame(metrics, output / "metrics.csv")
    write_frame(pd.DataFrame(selections), output / "selected_parameters.csv")
    write_json({"experiment": experiment.__dict__, "checkpoint": MODEL_ID, "local_files_only": True, "all_encoder_weights_unfrozen": True, "note": "The original submission's ChemBERTa scripts were not retained, so this fine-tuning runner was reimplemented for the revision; it produced the chemberta_smiles results reported in the revised manuscript. The chemberta_embeddings results come from the frozen-embedding runner (scripts/run_chemberta_frozen.py), not from this script." , "hardware": hardware_manifest()}, output / "run_manifest.json")


if __name__ == "__main__":
    main()
