"""Frozen ChemBERTa embeddings and the MLP head trained on top of them.

`load_or_build_chemberta_cache` computes (and caches) the mean-pooled ChemBERTa vector
for every molecule; `run_mlp_condition` trains the MLP head on those fixed vectors for
one target and one fold. Together they are the frozen-embedding ChemBERTa model, which
is distinct from the end-to-end fine-tuning in train_chemberta.py.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .constants import RANDOM_SEED
from .experiments import Experiment
from .train_tabular import fit_torch, model_target, torch_model

MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"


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


def _scale(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    scaler = StandardScaler().fit(train)
    return tuple(scaler.transform(part) for part in (train, *others))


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
