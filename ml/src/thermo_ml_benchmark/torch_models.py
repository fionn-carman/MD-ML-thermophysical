from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU(), "leaky_relu": nn.LeakyReLU(), "gelu": nn.GELU()}[name]


class NumericMLP(nn.Module):
    def __init__(self, inputs: int, hidden: int, layers: int, kind: str = "mlp"):
        super().__init__()
        blocks: list[nn.Module] = []
        previous = inputs
        for _ in range(layers):
            blocks += [nn.Linear(previous, hidden), nn.ReLU()]
            previous = hidden
        self.network = nn.Sequential(*blocks, nn.Linear(previous, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class NumericTransformer(nn.Module):
    """Each input feature is treated as a token: the scalar is projected to ``hidden`` and a
    learned per-feature position embedding is added so every feature carries a distinct identity.

    Without the position embedding the shared ``Linear(1, hidden)`` projection maps every feature
    through the same weights, and the subsequent encoder + mean-pool is permutation-invariant, so
    the model could not tell one PCA embedding dimension from another (a bag of values).  Adding
    the feature-position embedding is the numeric analogue of the positional-encoding fix applied
    to the SMILES/SELFIES sequence transformer.
    """

    def __init__(self, features: int, hidden: int, blocks: int, heads: int):
        super().__init__()
        self.project = nn.Linear(1, hidden)
        self.position = nn.Embedding(features, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads, dim_feedforward=hidden * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=blocks)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.project(x.unsqueeze(-1)) + self.position.weight
        encoded = self.encoder(tokens)
        return self.head(encoded.mean(dim=1)).squeeze(-1)


class SequenceMLP(nn.Module):
    def __init__(self, vocabulary: int, length: int, hidden: int, layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 16, padding_idx=0)
        blocks: list[nn.Module] = []
        previous = length * 16
        for _ in range(layers):
            blocks += [nn.Linear(previous, hidden), nn.ReLU()]
            previous = hidden
        self.head = nn.Sequential(*blocks, nn.Linear(previous, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedding(x).flatten(1)).squeeze(-1)


class SequenceCNN(nn.Module):
    def __init__(self, vocabulary: int, filters: int, layers: int, kernel: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 64, padding_idx=0)
        blocks: list[nn.Module] = []
        channels = 64
        for _ in range(layers):
            blocks += [nn.Conv1d(channels, filters, kernel, padding=kernel // 2), nn.ReLU()]
            channels = filters
        self.convolutions = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(filters, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x).transpose(1, 2)
        features = self.convolutions(embedded).amax(dim=2)
        return self.head(features).squeeze(-1)


class SequenceTransformer(nn.Module):
    """Order-aware SMILES/SELFIES transformer: token embedding plus a learned positional embedding,
    a standard encoder, then a padding-masked mean pool.

    The learned positional embedding is what makes this work: without it the masked mean pool is
    permutation-invariant and the model becomes a bag of characters, which collapses viscosity
    performance in particular.  Adding it recovers (and slightly beats) the reported Table S5 numbers.
    """

    def __init__(self, vocabulary: int, length: int, hidden: int, blocks: int, heads: int):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, hidden, padding_idx=0)
        self.position = nn.Embedding(length, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads, dim_feedforward=hidden * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=blocks)
        self.head = nn.Sequential(nn.Linear(hidden, max(16, hidden // 2)), nn.ReLU(), nn.Linear(max(16, hidden // 2), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = x == 0
        positions = torch.arange(x.shape[1], device=x.device)
        embedded = self.embedding(x) + self.position(positions)
        encoded = self.encoder(embedded, src_key_padding_mask=padding)
        weights = (~padding).unsqueeze(-1)
        pooled = (encoded * weights).sum(1) / weights.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def initialise_like_keras(model: nn.Module) -> None:
    """Use Keras Dense/Embedding defaults, rather than PyTorch defaults.

    The submitted MLPs were TensorFlow/Keras models.  Keras uses Glorot
    uniform initialisation for Dense and Embedding layers; making that choice
    explicit also makes model construction reproducible once its seed is set.
    """
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Embedding):
            nn.init.xavier_uniform_(layer.weight)
            if layer.padding_idx is not None:
                with torch.no_grad():
                    layer.weight[layer.padding_idx].zero_()


class NumericalTrainingError(RuntimeError):
    """Raised when a neural-network trial ceases to have finite values."""


@dataclass
class TorchFitResult:
    model: nn.Module
    validation_rmse: float
    best_epoch: int


def fit_regressor(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray, *, learning_rate: float, batch_size: int, optimizer_name: str, epochs: int = 100, patience: int = 12, seed: int = 0, device: str | None = None) -> TorchFitResult:
    runtime = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(runtime)
    input_type = torch.float32 if np.issubdtype(x_train.dtype, np.floating) else None
    train_data = TensorDataset(torch.as_tensor(x_train, dtype=input_type), torch.as_tensor(y_train, dtype=torch.float32))
    loader = DataLoader(train_data, batch_size=min(batch_size, len(train_data)), shuffle=True, generator=torch.Generator().manual_seed(seed))
    # Align the optimiser defaults with tf.keras used by the submitted MLPs.
    # PyTorch RMSprop otherwise uses alpha=0.99 and eps=1e-8, whereas Keras
    # uses rho=0.9 and epsilon=1e-7.
    optimise = (
        torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-7)
        if optimizer_name == "adam"
        else torch.optim.RMSprop(model.parameters(), lr=learning_rate, alpha=0.9, eps=1e-7)
    )
    loss_fn = nn.MSELoss()
    best, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    validation_x = torch.as_tensor(x_validation, dtype=input_type).to(runtime)
    validation_y = torch.as_tensor(y_validation, dtype=torch.float32).to(runtime)
    for epoch in range(1, epochs + 1):
        model.train()
        for x_batch, y_batch in loader:
            optimise.zero_grad()
            loss = loss_fn(model(x_batch.to(runtime)), y_batch.to(runtime))
            if not torch.isfinite(loss):
                raise NumericalTrainingError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(gradient_norm):
                raise NumericalTrainingError(f"non-finite gradient at epoch {epoch}")
            optimise.step()
        model.eval()
        with torch.no_grad():
            prediction = model(validation_x)
            if not torch.isfinite(prediction).all():
                raise NumericalTrainingError(f"non-finite validation prediction at epoch {epoch}")
            value = torch.sqrt(loss_fn(prediction, validation_y)).item()
        if not np.isfinite(value):
            raise NumericalTrainingError(f"non-finite validation RMSE at epoch {epoch}")
        if value < best_loss:
            best, best_loss, best_epoch, stale = copy.deepcopy(model.state_dict()), value, epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best is None:
        raise NumericalTrainingError("no finite validation epoch")
    model.load_state_dict(best)
    return TorchFitResult(model.cpu(), best_loss, best_epoch)


def predict(model: nn.Module, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            input_type = torch.float32 if np.issubdtype(x.dtype, np.floating) else None
            values = model(torch.as_tensor(x[start : start + batch_size], dtype=input_type))
            if not torch.isfinite(values).all():
                raise NumericalTrainingError("non-finite prediction")
            output.append(values.numpy())
    return np.concatenate(output)
