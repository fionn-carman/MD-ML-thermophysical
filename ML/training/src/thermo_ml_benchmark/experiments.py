"""The 26 model/representation pairs benchmarked in the revised manuscript (Table S5).

The identifiers deliberately match the manuscript rather than forming a convenient Cartesian
product.  They are the experiment contract for the rebuttal rerun: the 25 pairs of the
original submission plus XGBoost on frozen ChemBERTa embeddings, added in revision.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    identifier: str
    display_name: str
    model: str
    representation: str
    framework: str


PAPER_EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("xgboost_descriptors", "XGBoost + Descriptors", "xgboost", "descriptors", "xgboost"),
    Experiment("random_forest_descriptors", "Random Forest + Descriptors", "random_forest", "descriptors", "sklearn"),
    Experiment("xgboost_fingerprints", "XGBoost + Fingerprints", "xgboost", "fingerprints", "xgboost"),
    Experiment("transformer_embeddings", "Transformer + Embeddings", "transformer", "embeddings", "pytorch"),
    Experiment("xgboost_embeddings", "XGBoost + Embeddings", "xgboost", "embeddings", "xgboost"),
    Experiment("cnn_smiles", "CNN + SMILES", "cnn", "smiles", "pytorch"),
    Experiment("transformer_smiles", "Transformer + SMILES", "transformer", "smiles", "pytorch"),
    Experiment("mlp_embeddings", "MLP + Embeddings", "mlp", "embeddings", "pytorch"),
    Experiment("random_forest_fingerprints", "Random Forest + Fingerprints", "random_forest", "fingerprints", "sklearn"),
    Experiment("cnn_selfies", "CNN + SELFIES", "cnn", "selfies", "pytorch"),
    Experiment("knn_embeddings", "KNN + Embeddings", "knn", "embeddings", "sklearn"),
    Experiment("random_forest_embeddings", "Random Forest + Embeddings", "random_forest", "embeddings", "sklearn"),
    Experiment("mlp_smiles", "MLP + SMILES", "mlp", "smiles", "pytorch"),
    Experiment("transformer_selfies", "Transformer + SELFIES", "transformer", "selfies", "pytorch"),
    Experiment("knn_descriptors", "KNN + Descriptors", "knn", "descriptors", "sklearn"),
    Experiment("mlp_selfies", "MLP + SELFIES", "mlp", "selfies", "pytorch"),
    Experiment("svm_embeddings", "SVM + Embeddings", "svm", "embeddings", "sklearn"),
    Experiment("mlp_fingerprints", "MLP + Fingerprints", "mlp", "fingerprints", "pytorch"),
    Experiment("chemberta_embeddings", "ChemBERTa + Embeddings", "chemberta", "embeddings", "pytorch_transformers"),
    Experiment("gat_3d_graph", "GAT + 3D Graph", "gat", "graph_3d", "pyg"),
    Experiment("chemberta_smiles", "ChemBERTa + SMILES", "chemberta", "smiles", "pytorch_transformers"),
    Experiment("mpnn_3d_graph", "MPNN + 3D Graph", "mpnn", "graph_3d", "pyg"),
    Experiment("svm_fingerprints", "SVM + Fingerprints", "svm", "fingerprints", "sklearn"),
    Experiment("knn_fingerprints", "KNN + Fingerprints", "knn", "fingerprints", "sklearn"),
    Experiment("svm_descriptors", "SVM + Molecular Descriptors", "svm", "descriptors", "sklearn"),
    Experiment("xgboost_chemberta_embeddings", "XGBoost + ChemBERTa Embeddings", "xgboost", "chemberta_embeddings", "xgboost"),
)


def paper_26() -> list[Experiment]:
    return list(PAPER_EXPERIMENTS)


def find_experiments(identifiers: list[str] | None = None) -> list[Experiment]:
    requested = set(identifiers or [])
    known = {experiment.identifier: experiment for experiment in PAPER_EXPERIMENTS}
    unknown = requested - set(known)
    if unknown:
        raise ValueError(f"Unknown experiment identifiers: {sorted(unknown)}")
    return [experiment for experiment in PAPER_EXPERIMENTS if not requested or experiment.identifier in requested]
