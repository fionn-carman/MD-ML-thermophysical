#!/usr/bin/env python3
"""Build ML/results/selected_hyperparameters.csv: the hyperparameters selected on
the inner validation split for every model-representation combination, target, and
outer fold of the released benchmark.

Sources mirror the released out-of-fold predictions: viscosity targets come from the
dynamic-viscosity retraining artefacts, density and thermal conductivity from the
original benchmark artefacts (transformers and the MPNN from their own artefact
trees).

Run from the repository root:  python ML/training/scripts/build_selected_hyperparameters.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DELIVERABLES = Path.home() / "Desktop/MD ML Paper Rebuttal/deliverables"
MPNN_FINAL = Path.home() / "Desktop/HIGH_THROUGHPUT_STUDIES/thermo_ml_mpnn_final"

TARGETS = ("density_40c", "density_100c", "viscosity_40c", "viscosity_100c",
           "thermal_conductivity_40c", "thermal_conductivity_100c")
VISCOSITY = ("viscosity_40c", "viscosity_100c")
TRANSFORMERS = ("transformer_embeddings", "transformer_selfies", "transformer_smiles")

MODELS = sorted(p.name for p in (DELIVERABLES / "table_s5_dynamic_artifacts").iterdir() if p.is_dir())


def source_dir(model: str, target: str) -> Path:
    if target in VISCOSITY:
        return DELIVERABLES / "table_s5_dynamic_artifacts" / model
    if model in TRANSFORMERS:
        return DELIVERABLES / "transformer_artifacts" / model
    if model == "mpnn_3d_graph":
        return MPNN_FINAL / "mpnn_3d_graph"
    return DELIVERABLES / "table_s5_artifacts" / model


def read_selected(model: str, target: str) -> pd.DataFrame:
    base = source_dir(model, target)
    for candidate in (base / "selected_parameters" / f"{model}__{target}.csv",
                      base / target / "selected_parameters.csv",
                      base / "selected_parameters.csv"):
        if candidate.exists():
            frame = pd.read_csv(candidate)
            if "target" in frame:
                frame = frame.loc[frame.target == target].drop(columns="target")
            if len(frame):
                break
    else:
        raise FileNotFoundError(f"no selected-parameters file for {model} / {target} under {base}")
    keep = [c for c in ("outer_fold", "selected_parameters", "validation_rmse") if c in frame]
    frame = frame[keep].copy()
    frame.insert(0, "target", target)
    frame.insert(0, "model_representation", model)
    return frame


def main() -> None:
    frames = [read_selected(model, target) for model in MODELS for target in TARGETS]
    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["model_representation", "target", "outer_fold"]).reset_index(drop=True)
    expected = len(MODELS) * len(TARGETS) * 5
    if len(combined) != expected:
        raise RuntimeError(f"expected {expected} rows (models x targets x folds), got {len(combined)}")
    output = ROOT / "ML/results/selected_hyperparameters.csv"
    combined.to_csv(output, index=False)
    print(f"{output.relative_to(ROOT)}: {len(combined)} rows "
          f"({len(MODELS)} models x {len(TARGETS)} targets x 5 folds)")


if __name__ == "__main__":
    main()
