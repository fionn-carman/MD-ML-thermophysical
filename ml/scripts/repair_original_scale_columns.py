"""Recompute original-scale viscosity columns in predictions.csv files.

Artifacts written before the 10**x -> exp(x) inverse-transform fix carry incorrect
y_*_original_scale columns for viscosity targets. Both are deterministic functions of the
(correct) model-scale columns, so this repairs them in place.

Usage: python ml/scripts/repair_original_scale_columns.py results/table_s5_dynamic
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for path in Path(sys.argv[1]).rglob("predictions.csv"):
    frame = pd.read_csv(path)
    if "y_true_model_scale" not in frame.columns:
        continue
    visc = frame["target"].str.startswith("viscosity") if "target" in frame.columns else True
    changed = False
    for model_col, orig_col in [("y_true_model_scale", "y_true_original_scale"),
                                ("y_pred_model_scale", "y_pred_original_scale")]:
        if orig_col in frame.columns:
            correct = np.where(visc, np.exp(frame[model_col]), frame[model_col])
            if not np.allclose(frame[orig_col], correct, rtol=1e-4, equal_nan=True):
                frame[orig_col] = correct
                changed = True
    if changed:
        frame.to_csv(path, index=False)
        print("repaired", path)
    else:
        print("already correct", path)
