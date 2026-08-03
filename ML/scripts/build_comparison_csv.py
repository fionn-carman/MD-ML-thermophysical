"""Build paper vs. reproduction RMSE comparison CSV.
HPC results fetched directly; paper values from Table S5 of Supporting_Information.pdf.
"""
import csv
from pathlib import Path

PAPER_NAMES = {
    "xgboost_descriptors":        "XGBoost + Descriptors",
    "random_forest_descriptors":  "Random Forest + Descriptors",
    "xgboost_fingerprints":       "XGBoost + Fingerprints",
    "transformer_embeddings":     "Transformer + Embeddings",
    "xgboost_embeddings":         "XGBoost + Embedding",
    "cnn_smiles":                 "CNN + SMILES",
    "transformer_smiles":         "Transformer + SMILES",
    "mlp_embeddings":             "MLP + Embeddings",
    "random_forest_fingerprints": "Random Forest + Fingerprints",
    "cnn_selfies":                "CNN + SELFIES",
    "knn_embeddings":             "KNN + Embedding",
    "random_forest_embeddings":   "Random Forest + Embedding",
    "mlp_smiles":                 "MLP + SMILES",
    "transformer_selfies":        "Transformer + SELFIES",
    "knn_descriptors":            "KNN + Descriptors",
    "mlp_selfies":                "MLP + SELFIES",
    "svm_embeddings":             "SVM + Embedding",
    "mlp_fingerprints":           "MLP + Fingerprints",
    "chemberta_embeddings":       "ChemBerta + Embedding",
    "gat_graph":                  "GAT + 3D Graph",
    "chemberta_smiles":           "ChemBerta + SMILES",
    "mpnn_graph":                 "MPNN + 3D Graph",
    "svm_fingerprints":           "SVM + Fingerprints",
    "knn_fingerprints":           "KNN + Fingerprints",
    "svm_descriptors":            "SVM + Molecular Descriptors",
}

# Paper RMSE from Table S5 [visc40, visc100, dens40, dens100, tc40, tc100]
PAPER_TABLE = {
    "xgboost_descriptors":        [0.314, 0.272, 0.045, 0.045, 0.009, 0.009],
    "random_forest_descriptors":  [0.339, 0.289, 0.045, 0.045, 0.010, 0.010],
    "xgboost_fingerprints":       [0.351, 0.388, 0.034, 0.035, 0.009, 0.009],
    "transformer_embeddings":     [0.319, 0.275, 0.045, 0.045, 0.017, 0.017],
    "xgboost_embeddings":         [0.375, 0.322, 0.048, 0.047, 0.011, 0.011],
    "cnn_smiles":                 [0.382, 0.297, 0.055, 0.055, 0.020, 0.017],
    "transformer_smiles":         [0.355, 0.326, 0.055, 0.055, 0.020, 0.017],
    "mlp_embeddings":             [0.374, 0.318, 0.089, 0.077, 0.014, 0.014],
    "random_forest_fingerprints": [0.665, 0.505, 0.052, 0.051, 0.015, 0.014],
    "cnn_selfies":                [0.547, 0.435, 0.055, 0.055, 0.014, 0.014],
    "knn_embeddings":             [0.519, 0.409, 0.060, 0.058, 0.015, 0.014],
    "random_forest_embeddings":   [0.544, 0.413, 0.056, 0.055, 0.015, 0.015],
    "mlp_smiles":                 [0.483, 0.346, 0.054, 0.054, 0.022, 0.026],
    "transformer_selfies":        [0.458, 0.383, 0.055, 0.055, 0.020, 0.024],
    "knn_descriptors":            [0.479, 0.354, 0.063, 0.063, 0.020, 0.017],
    "mlp_selfies":                [0.500, 0.422, 0.054, 0.054, 0.022, 0.020],
    "svm_embeddings":             [0.346, 0.288, 0.070, 0.068, 0.036, 0.032],
    "mlp_fingerprints":           [0.435, 0.413, 0.122, 0.105, 0.016, 0.0141],
    "chemberta_embeddings":       [0.430, 0.327, 0.077, 0.069, 0.029, 0.028],
    "gat_graph":                  [0.794, 0.480, 0.077, 0.071, 0.020, 0.020],
    "chemberta_smiles":           [0.356, 0.319, 0.184, 0.100, 0.110, 0.077],
    "mpnn_graph":                 [0.637, 0.495, 0.055, 0.089, 0.028, 0.026],
    "svm_fingerprints":           [0.538, 0.417, 0.077, 0.075, 0.033, 0.030],
    "knn_fingerprints":           [1.070, 0.769, 0.089, 0.089, 0.020, 0.017],
    "svm_descriptors":            [0.854, 0.616, 0.100, 0.095, 0.032, 0.030],
}

# HPC reproduction results (fetched 2026-06-24)
# Format: {model_id: {target: (mean, std)}}
HPC_RESULTS = {
    "knn_fingerprints": {
        "viscosity_40c":             (1.094137, 0.104970),
        "viscosity_100c":            (0.810997, 0.054322),
        "density_40c":               (0.090037, 0.009681),
        "density_100c":              (0.091227, 0.010111),
        "thermal_conductivity_40c":  (0.019812, 0.000932),
        "thermal_conductivity_100c": (0.019296, 0.000967),
    },
    "mlp_selfies": {
        "viscosity_40c":             (0.537531, 0.048787),
        "viscosity_100c":            (0.404858, 0.025959),
        "density_40c":               (0.065556, 0.008855),
        "density_100c":              (0.062808, 0.006398),
        "thermal_conductivity_40c":  (0.019655, 0.002011),
        "thermal_conductivity_100c": (0.018609, 0.001593),
    },
    "mlp_smiles": {
        "viscosity_40c":             (0.533950, 0.058597),
        "viscosity_100c":            (0.404298, 0.021304),
        "density_40c":               (0.061537, 0.008869),
        "density_100c":              (0.063337, 0.009876),
        "thermal_conductivity_40c":  (0.018324, 0.001562),
        "thermal_conductivity_100c": (0.018540, 0.001885),
    },
    "random_forest_fingerprints": {
        "viscosity_40c":             (0.686088, 0.066990),
        "viscosity_100c":            (0.513738, 0.028206),
        "density_40c":               (0.059560, 0.004977),
        "density_100c":              (0.058728, 0.004873),
        "thermal_conductivity_40c":  (0.015123, 0.001423),
        "thermal_conductivity_100c": (0.014464, 0.001318),
    },
    "svm_fingerprints": {
        "viscosity_40c":             (0.606418, 0.044610),
        "viscosity_100c":            (0.462994, 0.034102),
        "density_40c":               (0.060069, 0.003918),
        "density_100c":              (0.059166, 0.003458),
        "thermal_conductivity_40c":  (0.014486, 0.001263),
        "thermal_conductivity_100c": (0.013711, 0.000986),
    },
}

TARGET_ORDER = [
    "viscosity_40c", "viscosity_100c",
    "density_40c", "density_100c",
    "thermal_conductivity_40c", "thermal_conductivity_100c",
]
TARGET_IDX = {t: i for i, t in enumerate(TARGET_ORDER)}

output_path = Path(__file__).parents[1] / "results" / "comparison_paper_vs_reproduction.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

# Order models by paper rank (rank column order in Table S5)
MODEL_ORDER = [
    "xgboost_descriptors", "random_forest_descriptors", "xgboost_fingerprints",
    "transformer_embeddings", "xgboost_embeddings", "cnn_smiles", "transformer_smiles",
    "mlp_embeddings", "random_forest_fingerprints", "cnn_selfies", "knn_embeddings",
    "random_forest_embeddings", "mlp_smiles", "transformer_selfies", "knn_descriptors",
    "mlp_selfies", "svm_embeddings", "mlp_fingerprints", "chemberta_embeddings",
    "gat_graph", "chemberta_smiles", "mpnn_graph", "svm_fingerprints",
    "knn_fingerprints", "svm_descriptors",
]

rows = []
for model_id in MODEL_ORDER:
    paper_vals = PAPER_TABLE[model_id]
    paper_name = PAPER_NAMES[model_id]
    hpc_model = HPC_RESULTS.get(model_id, {})
    for target in TARGET_ORDER:
        paper_rmse = paper_vals[TARGET_IDX[target]]
        repro_mean = repro_std = pct_diff = ""
        if target in hpc_model:
            m, s = hpc_model[target]
            repro_mean = round(m, 6)
            repro_std = round(s, 6)
            pct_diff = round(abs(m - paper_rmse) / paper_rmse * 100, 1)
        rows.append({
            "experiment_id":   model_id,
            "paper_model_name": paper_name,
            "target":          target,
            "paper_rmse":      paper_rmse,
            "repro_rmse_mean": repro_mean,
            "repro_rmse_std":  repro_std,
            "pct_diff":        pct_diff,
        })

fieldnames = ["experiment_id", "paper_model_name", "target",
              "paper_rmse", "repro_rmse_mean", "repro_rmse_std", "pct_diff"]
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Written {len(rows)} rows -> {output_path}")
completed = sorted(HPC_RESULTS.keys())
pending   = [m for m in MODEL_ORDER if m not in HPC_RESULTS]
print(f"Completed ({len(completed)}): {completed}")
print(f"Pending   ({len(pending)}):   {pending}")
