"""Merge per-(model, target) learning-curve bundles into one unified deliverable.

The HPC array runs each ``(model, target)`` as an isolated task writing to its own subdirectory.
This step concatenates those bundles into the single ``deliverables/learning_curves`` contract:
combined ``subset_assignments.csv`` / ``predictions.csv`` / ``selected_parameters.csv`` /
``metrics.csv``, then regenerates ``summary.csv``, the two plots, and ``data_efficiency_summary.csv``
across all models and targets together.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .io import ensure_dir, write_frame, write_json
from .run_learning_curves import data_efficiency_summary, make_plots


def _read_all(bundles: list[Path], name: str) -> pd.DataFrame:
    frames = [pd.read_csv(b / name) for b in bundles if (b / name).is_file()]
    if not frames:
        raise FileNotFoundError(f"No {name} found in any task bundle under the input directory.")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Directory containing per-(model,target) task subdirectories")
    parser.add_argument("--output", required=True, help="Unified learning-curve deliverable directory")
    parser.add_argument("--targets", nargs="+", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input)
    bundles = sorted(p for p in input_dir.iterdir() if p.is_dir() and (p / "metrics.csv").is_file())
    if not bundles:
        raise SystemExit(f"No task bundles with metrics.csv found under {input_dir}")
    output = ensure_dir(args.output)

    # subset_assignments are identical across models for a given target -> de-duplicate.
    subset = _read_all(bundles, "subset_assignments.csv").drop_duplicates(
        subset=["target", "outer_fold", "subset_fraction", "subset_seed", "molecule_id"]
    )
    write_frame(subset, output / "subset_assignments.csv")

    predictions = _read_all(bundles, "predictions.csv")
    write_frame(predictions, output / "predictions.csv")
    write_frame(_read_all(bundles, "selected_parameters.csv"), output / "selected_parameters.csv")

    metrics = _read_all(bundles, "metrics.csv")
    write_frame(metrics, output / "metrics.csv")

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

    present_targets = [t for t in args.targets if t in set(summary.target.unique())]
    make_plots(summary, present_targets, output)
    write_frame(data_efficiency_summary(summary, present_targets), output / "data_efficiency_summary.csv")

    # Merge the per-task manifests into one, recording the constituent bundles.
    manifests = []
    for b in bundles:
        manifest_path = b / "run_manifest.json"
        if manifest_path.is_file():
            manifests.append({"bundle": b.name, **json.loads(manifest_path.read_text())})
    write_json(
        {
            "aggregated_from": [b.name for b in bundles],
            "targets": present_targets,
            "models": sorted(metrics.model.unique().tolist()),
            "task_manifests": manifests,
        },
        output / "run_manifest.json",
    )
    print(f"Aggregated {len(bundles)} task bundles -> {output}")


if __name__ == "__main__":
    main()
