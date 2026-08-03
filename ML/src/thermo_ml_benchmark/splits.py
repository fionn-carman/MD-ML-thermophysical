from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .constants import RANDOM_SEED
from .io import write_frame, write_json


def _strata(frame: pd.DataFrame, bins: int = 5) -> pd.Series:
    """Create deterministic broad strata without using model targets at evaluation time."""
    anchor = frame.get("viscosity_40c", pd.Series(index=frame.index, dtype=float)).copy()
    anchor = np.log10(anchor.where(anchor > 0))
    if anchor.notna().sum() < bins * 2:
        return pd.Series("unknown", index=frame.index)
    filled = anchor.fillna(anchor.median())
    return pd.qcut(filled.rank(method="first"), q=bins, labels=False, duplicates="drop").astype(str)


def make_shared_splits(data: pd.DataFrame, validation_fraction: float = 0.15, seed: int = RANDOM_SEED) -> pd.DataFrame:
    required = {"molecule_id", "canonical_smiles"}
    if not required.issubset(data.columns):
        raise ValueError(f"Canonical data must include {sorted(required)}")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    strata = _strata(data)
    assignments = pd.DataFrame({"molecule_id": data["molecule_id"], "canonical_smiles": data["canonical_smiles"], "outer_fold": -1, "inner_role": ""})
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (remaining, test) in enumerate(outer.split(data, strata)):
        assignments.loc[test, "outer_fold"] = fold
        inner = StratifiedShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed + fold)
        remaining_strata = strata.iloc[remaining]
        train_relative, validation_relative = next(inner.split(np.zeros(len(remaining)), remaining_strata))
        assignments.loc[data.index[remaining[train_relative]], f"role_when_test_fold_{fold}"] = "train"
        assignments.loc[data.index[remaining[validation_relative]], f"role_when_test_fold_{fold}"] = "validation"
        assignments.loc[data.index[test], f"role_when_test_fold_{fold}"] = "test"
    if (assignments["outer_fold"] < 0).any():
        raise RuntimeError("At least one molecule was not assigned to an outer test fold.")
    return assignments


def validate_splits(assignments: pd.DataFrame) -> dict[str, object]:
    result: dict[str, object] = {"molecules": int(len(assignments)), "folds": {}}
    if assignments["molecule_id"].duplicated().any() or assignments["canonical_smiles"].duplicated().any():
        raise ValueError("Split manifest contains duplicate molecule identities.")
    for fold in range(5):
        column = f"role_when_test_fold_{fold}"
        counts = assignments[column].value_counts().to_dict()
        if set(counts) != {"train", "validation", "test"}:
            raise ValueError(f"Fold {fold} does not contain all train/validation/test roles.")
        result["folds"][str(fold)] = {key: int(value) for key, value in counts.items()}
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Create shared outer folds and inner validation allocations.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    assignments = make_shared_splits(pd.read_csv(args.data), args.validation_fraction, args.seed)
    output = Path(args.output)
    write_frame(assignments, output / "shared_fold_assignments.csv")
    report = validate_splits(assignments)
    report.update({"seed": args.seed, "validation_fraction_of_non_test": args.validation_fraction})
    write_json(report, output / "split_report.json")


if __name__ == "__main__":
    main()
