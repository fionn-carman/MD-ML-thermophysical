import pandas as pd

from thermo_ml_benchmark.splits import make_shared_splits, validate_splits


def test_shared_splits_have_one_locked_test_fold_and_small_validation_partition():
    frame = pd.DataFrame({"molecule_id": [f"m{i}" for i in range(100)], "canonical_smiles": [f"canonical-{i}" for i in range(100)], "viscosity_40c": [1.0 + i / 10 for i in range(100)]})
    assignments = make_shared_splits(frame)
    report = validate_splits(assignments)
    assert sorted(assignments.outer_fold.unique()) == [0, 1, 2, 3, 4]
    assert all(values["test"] == 20 for values in report["folds"].values())
    assert all(10 <= values["validation"] <= 13 for values in report["folds"].values())
