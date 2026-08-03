from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from rdkit import Chem

from .constants import TARGET_COLUMNS


def canonical_smiles(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    molecule = Chem.MolFromSmiles(value)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


def first_present(frame: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for candidate in candidates:
        if candidate in frame.columns:
            return pd.to_numeric(frame[candidate], errors="coerce")
    return pd.Series(index=frame.index, dtype=float)


def prepare_canonical(input_path: str | Path) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    raw = pd.read_csv(input_path)
    smiles_column = next((name for name in ("SMILES", "smiles") if name in raw.columns), None)
    if smiles_column is None:
        raise ValueError("Input must contain a SMILES column.")
    prepared = raw.copy()
    prepared["canonical_smiles"] = prepared[smiles_column].map(canonical_smiles)
    invalid = int(prepared["canonical_smiles"].isna().sum())
    prepared = prepared.dropna(subset=["canonical_smiles"]).copy()
    for target, aliases in TARGET_COLUMNS.items():
        prepared[target] = first_present(prepared, aliases)

    # Retain the first source row deterministically, but detect contradictory labels below.
    target_names = list(TARGET_COLUMNS)
    conflicts: list[dict[str, object]] = []
    for smiles, group in prepared.groupby("canonical_smiles", sort=False):
        for target in target_names:
            labels = group[target].dropna().unique()
            if len(labels) > 1:
                conflicts.append({"canonical_smiles": smiles, "target": target, "values": ";".join(map(str, sorted(labels))), "source_rows": len(group)})
    prepared = prepared.sort_values("canonical_smiles").drop_duplicates("canonical_smiles", keep="first")
    # A duplicated molecule with contradictory labels must be manually reconciled; never choose a
    # value silently. Its affected target is excluded while retaining other non-conflicting targets.
    for conflict in conflicts:
        prepared.loc[prepared["canonical_smiles"] == conflict["canonical_smiles"], conflict["target"]] = pd.NA
    columns = ["canonical_smiles", *target_names]
    passthrough = [name for name in ("Molecule Name", "Name", "Type", "Class", "Viscosity Prediction", "Density Prediction", "Thermal Conductivity Prediction") if name in prepared]
    prepared = prepared[[*columns, *passthrough]]
    prepared.insert(0, "molecule_id", [f"mol_{index:05d}" for index in range(len(prepared))])
    digest = hashlib.sha256(prepared.to_csv(index=False).encode()).hexdigest()
    report = {
        "input_rows": int(len(raw)),
        "invalid_smiles_removed": invalid,
        "unique_canonical_molecules": int(len(prepared)),
        "conflicting_duplicate_labels_excluded": len(conflicts),
        "available_labels": {target: int(prepared[target].notna().sum()) for target in target_names},
        "canonical_dataset_sha256": digest,
    }
    return prepared, report, pd.DataFrame(conflicts)
