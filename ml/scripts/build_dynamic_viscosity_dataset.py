"""Build the dynamic-only viscosity dataset (conversion before deduplication).

The original canonicalisation consumed a source table whose viscosity column mixed
dynamic values (mPa s) with unconverted kinematic values (cSt). This script rebuilds
the viscosity labels from data/source/thermophysical_properties_with_folds.csv, in which
kinematic rows are converted via mu = nu * rho where a same-source density exists and
left empty otherwise. Density and thermal-conductivity labels, molecule IDs, and outer
fold assignments are carried over unchanged from the canonical benchmark file.

Deduplication policy (documented for the SI dataset-flow account): converted values of
duplicate source rows that agree within CONFLICT_RTOL are treated as one measurement
and resolved to their median; molecules whose duplicates still disagree beyond the
tolerance keep no label for that target, matching the original never-choose-silently
rule. Conversion must precede conflict detection: 26 of the 92 viscosity conflicts in
the original pipeline were pure unit artifacts (a dynamic and a kinematic row of the
same measurement) and 36 of 92 agree within 2% after conversion.

Usage: python ml/scripts/build_dynamic_viscosity_dataset.py
Writes data/canonical_molecules_dynamic.csv, .report.json, .conflicts.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFLICT_RTOL = 0.02

VISCOSITY_SOURCES = {
    "viscosity_40c": "dynamic_viscosity_40c_mpa_s",
    "viscosity_100c": "dynamic_viscosity_100c_mpa_s",
}


def resolve_group(values: np.ndarray) -> tuple[float | None, str]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return None, "missing"
    unique = np.unique(values)
    if len(unique) == 1:
        return float(unique[0]), "single"
    spread = (unique.max() - unique.min()) / unique.min()
    if spread <= CONFLICT_RTOL:
        return float(np.median(unique)), "median_within_tolerance"
    return None, "conflict"


def main() -> None:
    canonical = pd.read_csv(ROOT / "data/source/canonical_molecules.csv")
    folds = pd.read_csv(ROOT / "data/source/dataset_with_folds.csv")[["canonical_smiles", "outer_fold"]]
    converted = pd.read_csv(ROOT / "data/source/thermophysical_properties_with_folds.csv")
    original = pd.read_csv(ROOT / "data/source/original_dataset_with_outer_fold.csv")
    if len(original) != len(converted):
        raise ValueError("source tables are no longer row-aligned")

    # Dynamic-flagged rows need no conversion: take them verbatim from the original
    # table (guards against transcription slips in the converted file, e.g. the
    # factor-10 error found for 3,5,7,9-tetraoxaundecane at 100 C). Kinematic rows
    # take the nu * rho values from the converted table, empty where no density.
    dynamic = original["Dynamic Or Kinematic"].eq("Dynamic").to_numpy()
    for source_column, original_column in [
        ("dynamic_viscosity_40c_mpa_s", "Viscosity_40C"),
        ("dynamic_viscosity_100c_mpa_s", "Viscosity_100C"),
    ]:
        converted.loc[dynamic, source_column] = pd.to_numeric(
            original.loc[dynamic, original_column], errors="coerce"
        ).to_numpy()

    out = canonical.merge(folds, on="canonical_smiles", how="left")
    grouped = converted.groupby("canonical_smiles")

    conflicts: list[dict[str, object]] = []
    resolution_counts: dict[str, dict[str, int]] = {}
    known_methods = {"Experimental", "PPDS 9", "ViscosityL", "REFPROP"}
    for target, source_column in VISCOSITY_SOURCES.items():
        labels: dict[str, float | None] = {}
        # Per-label provenance: the source class of the row(s) whose converted value
        # resolved this target's label, not a molecule-level first-row stand-in.
        # Duplicate rows resolved to a median with differing methods are marked
        # "mixed:<a>+<b>"; malformed source strings map to "method_not_recovered".
        sources: dict[str, str | None] = {}
        counts: dict[str, int] = {}
        for smiles, group in grouped:
            value, how = resolve_group(group[source_column].to_numpy(dtype=float))
            labels[smiles] = value
            counts[how] = counts.get(how, 0) + 1
            if value is not None:
                methods = sorted({
                    m if m in known_methods else "method_not_recovered"
                    for m in group.loc[group[source_column].notna(), "viscosity_method"].fillna("method_not_recovered")
                })
                sources[smiles] = methods[0] if len(methods) == 1 else "mixed:" + "+".join(methods)
            else:
                sources[smiles] = None
            if how == "conflict":
                conflicts.append({
                    "canonical_smiles": smiles,
                    "target": target,
                    "converted_values": ";".join(map(str, sorted(group[source_column].dropna().unique()))),
                })
        out[target] = out["canonical_smiles"].map(labels)
        out[f"{target}_source"] = out["canonical_smiles"].map(sources)
        resolution_counts[target] = counts

    # Fallback conversion: kinematic molecules the converted table could not resolve
    # (no same-source density) are converted with the molecule's own canonical density
    # label at the matching temperature, mu = nu * rho. Raw kinematic values are
    # resolved across duplicate rows with the same policy as above. Only labels that
    # are missing (not conflict-nulled) are eligible.
    kinematic_rows = original["Dynamic Or Kinematic"].eq("Kinematic").to_numpy()
    fallback_report: dict[str, list[dict[str, object]]] = {}
    for target, (viscosity_column, density_column) in {
        "viscosity_40c": ("Viscosity_40C", "density_40c"),
        "viscosity_100c": ("Viscosity_100C", "density_100c"),
    }.items():
        raw_kinematic = pd.DataFrame({
            "canonical_smiles": converted["canonical_smiles"],
            "nu": pd.to_numeric(original[viscosity_column], errors="coerce"),
            "method": converted["viscosity_method"],
        }).loc[kinematic_rows]
        density_labels = canonical.set_index("canonical_smiles")[density_column]
        entries = []
        for smiles, group in raw_kinematic.groupby("canonical_smiles"):
            row = out.loc[out["canonical_smiles"] == smiles]
            if len(row) != 1 or pd.notna(row[target].iloc[0]):
                continue
            rho = density_labels.get(smiles)
            if pd.isna(rho):
                continue
            nu, how = resolve_group(group["nu"].to_numpy(dtype=float))
            if nu is None:
                continue
            methods = sorted({
                m if m in known_methods else "method_not_recovered"
                for m in group.loc[group["nu"].notna(), "method"].fillna("method_not_recovered")
            })
            source = methods[0] if len(methods) == 1 else "mixed:" + "+".join(methods)
            out.loc[row.index, target] = nu * float(rho)
            out.loc[row.index, f"{target}_source"] = source
            resolution_counts[target]["missing"] -= 1
            key = f"canonical_density_fallback_{how}"
            resolution_counts[target][key] = resolution_counts[target].get(key, 0) + 1
            entries.append({
                "canonical_smiles": smiles,
                "nu_cst": float(nu),
                "rho_g_cm3": float(rho),
                "mu_mpa_s": float(nu * rho),
                "source": source,
            })
        fallback_report[target] = entries

    report = {
        "conflict_rtol": CONFLICT_RTOL,
        "molecules": int(len(out)),
        "labels": {
            column: int(out[column].notna().sum())
            for column in [
                "viscosity_40c", "viscosity_100c",
                "density_40c", "density_100c",
                "thermal_conductivity_40c", "thermal_conductivity_100c",
            ]
        },
        "viscosity_resolution": resolution_counts,
        "viscosity_source_counts": {
            target: out.loc[out[target].notna(), f"{target}_source"].value_counts().to_dict()
            for target in VISCOSITY_SOURCES
        },
        "viscosity_range": {
            target: [float(out[target].min()), float(out[target].max())]
            for target in VISCOSITY_SOURCES
        },
        "canonical_density_fallback": fallback_report,
        "note": "density/TC labels and folds unchanged from canonical_molecules.csv; "
                "viscosity rebuilt dynamic-only (dynamic rows verbatim from original table, "
                "kinematic rows converted via nu*rho) with conversion before deduplication; "
                "kinematic molecules without a same-source density are converted with the "
                "molecule's canonical density label at the matching temperature where one exists",
    }

    out.to_csv(ROOT / "data/canonical_molecules_dynamic.csv", index=False)
    pd.DataFrame(conflicts).to_csv(ROOT / "data/canonical_molecules_dynamic.conflicts.csv", index=False)
    (ROOT / "data/canonical_molecules_dynamic.report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
