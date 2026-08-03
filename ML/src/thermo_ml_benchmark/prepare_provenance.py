"""Create reviewer-facing label provenance tables from the recovered original dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROPERTY_SPECS = (
    ("viscosity", "40C", ("Viscosity_40C", "viscosity_40c"), "Viscosity Prediction"),
    ("viscosity", "100C", ("Viscosity_100C", "viscosity_100c"), "Viscosity Prediction"),
    ("density", "40C", ("Density_40C", "density_40c"), "Density Prediction"),
    ("density", "100C", ("Density_100C", "density_100c"), "Density Prediction"),
    ("thermal_conductivity", "40C", ("Thermal Conductivity_40C", "thermal_conductivity_40c"), "Thermal Conductivity Prediction"),
    ("thermal_conductivity", "100C", ("Thermal Conductivity_100C", "thermal_conductivity_100c"), "Thermal Conductivity Prediction"),
)


def classify(property_name: str, method: object, has_value: bool) -> tuple[str, str]:
    if not has_value:
        return "unavailable", "No label retained for this molecule/property/temperature."
    text = "" if pd.isna(method) else str(method).strip()
    if property_name == "viscosity" and text == "Experimental":
        return "explicitly_experimental", "The recovered field explicitly labels the viscosity value Experimental. Exact-temperature measurement provenance still requires source-record verification."
    if text in {"PPDS 9", "ViscosityL", "VDNSExpansion", "TransportPolynomial"}:
        return "correlation_or_interpolation", f"The retained source-method field is {text}, a fitted correlation/interpolation method."
    if text == "REFPROP":
        return "reference_property_model", "The retained source-method field is REFPROP, a reference-property model."
    return "method_not_recovered", "A label is present but the recovered dataset does not identify its source method."


def build_provenance(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    identifiers = [column for column in ("Molecule Name", "Type", "C-Number", "SMILES", "outer_fold") if column in data]
    for property_name, temperature, value_candidates, method_column in PROPERTY_SPECS:
        value_column = next((candidate for candidate in value_candidates if candidate in data.columns), None)
        if value_column is None:
            raise ValueError(f"No retained value column for {property_name} at {temperature}.")
        for _, source in data.iterrows():
            value = source.get(value_column)
            has_value = pd.notna(value)
            category, note = classify(property_name, source.get(method_column), has_value)
            row = {column: source.get(column) for column in identifiers}
            row.update({"property": property_name, "temperature": temperature, "value": value, "retained_source_method": source.get(method_column), "provenance_class": category, "interpretation": note})
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify retained labels as explicit experimental, correlated/interpolated, reference-model, or unknown.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance = build_provenance(pd.read_csv(args.input))
    provenance.to_csv(output / "property_label_provenance.csv", index=False)
    summary = provenance.groupby(["property", "temperature", "provenance_class", "retained_source_method"], dropna=False).agg(rows=("value", "size"), labels_available=("value", lambda values: int(values.notna().sum()))).reset_index()
    summary["fraction_of_available_labels"] = summary.groupby(["property", "temperature"])["labels_available"].transform(lambda values: values / values.sum() if values.sum() else 0)
    summary.to_csv(output / "property_label_provenance_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
