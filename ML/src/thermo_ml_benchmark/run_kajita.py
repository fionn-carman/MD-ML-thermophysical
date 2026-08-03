from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate recoverable Kajita data before transfer benchmarking.")
    parser.add_argument("--kajita-data", required=True)
    parser.add_argument("--experimental-data", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--target", required=True, choices=["viscosity_40c", "viscosity_100c", "density_40c", "density_100c"])
    args = parser.parse_args()
    kajita = pd.read_csv(args.kajita_data)
    experimental = pd.read_csv(args.experimental_data)
    assignments = pd.read_csv(Path(args.splits) / "shared_fold_assignments.csv")
    required_kajita = {"canonical_smiles", args.target}
    required_experimental = {"molecule_id", "canonical_smiles", args.target}
    if not required_kajita.issubset(kajita.columns):
        raise ValueError(f"Kajita data must contain {sorted(required_kajita)}. The historical repository does not retain this file.")
    if not required_experimental.issubset(experimental.columns):
        raise ValueError(f"Experimental data must contain {sorted(required_experimental)}")
    if set(experimental.molecule_id) != set(assignments.molecule_id):
        raise ValueError("Experimental data and shared split manifest do not describe the same molecules.")
    overlap = len(set(kajita.canonical_smiles) & set(experimental.canonical_smiles))
    print({"kajita_rows": len(kajita), "experimental_rows": len(experimental), "chemical_overlap": overlap, "status": "input validation passed; implement transfer model only after this raw dataset is archived with provenance."})


if __name__ == "__main__":
    main()
