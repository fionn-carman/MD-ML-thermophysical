"""Precompute frozen ChemBERTa embeddings once, so parallel array tasks never race to build them.

Mirrors ``build_descriptor_cache``: run this in the HPC setup step before submitting the
learning-curve array.  The cache is a canonical_smiles-indexed pickle reused read-only by every
frozen-embedding ChemBERTa runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .chemberta_embeddings import load_or_build_chemberta_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute frozen ChemBERTa embeddings for a canonical data set.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="Destination pickle for the embedding cache")
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    cache = load_or_build_chemberta_cache(Path(args.output), data.canonical_smiles.tolist())
    print(f"Frozen ChemBERTa cache ready: {len(cache)} molecules x {cache.shape[1]} dims -> {args.output}")


if __name__ == "__main__":
    main()
