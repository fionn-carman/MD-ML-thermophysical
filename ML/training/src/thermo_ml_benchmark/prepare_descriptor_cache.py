from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import pandas as pd

from .paper_features import build_descriptor_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute raw RDKit+Mordred descriptors once for a canonical data set.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="Output directory for independently readable descriptor chunks")
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    smiles = data.canonical_smiles.tolist()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    for start in range(0, len(smiles), args.chunk_size):
        part = output / f"part_{start // args.chunk_size:04d}.pkl"
        if not part.exists():
            cache = build_descriptor_cache(smiles[start : start + args.chunk_size])
            cache.to_pickle(part)
            del cache
            gc.collect()
            print(f"Calculated descriptors for {min(start + args.chunk_size, len(smiles))}/{len(smiles)} molecules", flush=True)
        else:
            print(f"Reusing descriptors for {min(start + args.chunk_size, len(smiles))}/{len(smiles)} molecules", flush=True)
        parts.append(part.name)
    (output / "manifest.json").write_text(json.dumps({"molecules": len(smiles), "chunks": parts, "chunk_size": args.chunk_size}, indent=2) + "\n")
    print(f"Saved {len(smiles)} molecules of raw descriptors as {len(parts)} chunks in {output}")


if __name__ == "__main__":
    main()
