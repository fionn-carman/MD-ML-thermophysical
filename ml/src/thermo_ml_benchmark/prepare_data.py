from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare_canonical
from .io import write_frame, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonicalize and deduplicate recovered thermophysical data.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frame, report, conflicts = prepare_canonical(args.input)
    write_frame(frame, args.output)
    write_json(report, Path(args.output).with_suffix(".report.json"))
    write_frame(conflicts, Path(args.output).with_suffix(".duplicate_conflicts.csv"))


if __name__ == "__main__":
    main()
