#!/bin/bash
# Build LAMMPS boxes locally from SMILES (runs on your laptop, NOT the HPC).
# Requires RDKit + Packmol on PATH:  conda env create -f ../../environment.yml && conda activate thermo-ml
# Edit the build lines below, then:   bash md/builder/build_boxes.sh
# Each box is packed at a dilute density (Packmol needs room for long molecules); the HPC
# equilibration step compresses it to the correct density. Output -> molecules/<name>/.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../molecules"
TARGET="${TARGET_ATOMS:-15000}"   # ~atoms per box; N is computed from atoms/molecule
DENSITY="${DENSITY:-0.45}"        # dilute packing density (g/cm^3)

build() {  # build <name> <SMILES> [target_atoms]
  echo "== building $1 =="
  python3 "$HERE/smiles2loplsaa.py" -smiles "$2" \
    --target-atoms "${3:-$TARGET}" --density "$DENSITY" --packmol-tolerance 2.0 \
    --out "$OUT/$1"
}

build cyclohexylnonane                  "CCCCCCCCCC1CCCCC1"
build bis2ethylhexyl_sebacate           "CCCCC(CC)COC(=O)CCCCCCCCC(=O)OCC(CC)CCCC"
build propylheptyl_naphthalene          "CCCCCCC(CCC)c1ccc2ccccc2c1"
build tetraethyleneglycol_diethyl_ether "CCOCCOCCOCCOCCOCC"

echo "done -> $OUT"
echo "Add/update rows in molecules.tsv (name + optional experimental values) to match."
