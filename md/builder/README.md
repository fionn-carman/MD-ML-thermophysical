# SMILES → LAMMPS system builder

`smiles2loplsaa.py` turns a SMILES string into a ready-to-run LAMMPS box: it parses
the molecule with RDKit, assigns strict L-OPLS-AA parameters, generates a 3D
conformer, packs N copies into a cubic box with Packmol, and writes the LAMMPS data
file plus force-field include.

Box building runs on a laptop, not the cluster. It needs **RDKit** and **Packmol**
on `PATH` — both come with the repository-root environment:

```
conda env create -f ../../environment.yml && conda activate thermo-ml
which packmol   # should print a path
```

(Packmol alternatives: `brew install packmol` on macOS, or build from
https://github.com/m3g/packmol and put the binary on `PATH`.)

## Usage

```
python smiles2loplsaa.py -smiles "CCCCCCCCCC1CCCCC1" \
    --target-atoms 15000 --density 0.45 --packmol-tolerance 2.0 \
    --out systems/cyclohexylnonane
```

| Flag | Meaning |
|---|---|
| `-smiles` | input SMILES (required) |
| `--target-atoms` | target total atom count; N molecules computed from atoms/molecule (~15000 used in the paper) |
| `-n` | alternative to `--target-atoms`: exact number of molecules |
| `--density` | packing density in g/cm³ — use a dilute value (0.45) so Packmol can place long molecules; the equilibration deck compresses to the true density |
| `--box-length` | cubic box edge in Å (alternative to `--density`) |
| `--out` | output directory (default `output/<N>x<SMILES>`) |
| `--seed` | RDKit/Packmol random seed (default 61453) |
| `--packmol-tolerance` | Packmol tolerance in Å (default 2.0) |

The output directory contains the LAMMPS data file, the `in.settings` force-field
include consumed by the decks in `../lammps/`, and a `metadata.json`.

## Supported chemistry

Strict L-OPLS-AA: alkanes (including saturated rings), alkenes, esters, dialkyl
(non-acetal) ethers, and aromatics including fused rings (benzene, naphthalene).
Anything outside this raises a named `ParameterError` identifying the missing
atom/bond/angle/dihedral type, rather than guessing parameters.

## Sanity checks for a new box

- `metadata.json` → `net_charge_per_molecule` should be ~0.
- A 0-step LAMMPS `read_data` run on the new box should complete cleanly.
