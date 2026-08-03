# Packmol + RDKit for local box building

Box building (SMILES -> `in.data`) runs **on your laptop**, not the HPC. It needs:

- **RDKit** (SMILES parse, 3D conformer)
- **Packmol** on your `PATH` (packs N molecules into the box)

## Easiest: conda
```
conda env create -f ../../environment.yml   # repo-root environment (thermo-ml)
conda activate thermo-ml
which packmol      # should print a path
```

## Alternatives for Packmol
- macOS: `brew install packmol`
- From source: https://github.com/m3g/packmol → `make`, then put the `packmol` binary on `PATH`.

## Chemistry supported by `smiles2loplsaa.py`
Strict L-OPLS-AA: alkanes (incl. saturated rings), alkenes, esters, dialkyl (non-acetal)
ethers, and aromatics incl. fused rings (benzene, naphthalene). Anything outside this raises
a `ParameterError` rather than guessing — if you hit one, the message names the missing
atom/bond/angle/dihedral type. The generated `metadata.json` reports `net_charge_per_molecule`
(should be ~0). A quick sanity check is a 0-step LAMMPS `read_data` on the new box.
