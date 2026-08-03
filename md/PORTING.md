# Running the MD benchmark

The MD side of this repository is deliberately minimal: a SMILES-to-LAMMPS system
builder (`builder/`) and three generic LAMMPS input decks (`lammps/`). There is no
scheduler layer — every site-specific value enters through `-var` on the LAMMPS
command line, so the decks run unchanged under any scheduler (or none).

## Requirements

- LAMMPS (tested with 29Aug2024) built with PPPM (`kspace_style pppm`), `fix shake`,
  and the heat-flux computes (`compute centroid/stress/atom`, `compute heat/flux`).
- The Python environment in the repository root `environment.yml` (RDKit + Packmol
  for the builder; the same file covers the ML code).

## 1. Build a simulation box from SMILES

```
./builder/build_boxes.sh                       # wraps smiles2loplsaa.py + Packmol
python builder/smiles2loplsaa.py --smiles "CCCCCCCCCC1CCCCC1" \
       --name cyclohexylnonane --target-atoms 15000 --outdir systems/cyclohexylnonane
```

`smiles2loplsaa.py` assigns strict L-OPLS-AA parameters (alkanes including rings,
alkenes, esters, dialkyl ethers, aromatics including fused rings); unsupported
chemistry raises a named `ParameterError` rather than guessing. Each system directory
receives the LAMMPS data file, an `in.settings` include with the force-field styles,
and a `metadata.json`. Before trusting a new box, check
`net_charge_per_molecule ≈ 0` in the metadata and run a 0-step `read_data` in LAMMPS.
See `builder/PACKMOL_NOTE.md` for the packing step.

## 2. Equilibrate

```
mpirun -np <N> lmp -in lammps/equilibrate.in \
    -var system_dir systems/<mol> -var T 313.15 -var run_id 1
```

Minimize → push-off relax → 1 ns NPT → deform to the NPT mean density →
`equilibrated_T<T>K.restart`. One equilibration per molecule per temperature.

## 3. Green–Kubo production (chained segments)

Each replica is an independent trajectory (`run_id` seeds the velocities). Segment 1
reseeds and warms up from the equilibrated restart; segments 2..K continue from the
previous segment's final restart. 8 ns as used in the paper = 4 segments of 2 ns
(`prod_steps 2000000` at 1 fs).

```
# segment 1
mpirun -np <N> lmp -in lammps/tdm.in \
    -var system_dir systems/<mol> -var dump_dir runs/<mol>/run_1 \
    -var T 313.15 -var run_id 1 -var seg 1
# segments 2..4
mpirun -np <N> lmp -in lammps/tdm_continue.in \
    -var system_dir systems/<mol> -var dump_dir runs/<mol>/run_1 \
    -var T 313.15 -var run_id 1 -var seg 2 -var prev_seg 1
```

Production is NVT with C–H bonds constrained by SHAKE. Every `dump_every` (5) steps
the decks append the pressure-tensor components (`Stress_perstep_...out`) and the
heat-flux vector (`HeatFlux_perstep_...out`); viscosity and thermal conductivity
follow from the Green–Kubo integrals of their autocorrelations (Methods in the
paper). Ten replicas per molecule per temperature were used.

On a cluster, submit each replica as a chain of dependent jobs
(eq → seg1 → … → segK, e.g. `--dependency=afterok` under Slurm); nothing in the
decks assumes a particular scheduler.

## Smoke test

Two replicas of a single 2 ns segment (`prod_steps 2000000`, or fewer) on one
molecule exercises the full path — builder, equilibration, production, output
files — in a few CPU-hours.
