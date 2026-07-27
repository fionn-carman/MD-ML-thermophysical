# CLAUDE.md — adapting this pipeline to a different HPC

This is a **single-submission MD pipeline** (SMILES-derived L-OPLS-AA boxes → chained
Green–Kubo production → truncated-trajectory ACFs). It was written for a **PBS/Torque**
scheduler (Imperial CX3). If you are adapting it for another cluster, read this first.

## Clean separation — what to touch vs leave alone
| Area | Touch when adapting? |
|---|---|
| `config.sh` | **Yes** — all site knobs live here (modules, scheduler cmd, cores, walltimes, scratch). |
| `pbs/*.pbs`, `submit_pipeline.sh` | **Only if changing scheduler** (PBS→Slurm etc). |
| `analysis/*.py` | No — pure Python (numpy/scipy/pandas); site-independent. |
| `lammps/*.in` | No — generic LAMMPS decks; all site values arrive via `-var`. |
| `molecules/`, `tools/` | No — pre-built boxes; `tools/` builds new boxes locally (off-cluster). |

## Same scheduler (another PBS/Torque site): edit `config.sh` only
- `MODULE_LAMMPS` — a LAMMPS build with **kokkos**, `centroid/stress/atom`, and PPPM.
- `MODULE_PY` — a module providing numpy/scipy/pandas (e.g. an anaconda/SciPy-bundle module).
- `QSUB`, `NCPUS_EQ`, `NCPUS_SEG`, `NCPUS_ANALYSIS`, `MEM`, `WALL_*`.
- `SCRATCH_BASE` — per-user fast scratch (defaults to `$EPHEMERAL`; set to `$SCRATCH`/`$TMPDIR`/`$WORK` etc).
- Queue routing: this build auto-routes by resources; if your site needs an explicit queue,
  add `-q <queue>` to the `qsub` lines in `submit_pipeline.sh`.

## Different scheduler (Slurm): translate the submission layer
Edit `pbs/*.pbs` and the `qsub` calls in `submit_pipeline.sh` using this mapping:
| PBS | Slurm |
|---|---|
| `qsub` | `sbatch` (jobid: parse `Submitted batch job N`, not the raw stdout) |
| `#PBS -N x` / `-l select=1:ncpus=C:mem=M` / `-l walltime=T` | `#SBATCH -J x` / `--ntasks=C --mem=M` / `--time=T` |
| `-J 1-N` (array) | `--array=1-N` |
| `$PBS_ARRAY_INDEX` | `$SLURM_ARRAY_TASK_ID` |
| `-W depend=afterok:JID` (array id like `123[]`) | `--dependency=afterok:JID` |
| `$PBS_O_WORKDIR` | `$SLURM_SUBMIT_DIR` |
| `mpirun -np C lmp` | usually `srun lmp` |
Keep the same env passed into jobs (`PIPE_ROOT`, `SYSTEM_DIR`, `MOL`, `SEG`, `EXP_*`); with
`sbatch` use `--export=ALL,PIPE_ROOT=…,…`. The DAG logic (eq → seg1…segK → analysis → collect)
and everything the jobs do (sourcing `config.sh`, module load, the LAMMPS `-var` calls, the
analyzer) stay identical.

## Verify without running (as was done here)
Point `QSUB` at a mock that echoes its args and returns a fake jobid, then run
`./submit_pipeline.sh` — you see the full DAG (all molecules, all segments, dependencies)
with zero compute. Then a real submit with `N_REPLICAS=2 TARGET_NS=2` on one molecule
(via `MOLECULES_TSV=…` and env overrides) exercises the whole path cheaply.

## Building new molecule boxes (local, off-cluster)
`tools/build_boxes.sh` + `tools/environment.yml` (RDKit + Packmol). The generator
`tools/smiles2loplsaa.py` is strict L-OPLS-AA (alkanes incl. rings, alkenes, esters, dialkyl
ethers, aromatics incl. fused rings); unsupported chemistry raises a named `ParameterError`.
Use `--target-atoms 15000`. Check `metadata.json` `net_charge_per_molecule ≈ 0` and a 0-step
LAMMPS `read_data` before trusting a new box.
