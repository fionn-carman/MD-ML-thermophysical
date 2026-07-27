#!/bin/bash
# ============================================================================
# tdm_pipeline configuration — edit this, then run ./submit_pipeline.sh
# ============================================================================
# Molecules = the subdirectories of molecules/ listed in molecules.tsv (with
# optional experimental values). To add a molecule, build its box locally with
# tools/build_boxes.sh and add a row to molecules.tsv.

# ---- run parameters (any of these can be overridden from the environment, e.g. for a quick
#      test:  N_REPLICAS=2 TARGET_NS=2 ./submit_pipeline.sh ) ----
T="${T:-313.15}"                       # temperature (K); 313.15 = 40 C
N_REPLICAS="${N_REPLICAS:-10}"         # independent TDM replicas per molecule
TARGET_NS="${TARGET_NS:-8}"            # total trajectory per replica (chained in 2 ns blocks)
PROD_STEPS_PER_SEG="${PROD_STEPS_PER_SEG:-2000000}"  # 2 ns at 1 fs  (SEG length; keep = 2 ns)
WARMUP_STEPS="${WARMUP_STEPS:-200000}"               # 200 ps NVT warmup after reseed (seg 1)
DUMP_EVERY_FS="${DUMP_EVERY_FS:-5}"                  # sample tensors every N fs (=steps at 1 fs dt);
                                                     # 5 fs is the ACF resolution, so no redundant data

# ---- analysis output ----
DECIM="${DECIM:-1}"            # extra stride on the dumped samples (1 = use every DUMP_EVERY_FS sample)
ACF_STRIDE="${ACF_STRIDE:-2}" # store every ACF_STRIDE-th ACF point (5 fs x 2 -> 10 fs lag spacing)
LAG_CAP_NS="${LAG_CAP_NS:-2.0}"  # store ACF lag up to this many ns per truncation

# ---- HPC / site (Imperial CX3 defaults; edit for your site) ----
MODULE_LAMMPS="${MODULE_LAMMPS:-LAMMPS/29Aug2024-foss-2023b-kokkos}"
MODULE_PY="${MODULE_PY:-SciPy-bundle/2023.11-gfbf-2023b}"     # provides numpy/scipy/pandas
QSUB="${QSUB:-qsub}"           # or an absolute path e.g. /opt/pbs/bin/qsub
NCPUS_EQ="${NCPUS_EQ:-32}"     # cores for equilibration
NCPUS_SEG="${NCPUS_SEG:-24}"   # cores per production segment (per replica)
MEM="${MEM:-64gb}"
WALL_EQ="${WALL_EQ:-48:00:00}"
WALL_SEG="${WALL_SEG:-72:00:00}"
WALL_ANALYSIS="${WALL_ANALYSIS:-04:00:00}"
NCPUS_ANALYSIS="${NCPUS_ANALYSIS:-8}"

# ---- scratch for the big regenerable dumps ----
# SCRATCH_BASE = per-user fast scratch. Defaults to $EPHEMERAL (Imperial CX3). On other
# sites set it to your scratch env var, e.g.  SCRATCH_BASE="$SCRATCH"  or  "$TMPDIR" / "$WORK".
SCRATCH_BASE="${SCRATCH_BASE:-${EPHEMERAL:-}}"

# ---- paths (derived; usually leave as-is) ----
: "${PIPE_ROOT:?source this from submit_pipeline.sh or export PIPE_ROOT}"
: "${SCRATCH_BASE:?set SCRATCH_BASE (or EPHEMERAL) to your per-user scratch directory}"
EPH_BASE="$SCRATCH_BASE/tdm_pipeline"           # heavy per-step dumps (regenerable)
CACHE_BASE="$SCRATCH_BASE/tdm_pipeline_cache"   # decimated ACF/stress cache
RESULTS_DIR="$PIPE_ROOT/results"                # small analysis outputs (downloaded)
