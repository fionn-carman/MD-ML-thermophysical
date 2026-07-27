#!/bin/bash
# ============================================================================
# tdm_pipeline — single-submission orchestrator.
#   Run once on an HPC login node:  ./submit_pipeline.sh
# For every molecule in molecules.tsv it submits (with PBS afterok dependencies):
#   [equilibrate] -> seg1 -> seg2 -> ... -> segK  (K = TARGET_NS/2, each 2 ns, N replicas)
#     -> analysis (truncated ACFs) ;  then one collect job tars all results into one download.
# Nothing runs until the whole DAG is queued; you can log off and come back.
# ============================================================================
set -euo pipefail
PIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PIPE_ROOT
source "$PIPE_ROOT/config.sh"

(( TARGET_NS % 2 == 0 )) || { echo "TARGET_NS must be a multiple of 2 (each segment is 2 ns)"; exit 1; }
SEGS=$(( TARGET_NS / 2 ))
TSV="${MOLECULES_TSV:-$PIPE_ROOT/molecules.tsv}"
RES_EQ="-l select=1:ncpus=${NCPUS_EQ}:mpiprocs=${NCPUS_EQ}:mem=${MEM} -l walltime=${WALL_EQ}"
RES_SEG="-l select=1:ncpus=${NCPUS_SEG}:mpiprocs=${NCPUS_SEG}:mem=${MEM} -l walltime=${WALL_SEG}"
RES_AN="-l select=1:ncpus=${NCPUS_ANALYSIS}:mem=${MEM} -l walltime=${WALL_ANALYSIS}"
mkdir -p "$RESULTS_DIR"

echo "PIPE_ROOT=$PIPE_ROOT"
echo "T=$T K | N_REPLICAS=$N_REPLICAS | TARGET_NS=$TARGET_NS ($SEGS x 2 ns segments)"
echo "dumps -> $EPH_BASE ;  results -> $RESULTS_DIR"
echo

ANALYSIS_IDS=()
while IFS=$'\t ' read -r tag eta tc rho _rest; do
  [[ -z "${tag:-}" || "$tag" == \#* ]] && continue
  sys="$PIPE_ROOT/molecules/$tag"
  if [ ! -f "$sys/in.data" ]; then echo "SKIP $tag: no molecules/$tag/in.data"; continue; fi
  echo "=== $tag ==="

  # 1. equilibrate (skip if a restart is already present)
  dep=""
  if [ ! -f "$sys/equilibrated_T${T}K.restart" ]; then
    eqid=$($QSUB -N "eq_$tag" $RES_EQ \
      -v PIPE_ROOT="$PIPE_ROOT",SYSTEM_DIR="$sys" "$PIPE_ROOT/pbs/submit_equilibrate.pbs")
    dep="-W depend=afterok:$eqid"; echo "  equilibrate: $eqid"
  else
    echo "  equilibrate: skipped (equilibrated_T${T}K.restart present)"
  fi

  # 2. production segments seg1..segK, chained
  prev=""
  for ((s=1; s<=SEGS; s++)); do
    d="$dep"; [ "$s" -gt 1 ] && d="-W depend=afterok:$prev"
    sid=$($QSUB -N "${tag}_s${s}" -J "1-${N_REPLICAS}" $RES_SEG $d \
      -v PIPE_ROOT="$PIPE_ROOT",SYSTEM_DIR="$sys",MOL="$tag",SEG="$s" "$PIPE_ROOT/pbs/submit_seg.pbs")
    echo "  seg$s: $sid"; prev="$sid"
  done

  # 3. analysis (truncated ACFs) after the last segment
  aid=$($QSUB -N "an_$tag" $RES_AN -W depend=afterok:"$prev" \
    -v PIPE_ROOT="$PIPE_ROOT",MOL="$tag",SYSTEM_DIR="$sys",EXP_ETA="$eta",EXP_TC="$tc",EXP_RHO="$rho" \
    "$PIPE_ROOT/pbs/submit_analysis.pbs")
  echo "  analysis: $aid"; ANALYSIS_IDS+=("$aid")
done < "$TSV"

if [ "${#ANALYSIS_IDS[@]}" -eq 0 ]; then echo "no molecules submitted"; exit 1; fi

# 4. one collect job after all analyses -> single tarball
alldep=$(IFS=:; echo "${ANALYSIS_IDS[*]}")
cid=$($QSUB -N "tdm_collect" $RES_AN -W depend=afterok:"$alldep" \
  -v PIPE_ROOT="$PIPE_ROOT" "$PIPE_ROOT/pbs/submit_collect.pbs")
echo
echo "collect: $cid"
echo "When everything finishes, download  $PIPE_ROOT/tdm_results_<date>.tar.gz"
