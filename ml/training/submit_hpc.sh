#!/usr/bin/env bash
# submit_hpc.sh — SCP project to Imperial HPC and submit all 25 PBS jobs.
#
# Usage:
#   bash training/submit_hpc.sh          # full SCP + setup + submit
#   bash training/submit_hpc.sh --skip-scp   # skip SCP (already transferred)
#   bash training/submit_hpc.sh --dry-run    # print commands without executing
set -euo pipefail

HPC_USER=fc4018
HPC_HOST=dtn-c.cx3.hpc.ic.ac.uk
HPC_PASS_FILE=~/.ssh/hpc_pass
REMOTE_PROJ=/rds/general/user/fc4018/home/projects/thermo-ml
LOCAL_PROJ="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_ENV=mol-rl

SKIP_SCP=0
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --skip-scp) SKIP_SCP=1 ;;
        --dry-run)  DRY_RUN=1 ;;
    esac
done

ssh_cmd()  { sshpass -f "$HPC_PASS_FILE" ssh "${HPC_USER}@${HPC_HOST}" "$@"; }
scp_cmd()  { sshpass -f "$HPC_PASS_FILE" scp "$@"; }

run() {
    echo ">>> $*"
    if [ "$DRY_RUN" -eq 0 ]; then "$@"; fi
}

# ── 1. SCP project ────────────────────────────────────────────────────────────
if [ "$SKIP_SCP" -eq 0 ]; then
    echo ""
    echo "=== Transferring project to HPC ==="
    # Create target dir first so scp copies contents, not a nested directory
    run ssh_cmd "mkdir -p '${REMOTE_PROJ}'"
    run scp_cmd -r "${LOCAL_PROJ}/." "${HPC_USER}@${HPC_HOST}:${REMOTE_PROJ}/"
else
    echo "=== Skipping SCP (--skip-scp) ==="
fi

# ── 2. Environment setup ──────────────────────────────────────────────────────
echo ""
echo "=== Setting up environment and descriptor cache on HPC ==="
run ssh_cmd "
    set -euo pipefail
    cd '${REMOTE_PROJ}'
    eval \"\$(/rds/general/user/fc4018/home/miniforge3/bin/conda shell.bash hook)\"
    conda activate ${CONDA_ENV}

    echo '--- Installing package ---'
    pip install -e '.[heavy]' --quiet

    echo '--- Preparing descriptor cache ---'
    python -m thermo_ml_benchmark.prepare_descriptor_cache \
        --data deliverables/folds/canonical_molecules.csv \
        --output data/descriptors --chunk-size 25

    mkdir -p logs results/table_s5
    echo '--- Setup complete ---'
"

# ── 3. Submit all 25 PBS scripts ──────────────────────────────────────────────
echo ""
echo "=== Submitting 25 PBS jobs ==="
run ssh_cmd "
    set -euo pipefail
    cd '${REMOTE_PROJ}'
    submitted=0
    for pbs in training/pbs/*.pbs; do
        job_id=\$(/opt/pbs/bin/qsub \"\$pbs\")
        echo \"Submitted \$pbs -> \$job_id\"
        submitted=\$((submitted + 1))
    done
    echo \"--- \${submitted} jobs submitted ---\"
"

echo ""
echo "=== Done. Monitor with: ==="
echo "  sshpass -f ${HPC_PASS_FILE} ssh ${HPC_USER}@${HPC_HOST} '/opt/pbs/bin/qstat -u ${HPC_USER}'"
