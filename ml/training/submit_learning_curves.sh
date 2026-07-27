#!/usr/bin/env bash
# submit_learning_curves.sh — SCP project to Imperial HPC, prepare caches, and submit the
# learning-curve CPU array (9 model/target tasks) plus a dependent merge job.
#
# Usage:
#   bash training/submit_learning_curves.sh              # full SCP + setup + submit
#   bash training/submit_learning_curves.sh --skip-scp   # skip SCP (already transferred)
#   bash training/submit_learning_curves.sh --dry-run    # print commands without executing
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
run() { echo ">>> $*"; if [ "$DRY_RUN" -eq 0 ]; then "$@"; fi; }

# rsync (not scp): incremental, and excludes both the read-only .git objects that break scp
# overwrites and the heavy result/artifact dirs irrelevant to this job.
rsync_project() {
    sshpass -f "$HPC_PASS_FILE" rsync -az --no-perms --omit-dir-times -e ssh \
        --exclude '.git' \
        --exclude '__pycache__' \
        --exclude '*.pyc' \
        --exclude '.DS_Store' \
        --exclude '.pytest_cache' \
        --exclude 'results' \
        --exclude 'deliverables/transformer_artifacts' \
        --exclude 'deliverables/xgboost_fingerprints_artifacts' \
        "${LOCAL_PROJ}/" "${HPC_USER}@${HPC_HOST}:${REMOTE_PROJ}/"
}

# ── 1. Transfer project ───────────────────────────────────────────────────────
if [ "$SKIP_SCP" -eq 0 ]; then
    echo "=== Transferring project to HPC (rsync, excluding .git/results/heavy artifacts) ==="
    run ssh_cmd "mkdir -p '${REMOTE_PROJ}'"
    run rsync_project
else
    echo "=== Skipping transfer (--skip-scp) ==="
fi

# ── 2. Environment + caches ───────────────────────────────────────────────────
echo "=== Preparing environment, descriptor cache, and frozen ChemBERTa cache ==="
run ssh_cmd "
    set -euo pipefail
    cd '${REMOTE_PROJ}'
    eval \"\$(/rds/general/user/fc4018/home/miniforge3/bin/conda shell.bash hook)\"
    conda activate ${CONDA_ENV}

    pip install -e '.[heavy]' --quiet

    echo '--- Descriptor cache ---'
    python -m thermo_ml_benchmark.prepare_descriptor_cache \
        --data deliverables/folds/canonical_molecules.csv \
        --output data/descriptors --chunk-size 25

    echo '--- Frozen ChemBERTa embedding cache (built once to avoid array races) ---'
    mkdir -p deliverables/learning_curves
    python -m thermo_ml_benchmark.prepare_chemberta_cache \
        --data deliverables/folds/canonical_molecules.csv \
        --output deliverables/learning_curves/chemberta_embedding_cache.pkl

    mkdir -p logs results/learning_curves
    echo '--- Setup complete ---'
"

# ── 3. Submit the array, then a dependent merge job ───────────────────────────
echo "=== Submitting learning-curve array (9 tasks) + dependent merge ==="
if [ "$DRY_RUN" -eq 1 ]; then
    echo ">>> qsub training/pbs/cpu_learning_curves.pbs"
    echo ">>> qsub -W depend=afterok:<ARRAY_ID> training/pbs/cpu_learning_curves_merge.pbs"
    exit 0
fi

ARRAY_ID=$(ssh_cmd "cd '${REMOTE_PROJ}' && /opt/pbs/bin/qsub training/pbs/cpu_learning_curves.pbs")
echo "Array job: ${ARRAY_ID}"
MERGE_ID=$(ssh_cmd "cd '${REMOTE_PROJ}' && /opt/pbs/bin/qsub -W depend=afterok:${ARRAY_ID} training/pbs/cpu_learning_curves_merge.pbs")
echo "Merge job (runs after array): ${MERGE_ID}"

echo ""
echo "=== Submitted. Monitor with: ==="
echo "  sshpass -f ${HPC_PASS_FILE} ssh ${HPC_USER}@${HPC_HOST} '/opt/pbs/bin/qstat -tu ${HPC_USER}'"
echo "Final bundle will appear at ${REMOTE_PROJ}/deliverables/learning_curves/"
