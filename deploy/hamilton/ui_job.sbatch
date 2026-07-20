#!/bin/bash
#SBATCH -J npl-ui
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 2:0:0

# Usage (from repo root on Hamilton):
#   sbatch --export=ALL,NPL_JOB_DIR=/path/to/jobdir [-c N] deploy/hamilton/ui_job.sbatch

set -euo pipefail

echo "Host: $(hostname)"
echo "Start: $(date -Is)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "NPL_JOB_DIR=${NPL_JOB_DIR:?NPL_JOB_DIR not set}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"

ROOT="/nobackup/${USER}/noble-loop-simulator"
cd "$ROOT"

module load python/3.12.6
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -V
python deploy/hamilton/run_ui_job.py "$NPL_JOB_DIR"

echo "End: $(date -Is)"
