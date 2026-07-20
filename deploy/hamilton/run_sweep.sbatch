#!/bin/bash
#SBATCH -J npl-sweep
#SBATCH -o slurm-sweep-%j.out
#SBATCH -e slurm-sweep-%j.err
#SBATCH -p shared
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 4:0:0

# Example multi-core sweep job. Edit cores/mem/time to match study size.
# Override at submit time, e.g.:
#   sbatch --export=ALL,NPL_SWEEP_KIND=full_load -c 64 --mem=128G deploy/hamilton/run_sweep.sbatch

set -euo pipefail

echo "Host: $(hostname)"
echo "Start: $(date -Is)"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-unknown}"

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
ENV_NAME="${NPL_CONDA_ENV:-noble-loop}"

if [[ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Entry point: replace with your preferred sweep CLI when Phase 1 scripts mature.
# For now this is a placeholder that runs a single fired case unless NPL_CMD is set.
if [[ -n "${NPL_CMD:-}" ]]; then
  eval "$NPL_CMD"
else
  echo "Set NPL_CMD to your sweep command, e.g.:"
  echo "  sbatch --export=ALL,NPL_CMD='python -c \"...\"' deploy/hamilton/run_sweep.sbatch"
  python examples/run_fired.py
fi

echo "End: $(date -Is)"
