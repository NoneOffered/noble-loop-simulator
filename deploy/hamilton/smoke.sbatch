#!/bin/bash
#SBATCH -J npl-smoke
#SBATCH -o slurm-smoke-%j.out
#SBATCH -e slurm-smoke-%j.err
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0:20:0

# Tiny Hamilton smoke test for noble-loop-simulator.
# Submit from the repo root on Hamilton:
#   sbatch deploy/hamilton/smoke.sbatch

set -euo pipefail

echo "Host: $(hostname)"
echo "Start: $(date -Is)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

module load python/3.12.6
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="/nobackup/${USER}/noble-loop-simulator/src:${PYTHONPATH:-}"

echo "Python: $(command -v python)"
python -V
python -c "import noble_loop, cantera, numpy, scipy; print('imports ok', cantera.__version__)"

cd /nobackup/"${USER}"/noble-loop-simulator
if [[ -f examples/run_fired.py ]]; then
  python examples/run_fired.py
else
  echo "No examples/run_fired.py — import smoke only"
fi

echo "End: $(date -Is)"
