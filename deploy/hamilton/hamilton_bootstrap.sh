#!/bin/bash
# Run once inside your already-authenticated Hamilton SSH session:
#   bash -s < hamilton_bootstrap.sh
# or paste/curl equivalent. Creates dirs, checks python modules, prints next steps.

set -euo pipefail
echo "=== Hamilton bootstrap for noble-loop ==="
echo "User: $(whoami)"
echo "Host: $(hostname)"
echo "Date: $(date -Is)"
echo

ROOT="/nobackup/${USER}/noble-loop-simulator"
mkdir -p /nobackup/"${USER}" 2>/dev/null || true
if [[ ! -d /nobackup/"${USER}" ]]; then
  ROOT="${HOME}/noble-loop-simulator"
  echo "NOTE: /nobackup not available — using $ROOT"
fi
mkdir -p "$ROOT"
echo "Work root: $ROOT"
echo

echo "=== disk ==="
df -h "$HOME" 2>/dev/null | tail -1 || true
df -h /nobackup 2>/dev/null | tail -1 || true
echo

echo "=== python modules ==="
module avail python 2>&1 | head -40 || true
echo

echo "=== slurm smoke ==="
which sbatch squeue sacct 2>/dev/null || true
echo

echo "=== write marker ==="
echo "bootstrap_ok $(date -Is)" > "$ROOT/.hamilton_bootstrap_ok"
cat "$ROOT/.hamilton_bootstrap_ok"
echo
echo "NEXT: clone or rsync the repo into $ROOT, then create conda env."
echo "Done."
