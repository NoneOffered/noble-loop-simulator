#!/usr/bin/env bash
# Local CI equivalent: unit + integration on every change (Gate 1: unit only populated).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -m "unit or integration" -v --tb=short
