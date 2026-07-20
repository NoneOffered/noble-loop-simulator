"""Executor selection: local CPU pool vs Durham Hamilton."""

from __future__ import annotations

import os
from typing import Literal

ExecutorName = Literal["local", "hamilton"]

_executor: ExecutorName = (
    "hamilton" if os.environ.get("NPL_EXECUTOR", "").lower() == "hamilton" else "local"
)


def get_executor() -> ExecutorName:
    return _executor


def set_executor(name: str) -> ExecutorName:
    global _executor
    key = str(name).strip().lower()
    if key not in ("local", "hamilton"):
        raise ValueError("executor must be 'local' or 'hamilton'")
    _executor = key  # type: ignore[assignment]
    return _executor


def hamilton_defaults_for_kind(kind: str, n_points: int | None = None) -> dict:
    """Slurm resource defaults by job kind."""
    if kind == "single":
        return {"cpus": 2, "mem": "8G", "time_limit": "1:0:0", "partition": "shared"}
    pts = max(1, int(n_points or 8))
    cpus = min(32, max(4, pts))
    return {
        "cpus": cpus,
        "mem": f"{max(16, cpus * 2)}G",
        "time_limit": "4:0:0",
        "partition": "shared",
    }


# Soft cap for UI / API-requested worker counts (Hamilton shared partition).
MAX_SWEEP_WORKERS = 32


def clamp_n_workers(n: int | None, *, n_points: int | None = None) -> int | None:
    """Clamp optional user worker count to 1..MAX_SWEEP_WORKERS (and ≤ n_points)."""
    if n is None:
        return None
    want = max(1, min(MAX_SWEEP_WORKERS, int(n)))
    if n_points is not None and n_points > 0:
        want = min(want, int(n_points))
    return want
