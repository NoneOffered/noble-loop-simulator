"""Executor selection: local CPU pool vs Durham Hamilton."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

ExecutorName = Literal["local", "hamilton"]

# Persist UI preference across API restarts (env NPL_EXECUTOR still wins at boot
# when set; otherwise last PUT /api/jobs/executor is restored from this file).
_REPO_ROOT = Path(__file__).resolve().parents[3]
_EXECUTOR_STATE_FILE = _REPO_ROOT / "results" / ".npl_executor"


def _read_persisted_executor() -> ExecutorName | None:
    try:
        raw = _EXECUTOR_STATE_FILE.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    if raw in ("local", "hamilton"):
        return raw  # type: ignore[return-value]
    return None


def _write_persisted_executor(name: ExecutorName) -> None:
    try:
        _EXECUTOR_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _EXECUTOR_STATE_FILE.write_text(name + "\n", encoding="utf-8")
    except OSError:
        pass


def _initial_executor() -> ExecutorName:
    env = (os.environ.get("NPL_EXECUTOR") or "").strip().lower()
    if env in ("local", "hamilton"):
        return env  # type: ignore[return-value]
    persisted = _read_persisted_executor()
    if persisted is not None:
        return persisted
    return "local"


_executor: ExecutorName = _initial_executor()


def get_executor() -> ExecutorName:
    return _executor


def persisted_executor() -> ExecutorName | None:
    return _read_persisted_executor()


def set_executor(name: str) -> ExecutorName:
    global _executor
    key = str(name).strip().lower()
    if key not in ("local", "hamilton"):
        raise ValueError("executor must be 'local' or 'hamilton'")
    _executor = key  # type: ignore[assignment]
    _write_persisted_executor(_executor)
    return _executor


# Soft cap for UI / API-requested worker counts.
# Hamilton8 standard nodes: 128 CPU cores, ~246 GB RAM available to users.
MAX_SWEEP_WORKERS = 128
# Soft / startable parallel width for *single-allocation* multi-core jobs
# (sweeps). Optimisation uses 1-core job arrays instead — see
# ``resolve_array_throttle``.
DEFAULT_HAMILTON_PARALLEL = 16
STARTABLE_HAMILTON_PARALLEL = 16
# Concurrent 1-core array tasks when idle probe is unavailable.
DEFAULT_ARRAY_THROTTLE = 32
# Slurm MaxArraySize is often 1001 (max index 1000). Cap array width so large
# studies shard many cases per task instead of submitting 0-(N-1) with N huge.
DEFAULT_SLURM_MAX_ARRAY_SIZE = 1000
# Leave headroom under the ~246 GB node limit when requesting --mem.
HAMILTON_MEM_CEILING_GB = 240


def clamp_slurm_array_tasks(
    n_work_items: int,
    *,
    max_array_size: int | None = None,
    default_max: int = DEFAULT_SLURM_MAX_ARRAY_SIZE,
) -> tuple[int, str | None]:
    """Return ``(n_array_tasks, note)`` with ``n_array_tasks <= MaxArraySize``.

    Each array task then processes ``ceil(n_work / n_tasks)`` cases via the
    existing stride shard ``pending[task::n_tasks]``.
    """
    n = max(1, int(n_work_items))
    limit = int(max_array_size) if max_array_size and int(max_array_size) > 1 else int(default_max)
    limit = max(1, limit)
    if n <= limit:
        return n, None
    return (
        limit,
        f"capped Slurm array at {limit} tasks for {n} work items "
        f"(MaxArraySize; ~{(n + limit - 1) // limit} cases/task)",
    )


def hamilton_mem_for_cpus(cpus: int, *, per_cpu_gb: int = 2, floor_gb: int = 16) -> str:
    """Slurm --mem string capped to a standard Hamilton node."""
    cpus = max(1, int(cpus))
    gb = min(HAMILTON_MEM_CEILING_GB, max(floor_gb, cpus * per_cpu_gb))
    return f"{gb}G"


def resolve_array_throttle(
    n_tasks: int,
    *,
    idle_cpus: int | None = None,
    user_max: int | None = None,
    hard_cap: int = MAX_SWEEP_WORKERS,
    default_throttle: int = DEFAULT_ARRAY_THROTTLE,
) -> tuple[int, str]:
    """Max concurrent 1-core array tasks across the partition.

    Tasks may land on any free node; throttle is limited by partition-wide
    idle cores (and optional Workers ceiling), not by a single node's size.
    """
    n = max(1, int(n_tasks))
    ceiling = min(hard_cap, n)
    if user_max is not None and int(user_max) > 0:
        ceiling = min(ceiling, max(1, int(user_max)))
    if idle_cpus is not None and idle_cpus >= 0:
        # Small headroom: sinfo idle races with other users.
        usable = max(1, int(idle_cpus) - max(2, int(0.05 * int(idle_cpus))))
        throttle = max(1, min(ceiling, usable))
        return (
            throttle,
            f"array throttle {throttle}/{n} "
            f"(partition idle~{idle_cpus}, ceiling {ceiling})",
        )
    throttle = max(1, min(ceiling, default_throttle))
    return (
        throttle,
        f"array throttle {throttle}/{n} (no idle probe; default {default_throttle})",
    )


def hamilton_defaults_for_kind(kind: str, n_points: int | None = None) -> dict:
    """Slurm resource defaults by job kind.

    Optimisation kinds use 1-core array tasks (mem per task); sweeps still use
    a modest multi-core allocation with an in-process pool.

    Optimisation walls default to multi-day so large studies can finish in one
    array. Hamilton ``shared`` MaxTime is **3 days** — walls must not exceed that
    or Slurm holds the job with ``PartitionTimeLimit``. Override with
    ``NPL_HAMILTON_OPT_TIME_LIMIT`` (Slurm ``-t`` syntax, e.g. ``3-0:0``).
    """
    if kind == "single":
        return {"cpus": 2, "mem": "8G", "time_limit": "1:0:0", "partition": "shared"}
    pts = max(1, int(n_points or 8))
    if kind in (
        "optimisation_sampling",
        "optimisation_batch",
        "optimisation_map",
        "optimisation_confirm",
        "optimisation_smooth_confirm",
        "optimisation_robustness",
    ):
        env_wall = (os.environ.get("NPL_HAMILTON_OPT_TIME_LIMIT") or "").strip()
        if env_wall:
            wall = env_wall
        elif "map" in kind or "confirm" in kind or "robust" in kind:
            wall = "2-0:0"  # 2 days
        else:
            # shared partition MaxTime=3-00:00:00 (5d requests sit PENDING forever)
            wall = "3-0:0"
        return {
            "cpus": 1,
            "mem": "8G",
            "time_limit": wall,
            "partition": "shared",
        }
    soft = DEFAULT_HAMILTON_PARALLEL
    cpus = min(soft, max(4, pts))
    return {
        "cpus": cpus,
        "mem": hamilton_mem_for_cpus(cpus),
        "time_limit": "4:0:0",
        "partition": "shared",
    }


def local_cpu_capacity(*, reserve: int = 1) -> int:
    """Logical CPUs usable for local process pools (leave a little for the UI/OS)."""
    total = max(1, int(os.cpu_count() or 1))
    return max(1, total - max(0, int(reserve)))


def resolve_local_workers(
    n_points: int,
    n_workers: int | None = None,
    *,
    soft_cap: int = DEFAULT_HAMILTON_PARALLEL,
    hard_cap: int = MAX_SWEEP_WORKERS,
    reserve: int = 1,
) -> int:
    """Local pool width: use available machine capacity up to a maximum.

    ``n_workers`` is an optional ceiling (toolbar Workers). When omitted, use
    all usable local CPUs (minus a small UI/OS reserve), capped by case count.
    """
    del soft_cap  # kept for call-site compatibility with Hamilton helpers
    pts = max(1, int(n_points) if n_points and n_points > 0 else 1)
    avail = local_cpu_capacity(reserve=reserve)
    ceiling = min(hard_cap, pts, avail)
    if n_workers is not None:
        ceiling = min(ceiling, max(1, int(n_workers)))
    return max(1, ceiling)


def clamp_n_workers(n: int | None, *, n_points: int | None = None) -> int | None:
    """Clamp optional user worker count to 1..MAX_SWEEP_WORKERS (and ≤ n_points)."""
    if n is None:
        return None
    want = max(1, min(MAX_SWEEP_WORKERS, int(n)))
    if n_points is not None and n_points > 0:
        want = min(want, int(n_points))
    return want


def resolve_flexible_cpus(
    requested: int,
    *,
    n_points: int | None = None,
    idle_cpus: int | None = None,
    user_max: int | None = None,
    soft_cap: int = DEFAULT_HAMILTON_PARALLEL,
    hard_cap: int = MAX_SWEEP_WORKERS,
    startable_cap: int = STARTABLE_HAMILTON_PARALLEL,
    min_cpus: int = 4,
    reserve: int = 16,
) -> tuple[int, str]:
    """Choose Slurm ``-c`` from live idle capacity.

    Uses free capacity on a node, but caps the bite so the job is likely to
    *start* on ``shared`` (near-full-node requests often sit PENDING/Resources).
    Remaining cases still run in-pool.
    """
    pts = max(1, int(n_points) if n_points and n_points > 0 else int(requested) or 1)
    ceiling = min(hard_cap, pts)
    um = int(user_max) if user_max is not None and int(user_max) > 0 else None
    if um is not None and um > soft_cap:
        ceiling = min(ceiling, um)

    # Always prefer a startable bite on shared (full-node asks often PENDING).
    # user_max only lowers the ceiling; it does not force a near-full node grab.
    take_cap = startable_cap

    if idle_cpus is not None and idle_cpus >= 0:
        # Leave free cores so shared can place the allocation (sinfo idle races).
        headroom = max(int(reserve), int(0.15 * int(idle_cpus)))
        usable = max(0, int(idle_cpus) - headroom)
        if usable >= min_cpus:
            fitted = max(min_cpus, min(ceiling, usable, take_cap))
            return (
                fitted,
                f"flexible: startable share of capacity -> {fitted} cores "
                f"(idle~{idle_cpus}, usable~{usable}, take_cap {take_cap}, "
                f"ceiling {ceiling}, cases {pts})",
            )
        modest = min(ceiling, soft_cap, take_cap, max(min_cpus, usable or min_cpus))
        return (
            modest,
            f"flexible: idle~{idle_cpus} (tight) -> requesting {modest} cores "
            f"for a smaller queue slot (ceiling {ceiling})",
        )

    fallback = min(ceiling, soft_cap, take_cap)
    return fallback, f"using {fallback} cores (no idle probe; ceiling {ceiling})"

