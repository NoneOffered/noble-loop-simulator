"""Map continuity: neighbour-gradient limits and Laplacian smoothing."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.optimisation.schema import DecisionVariable, MapCell
from noble_loop.optimisation.variables import (
    apply_fixed_valve_durations,
    free_decision_variables,
)


def _grid_index(cells: list[MapCell]) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    speeds = sorted({c.speed_rpm for c in cells})
    loads = sorted({c.load_value for c in cells})
    s_i = {v: i for i, v in enumerate(speeds)}
    l_i = {v: i for i, v in enumerate(loads)}
    index = {}
    for k, c in enumerate(cells):
        index[(s_i[c.speed_rpm], l_i[c.load_value])] = k
    return np.asarray(speeds), np.asarray(loads), index


def neighbour_gradient_violations(
    cells: list[MapCell],
    variables: list[DecisionVariable],
    *,
    use: str = "raw",
) -> list[dict[str, Any]]:
    """Report adjacent-cell deltas that exceed max_neighbour_delta."""
    enabled = free_decision_variables(variables)
    speeds, loads, index = _grid_index(cells)
    violations: list[dict[str, Any]] = []
    for v in enabled:
        limit = v.max_neighbour_delta
        if limit is None:
            continue
        for (si, li), k in index.items():
            for dsi, dli in ((1, 0), (0, 1)):
                key2 = (si + dsi, li + dli)
                if key2 not in index:
                    continue
                c1, c2 = cells[k], cells[index[key2]]
                d1 = c1.decision_raw if use == "raw" else (
                    c1.decision_smoothed or c1.decision_raw
                )
                d2 = c2.decision_raw if use == "raw" else (
                    c2.decision_smoothed or c2.decision_raw
                )
                if v.key not in d1 or v.key not in d2:
                    continue
                delta = abs(float(d1[v.key]) - float(d2[v.key]))
                if delta > float(limit) + 1e-9:
                    violations.append(
                        {
                            "variable": v.key,
                            "delta": delta,
                            "limit": float(limit),
                            "from": {"speed_rpm": c1.speed_rpm, "load_value": c1.load_value},
                            "to": {"speed_rpm": c2.speed_rpm, "load_value": c2.load_value},
                        }
                    )
    return violations


def smooth_map_cells(
    cells: list[MapCell],
    variables: list[DecisionVariable],
    *,
    iterations: int = 8,
    relax: float = 0.35,
) -> list[MapCell]:
    """Laplacian smooth of decision maps without mutating decision_raw.

    Stores result in ``decision_smoothed``. Applies hard neighbour caps after
    smoothing when ``max_neighbour_delta`` is set.
    """
    if not cells:
        return cells
    enabled = free_decision_variables(variables)
    keys = [v.key for v in enabled]
    speeds, loads, index = _grid_index(cells)
    # Working arrays
    fields: dict[str, np.ndarray] = {}
    n_s, n_l = len(speeds), len(loads)
    for key in keys:
        arr = np.full((n_s, n_l), np.nan)
        for (si, li), k in index.items():
            raw = cells[k].decision_raw
            if key in raw:
                arr[si, li] = float(raw[key])
        fields[key] = arr

    for _ in range(max(1, iterations)):
        for key in keys:
            arr = fields[key]
            new = arr.copy()
            for si in range(n_s):
                for li in range(n_l):
                    if np.isnan(arr[si, li]):
                        continue
                    neigh = []
                    for dsi, dli in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        sj, lj = si + dsi, li + dli
                        if 0 <= sj < n_s and 0 <= lj < n_l and not np.isnan(arr[sj, lj]):
                            neigh.append(arr[sj, lj])
                    if not neigh:
                        continue
                    target = float(np.mean(neigh))
                    new[si, li] = (1.0 - relax) * arr[si, li] + relax * target
            fields[key] = new

    # Enforce neighbour gradient limits by clamping toward neighbour mean
    for v in enabled:
        if v.max_neighbour_delta is None:
            continue
        lim = float(v.max_neighbour_delta)
        arr = fields[v.key]
        for (si, li), _k in index.items():
            for dsi, dli in ((1, 0), (0, 1)):
                sj, lj = si + dsi, li + dli
                if not (0 <= sj < n_s and 0 <= lj < n_l):
                    continue
                if np.isnan(arr[si, li]) or np.isnan(arr[sj, lj]):
                    continue
                delta = arr[sj, lj] - arr[si, li]
                if abs(delta) > lim:
                    mid = 0.5 * (arr[si, li] + arr[sj, lj])
                    half = 0.5 * lim * np.sign(delta)
                    arr[si, li] = mid - half
                    arr[sj, lj] = mid + half
        fields[v.key] = arr

    out: list[MapCell] = []
    for (si, li), k in index.items():
        c = cells[k]
        smoothed = {
            key: float(fields[key][si, li])
            for key in keys
            if not np.isnan(fields[key][si, li])
        }
        smoothed = apply_fixed_valve_durations(smoothed, variables)
        # Never overwrite raw
        out.append(
            c.model_copy(
                update={
                    "decision_smoothed": smoothed,
                    "decision_raw": dict(c.decision_raw),
                }
            )
        )
    return out
