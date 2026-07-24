"""Operating-point grids and decision-space sampling (LHS / Sobol / factorial)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import qmc

from noble_loop.optimisation.schema import (
    DecisionVariable,
    MapAxes,
    OperatingMode,
    OptimisationStudy,
    SamplingMethod,
)
from noble_loop.optimisation.variables import (
    apply_fixed_valve_durations,
    effective_free_bounds,
    free_decision_variables,
)


def speed_load_grid(axes: MapAxes) -> list[tuple[float, float]]:
    """Rectangular speed × load grid, optionally clipped by load envelope."""
    speeds = np.linspace(axes.speed_rpm_min, axes.speed_rpm_max, int(axes.speed_rpm_n))
    loads = np.linspace(axes.load_min, axes.load_max, int(axes.load_n))
    pts: list[tuple[float, float]] = []
    for n in speeds:
        n_f = float(n)
        load_cap = _envelope_load_max(axes, n_f)
        for L in loads:
            L_f = float(L)
            if load_cap is not None and L_f > load_cap + 1e-9:
                continue
            pts.append((n_f, L_f))
    return pts


def _envelope_load_max(axes: MapAxes, speed_rpm: float) -> float | None:
    env = axes.load_envelope or []
    if not env:
        return None
    xs = sorted(float(e["speed_rpm"]) for e in env if "speed_rpm" in e and "load_max" in e)
    ys = [
        float(e["load_max"])
        for e in sorted(env, key=lambda d: float(d.get("speed_rpm", 0)))
        if "speed_rpm" in e and "load_max" in e
    ]
    if not xs:
        return None
    return float(np.interp(speed_rpm, xs, ys))


def operating_points(study: OptimisationStudy) -> list[tuple[float, float]]:
    if study.operating_mode == OperatingMode.SINGLE_POINT:
        if study.selected_points:
            p = study.selected_points[0]
            return [(float(p["speed_rpm"]), float(p.get("load_value", p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0)))))]
        mid_n = 0.5 * (study.map_axes.speed_rpm_min + study.map_axes.speed_rpm_max)
        mid_l = 0.5 * (study.map_axes.load_min + study.map_axes.load_max)
        return [(mid_n, mid_l)]
    if study.operating_mode == OperatingMode.SELECTED_POINTS:
        return [
            (float(p["speed_rpm"]), float(p.get("load_value", p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0)))))
            for p in study.selected_points
        ]
    return speed_load_grid(study.map_axes)


def sample_decision_space(
    variables: list[DecisionVariable],
    *,
    n_samples: int,
    method: SamplingMethod,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Sample only free continuous variables within [lower, upper].

    Valve close events (IVC/EVC) are not sampled independently when the matching
    open event is enabled — they are filled at fixed baseline duration.
    """
    enabled = free_decision_variables(variables)
    if not enabled:
        return [{} for _ in range(max(1, n_samples))]
    dim = len(enabled)
    bounds = [effective_free_bounds(v, variables) for v in enabled]
    lows = np.array([b[0] for b in bounds])
    ups = np.array([b[1] for b in bounds])
    n = max(1, int(n_samples))

    if method == SamplingMethod.FULL_FACTORIAL:
        # Cap factorial explosion: 3 levels per dim, truncate to n
        levels = 3 if dim <= 3 else 2
        grids = [np.linspace(lows[i], ups[i], levels) for i in range(dim)]
        mesh = np.meshgrid(*grids, indexing="ij")
        pts = np.column_stack([m.ravel() for m in mesh])
        if len(pts) > n:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(pts), size=n, replace=False)
            pts = pts[idx]
        unit = pts
    elif method == SamplingMethod.SOBOL:
        eng = qmc.Sobol(d=dim, scramble=True, seed=seed)
        # Sobol prefers power-of-2; take next power then trim
        m = int(np.ceil(np.log2(max(n, 2))))
        raw = eng.random_base2(m=m)[:n]
        unit = qmc.scale(raw, lows, ups)
    else:
        # Latin hypercube (default); adaptive uses LHS for the initial batch
        eng = qmc.LatinHypercube(d=dim, seed=seed)
        raw = eng.random(n=n)
        unit = qmc.scale(raw, lows, ups)

    rows: list[dict[str, float]] = []
    for row in unit:
        d = {enabled[i].key: float(row[i]) for i in range(dim)}
        rows.append(apply_fixed_valve_durations(d, variables))
    return rows


def adaptive_infill(
    variables: list[DecisionVariable],
    existing: list[dict[str, float]],
    *,
    n_new: int,
    seed: int = 42,
    uncertainty_scores: list[float] | None = None,
) -> list[dict[str, float]]:
    """Sequential infill: prefer high-uncertainty regions, else maximin LHS.

    ``uncertainty_scores`` align with ``existing`` when provided (higher ⇒ more
    samples nearby). Falls back to space-filling LHS away from existing points.
    """
    enabled = free_decision_variables(variables)
    if not enabled or n_new <= 0:
        return []
    dim = len(enabled)
    bounds = [effective_free_bounds(v, variables) for v in enabled]
    lows = np.array([b[0] for b in bounds])
    ups = np.array([b[1] for b in bounds])
    rng = np.random.default_rng(seed)
    # Candidate pool
    eng = qmc.LatinHypercube(d=dim, seed=seed + 17)
    cand = qmc.scale(eng.random(n=max(n_new * 20, 40)), lows, ups)
    if not existing:
        idx = rng.choice(len(cand), size=min(n_new, len(cand)), replace=False)
        return [
            apply_fixed_valve_durations(
                {enabled[i].key: float(cand[j, i]) for i in range(dim)},
                variables,
            )
            for j in idx
        ]

    exist = np.asarray(
        [[float(e.get(v.key, 0.5 * (lows[i] + ups[i]))) for i, v in enumerate(enabled)] for e in existing],
        dtype=float,
    )
    # Normalise
    span = np.maximum(ups - lows, 1e-12)
    exist_n = (exist - lows) / span
    cand_n = (cand - lows) / span
    chosen: list[int] = []
    scores = np.asarray(uncertainty_scores or [], dtype=float)
    for _ in range(n_new):
        # Distance to nearest existing (+ already chosen)
        pool = exist_n if not chosen else np.vstack([exist_n, cand_n[chosen]])
        dmin = np.min(
            np.linalg.norm(cand_n[:, None, :] - pool[None, :, :], axis=2), axis=1
        )
        # Boost candidates near high-uncertainty existing points
        boost = np.zeros(len(cand))
        if len(scores) == len(exist):
            for j, sc in enumerate(scores):
                boost += float(sc) * np.exp(
                    -8.0 * np.linalg.norm(cand_n - exist_n[j], axis=1) ** 2
                )
        rank = dmin + 0.25 * boost
        rank[chosen] = -np.inf
        j = int(np.argmax(rank))
        chosen.append(j)
    return [
        apply_fixed_valve_durations(
            {enabled[i].key: float(cand[j, i]) for i in range(dim)},
            variables,
        )
        for j in chosen
    ]


def build_sample_plan(study: OptimisationStudy) -> list[dict[str, Any]]:
    """Cartesian product of operating points × decision samples (or per-point)."""
    ops = operating_points(study)
    decisions = sample_decision_space(
        study.variables,
        n_samples=study.n_samples,
        method=study.sampling_method,
        seed=study.random_seed,
    )
    # For map mode: sample decision space once and apply at every op point
    # → n_ops * n_samples cases. Cap via study.n_samples meaning total budget
    # when operating_mode is COMPLETE_MAP: distribute samples across map.
    plan: list[dict[str, Any]] = []
    if study.operating_mode == OperatingMode.COMPLETE_MAP and len(ops) > 1:
        # n_samples is total engine cases; allocate roughly evenly
        n_total = max(len(ops), int(study.n_samples))
        # One decision draw per case, cycling map points
        decisions = sample_decision_space(
            study.variables,
            n_samples=n_total,
            method=study.sampling_method,
            seed=study.random_seed,
        )
        for i, dec in enumerate(decisions):
            n_rpm, load = ops[i % len(ops)]
            plan.append({"speed_rpm": n_rpm, "load_value": load, "decision": dec})
        return plan

    for n_rpm, load in ops:
        for dec in decisions:
            plan.append({"speed_rpm": n_rpm, "load_value": load, "decision": dict(dec)})
    return plan
