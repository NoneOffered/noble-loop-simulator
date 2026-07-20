"""Helpers for mixture-composition checks at component boundaries."""

from __future__ import annotations

import numpy as np

from noble_loop.engine import Engine, SimulationResult
from ui.sweep_runner import STOICH_O2_PER_H2_MASS

Reactants = ("H2", "O2")
Tracked = Reactants + ("H2O", "AR", "HO2", "CO2", "N2")

_MIN_FLOW_KG_S = 1e-6
_MIN_REACTANT_Y = 1e-4
_PHI_RTOL = 0.08


def phi_mass(Y: dict[str, float]) -> float:
    """φ from mass fractions: 1.0 when m_O₂/m_H₂ = 8."""
    h2 = float(Y.get("H2", 0.0))
    o2 = float(Y.get("O2", 0.0))
    if h2 < 1e-15 and o2 < 1e-15:
        return float("nan")
    if o2 < 1e-15:
        return float("inf")
    return h2 * STOICH_O2_PER_H2_MASS / o2


def y_sum(Y: dict[str, float]) -> float:
    return float(sum(max(0.0, float(v)) for v in Y.values()))


def y_at_index(species_history: dict[str, list[float]], idx: int) -> dict[str, float]:
    return {
        sp: float(series[idx])
        for sp, series in species_history.items()
        if len(series) > idx
    }


def y_from_manifold_hist(Y_hist: dict[str, list[float]], idx: int) -> dict[str, float]:
    return {sp: float(series[idx]) for sp, series in Y_hist.items() if len(series) > idx}


def nearest_index(values: list[float] | np.ndarray, target: float) -> int:
    arr = np.asarray(values, dtype=float)
    return int(np.argmin(np.abs(arr - (target % 720.0))))


def nearest_global_index(
    global_theta: list[float] | np.ndarray, target: float
) -> int:
    arr = np.asarray(global_theta, dtype=float)
    return int(np.argmin(np.abs(arr - target)))


def sample_cylinder_at_local(cyl, local_deg: float) -> dict[str, float]:
    idx = nearest_index(cyl.history["theta_local"], local_deg)
    return y_at_index(cyl.species_history, idx)


def intake_only_indices(cyl, *, ivo: float, ivc: float) -> list[int]:
    loc = np.asarray(cyl.history["theta_local"], dtype=float)
    mdot_i = np.asarray(cyl.history["mdot_int"], dtype=float)
    mdot_e = np.asarray(cyl.history["mdot_exh"], dtype=float)
    if ivo <= ivc:
        stroke = (loc >= ivo) & (loc <= ivc)
    else:
        stroke = (loc >= ivo) | (loc <= ivc)
    mask = stroke & (mdot_i > _MIN_FLOW_KG_S) & (mdot_e <= _MIN_FLOW_KG_S)
    return list(np.where(mask)[0])


def exhaust_only_indices(cyl, *, evo: float, evc: float) -> list[int]:
    loc = np.asarray(cyl.history["theta_local"], dtype=float)
    mdot_i = np.asarray(cyl.history["mdot_int"], dtype=float)
    mdot_e = np.asarray(cyl.history["mdot_exh"], dtype=float)
    if evo <= evc:
        stroke = (loc >= evo) & (loc <= evc)
    else:
        stroke = (loc >= evo) | (loc <= evc)
    mask = stroke & (mdot_e > _MIN_FLOW_KG_S) & (mdot_i <= _MIN_FLOW_KG_S)
    return list(np.where(mask)[0])


def im_index_for_cylinder(result: SimulationResult, cyl, cyl_idx: int) -> int:
    th_g = cyl.history["theta_global"][cyl_idx]
    th_im = result.intake_manifold_history["theta"]
    return nearest_global_index(th_im, th_g)


def em_index_for_cylinder(result: SimulationResult, cyl, cyl_idx: int) -> int:
    th_g = cyl.history["theta_global"][cyl_idx]
    th_em = result.exhaust_manifold_history["theta"]
    return nearest_global_index(th_em, th_g)


def injector_mdots(engine: Engine) -> tuple[float, float]:
    h2 = 0.0
    o2 = 0.0
    for inj in engine.injector_runtime:
        if not inj.enabled or inj.target != "intake_manifold":
            continue
        if float(inj.Y.get("H2", 0.0)) > 0.9:
            h2 += float(inj.mdot_kg_s)
        if float(inj.Y.get("O2", 0.0)) > 0.9:
            o2 += float(inj.mdot_kg_s)
    return h2, o2


def cycle_mean_Y(hist: dict[str, list[float]]) -> dict[str, float]:
    return {
        sp: float(np.mean(np.asarray(series, dtype=float)))
        for sp, series in hist.items()
        if series
    }
