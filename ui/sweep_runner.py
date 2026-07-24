"""Operating-point mutations and parameter-sweep helpers for the Streamlit UI.

Load = O₂ mass injected per engine cycle [g/cycle]; H₂ is stoichiometric:

    ṁ_H₂ = ṁ_O₂ / 8    (mass; H₂ + ½ O₂ → H₂O)
    ṁ_O₂ [g/s] = m_O₂ [g/cycle] × N [rpm] / 120

Rates are held fixed during the run (``fixed_injection_mdot``) at the ṁ that
delivers the requested per-cycle dose at the operating speed. Legacy absolute
``mdot_o2_g_s`` inputs remain supported. Helpers that size injectors from an
intake-stream O₂ mass % are retained for tests.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from math import pi
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noble_loop.plotting import figure_size, stamp_figure

from noble_loop.config import SimulatorConfig
from noble_loop.diagnostics import engine_performance, export_sweep_point_ca, resolve_run_wiebe_params
from noble_loop.engine import Engine, SimulationResult


ProgressFn = Callable[[str], None] | None

# Former full-load absolute rate [g/s]; kept for captions / legacy conversion.
STANDARD_O2_MDOT_G_S = 13.0
# Speed at which STANDARD_O2_MDOT_G_S defined "full load" → per-cycle dose.
REFERENCE_SPEED_RPM_FOR_STANDARD_LOAD = 2000.0
# Canonical full-load O₂ dose [g/cycle] (≡ 13 g/s at 2000 rpm).
STANDARD_O2_G_CYCLE = (
    STANDARD_O2_MDOT_G_S * 120.0 / REFERENCE_SPEED_RPM_FOR_STANDARD_LOAD
)  # 0.78
# Legacy full-load definition (intake-stream O₂ mass %)
STANDARD_O2_MASS_PCT = 20.0
PA_PER_BAR = 1.0e5
STANDARD_ATM_BAR = 1.01325

# Initial sealed-loop fill (IM, EM, condenser, cylinders) — pure argon working fluid
PURE_AR_LOOP_COMPOSITION: dict[str, float] = {"AR": 1.0}

# H2 + 1/2 O2 → H2O : m_O2 / m_H2 = 32/4 = 8
STOICH_O2_PER_H2_MASS = 8.0
_R_UNIV = 8314.462618  # J/(kmol·K)
_MW = {"AR": 39.948, "O2": 31.9988, "H2": 2.01588}


def intake_pressure_bar(pressure_Pa: float) -> float:
    return float(pressure_Pa) / PA_PER_BAR


def intake_pressure_from_bar(pressure_bar: float) -> float:
    return float(pressure_bar) * PA_PER_BAR


def intake_temperature_celsius(temperature_K: float) -> float:
    return float(temperature_K) - 273.15


def intake_temperature_from_celsius(temperature_C: float) -> float:
    return float(temperature_C) + 273.15


def total_displacement_m3(cfg: SimulatorConfig) -> float:
    g = cfg.geometry
    v_one = 0.25 * pi * float(g.bore_m) ** 2 * float(g.stroke_m)
    return v_one * int(cfg.engine.n_cylinders)


def sealed_loop_volume_m3(cfg: SimulatorConfig) -> float:
    """Approximate sealed CV volume (manifolds + condenser + mean cylinder)."""
    g = cfg.geometry
    v_swept = 0.25 * pi * float(g.bore_m) ** 2 * float(g.stroke_m)
    v_clear = v_swept / (float(g.compression_ratio) - 1.0)
    v_cyl_mean = v_clear + 0.5 * v_swept
    n = int(cfg.engine.n_cylinders)
    cd_vol = cfg.condenser.volume_m3 if cfg.condenser.enabled else 0.0
    return (
        float(cfg.pipes.intake_manifold_volume_m3)
        + float(cfg.pipes.exhaust_manifold_volume_m3)
        + float(cd_vol)
        + n * v_cyl_mean
    )


def loop_inventory_mass_kg(
    cfg: SimulatorConfig,
    *,
    pressure_Pa: float | None = None,
    temperature_K: float | None = None,
) -> float:
    """Nominal Ar inventory mass for the sealed loop at fill P/T."""
    P = float(pressure_Pa if pressure_Pa is not None else cfg.thermo.intake_pressure_Pa)
    T = float(temperature_K if temperature_K is not None else cfg.thermo.intake_temperature_K)
    R_ar = _R_UNIV / _MW["AR"]
    rho = P / (R_ar * T)
    return float(rho * sealed_loop_volume_m3(cfg))


def argon_reference_mdot(
    cfg: SimulatorConfig,
    *,
    speed_rpm: float | None = None,
    pressure_Pa: float | None = None,
    temperature_K: float | None = None,
) -> float:
    """Reference Ar mass throughput [kg/s] at intake P,T over V_d · cycle rate."""
    rpm = float(cfg.engine.speed_rpm if speed_rpm is None else speed_rpm)
    P = float(cfg.thermo.intake_pressure_Pa if pressure_Pa is None else pressure_Pa)
    T = float(cfg.thermo.intake_temperature_K if temperature_K is None else temperature_K)
    R_ar = _R_UNIV / _MW["AR"]
    rho_ar = P / (R_ar * T)
    return float(rho_ar * total_displacement_m3(cfg) * (rpm / 120.0))


def o2_mass_pct_to_o2_ar_ratio(o2_mass_pct: float) -> float:
    """Convert O₂ mass % in (O₂+Ar) to m_O2/m_Ar."""
    y = float(o2_mass_pct) / 100.0
    if y <= 0.0:
        return 0.0
    if y >= 0.999:
        y = 0.999
    return y / (1.0 - y)


def o2_ar_ratio_to_o2_mass_pct(o2_ar_mass_ratio: float) -> float:
    """Convert m_O2/m_Ar to O₂ mass % in (O₂+Ar)."""
    r = float(max(o2_ar_mass_ratio, 0.0))
    return 100.0 * r / (1.0 + r)


def reference_o2_mdot_at_standard(_cfg: SimulatorConfig | None = None) -> float:
    """Canonical full-load O₂ injector rate [kg/s] at the reference speed."""
    return float(STANDARD_O2_MDOT_G_S) / 1000.0


def cycle_period_s(speed_rpm: float) -> float:
    """Four-stroke cycle period [s] from engine speed [rpm]."""
    return 120.0 / float(max(speed_rpm, 1e-9))


def o2_g_s_from_g_cycle(m_o2_g_cycle: float, speed_rpm: float) -> float:
    """Convert O₂ dose [g/cycle] → continuous injector rate [g/s]."""
    return float(max(m_o2_g_cycle, 0.0)) / cycle_period_s(speed_rpm)


def o2_g_cycle_from_g_s(mdot_o2_g_s: float, speed_rpm: float) -> float:
    """Convert continuous O₂ rate [g/s] → dose [g/cycle] at ``speed_rpm``."""
    return float(max(mdot_o2_g_s, 0.0)) * cycle_period_s(speed_rpm)


def resolve_o2_load(
    *,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
) -> tuple[float, float]:
    """Return ``(m_o2_g_cycle, mdot_o2_g_s)``. Prefer per-cycle load when both given."""
    if m_o2_g_cycle is not None:
        g_cyc = float(max(m_o2_g_cycle, 0.0))
        return g_cyc, o2_g_s_from_g_cycle(g_cyc, speed_rpm)
    if mdot_o2_g_s is not None:
        g_s = float(max(mdot_o2_g_s, 0.0))
        return o2_g_cycle_from_g_s(g_s, speed_rpm), g_s
    raise ValueError("Need m_o2_g_cycle or mdot_o2_g_s")


def mdots_from_o2_mdot_g_s(
    mdot_o2_g_s: float,
    *,
    stoich_o2_per_h2: float = STOICH_O2_PER_H2_MASS,
) -> tuple[float, float]:
    """Return (ṁ_H₂, ṁ_O₂) [kg/s] for fixed O₂ rate [g/s] and stoich H₂."""
    m_o2 = float(max(mdot_o2_g_s, 0.0)) / 1000.0
    if m_o2 <= 0.0:
        return 0.0, 0.0
    return m_o2 / float(stoich_o2_per_h2), m_o2


def mdots_from_o2_g_cycle(
    m_o2_g_cycle: float,
    speed_rpm: float,
    *,
    stoich_o2_per_h2: float = STOICH_O2_PER_H2_MASS,
) -> tuple[float, float]:
    """Return (ṁ_H₂, ṁ_O₂) [kg/s] for O₂ dose [g/cycle] at ``speed_rpm``."""
    return mdots_from_o2_mdot_g_s(
        o2_g_s_from_g_cycle(m_o2_g_cycle, speed_rpm),
        stoich_o2_per_h2=stoich_o2_per_h2,
    )


def mdots_from_load(
    cfg: SimulatorConfig,
    load_o2_g_cycle: float,
    *,
    speed_rpm: float | None = None,
    pressure_Pa: float | None = None,
    temperature_K: float | None = None,
    **_ignored: Any,
) -> tuple[float, float, float]:
    """Return (ṁ_H₂, ṁ_O₂, ṁ_loop) for O₂ load [g/cycle].

    ``ṁ_loop`` is the reference Ar throughput (caption / diagnostics only);
    injector rates do not scale with it.
    """
    rpm = float(speed_rpm if speed_rpm is not None else cfg.engine.speed_rpm)
    mdot_h2, mdot_o2 = mdots_from_o2_g_cycle(load_o2_g_cycle, rpm)
    mdot_loop = argon_reference_mdot(
        cfg,
        speed_rpm=rpm,
        pressure_Pa=pressure_Pa,
        temperature_K=temperature_K,
    )
    return mdot_h2, mdot_o2, mdot_loop


def o2_mass_fraction_in_intake_flow(
    mdot_h2: float,
    mdot_o2: float,
    mdot_loop: float,
) -> float:
    """Achieved O₂ mass % in combined intake flow (loop + O₂ + H₂)."""
    total = float(mdot_loop) + float(mdot_o2) + float(mdot_h2)
    if total <= 0.0:
        return 0.0
    return 100.0 * float(mdot_o2) / total


def mdots_from_o2_mass_pct(
    cfg: SimulatorConfig,
    o2_mass_pct: float,
    *,
    speed_rpm: float | None = None,
    pressure_Pa: float | None = None,
    temperature_K: float | None = None,
) -> tuple[float, float, float]:
    """Return (ṁ_H₂, ṁ_O₂, ṁ_loop) for dry-recycle open-loop O₂-% setpoint (legacy).

    Assumes recycle is O₂-free argon at ``argon_reference_mdot``. Runtime gas
    exchange **tops up** against actual recycle O₂ so the combined intake stream
    (recycle + injectors) hits the same O₂ mass fraction without double-counting.

    ``pressure_Pa`` / ``temperature_K`` override ``cfg.thermo`` so setpoints can be
    sized at the intended loop fill before those fields are written onto ``cfg``.
    """
    from noble_loop.injection import mdots_topup_o2_target

    y = float(max(o2_mass_pct, 0.0)) / 100.0
    mdot_loop = argon_reference_mdot(
        cfg,
        speed_rpm=speed_rpm,
        pressure_Pa=pressure_Pa,
        temperature_K=temperature_K,
    )
    mdot_h2, mdot_o2 = mdots_topup_o2_target(mdot_loop, 0.0, y)
    return mdot_h2, mdot_o2, mdot_loop


def _apply_injector_mdots(
    cfg: SimulatorConfig,
    mdot_h2: float,
    mdot_o2: float,
) -> SimulatorConfig:
    from noble_loop.injection import (
        ensure_timed_cylinder_injection,
        is_cylinder_connected_target,
    )

    rpm = float(cfg.engine.speed_rpm)
    new_injs = []
    for inj in cfg.injections:
        is_h2 = inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower()
        is_o2 = inj.composition.get("O2", 0.0) >= 0.5 or "o2" in inj.id.lower()
        if is_h2 or is_o2:
            mdot = float(mdot_h2 if is_h2 else mdot_o2)
            if is_cylinder_connected_target(inj.target):
                upd = ensure_timed_cylinder_injection(
                    target=inj.target,
                    mdot_kg_s=mdot,
                    pulse_mass_kg=0.0,
                    pulse_start_deg=inj.pulse_start_deg,
                    pulse_duration_deg=inj.pulse_duration_deg,
                    angle_basis=inj.angle_basis,
                    speed_rpm=rpm,
                )
                new_injs.append(inj.model_copy(update=upd))
            else:
                new_injs.append(
                    inj.model_copy(update={"mdot_kg_s": mdot, "pulse_mass_kg": 0.0})
                )
        else:
            new_injs.append(inj)
    return cfg.model_copy(update={"injections": new_injs})


def mdots_topup_o2_target(
    mdot_recycle: float,
    y_o2_recycle: float,
    y_o2_target: float,
    *,
    y_h2_recycle: float = 0.0,
    stoich_o2_per_h2: float = STOICH_O2_PER_H2_MASS,
) -> tuple[float, float]:
    """UI re-export of :func:`noble_loop.injection.mdots_topup_o2_target`."""
    from noble_loop.injection import mdots_topup_o2_target as _topup

    return _topup(
        mdot_recycle,
        y_o2_recycle,
        y_o2_target,
        y_h2_recycle=y_h2_recycle,
        stoich_o2_per_h2=stoich_o2_per_h2,
    )


def mdots_from_o2_ar_ratio(
    cfg: SimulatorConfig,
    o2_ar_mass_ratio: float,
    *,
    speed_rpm: float | None = None,
) -> tuple[float, float, float]:
    pct = o2_ar_ratio_to_o2_mass_pct(o2_ar_mass_ratio)
    return mdots_from_o2_mass_pct(cfg, pct, speed_rpm=speed_rpm)


def composition_from_o2_mass_pct(
    o2_mass_pct: float, *, with_stoich_h2: bool = False
) -> dict[str, float]:
    """Mole fractions for O₂/Ar oxidizer at given O₂ mass % (optional stoich H₂)."""
    r = o2_mass_pct_to_o2_ar_ratio(o2_mass_pct)
    masses: dict[str, float] = {"AR": 1.0, "O2": r}
    if with_stoich_h2 and r > 0.0:
        masses["H2"] = r / STOICH_O2_PER_H2_MASS
    moles = {sp: masses[sp] / _MW[sp] for sp in masses}
    ntot = sum(moles.values())
    if ntot <= 0.0:
        return {"AR": 1.0}
    return {sp: moles[sp] / ntot for sp in moles}


def composition_from_o2_ar_ratio(o2_ar_mass_ratio: float) -> dict[str, float]:
    return composition_from_o2_mass_pct(o2_ar_ratio_to_o2_mass_pct(o2_ar_mass_ratio))


def apply_operating_point(
    cfg: SimulatorConfig,
    *,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    o2_mass_pct: float | None = None,
    o2_ar_mass_ratio: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    spark_timing_deg_aTDC: float | None = None,
    compression_ratio: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    stop_on_convergence: bool | None = None,
    injection_avg_cycles: int | None = None,
    sync_initial_composition: bool = True,
) -> SimulatorConfig:
    """Deep-copy config with speed / load / loop fill / numerics overrides.

    Prefer ``m_o2_g_cycle`` (O₂ mass per cycle, stoich H₂). Continuous injector
    rates are set so the integrated dose over one cycle matches that request at
    ``speed_rpm``. Legacy ``mdot_o2_g_s`` (absolute rate) and ``o2_mass_pct`` /
    ``o2_ar_mass_ratio`` remain supported.
    """
    out = cfg.model_copy(deep=True)

    if mdot_o2_g_s is None and m_o2_g_cycle is None and o2_mass_pct is None and o2_ar_mass_ratio is not None:
        o2_mass_pct = o2_ar_ratio_to_o2_mass_pct(o2_ar_mass_ratio)

    # Apply loop fill P/T *before* sizing injectors when using O₂-% (ṁ ∝ ρ).
    thermo_upd: dict[str, Any] = {}
    P_fill = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    if P_fill is not None:
        P_fill = float(P_fill)
        # Closed loop: uniform initial fill across IM, EM, condenser, and cylinders.
        thermo_upd["intake_pressure_Pa"] = P_fill
        thermo_upd["exhaust_pressure_Pa"] = P_fill
    if intake_temperature_K is not None:
        thermo_upd["intake_temperature_K"] = float(intake_temperature_K)
    if thermo_upd:
        out.thermo = out.thermo.model_copy(update=thermo_upd)

    if m_o2_g_cycle is not None or mdot_o2_g_s is not None:
        _g_cyc, g_s = resolve_o2_load(
            speed_rpm=float(speed_rpm),
            m_o2_g_cycle=m_o2_g_cycle,
            mdot_o2_g_s=None if m_o2_g_cycle is not None else mdot_o2_g_s,
        )
        mdot_h2, mdot_o2 = mdots_from_o2_mdot_g_s(g_s)
        out = _apply_injector_mdots(out, mdot_h2, mdot_o2)
        out = out.model_copy(update={"fixed_injection_mdot": True})
        if sync_initial_composition:
            x = dict(PURE_AR_LOOP_COMPOSITION)
            out.thermo = out.thermo.model_copy(
                update={
                    "intake_composition": x,
                    "exhaust_composition": dict(x),
                }
            )
    elif o2_mass_pct is not None:
        pct = float(o2_mass_pct)
        mdot_h2, mdot_o2, _mdot_loop = mdots_from_o2_mass_pct(
            out,
            pct,
            speed_rpm=float(speed_rpm),
        )
        out = _apply_injector_mdots(out, mdot_h2, mdot_o2)
        out = out.model_copy(update={"fixed_injection_mdot": False})
        if sync_initial_composition:
            x = dict(PURE_AR_LOOP_COMPOSITION)
            out.thermo = out.thermo.model_copy(
                update={
                    "intake_composition": x,
                    "exhaust_composition": dict(x),
                }
            )

    out.engine = out.engine.model_copy(update={"speed_rpm": float(speed_rpm)})

    if injection_avg_cycles is not None:
        out = out.model_copy(update={"injection_avg_cycles": int(injection_avg_cycles)})

    num_upd: dict[str, Any] = {}
    if max_cycles is not None:
        num_upd["max_cycles"] = int(max_cycles)
    if ca_step_deg is not None:
        num_upd["ca_step_deg"] = float(ca_step_deg)
    if stop_on_convergence is not None:
        num_upd["stop_on_convergence"] = bool(stop_on_convergence)
    if num_upd:
        out.numerics = out.numerics.model_copy(update=num_upd)

    if spark_timing_deg_aTDC is not None:
        out.combustion_placeholder = out.combustion_placeholder.model_copy(
            update={"spark_timing_deg_aTDC": float(spark_timing_deg_aTDC)}
        )
    if compression_ratio is not None:
        cr = float(compression_ratio)
        if cr <= 1.0:
            raise ValueError(f"compression_ratio must be > 1, got {cr}")
        out.geometry = out.geometry.model_copy(update={"compression_ratio": cr})

    from noble_loop.injection import apply_timed_injection_to_config_list

    out = out.model_copy(
        update={
            "injections": apply_timed_injection_to_config_list(
                list(out.injections),
                speed_rpm=float(out.engine.speed_rpm),
            )
        }
    )
    return out



def _section_update(model: Any, updates: Mapping[str, Any] | None) -> Any:
    """Copy a Pydantic model with only known fields from *updates*."""
    if not updates:
        return model
    allowed = set(model.model_fields.keys())
    upd = {k: v for k, v in updates.items() if k in allowed and v is not None}
    return model.model_copy(update=upd) if upd else model


def apply_ui_overrides(
    cfg: SimulatorConfig,
    overrides: Mapping[str, Any] | None,
) -> SimulatorConfig:
    """Deep-copy config with engine / condenser / HT / combustion / valve overrides.

    Expected keys (all optional)::

        geometry, condenser, heat_transfer, combustion_placeholder, autoignition,
        numerics, valves: {intake: {...}, exhaust: {...}},
        injection_temperature_K, exhaust_temperature_K
    """
    if not overrides:
        return cfg.model_copy(deep=True)
    out = cfg.model_copy(deep=True)

    if "geometry" in overrides:
        out.geometry = _section_update(out.geometry, overrides.get("geometry"))
    if "condenser" in overrides:
        out.condenser = _section_update(out.condenser, overrides.get("condenser"))
    if "heat_transfer" in overrides:
        out.heat_transfer = _section_update(
            out.heat_transfer, overrides.get("heat_transfer")
        )
    if "combustion_placeholder" in overrides:
        out.combustion_placeholder = _section_update(
            out.combustion_placeholder, overrides.get("combustion_placeholder")
        )
    if "autoignition" in overrides:
        out.autoignition = _section_update(out.autoignition, overrides.get("autoignition"))
    if "numerics" in overrides:
        out.numerics = _section_update(out.numerics, overrides.get("numerics"))

    valves_ov = overrides.get("valves")
    if isinstance(valves_ov, Mapping):
        intake_ov = valves_ov.get("intake")
        exhaust_ov = valves_ov.get("exhaust")
        v_upd: dict[str, Any] = {}
        if isinstance(intake_ov, Mapping):
            v_upd["intake"] = _section_update(out.valves.intake, intake_ov)
        if isinstance(exhaust_ov, Mapping):
            v_upd["exhaust"] = _section_update(out.valves.exhaust, exhaust_ov)
        if v_upd:
            out.valves = out.valves.model_copy(update=v_upd)

    if overrides.get("injection_temperature_K") is not None:
        T_inj = float(overrides["injection_temperature_K"])
        out = out.model_copy(
            update={
                "injections": [
                    inj.model_copy(update={"temperature_K": T_inj})
                    for inj in out.injections
                ]
            }
        )

    # Per-injector location / temperature overrides:
    #   injection_targets: {injector_id_or_h2|o2: "intake_manifold"|...}
    #   injection_temperatures: {id: T_K}
    tgt_map = overrides.get("injection_targets")
    if isinstance(tgt_map, Mapping) and tgt_map:
        new_injs = []
        for inj in out.injections:
            key = inj.id
            alt = (
                "h2"
                if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower()
                else "o2"
                if inj.composition.get("O2", 0.0) >= 0.5 or "o2" in inj.id.lower()
                else None
            )
            raw = tgt_map.get(key)
            if raw is None and alt is not None:
                raw = tgt_map.get(alt)
            if raw is not None:
                new_injs.append(inj.model_copy(update={"target": str(raw)}))
            else:
                new_injs.append(inj)
        out = out.model_copy(update={"injections": new_injs})

    T_map = overrides.get("injection_temperatures")
    if isinstance(T_map, Mapping) and T_map:
        new_injs = []
        for inj in out.injections:
            key = inj.id
            alt = (
                "h2"
                if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower()
                else "o2"
                if inj.composition.get("O2", 0.0) >= 0.5 or "o2" in inj.id.lower()
                else None
            )
            raw = T_map.get(key)
            if raw is None and alt is not None:
                raw = T_map.get(alt)
            if raw is not None:
                new_injs.append(inj.model_copy(update={"temperature_K": float(raw)}))
            else:
                new_injs.append(inj)
        out = out.model_copy(update={"injections": new_injs})

    w_ov = overrides.get("water_injection")
    if isinstance(w_ov, Mapping) and w_ov:
        out.water_injection = _section_update(out.water_injection, w_ov)

    # Per-species pulse timing (used when location is cylinder-connected).
    pulse_map = overrides.get("injection_pulses")
    if isinstance(pulse_map, Mapping) and pulse_map:
        new_injs = []
        for inj in out.injections:
            key = inj.id
            alt = (
                "h2"
                if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower()
                else "o2"
                if inj.composition.get("O2", 0.0) >= 0.5 or "o2" in inj.id.lower()
                else None
            )
            raw = pulse_map.get(key)
            if raw is None and alt is not None:
                raw = pulse_map.get(alt)
            if isinstance(raw, Mapping):
                upd: dict[str, Any] = {}
                if raw.get("pulse_start_deg") is not None:
                    upd["pulse_start_deg"] = float(raw["pulse_start_deg"])
                if raw.get("pulse_duration_deg") is not None:
                    upd["pulse_duration_deg"] = float(raw["pulse_duration_deg"])
                if raw.get("angle_basis") is not None:
                    upd["angle_basis"] = str(raw["angle_basis"])
                new_injs.append(inj.model_copy(update=upd) if upd else inj)
            else:
                new_injs.append(inj)
        out = out.model_copy(update={"injections": new_injs})

    # Enforce timed pulses for cylinder / port targets (convert ṁ → pulse mass).
    from noble_loop.injection import apply_timed_injection_to_config_list

    out = out.model_copy(
        update={
            "injections": apply_timed_injection_to_config_list(
                list(out.injections),
                speed_rpm=float(out.engine.speed_rpm),
            )
        }
    )

    if overrides.get("exhaust_temperature_K") is not None:
        out.thermo = out.thermo.model_copy(
            update={"exhaust_temperature_K": float(overrides["exhaust_temperature_K"])}
        )

    return out


def apply_valve_timing_opt(
    cfg: SimulatorConfig,
    overrides: Mapping[str, Any] | None,
) -> SimulatorConfig:
    """Deep-copy config with valve-timing seeker overrides from the UI."""
    if not overrides:
        return cfg.model_copy(deep=True)
    out = cfg.model_copy(deep=True)
    allowed = set(out.valve_timing_opt.model_fields.keys())
    upd = {k: v for k, v in overrides.items() if k in allowed}
    if upd:
        out.valve_timing_opt = out.valve_timing_opt.model_copy(update=upd)
    return out


def _kpi_row(
    result: SimulationResult,
    *,
    speed_rpm: float,
    mdot_o2_g_s: float,
    mdot_h2_kg_s: float,
    mdot_o2_kg_s: float,
    m_o2_g_cycle: float | None = None,
    intake_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    mdot_loop_kg_s: float | None = None,
) -> dict[str, Any]:
    perf = engine_performance(result)
    g_cyc = (
        float(m_o2_g_cycle)
        if m_o2_g_cycle is not None
        else o2_g_cycle_from_g_s(mdot_o2_g_s, speed_rpm)
    )
    load_frac = float(g_cyc) / float(STANDARD_O2_G_CYCLE) if STANDARD_O2_G_CYCLE > 0 else 0.0
    o2_pct = float("nan")
    if mdot_loop_kg_s is not None:
        o2_pct = o2_mass_fraction_in_intake_flow(mdot_h2_kg_s, mdot_o2_kg_s, mdot_loop_kg_s)
    row: dict[str, Any] = {
        "speed_rpm": float(speed_rpm),
        "m_o2_g_cycle": float(g_cyc),
        "mdot_o2_g_s": float(mdot_o2_g_s),
        "load_frac": float(load_frac),
        "o2_mass_pct": float(o2_pct),
        "load_pct": float(g_cyc),  # alias: primary load [g/cycle]
        "mdot_h2_kg_s": float(mdot_h2_kg_s),
        "mdot_o2_kg_s": float(mdot_o2_kg_s),
        "mdot_h2_inj_g_s": float(perf.get("mdot_h2_inj_g_s") or (mdot_h2_kg_s * 1.0e3)),
        "mdot_o2_inj_g_s": float(perf.get("mdot_o2_inj_g_s") or mdot_o2_g_s),
        "converged": bool(result.converged),
        "kpi_converged": bool(result.summary.get("kpi_converged", False)),
        "cycles_run": int(result.cycles_run),
        "max_cycles_limit": int(result.summary.get("max_cycles_limit") or result.cycles_run),
        "warning": result.summary.get("warning"),
        "indicated_power_kW": float(perf.get("indicated_power_kW") or 0.0),
        "brake_power_est_kW": float(perf.get("brake_power_est_kW") or 0.0),
        "brake_torque_Nm": float(perf.get("brake_torque_Nm") or 0.0),
        "electric_power_est_kW": float(perf.get("electric_power_est_kW") or 0.0),
        "IMEP_bar_mean": float(perf.get("IMEP_bar_mean") or 0.0),
        "CMEP_bar_mean": float(perf.get("CMEP_bar_mean") or 0.0),
        "PMEP_bar_mean": float(perf.get("PMEP_bar_mean") or 0.0),
        "PMEP_loss_bar_mean": float(perf.get("PMEP_loss_bar_mean") or 0.0),
        "FMEP_bar_mean": float(perf.get("FMEP_bar_mean") or 0.0),
        "BMEP_bar_mean": float(perf.get("BMEP_bar_mean") or 0.0),
        "mechanical_efficiency": float(perf.get("mechanical_efficiency") or float("nan")),
        "friction_power_kW": float(perf.get("friction_power_kW") or 0.0),
        "pumping_power_kW": float(perf.get("pumping_power_kW") or 0.0),
        "eta_indicated_thermal": float(perf.get("eta_indicated_thermal") or 0.0),
        "eta_brake_thermal": float(perf.get("eta_brake_thermal") or 0.0),
        "ISFC_g_per_kWh": float(perf.get("ISFC_g_per_kWh") or float("nan")),
        "BSFC_g_per_kWh": float(perf.get("BSFC_g_per_kWh") or float("nan")),
        "system_total_mass_kg": float(perf.get("system_total_mass_kg") or float("nan")),
        "volumetric_efficiency_mean": float(
            perf.get("volumetric_efficiency_mean") or float("nan")
        ),
        "fuel_mass_kg_cycle": float(perf.get("fuel_mass_kg_cycle") or 0.0),
        "P_peak_bar": float(np.mean(perf.get("P_peak_Pa_per_cyl") or [0.0]) / 1e5),
        "dP_dtheta_max_bar_per_deg": float(
            perf.get("dP_dtheta_max_bar_per_deg")
            if perf.get("dP_dtheta_max_bar_per_deg") is not None
            else np.mean(perf.get("dP_dtheta_max_Pa_per_deg_per_cyl") or [0.0]) / 1e5
        ),
    }
    wp = resolve_run_wiebe_params(result=result, perf=perf)
    cp = result.cfg.combustion_placeholder
    spark = getattr(cp, "spark_timing_deg_aTDC", None)
    row["spark_timing_deg_aTDC"] = (
        float(spark) if spark is not None else float(wp["soc_deg"])
    )
    row["soc_deg"] = float(wp["soc_deg"])
    row["combustion_duration_deg"] = float(wp["duration_deg"])
    row["compression_ratio"] = float(result.cfg.geometry.compression_ratio)
    if intake_pressure_Pa is not None:
        row["intake_pressure_Pa"] = float(intake_pressure_Pa)
        row["intake_pressure_bar"] = intake_pressure_bar(intake_pressure_Pa)
        row["intake_pressure_gauge_bar"] = intake_pressure_bar(intake_pressure_Pa) - STANDARD_ATM_BAR
    if intake_temperature_K is not None:
        row["intake_temperature_K"] = float(intake_temperature_K)
        row["intake_temperature_C"] = intake_temperature_celsius(intake_temperature_K)

    try:
        from noble_loop.combustion.autoignition_runtime import (
            autoignition_kpis_from_summary,
        )

        row.update(autoignition_kpis_from_summary(result.summary))
    except Exception:  # noqa: BLE001
        pass

    # Cycle-mean P/T for map contours (last recorded cycle)
    try:
        from noble_loop.diagnostics import component_cycle_means

        means = component_cycle_means(result)
        im = means.get("intake_manifold") or {}
        em = means.get("exhaust_manifold") or {}
        cd = means.get("condenser") or {}
        if im:
            row["P_im_mean_bar"] = float(im.get("P_mean_bar", float("nan")))
            row["T_im_mean_K"] = float(im.get("T_mean_K", float("nan")))
        if em:
            row["P_em_mean_bar"] = float(em.get("P_mean_bar", float("nan")))
            row["T_em_mean_K"] = float(em.get("T_mean_K", float("nan")))
        if cd:
            row["P_cd_mean_bar"] = float(cd.get("P_mean_bar", float("nan")))
            row["T_cd_mean_K"] = float(cd.get("T_mean_K", float("nan")))
        cyl_p: list[float] = []
        cyl_t: list[float] = []
        for name, m in means.items():
            if not str(name).startswith("cylinder_"):
                continue
            if m.get("P_mean_bar") is not None:
                cyl_p.append(float(m["P_mean_bar"]))
            if m.get("T_mean_K") is not None:
                cyl_t.append(float(m["T_mean_K"]))
        if cyl_p:
            row["P_cyl_mean_bar"] = float(np.mean(cyl_p))
        if cyl_t:
            row["T_cyl_mean_K"] = float(np.mean(cyl_t))
        # Convenience aliases for map UI
        if "P_cyl_mean_bar" in row:
            row["P_mean_bar"] = row["P_cyl_mean_bar"]
        if "T_cyl_mean_K" in row:
            row["T_mean_K"] = row["T_cyl_mean_K"]
    except Exception:  # noqa: BLE001
        pass

    return row


def run_operating_point(
    cfg: SimulatorConfig,
    *,
    mode: str,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    intake_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    system_pressure_Pa: float | None = None,
    spark_timing_deg_aTDC: float | None = None,
    compression_ratio: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    progress: ProgressFn = None,
    log_engine_cycles: bool = True,
    hot_start_path: str | Path | None = None,
) -> tuple[dict[str, Any], SimulationResult]:
    """Run one (N, m_O₂/cycle) point and return KPI row + SimulationResult.

    Prefer ``m_o2_g_cycle``. Legacy ``mdot_o2_g_s`` (absolute rate) is still accepted.

    When ``log_engine_cycles`` is False, ``progress`` is not forwarded into
    ``Engine.run`` (use for sweeps so the run log stays point-level).

    ``hot_start_path`` seeds the ODE from a previous converged CV snapshot
    (batch optimisation / nearby operating point).
    """
    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        m_o2_g_cycle = STANDARD_O2_G_CYCLE
    g_cyc, g_s = resolve_o2_load(
        speed_rpm=float(speed_rpm),
        m_o2_g_cycle=m_o2_g_cycle,
        mdot_o2_g_s=None if m_o2_g_cycle is not None else mdot_o2_g_s,
    )
    P_sys = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    mdot_h2, mdot_o2, mdot_loop = mdots_from_load(
        cfg,
        g_cyc,
        speed_rpm=speed_rpm,
        pressure_Pa=P_sys,
        temperature_K=intake_temperature_K,
    )
    point_cfg = apply_operating_point(
        cfg,
        speed_rpm=speed_rpm,
        m_o2_g_cycle=g_cyc,
        system_pressure_Pa=P_sys,
        intake_temperature_K=intake_temperature_K,
        spark_timing_deg_aTDC=spark_timing_deg_aTDC,
        compression_ratio=compression_ratio,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
    )
    if hot_start_path is not None:
        point_cfg = point_cfg.model_copy(
            update={
                "numerics": point_cfg.numerics.model_copy(
                    update={"hot_start_path": str(hot_start_path)}
                )
            }
        )
    P_fill = float(point_cfg.thermo.intake_pressure_Pa)
    T_im = float(point_cfg.thermo.intake_temperature_K)
    eng = Engine(point_cfg, mode=mode)
    result = eng.run(
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
        lite_logging=not log_engine_cycles,
        progress=progress if log_engine_cycles else None,
        hot_start_path=hot_start_path,
    )
    row = _kpi_row(
        result,
        speed_rpm=speed_rpm,
        mdot_o2_g_s=g_s,
        m_o2_g_cycle=g_cyc,
        mdot_h2_kg_s=mdot_h2,
        mdot_o2_kg_s=mdot_o2,
        intake_pressure_Pa=P_fill,
        intake_temperature_K=T_im,
        mdot_loop_kg_s=mdot_loop,
    )
    row["system_pressure_Pa"] = P_fill
    row["system_pressure_bar"] = intake_pressure_bar(P_fill)
    row["system_pressure_gauge_bar"] = intake_pressure_bar(P_fill) - STANDARD_ATM_BAR
    if hot_start_path is not None:
        row["hot_start_used"] = True
    return row, result


@dataclass
class SweepSpec:
    speeds_rpm: Sequence[float]
    m_o2_g_cycle: Sequence[float] | None = None
    mdot_o2_g_s: Sequence[float] | None = None  # legacy absolute [g/s] grid
    mode: str = "fired"
    max_cycles: int = 50
    ca_step_deg: float = 0.25
    system_pressure_Pa: float | None = None
    intake_pressure_Pa: float | None = None  # legacy alias for system_pressure_Pa
    intake_temperature_K: float | None = None
    n_workers: int | None = None  # None → all CPUs (capped by number of points)

    def __post_init__(self) -> None:
        if self.m_o2_g_cycle is None and self.mdot_o2_g_s is None:
            object.__setattr__(self, "m_o2_g_cycle", [STANDARD_O2_G_CYCLE])


def effective_sweep_workers(n_points: int, n_workers: int | None = None) -> int:
    """Return worker count for a sweep / opt pool (≥1, ≤ n_points).

    On Slurm, honour the allocation. Locally, take available machine capacity
    up to an optional Workers maximum (see ``resolve_local_workers``).
    """
    if n_points <= 1:
        return 1
    # Prefer Slurm / explicit env allocation when running on Hamilton.
    slurm = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("NPL_N_WORKERS")
    if slurm:
        cap = max(1, int(slurm))
        want = cap if n_workers is None else max(1, int(n_workers))
        return min(want, n_points, cap)
    from noble_loop.api.executor import resolve_local_workers

    return resolve_local_workers(n_points, n_workers)


def _failed_sweep_row(
    *,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    error: str,
) -> dict[str, Any]:
    """Minimal KPI row when a sweep point raises."""
    g_cyc, g_s = resolve_o2_load(
        speed_rpm=float(speed_rpm),
        m_o2_g_cycle=m_o2_g_cycle,
        mdot_o2_g_s=None if m_o2_g_cycle is not None else mdot_o2_g_s,
    )
    load_frac = float(g_cyc) / float(STANDARD_O2_G_CYCLE) if STANDARD_O2_G_CYCLE > 0 else 0.0
    return {
        "speed_rpm": float(speed_rpm),
        "m_o2_g_cycle": float(g_cyc),
        "mdot_o2_g_s": float(g_s),
        "load_frac": float(load_frac),
        "load_pct": float(g_cyc),
        "converged": False,
        "cycles_run": 0,
        "error": str(error),
    }


def _sweep_hot_start_bank() -> Any:
    from noble_loop.hot_start import HotStartBank

    return HotStartBank(Path("results") / "sweeps" / "hot_start_bank")


def _store_sweep_hot_start(
    bank: Any,
    result: SimulationResult,
    *,
    speed_rpm: float,
    m_o2_g_cycle: float,
    case_id: str | None = None,
) -> None:
    snap = result.summary.get("hot_start_snapshot")
    ok = bool(result.converged) or bool(result.summary.get("kpi_converged"))
    if isinstance(snap, dict) and ok:
        bank.store(
            snap,
            speed_rpm=float(speed_rpm),
            load=float(m_o2_g_cycle),
            case_id=case_id,
            converged=True,
        )


def _sweep_point_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any]]:
    """Run one (speed, O₂ load) point in a worker process.

    Trailing optional ``bank_dir`` seeds / stores nearby converged ODE state.
    ``load_kind`` is ``\"cycle\"`` (g/cycle, default) or ``\"rate\"`` (legacy g/s).
    """
    points_dir = payload[9] if len(payload) > 9 else None
    bank_dir = payload[10] if len(payload) > 10 else None
    load_kind = str(payload[11]) if len(payload) > 11 else "cycle"
    idx, cfg_dict, mode, rpm, o2_load, max_cycles, ca_step_deg, system_P, intake_T = payload[:9]
    cfg = SimulatorConfig.model_validate(cfg_dict)
    hs_path = None
    bank = None
    load_kw: dict[str, float] = (
        {"m_o2_g_cycle": float(o2_load)}
        if load_kind == "cycle"
        else {"mdot_o2_g_s": float(o2_load)}
    )
    g_cyc_key = float(o2_load) if load_kind == "cycle" else o2_g_cycle_from_g_s(
        float(o2_load), float(rpm)
    )
    if bank_dir:
        from noble_loop.hot_start import HotStartBank

        bank = HotStartBank(bank_dir)
        hs_path = bank.find_nearest(speed_rpm=float(rpm), load=float(g_cyc_key))
    try:
        row, result = run_operating_point(
            cfg,
            mode=mode,
            speed_rpm=rpm,
            system_pressure_Pa=system_P,
            intake_temperature_K=intake_T,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            hot_start_path=hs_path,
            **load_kw,
        )
        row.setdefault("error", "")
        if bank is not None:
            _store_sweep_hot_start(
                bank,
                result,
                speed_rpm=float(rpm),
                m_o2_g_cycle=float(row.get("m_o2_g_cycle", g_cyc_key)),
                case_id=f"pt_{idx:03d}",
            )
        if points_dir and not row.get("error"):
            pt_dir = Path(points_dir) / f"pt_{idx:03d}"
            export_sweep_point_ca(result, pt_dir)
            row["point_dir"] = str(pt_dir)
    except Exception as exc:  # noqa: BLE001 — isolate worker failures
        row = _failed_sweep_row(
            speed_rpm=float(rpm),
            m_o2_g_cycle=float(o2_load) if load_kind == "cycle" else None,
            mdot_o2_g_s=float(o2_load) if load_kind != "cycle" else None,
            error=str(exc),
        )
    return idx, row


def _run_sweep_sequential(
    cfg: SimulatorConfig,
    spec: SweepSpec,
    pts: list[tuple[float, float]],
    *,
    load_kind: str = "cycle",
    progress: ProgressFn = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(pts)
    bank = _sweep_hot_start_bank()
    for i, (rpm, o2_load) in enumerate(pts, start=1):
        load_kw: dict[str, float] = (
            {"m_o2_g_cycle": float(o2_load)}
            if load_kind == "cycle"
            else {"mdot_o2_g_s": float(o2_load)}
        )
        g_cyc = (
            float(o2_load)
            if load_kind == "cycle"
            else o2_g_cycle_from_g_s(float(o2_load), float(rpm))
        )
        mdot_h2, mdot_o2, mdot_loop = mdots_from_load(
            cfg, float(g_cyc), speed_rpm=float(rpm)
        )
        if progress:
            progress(
                f"Sweep {i}/{total}: {rpm:.0f} rpm | O₂={g_cyc:.3f} g/cycle | "
                f"mdot_O2={mdot_o2:.4e} | mdot_H2={mdot_h2:.4e} "
                f"| mdot_loop={mdot_loop:.4e}"
            )
        hs_path = bank.find_nearest(speed_rpm=float(rpm), load=float(g_cyc))
        try:
            row, result = run_operating_point(
                cfg,
                mode=spec.mode,
                speed_rpm=float(rpm),
                system_pressure_Pa=spec.system_pressure_Pa or spec.intake_pressure_Pa,
                intake_temperature_K=spec.intake_temperature_K,
                max_cycles=spec.max_cycles,
                ca_step_deg=spec.ca_step_deg,
                progress=progress,
                log_engine_cycles=False,
                hot_start_path=hs_path,
                **load_kw,
            )
            row.setdefault("error", "")
            _store_sweep_hot_start(
                bank,
                result,
                speed_rpm=float(rpm),
                m_o2_g_cycle=float(row.get("m_o2_g_cycle", g_cyc)),
                case_id=f"pt_{i - 1:03d}",
            )
            if not row.get("error"):
                pt_dir = Path("results") / "sweeps" / "points" / f"pt_{i - 1:03d}"
                export_sweep_point_ca(result, pt_dir)
                row["point_dir"] = str(pt_dir)
        except Exception as exc:  # noqa: BLE001 — keep sweep going
            if progress:
                progress(
                    f"Sweep point FAILED @ {rpm:.0f} rpm / {g_cyc:.3f} g/cycle: {exc}"
                )
            row = _failed_sweep_row(
                speed_rpm=float(rpm),
                m_o2_g_cycle=float(o2_load) if load_kind == "cycle" else None,
                mdot_o2_g_s=float(o2_load) if load_kind != "cycle" else None,
                error=str(exc),
            )
        rows.append(row)
    return rows


def _run_sweep_parallel(
    cfg: SimulatorConfig,
    spec: SweepSpec,
    pts: list[tuple[float, float]],
    *,
    workers: int,
    load_kind: str = "cycle",
    progress: ProgressFn = None,
) -> list[dict[str, Any]]:
    total = len(pts)
    cfg_dict = cfg.model_dump(mode="python")
    points_dir = str(Path("results") / "sweeps" / "points")
    bank_dir = str(Path("results") / "sweeps" / "hot_start_bank")
    Path(bank_dir).mkdir(parents=True, exist_ok=True)
    payloads = [
        (
            i,
            cfg_dict,
            spec.mode,
            float(rpm),
            float(o2_load),
            spec.max_cycles,
            spec.ca_step_deg,
            spec.system_pressure_Pa or spec.intake_pressure_Pa,
            spec.intake_temperature_K,
            points_dir,
            bank_dir,
            load_kind,
        )
        for i, (rpm, o2_load) in enumerate(pts)
    ]
    rows: list[dict[str, Any] | None] = [None] * total
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_sweep_point_job, p) for p in payloads]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows[idx] = row
            done += 1
            if progress:
                rpm, o2_load = pts[idx]
                g_cyc = (
                    float(o2_load)
                    if load_kind == "cycle"
                    else o2_g_cycle_from_g_s(float(o2_load), float(rpm))
                )
                err = str(row.get("error") or "")
                if err:
                    progress(
                        f"Sweep {done}/{total} ({workers} workers): {rpm:.0f} rpm | "
                        f"O₂={g_cyc:.3f} g/cycle | FAILED: {err}"
                    )
                else:
                    mdot_h2, mdot_o2, mdot_loop = mdots_from_load(
                        cfg, float(g_cyc), speed_rpm=float(rpm)
                    )
                    progress(
                        f"Sweep {done}/{total} ({workers} workers): {rpm:.0f} rpm | "
                        f"O₂={g_cyc:.3f} g/cycle | mdot_O2={mdot_o2:.4e} | "
                        f"mdot_H2={mdot_h2:.4e} | mdot_loop={mdot_loop:.4e}"
                    )
    return [r for r in rows if r is not None]


def run_sweep(
    cfg: SimulatorConfig,
    spec: SweepSpec,
    *,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Cartesian speed × O₂ [g/cycle] sweep → DataFrame of KPIs.

    Points run in parallel across all CPU cores by default (``spec.n_workers``).
    Legacy ``spec.mdot_o2_g_s`` grids are still accepted as absolute [g/s].
    """
    if spec.m_o2_g_cycle is not None:
        load_kind = "cycle"
        loads = spec.m_o2_g_cycle
    else:
        load_kind = "rate"
        loads = spec.mdot_o2_g_s or [STANDARD_O2_MDOT_G_S]
    pts = [(float(n), float(g)) for n in spec.speeds_rpm for g in loads]
    workers = effective_sweep_workers(len(pts), spec.n_workers)
    if workers <= 1:
        rows = _run_sweep_sequential(
            cfg, spec, pts, load_kind=load_kind, progress=progress
        )
    else:
        if progress:
            progress(f"Parallel sweep: {len(pts)} points on {workers} workers")
        rows = _run_sweep_parallel(
            cfg, spec, pts, workers=workers, load_kind=load_kind, progress=progress
        )
    return pd.DataFrame(rows)


def run_full_load_curve(
    cfg: SimulatorConfig,
    *,
    speeds_rpm: Sequence[float],
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    intake_pressure_Pa: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed O₂ dose [g/cycle] (default full load) vs speed."""
    P_sys = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        m_o2_g_cycle = STANDARD_O2_G_CYCLE
    return run_sweep(
        cfg,
        SweepSpec(
            speeds_rpm=speeds_rpm,
            m_o2_g_cycle=[float(m_o2_g_cycle)] if m_o2_g_cycle is not None else None,
            mdot_o2_g_s=[float(mdot_o2_g_s)] if mdot_o2_g_s is not None and m_o2_g_cycle is None else None,
            mode=mode,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            system_pressure_Pa=P_sys,
            intake_temperature_K=intake_temperature_K,
            n_workers=n_workers,
        ),
        progress=progress,
    )


INJECTION_LOCATION_TARGETS = (
    "intake_manifold",
    "intake_runner",
    "in_cylinder",
)

_LOCATION_SHORT = {
    "intake_manifold": "manifold",
    "intake_runner": "runner",
    "in_cylinder": "DI",
}


def _short_inj_location(target: str) -> str:
    t = str(target).strip().lower()
    return _LOCATION_SHORT.get(t, t)


def build_injection_location_cases(
    *,
    h2_targets: Sequence[str],
    o2_targets: Sequence[str],
    water_enabled_modes: Sequence[bool],
    matched_h2_o2: bool = True,
) -> list[dict[str, Any]]:
    """Expand H₂/O₂(/water) location selections into labelled cases."""
    h2s = [str(t).strip().lower() for t in h2_targets if str(t).strip()]
    o2s = [str(t).strip().lower() for t in o2_targets if str(t).strip()]
    waters = [bool(w) for w in water_enabled_modes]
    if not h2s:
        raise ValueError("h2_targets is empty")
    if not o2s:
        raise ValueError("o2_targets is empty")
    if not waters:
        waters = [False]
    for t in h2s + o2s:
        if t not in INJECTION_LOCATION_TARGETS:
            raise ValueError(
                f"Unknown injection location {t!r}; expected one of {INJECTION_LOCATION_TARGETS}"
            )

    pairs: list[tuple[str, str]]
    if matched_h2_o2:
        shared = [t for t in h2s if t in o2s]
        if not shared:
            raise ValueError(
                "matched_h2_o2 requires at least one location common to H₂ and O₂ selections"
            )
        pairs = [(t, t) for t in shared]
    else:
        pairs = [(h, o) for h in h2s for o in o2s]

    cases: list[dict[str, Any]] = []
    for i, ((h2, o2), water_on) in enumerate(
        ((p, w) for p in pairs for w in waters),
        start=0,
    ):
        label = (
            f"H₂:{_short_inj_location(h2)} · O₂:{_short_inj_location(o2)} · "
            f"H₂O:{'on' if water_on else 'off'}"
        )
        cases.append(
            {
                "case_index": int(i),
                "case_label": label,
                "h2_target": h2,
                "o2_target": o2,
                "water_enabled": bool(water_on),
            }
        )
    return cases


def _cfg_for_injection_location_case(
    cfg: SimulatorConfig,
    case: Mapping[str, Any],
    *,
    water_pulse_mass_kg: float | None = None,
) -> SimulatorConfig:
    """Apply H₂/O₂ targets and optional liquid-water enable for one case."""
    water_on = bool(case.get("water_enabled"))
    w_ov: dict[str, Any] = {"enabled": water_on}
    if water_on:
        pulse = water_pulse_mass_kg
        if pulse is None:
            existing = float(getattr(cfg.water_injection, "pulse_mass_kg", 0.0) or 0.0)
            pulse = existing if existing > 0.0 else 5.0e-6  # 5 mg/cyl default
        w_ov["pulse_mass_kg"] = float(pulse)
        if float(getattr(cfg.water_injection, "pulse_duration_deg", 0.0) or 0.0) <= 0.0:
            w_ov["pulse_duration_deg"] = 20.0
            w_ov["pulse_start_deg"] = -60.0
            w_ov["angle_basis"] = "local"
    return apply_ui_overrides(
        cfg,
        {
            "injection_targets": {
                "h2": str(case["h2_target"]),
                "o2": str(case["o2_target"]),
            },
            "water_injection": w_ov,
        },
    )


def run_injection_location_full_load_sweep(
    cfg: SimulatorConfig,
    *,
    speeds_rpm: Sequence[float],
    h2_targets: Sequence[str] | None = None,
    o2_targets: Sequence[str] | None = None,
    water_enabled_modes: Sequence[bool] | None = None,
    matched_h2_o2: bool = True,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    water_pulse_mass_kg: float | None = None,
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Full-load speed curves for selected H₂/O₂(/water) injection locations.

    Each location case is one full-load curve; rows are tagged with ``case_label``
    (and numeric ``series_value`` = case_index) for multi-line charts.
    """
    speeds = [float(v) for v in speeds_rpm]
    if not speeds:
        raise ValueError("speeds_rpm is empty")
    cases = build_injection_location_cases(
        h2_targets=h2_targets or list(INJECTION_LOCATION_TARGETS),
        o2_targets=o2_targets or list(INJECTION_LOCATION_TARGETS),
        water_enabled_modes=water_enabled_modes if water_enabled_modes is not None else [False],
        matched_h2_o2=bool(matched_h2_o2),
    )
    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        m_o2_g_cycle = STANDARD_O2_G_CYCLE

    frames: list[pd.DataFrame] = []
    n_cases = len(cases)
    for ci, case in enumerate(cases, start=1):
        if progress:
            progress(
                f"Injection-location full load {ci}/{n_cases}: {case['case_label']} "
                f"({len(speeds)} speeds)"
            )
        case_cfg = _cfg_for_injection_location_case(
            cfg, case, water_pulse_mass_kg=water_pulse_mass_kg
        )
        df_case = run_full_load_curve(
            case_cfg,
            speeds_rpm=speeds,
            m_o2_g_cycle=float(m_o2_g_cycle) if m_o2_g_cycle is not None else None,
            mdot_o2_g_s=(
                float(mdot_o2_g_s) if m_o2_g_cycle is None and mdot_o2_g_s is not None else None
            ),
            mode=mode,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            system_pressure_Pa=system_pressure_Pa,
            intake_temperature_K=intake_temperature_K,
            n_workers=n_workers,
            progress=progress,
        )
        df_case = df_case.copy()
        df_case["case_index"] = int(case["case_index"])
        df_case["case_label"] = str(case["case_label"])
        df_case["h2_target"] = str(case["h2_target"])
        df_case["o2_target"] = str(case["o2_target"])
        df_case["water_enabled"] = bool(case["water_enabled"])
        df_case["series_axis"] = "injection_location"
        df_case["series_value"] = float(case["case_index"])
        df_case["x_axis"] = "speed_rpm"
        df_case["x_value"] = df_case["speed_rpm"]
        frames.append(df_case)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def run_spark_timing_sweep(
    cfg: SimulatorConfig,
    *,
    spark_timings_deg_aTDC: Sequence[float],
    speed_rpm: float,
    mdot_o2_g_s: float = STANDARD_O2_MDOT_G_S,
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    intake_pressure_Pa: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed speed / O₂ vs spark timing [deg aTDC]."""
    P_sys = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    sparks = [float(s) for s in spark_timings_deg_aTDC]
    if not sparks:
        raise ValueError("Spark timing list is empty")
    rpm = float(speed_rpm)
    o2 = float(mdot_o2_g_s)
    workers = effective_sweep_workers(len(sparks), n_workers)
    if workers <= 1:
        rows: list[dict[str, Any]] = []
        for i, spark in enumerate(sparks, start=1):
            if progress:
                progress(
                    f"Spark sweep {i}/{len(sparks)}: spark={spark:.1f}° aTDC | "
                    f"{rpm:.0f} rpm | O₂={o2:.2f} g/s"
                )
            try:
                row, _ = run_operating_point(
                    cfg,
                    mode=mode,
                    speed_rpm=rpm,
                    mdot_o2_g_s=o2,
                    spark_timing_deg_aTDC=spark,
                    system_pressure_Pa=P_sys,
                    intake_temperature_K=intake_temperature_K,
                    max_cycles=max_cycles,
                    ca_step_deg=ca_step_deg,
                    progress=progress,
                    log_engine_cycles=False,
                )
                row.setdefault("error", "")
            except Exception as exc:  # noqa: BLE001
                if progress:
                    progress(f"Spark point FAILED @ {spark:.1f}°: {exc}")
                row = _failed_sweep_row(
                    speed_rpm=rpm, mdot_o2_g_s=o2, error=str(exc)
                )
                row["spark_timing_deg_aTDC"] = float(spark)
            rows.append(row)
        df = pd.DataFrame(rows)
        mbt = summarize_mbt_spark(df)
        if progress and mbt:
            progress(
                f"MBT @ {mbt['mbt_spark_timing_deg_aTDC']:.1f}° aTDC | "
                f"T_b={mbt['mbt_brake_torque_Nm']:.1f} N·m"
            )
        return df

    if progress:
        progress(f"Parallel spark sweep: {len(sparks)} points on {workers} workers")
    cfg_dict = cfg.model_dump(mode="python")
    payloads = [
        (
            i,
            cfg_dict,
            mode,
            rpm,
            o2,
            float(spark),
            max_cycles,
            ca_step_deg,
            P_sys,
            intake_temperature_K,
        )
        for i, spark in enumerate(sparks)
    ]
    rows_out: list[dict[str, Any] | None] = [None] * len(sparks)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_spark_sweep_point_job, p) for p in payloads]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows_out[idx] = row
            done += 1
            if progress:
                spark = sparks[idx]
                err = str(row.get("error") or "")
                if err:
                    progress(
                        f"Spark sweep {done}/{len(sparks)} ({workers} workers): "
                        f"spark={spark:.1f}° | FAILED: {err}"
                    )
                else:
                    progress(
                        f"Spark sweep {done}/{len(sparks)} ({workers} workers): "
                        f"spark={spark:.1f}° aTDC | {rpm:.0f} rpm | O₂={o2:.2f} g/s"
                    )
    df = pd.DataFrame([r for r in rows_out if r is not None])
    mbt = summarize_mbt_spark(df)
    if progress and mbt:
        progress(
            f"MBT @ {mbt['mbt_spark_timing_deg_aTDC']:.1f}° aTDC | "
            f"T_b={mbt['mbt_brake_torque_Nm']:.1f} N·m"
        )
    return df


def run_compression_ratio_sweep(
    cfg: SimulatorConfig,
    *,
    compression_ratios: Sequence[float],
    speed_rpm: float,
    mdot_o2_g_s: float = STANDARD_O2_MDOT_G_S,
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    intake_pressure_Pa: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed speed / O₂ vs geometric compression ratio."""
    P_sys = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    crs = [float(c) for c in compression_ratios]
    if not crs:
        raise ValueError("Compression ratio list is empty")
    if any(c <= 1.0 for c in crs):
        raise ValueError("All compression ratios must be > 1")
    rpm = float(speed_rpm)
    o2 = float(mdot_o2_g_s)
    workers = effective_sweep_workers(len(crs), n_workers)
    if workers <= 1:
        rows: list[dict[str, Any]] = []
        for i, cr in enumerate(crs, start=1):
            if progress:
                progress(
                    f"CR sweep {i}/{len(crs)}: CR={cr:.2f} | "
                    f"{rpm:.0f} rpm | O₂={o2:.2f} g/s"
                )
            try:
                row, _ = run_operating_point(
                    cfg,
                    mode=mode,
                    speed_rpm=rpm,
                    mdot_o2_g_s=o2,
                    compression_ratio=cr,
                    system_pressure_Pa=P_sys,
                    intake_temperature_K=intake_temperature_K,
                    max_cycles=max_cycles,
                    ca_step_deg=ca_step_deg,
                    progress=progress,
                    log_engine_cycles=False,
                )
                row.setdefault("error", "")
                row["compression_ratio"] = float(cr)
            except Exception as exc:  # noqa: BLE001
                if progress:
                    progress(f"CR point FAILED @ CR={cr:.2f}: {exc}")
                row = _failed_sweep_row(
                    speed_rpm=rpm, mdot_o2_g_s=o2, error=str(exc)
                )
                row["compression_ratio"] = float(cr)
            rows.append(row)
        return pd.DataFrame(rows)

    if progress:
        progress(f"Parallel CR sweep: {len(crs)} points on {workers} workers")
    cfg_dict = cfg.model_dump(mode="python")
    payloads = [
        (
            i,
            cfg_dict,
            mode,
            rpm,
            o2,
            float(cr),
            max_cycles,
            ca_step_deg,
            P_sys,
            intake_temperature_K,
        )
        for i, cr in enumerate(crs)
    ]
    rows_out: list[dict[str, Any] | None] = [None] * len(crs)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_cr_sweep_point_job, p) for p in payloads]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows_out[idx] = row
            done += 1
            if progress:
                cr = crs[idx]
                err = str(row.get("error") or "")
                if err:
                    progress(
                        f"CR sweep {done}/{len(crs)} ({workers} workers): "
                        f"CR={cr:.2f} | FAILED: {err}"
                    )
                else:
                    progress(
                        f"CR sweep {done}/{len(crs)} ({workers} workers): "
                        f"CR={cr:.2f} | {rpm:.0f} rpm | O₂={o2:.2f} g/s"
                    )
    return pd.DataFrame([r for r in rows_out if r is not None])


def run_valve_timing_sweep(
    cfg: SimulatorConfig,
    *,
    axis: str,
    values_deg: Sequence[float],
    speed_rpm: float,
    mdot_o2_g_s: float = STANDARD_O2_MDOT_G_S,
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    intake_duration_deg: float | None = None,
    exhaust_duration_deg: float | None = None,
    intake_pressure_Pa: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed speed / O₂ vs one valve event with open duration held fixed.

    ``axis`` is ``ivo`` | ``ivc`` | ``evo`` | ``evc``. The swept angle moves the
    whole event window; companion open/close is derived from
    ``intake_duration_deg`` / ``exhaust_duration_deg`` (default = current YAML
    open period). On Windows, workers are forced to 1 (Cantera spawn safety).
    """
    from noble_loop.valve import open_duration_deg, valve_timing_sweep_points

    P_sys = system_pressure_Pa if system_pressure_Pa is not None else intake_pressure_Pa
    vals = [float(v) for v in values_deg]
    if not vals:
        raise ValueError("Valve timing list is empty")
    axis_l = str(axis).lower()
    iv = cfg.valves.intake
    ev = cfg.valves.exhaust
    dur_in = (
        float(intake_duration_deg)
        if intake_duration_deg is not None
        else open_duration_deg(iv.open_deg, iv.close_deg)
    )
    dur_ex = (
        float(exhaust_duration_deg)
        if exhaust_duration_deg is not None
        else open_duration_deg(ev.open_deg, ev.close_deg)
    )
    points = valve_timing_sweep_points(
        vals,
        axis=axis_l,  # type: ignore[arg-type]
        intake_open_deg=iv.open_deg,
        intake_close_deg=iv.close_deg,
        exhaust_open_deg=ev.open_deg,
        exhaust_close_deg=ev.close_deg,
        intake_duration_deg=dur_in,
        exhaust_duration_deg=dur_ex,
    )
    rpm = float(speed_rpm)
    o2 = float(mdot_o2_g_s)
    # Windows: Cantera + spawn is unsafe — match valve_timing_map.
    import sys

    workers = 1 if sys.platform == "win32" else effective_sweep_workers(len(points), n_workers)

    def _one(i: int, pt: dict[str, Any]) -> dict[str, Any]:
        if progress:
            progress(
                f"Valve sweep {i}/{len(points)}: {axis_l.upper()}={pt['sweep_deg']:.1f}° | "
                f"IVO={pt['IVO_deg']:.1f} IVC={pt['IVC_deg']:.1f} "
                f"EVO={pt['EVO_deg']:.1f} EVC={pt['EVC_deg']:.1f} | "
                f"{rpm:.0f} rpm | O₂={o2:.2f} g/s"
            )
        point_cfg = apply_ui_overrides(
            cfg,
            {
                "valves": {
                    "intake": {
                        "open_deg": float(pt["IVO_deg"]),
                        "close_deg": float(pt["IVC_deg"]),
                    },
                    "exhaust": {
                        "open_deg": float(pt["EVO_deg"]),
                        "close_deg": float(pt["EVC_deg"]),
                    },
                }
            },
        )
        # Disable seeker so the sweep point is not overwritten mid-run.
        point_cfg.valve_timing_opt = point_cfg.valve_timing_opt.model_copy(
            update={"enabled": False}
        )
        try:
            row, _ = run_operating_point(
                point_cfg,
                mode=mode,
                speed_rpm=rpm,
                mdot_o2_g_s=o2,
                system_pressure_Pa=P_sys,
                intake_temperature_K=intake_temperature_K,
                max_cycles=max_cycles,
                ca_step_deg=ca_step_deg,
                progress=progress,
                log_engine_cycles=False,
            )
            row.setdefault("error", "")
        except Exception as exc:  # noqa: BLE001
            if progress:
                progress(f"Valve point FAILED @ {axis_l}={pt['sweep_deg']:.1f}°: {exc}")
            row = _failed_sweep_row(speed_rpm=rpm, mdot_o2_g_s=o2, error=str(exc))
        row["valve_axis"] = axis_l
        row["sweep_deg"] = float(pt["sweep_deg"])
        row["IVO_deg"] = float(pt["IVO_deg"])
        row["IVC_deg"] = float(pt["IVC_deg"])
        row["EVO_deg"] = float(pt["EVO_deg"])
        row["EVC_deg"] = float(pt["EVC_deg"])
        row["intake_duration_deg"] = float(pt["intake_duration_deg"])
        row["exhaust_duration_deg"] = float(pt["exhaust_duration_deg"])
        return row

    if workers <= 1:
        return pd.DataFrame([_one(i, pt) for i, pt in enumerate(points, start=1)])

    if progress:
        progress(f"Parallel valve sweep: {len(points)} points on {workers} workers")
    cfg_dict = cfg.model_dump(mode="python")
    payloads = [
        (
            i,
            cfg_dict,
            mode,
            rpm,
            o2,
            axis_l,
            dict(pt),
            max_cycles,
            ca_step_deg,
            P_sys,
            intake_temperature_K,
        )
        for i, pt in enumerate(points)
    ]
    rows_out: list[dict[str, Any] | None] = [None] * len(points)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_valve_sweep_point_job, p) for p in payloads]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows_out[idx] = row
            done += 1
            if progress:
                err = str(row.get("error") or "")
                sw = float(row.get("sweep_deg") or points[idx]["sweep_deg"])
                if err:
                    progress(
                        f"Valve sweep {done}/{len(points)} ({workers} workers): "
                        f"{axis_l.upper()}={sw:.1f}° | FAILED: {err}"
                    )
                else:
                    progress(
                        f"Valve sweep {done}/{len(points)} ({workers} workers): "
                        f"{axis_l.upper()}={sw:.1f}° | {rpm:.0f} rpm | O₂={o2:.2f} g/s"
                    )
    return pd.DataFrame([r for r in rows_out if r is not None])


def _valve_sweep_point_job(
    payload: tuple[
        int,
        dict[str, Any],
        str,
        float,
        float,
        str,
        dict[str, Any],
        int | None,
        float | None,
        float | None,
        float | None,
    ],
) -> tuple[int, dict[str, Any]]:
    """Worker: one fixed-duration valve-timing operating point."""
    (
        idx,
        cfg_dict,
        mode,
        rpm,
        o2_g_s,
        axis_l,
        pt,
        max_cycles,
        ca_step_deg,
        system_P,
        intake_T,
    ) = payload
    cfg = SimulatorConfig.model_validate(cfg_dict)
    point_cfg = apply_ui_overrides(
        cfg,
        {
            "valves": {
                "intake": {
                    "open_deg": float(pt["IVO_deg"]),
                    "close_deg": float(pt["IVC_deg"]),
                },
                "exhaust": {
                    "open_deg": float(pt["EVO_deg"]),
                    "close_deg": float(pt["EVC_deg"]),
                },
            }
        },
    )
    point_cfg.valve_timing_opt = point_cfg.valve_timing_opt.model_copy(
        update={"enabled": False}
    )
    try:
        row, _ = run_operating_point(
            point_cfg,
            mode=mode,
            speed_rpm=rpm,
            mdot_o2_g_s=o2_g_s,
            system_pressure_Pa=system_P,
            intake_temperature_K=intake_T,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
        )
        row.setdefault("error", "")
    except Exception as exc:  # noqa: BLE001
        row = _failed_sweep_row(
            speed_rpm=float(rpm), mdot_o2_g_s=float(o2_g_s), error=str(exc)
        )
    row["valve_axis"] = str(axis_l)
    row["sweep_deg"] = float(pt["sweep_deg"])
    row["IVO_deg"] = float(pt["IVO_deg"])
    row["IVC_deg"] = float(pt["IVC_deg"])
    row["EVO_deg"] = float(pt["EVO_deg"])
    row["EVC_deg"] = float(pt["EVC_deg"])
    row["intake_duration_deg"] = float(pt["intake_duration_deg"])
    row["exhaust_duration_deg"] = float(pt["exhaust_duration_deg"])
    return idx, row


def _spark_sweep_point_job(
    payload: tuple[
        int,
        dict[str, Any],
        str,
        float,
        float,
        float,
        int | None,
        float | None,
        float | None,
        float | None,
    ],
) -> tuple[int, dict[str, Any]]:
    """Worker: one spark-timing operating point."""
    (
        idx,
        cfg_dict,
        mode,
        rpm,
        o2_g_s,
        spark,
        max_cycles,
        ca_step_deg,
        system_P,
        intake_T,
    ) = payload
    cfg = SimulatorConfig.model_validate(cfg_dict)
    try:
        row, _ = run_operating_point(
            cfg,
            mode=mode,
            speed_rpm=rpm,
            mdot_o2_g_s=o2_g_s,
            spark_timing_deg_aTDC=spark,
            system_pressure_Pa=system_P,
            intake_temperature_K=intake_T,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
        )
        row.setdefault("error", "")
        row["spark_timing_deg_aTDC"] = float(spark)
    except Exception as exc:  # noqa: BLE001
        row = _failed_sweep_row(
            speed_rpm=float(rpm), mdot_o2_g_s=float(o2_g_s), error=str(exc)
        )
        row["spark_timing_deg_aTDC"] = float(spark)
    return idx, row


def _cr_sweep_point_job(
    payload: tuple[
        int,
        dict[str, Any],
        str,
        float,
        float,
        float,
        int | None,
        float | None,
        float | None,
        float | None,
    ],
) -> tuple[int, dict[str, Any]]:
    """Worker: one compression-ratio operating point."""
    (
        idx,
        cfg_dict,
        mode,
        rpm,
        o2_g_s,
        cr,
        max_cycles,
        ca_step_deg,
        system_P,
        intake_T,
    ) = payload
    cfg = SimulatorConfig.model_validate(cfg_dict)
    try:
        row, _ = run_operating_point(
            cfg,
            mode=mode,
            speed_rpm=rpm,
            mdot_o2_g_s=o2_g_s,
            compression_ratio=cr,
            system_pressure_Pa=system_P,
            intake_temperature_K=intake_T,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
        )
        row.setdefault("error", "")
        row["compression_ratio"] = float(cr)
    except Exception as exc:  # noqa: BLE001
        row = _failed_sweep_row(
            speed_rpm=float(rpm), mdot_o2_g_s=float(o2_g_s), error=str(exc)
        )
        row["compression_ratio"] = float(cr)
    return idx, row


def parse_float_list(text: str) -> list[float]:
    """Parse comma/space-separated floats (e.g. '1000, 1500, 2000')."""
    raw = text.replace(";", ",").replace("|", ",")
    parts = [p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()]
    if len(parts) == 1 and " " in parts[0]:
        parts = [p for p in parts[0].split() if p]
    return [float(p) for p in parts]


def linspace_or_list(
    mode: str,
    *,
    list_text: str,
    n_min: float,
    n_max: float,
    n_points: int,
) -> list[float]:
    if mode == "list":
        vals = parse_float_list(list_text)
        if not vals:
            raise ValueError("Speed list is empty")
        return vals
    if n_points < 2:
        return [float(n_min)]
    return list(np.linspace(float(n_min), float(n_max), int(n_points)))


def plot_full_load_curves(df: pd.DataFrame) -> plt.Figure:
    """Power / IMEP / η / ISFC vs speed at fixed O₂ rate (Seaborn)."""
    from ui.interactive_charts import fig_full_load_curves

    d = df.sort_values("speed_rpm")
    if "mdot_o2_g_s" in d.columns:
        o2_lab = f"{float(d['mdot_o2_g_s'].iloc[0]):.1f} g/s O2"
    elif "o2_mass_pct" in d.columns:
        o2_lab = f"{float(d['o2_mass_pct'].iloc[0]):.0f}% O2 mass"
    else:
        o2_lab = f"{STANDARD_O2_MDOT_G_S:.0f} g/s O2"
    fig = fig_full_load_curves(df)
    if fig is None:
        fig, ax = plt.subplots(figsize=figure_size(width=8.0), constrained_layout=True)
        ax.text(0.5, 0.5, "No sweep data", ha="center", va="center", transform=ax.transAxes)
    stamp_figure(fig, "NL-CH-16", subtitle=o2_lab)
    return fig


def plot_load_map(
    df: pd.DataFrame,
    quantity: str = "indicated_power_kW",
    *,
    y_column: str | None = None,
) -> plt.Figure:
    """Heatmap of a KPI over speed × load (Seaborn / Plotly)."""
    from ui.interactive_charts import fig_load_map

    labels = {
        "indicated_power_kW": "Indicated power map",
        "IMEP_bar_mean": "IMEP map",
        "CMEP_bar_mean": "Closed-cycle MEP map",
        "PMEP_bar_mean": "Pumping MEP map (signed)",
        "FMEP_bar_mean": "Friction MEP map",
        "BMEP_bar_mean": "Brake MEP map",
        "brake_power_est_kW": "Brake power map",
        "brake_torque_Nm": "Brake torque (MBT) map",
        "eta_indicated_thermal": "Indicated efficiency map",
        "eta_brake_thermal": "Brake efficiency map",
        "P_peak_bar": "Max in-cylinder pressure map",
        "dP_dtheta_max_bar_per_deg": "Max dP/dθ map",
        "spark_timing_deg_aTDC": "Spark timing map",
        "soc_deg": "SOC map",
        "combustion_duration_deg": "Combustion duration map",
        "ISFC_g_per_kWh": "ISFC map",
        "BSFC_g_per_kWh": "BSFC map",
        "system_total_mass_kg": "Total system mass map",
    }
    title = labels.get(quantity, quantity)
    fig = fig_load_map(df, quantity=quantity, y_column=y_column)
    if fig is None:
        fig, ax = plt.subplots(figsize=figure_size(width=8.0), constrained_layout=True)
        ax.text(0.5, 0.5, "No map data", ha="center", va="center", transform=ax.transAxes)
    stamp_figure(fig, "NL-CH-17", subtitle=title)
    return fig


def save_sweep_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def summarize_mbt_spark(df: pd.DataFrame) -> dict[str, Any]:
    """Spark timing [deg aTDC] and brake torque at MBT from a spark-timing sweep."""
    if df is None or df.empty:
        return {}
    sub = df.copy()
    if "error" in sub.columns:
        sub = sub[sub["error"].astype(str).str.strip() == ""]
    if sub.empty or "spark_timing_deg_aTDC" not in sub.columns:
        return {}

    torque_col = "brake_torque_Nm"
    if torque_col not in sub.columns:
        if "brake_power_est_kW" in sub.columns and "speed_rpm" in sub.columns:
            from noble_loop.diagnostics import shaft_torque_Nm

            sub = sub.copy()
            sub[torque_col] = [
                shaft_torque_Nm(float(p) * 1000.0, float(r))
                for p, r in zip(sub["brake_power_est_kW"], sub["speed_rpm"], strict=True)
            ]
        else:
            return {}

    best = sub.loc[sub[torque_col].astype(float).idxmax()]
    return {
        "mbt_spark_timing_deg_aTDC": float(best["spark_timing_deg_aTDC"]),
        "mbt_brake_torque_Nm": float(best[torque_col]),
        "mbt_brake_power_est_kW": float(best.get("brake_power_est_kW") or float("nan")),
    }


# ---------------------------------------------------------------------------
# Unified parameter sweep (x-axis × optional series overlay)
# ---------------------------------------------------------------------------

PARAMETER_SWEEP_AXES = (
    "speed_rpm",
    "m_o2_g_cycle",
    "mdot_o2_g_s",  # legacy absolute [g/s] axis
    "spark_timing_deg_aTDC",
    "compression_ratio",
    "system_pressure_bar",
    "valve",
)


def _cfg_with_valve_event(
    cfg: SimulatorConfig,
    *,
    axis: str,
    sweep_deg: float,
) -> SimulatorConfig:
    """Move one valve event angle, holding open duration fixed."""
    from noble_loop.valve import open_duration_deg, valve_timing_sweep_points

    axis_l = str(axis).lower()
    iv = cfg.valves.intake
    ev = cfg.valves.exhaust
    pts = valve_timing_sweep_points(
        [float(sweep_deg)],
        axis=axis_l,  # type: ignore[arg-type]
        intake_open_deg=iv.open_deg,
        intake_close_deg=iv.close_deg,
        exhaust_open_deg=ev.open_deg,
        exhaust_close_deg=ev.close_deg,
        intake_duration_deg=open_duration_deg(iv.open_deg, iv.close_deg),
        exhaust_duration_deg=open_duration_deg(ev.open_deg, ev.close_deg),
    )
    pt = pts[0]
    out = apply_ui_overrides(
        cfg,
        {
            "valves": {
                "intake": {
                    "open_deg": float(pt["IVO_deg"]),
                    "close_deg": float(pt["IVC_deg"]),
                },
                "exhaust": {
                    "open_deg": float(pt["EVO_deg"]),
                    "close_deg": float(pt["EVC_deg"]),
                },
            }
        },
    )
    out.valve_timing_opt = out.valve_timing_opt.model_copy(update={"enabled": False})
    return out


def _axis_column(axis: str) -> str:
    if axis == "valve":
        return "sweep_deg"
    return str(axis)


def _stamp_axis_value(row: dict[str, Any], axis: str, value: float) -> None:
    col = _axis_column(axis)
    row[col] = float(value)
    if axis == "system_pressure_bar":
        row["system_pressure_Pa"] = float(value) * PA_PER_BAR
        row["system_pressure_bar"] = float(value)


def run_parameter_sweep(
    cfg: SimulatorConfig,
    *,
    x_axis: str,
    x_values: Sequence[float],
    series_axis: str | None = None,
    series_values: Sequence[float] | None = None,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    spark_timing_deg_aTDC: float | None = None,
    compression_ratio: float | None = None,
    system_pressure_Pa: float | None = None,
    intake_temperature_K: float | None = None,
    valve_event: str = "ivc",
    mode: str = "fired",
    max_cycles: int = 50,
    ca_step_deg: float = 0.25,
    n_workers: int | None = None,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Sweep ``x_axis``; optionally overlay lines for discrete ``series_axis`` values.

    Non-swept operating-point fields come from the scalar arguments (and the
    project config when those are ``None``). Prefer ``m_o2_g_cycle``; legacy
    ``mdot_o2_g_s`` (absolute rate) remains accepted. Parallel on Linux/Hamilton;
    defaults to sequential on Windows unless ``n_workers`` is set.
    """
    x_ax = str(x_axis)
    if x_ax not in PARAMETER_SWEEP_AXES:
        raise ValueError(f"Unknown x_axis {x_ax!r}; expected one of {PARAMETER_SWEEP_AXES}")
    x_vals = [float(v) for v in x_values]
    if not x_vals:
        raise ValueError("x_values is empty")

    s_ax = str(series_axis) if series_axis else None
    if s_ax is not None:
        if s_ax not in PARAMETER_SWEEP_AXES:
            raise ValueError(
                f"Unknown series_axis {s_ax!r}; expected one of {PARAMETER_SWEEP_AXES}"
            )
        if s_ax == x_ax:
            raise ValueError("series_axis must differ from x_axis")
        s_vals: list[float | None] = [float(v) for v in (series_values or [])]
        if not s_vals:
            raise ValueError("series_values is empty when series_axis is set")
    else:
        s_vals = [None]

    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        m_o2_g_cycle = STANDARD_O2_G_CYCLE
    g_cyc_fixed = float(m_o2_g_cycle) if m_o2_g_cycle is not None else None
    g_s_fixed = (
        float(mdot_o2_g_s) if mdot_o2_g_s is not None and m_o2_g_cycle is None else None
    )
    load_label = (
        f"O₂={g_cyc_fixed:.3f} g/cycle"
        if g_cyc_fixed is not None
        else f"O₂={float(g_s_fixed):.2f} g/s"
    )

    points: list[tuple[float, float | None]] = [
        (float(x_val), None if s_val is None else float(s_val))
        for s_val in s_vals
        for x_val in x_vals
    ]
    n_jobs = len(points)
    # Fresh CA archive for this sweep (click-through from summary table).
    points_root = Path("results") / "sweeps" / "points"
    if points_root.exists():
        import shutil

        shutil.rmtree(points_root, ignore_errors=True)
    points_root.mkdir(parents=True, exist_ok=True)
    workers = (
        1
        if sys.platform == "win32" and n_workers is None
        else effective_sweep_workers(n_jobs, n_workers)
    )

    def _one(x_val: float, s_val: float | None, index: int) -> dict[str, Any]:
        return _parameter_point_job(
            (
                index - 1,
                cfg.model_dump(mode="python"),
                x_ax,
                float(x_val),
                s_ax,
                None if s_val is None else float(s_val),
                float(speed_rpm),
                g_cyc_fixed,
                g_s_fixed,
                spark_timing_deg_aTDC,
                compression_ratio,
                system_pressure_Pa,
                intake_temperature_K,
                str(valve_event),
                mode,
                int(max_cycles),
                float(ca_step_deg),
            )
        )[1]

    if workers <= 1:
        rows: list[dict[str, Any]] = []
        for i, (x_val, s_val) in enumerate(points, start=1):
            if progress:
                label_s = (
                    f"{s_ax}={s_val:g}" if s_ax is not None and s_val is not None else "—"
                )
                progress(
                    f"Parameter sweep {i}/{n_jobs}: {x_ax}={x_val:g} | "
                    f"series {label_s} | {float(speed_rpm):.0f} rpm | {load_label}"
                )
            rows.append(_one(float(x_val), s_val, i))
        return pd.DataFrame(rows)

    if progress:
        progress(f"Parallel parameter sweep: {n_jobs} points on {workers} workers")
    cfg_dict = cfg.model_dump(mode="python")
    payloads = [
        (
            i,
            cfg_dict,
            x_ax,
            float(x_val),
            s_ax,
            None if s_val is None else float(s_val),
            float(speed_rpm),
            g_cyc_fixed,
            g_s_fixed,
            spark_timing_deg_aTDC,
            compression_ratio,
            system_pressure_Pa,
            intake_temperature_K,
            str(valve_event),
            mode,
            int(max_cycles),
            float(ca_step_deg),
        )
        for i, (x_val, s_val) in enumerate(points)
    ]
    rows_out: list[dict[str, Any] | None] = [None] * n_jobs
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_parameter_point_job, p) for p in payloads]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows_out[idx] = row
            done += 1
            if progress:
                x_val, s_val = points[idx]
                label_s = (
                    f"{s_ax}={s_val:g}" if s_ax is not None and s_val is not None else "—"
                )
                err = str(row.get("error") or "")
                if err:
                    progress(
                        f"Parameter sweep {done}/{n_jobs} ({workers} workers): "
                        f"{x_ax}={x_val:g} | FAILED: {err}"
                    )
                else:
                    progress(
                        f"Parameter sweep {done}/{n_jobs} ({workers} workers): "
                        f"{x_ax}={x_val:g} | series {label_s}"
                    )
    return pd.DataFrame([r for r in rows_out if r is not None])


def _parameter_point_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any]]:
    """Worker for one parameter-sweep point.

    Payload (17-tuple)::
        index, cfg_dict, x_ax, x_val, s_ax, s_val, speed_rpm,
        m_o2_g_cycle, mdot_o2_g_s, spark, CR, P_sys, T_in, valve_event,
        mode, max_cycles, ca_step_deg

    Legacy 16-tuple (``mdot_o2_g_s`` only, no ``m_o2_g_cycle``) is still accepted.
    """
    if len(payload) == 16:
        (
            index,
            cfg_dict,
            x_ax,
            x_val,
            s_ax,
            s_val,
            speed_rpm,
            mdot_o2_g_s,
            spark_timing_deg_aTDC,
            compression_ratio,
            system_pressure_Pa,
            intake_temperature_K,
            valve_event,
            mode,
            max_cycles,
            ca_step_deg,
        ) = payload
        m_o2_g_cycle = None
    elif len(payload) >= 17:
        (
            index,
            cfg_dict,
            x_ax,
            x_val,
            s_ax,
            s_val,
            speed_rpm,
            m_o2_g_cycle,
            mdot_o2_g_s,
            spark_timing_deg_aTDC,
            compression_ratio,
            system_pressure_Pa,
            intake_temperature_K,
            valve_event,
            mode,
            max_cycles,
            ca_step_deg,
        ) = payload[:17]
    else:
        raise ValueError(f"_parameter_point_job payload too short: {len(payload)}")

    point_cfg = SimulatorConfig.model_validate(cfg_dict)
    rpm = float(speed_rpm)
    o2_cycle = float(m_o2_g_cycle) if m_o2_g_cycle is not None else None
    o2_rate = float(mdot_o2_g_s) if mdot_o2_g_s is not None else None
    spark = spark_timing_deg_aTDC
    cr = compression_ratio
    P_sys = system_pressure_Pa

    def _apply(axis: str, value: float) -> None:
        nonlocal point_cfg, rpm, o2_cycle, o2_rate, spark, cr, P_sys
        if axis == "speed_rpm":
            rpm = float(value)
        elif axis == "m_o2_g_cycle":
            o2_cycle = float(value)
            o2_rate = None
        elif axis == "mdot_o2_g_s":
            o2_rate = float(value)
            o2_cycle = None
        elif axis == "spark_timing_deg_aTDC":
            spark = float(value)
        elif axis == "compression_ratio":
            cr = float(value)
        elif axis == "system_pressure_bar":
            P_sys = float(value) * PA_PER_BAR
        elif axis == "valve":
            point_cfg = _cfg_with_valve_event(
                point_cfg, axis=valve_event, sweep_deg=float(value)
            )
        else:
            raise ValueError(f"Unhandled axis {axis!r}")

    if s_ax is not None and s_val is not None:
        _apply(s_ax, float(s_val))
    _apply(x_ax, float(x_val))

    if o2_cycle is None and o2_rate is None:
        o2_cycle = STANDARD_O2_G_CYCLE

    try:
        row, result = run_operating_point(
            point_cfg,
            mode=mode,
            speed_rpm=rpm,
            m_o2_g_cycle=o2_cycle,
            mdot_o2_g_s=None if o2_cycle is not None else o2_rate,
            spark_timing_deg_aTDC=spark,
            compression_ratio=cr,
            system_pressure_Pa=P_sys,
            intake_temperature_K=intake_temperature_K,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
        )
        row.setdefault("error", "")
        if not row.get("error"):
            pt_dir = Path("results") / "sweeps" / "points" / f"pt_{index:03d}"
            export_sweep_point_ca(result, pt_dir)
            row["point_dir"] = str(pt_dir)
    except Exception as exc:  # noqa: BLE001
        g_s_fail = (
            o2_g_s_from_g_cycle(o2_cycle, rpm)
            if o2_cycle is not None
            else float(o2_rate or 0.0)
        )
        row = _failed_sweep_row(speed_rpm=rpm, mdot_o2_g_s=g_s_fail, error=str(exc))
        if o2_cycle is not None:
            row["m_o2_g_cycle"] = float(o2_cycle)

    row["x_axis"] = x_ax
    row["x_value"] = float(x_val)
    _stamp_axis_value(row, x_ax, float(x_val))
    if x_ax == "valve":
        row["valve_axis"] = str(valve_event)
        row["sweep_deg"] = float(x_val)
    if s_ax is not None and s_val is not None:
        row["series_axis"] = s_ax
        row["series_value"] = float(s_val)
        _stamp_axis_value(row, s_ax, float(s_val))
        if s_ax == "valve":
            row["valve_axis"] = str(valve_event)
    else:
        row["series_axis"] = ""
        row["series_value"] = float("nan")
    return index, row
