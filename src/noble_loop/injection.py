"""Mass / composition injectors (ports, manifolds, cylinders).

Also provides the optional in-cylinder liquid-water film evaporation model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from noble_loop.thermo import ThermoBackend

# Gas injector location tokens used by the ODE / UI.
GAS_INJECTION_TARGETS = (
    "intake_manifold",
    "intake_runner",
    "in_cylinder",
    "exhaust_manifold",
)

# Mass O₂ / mass H₂ for 2 H₂ + O₂ → 2 H₂O (exact MW: 31.9988 / (2·2.016)).
# Load is O₂; H₂ ṁ is always derived as ṁ_O₂ / this ratio when stoich_injection is on.
STOICH_O2_PER_H2_MASS = 31.9988 / (2.0 * 2.016)


def mdot_h2_from_o2(
    mdot_o2_kg_s: float,
    *,
    stoich_o2_per_h2: float = STOICH_O2_PER_H2_MASS,
) -> float:
    """Stoichiometric H₂ mass-flow [kg/s] for a commanded O₂ injection rate."""
    ratio = float(stoich_o2_per_h2)
    if ratio <= 0.0:
        raise ValueError("stoich_o2_per_h2 must be > 0")
    return float(max(mdot_o2_kg_s, 0.0)) / ratio


def is_h2_injector(composition: Mapping[str, float] | None, injector_id: str = "") -> bool:
    comp = composition or {}
    return float(comp.get("H2", 0.0)) >= 0.5 or "h2" in str(injector_id).lower()


def is_o2_injector(composition: Mapping[str, float] | None, injector_id: str = "") -> bool:
    comp = composition or {}
    return float(comp.get("O2", 0.0)) >= 0.5 or "o2" in str(injector_id).lower()


def sync_stoich_h2_from_o2_injections(
    injections: list[Any],
    *,
    stoich_o2_per_h2: float = STOICH_O2_PER_H2_MASS,
) -> list[Any]:
    """Rewrite H₂ injector ṁ / pulse mass from Σ O₂ (stoich). O₂ is the load input."""
    if not injections:
        return injections
    o2_mdot = 0.0
    o2_pulse = 0.0
    h2_idxs: list[int] = []
    for i, inj in enumerate(injections):
        # Support both pydantic models and plain dicts.
        if isinstance(inj, Mapping):
            enabled = bool(inj.get("enabled", True))
            comp = inj.get("composition") or {}
            inj_id = str(inj.get("id") or "")
            mdot = float(inj.get("mdot_kg_s") or 0.0)
            pulse = float(inj.get("pulse_mass_kg") or 0.0)
        else:
            enabled = bool(getattr(inj, "enabled", True))
            comp = getattr(inj, "composition", None) or {}
            inj_id = str(getattr(inj, "id", "") or "")
            mdot = float(getattr(inj, "mdot_kg_s", 0.0) or 0.0)
            pulse = float(getattr(inj, "pulse_mass_kg", 0.0) or 0.0)
        if not enabled:
            continue
        if is_o2_injector(comp, inj_id):
            o2_mdot += mdot
            o2_pulse += pulse
        elif is_h2_injector(comp, inj_id):
            h2_idxs.append(i)
    if not h2_idxs:
        return injections
    m_h2 = mdot_h2_from_o2(o2_mdot, stoich_o2_per_h2=stoich_o2_per_h2)
    p_h2 = mdot_h2_from_o2(o2_pulse, stoich_o2_per_h2=stoich_o2_per_h2)
    n = len(h2_idxs)
    share_m = m_h2 / n
    share_p = p_h2 / n
    out = list(injections)
    for i in h2_idxs:
        inj = out[i]
        if isinstance(inj, Mapping):
            updated = dict(inj)
            updated["mdot_kg_s"] = share_m
            updated["pulse_mass_kg"] = share_p
            out[i] = updated
        elif hasattr(inj, "model_copy"):
            out[i] = inj.model_copy(update={"mdot_kg_s": share_m, "pulse_mass_kg": share_p})
        else:
            out[i] = replace(inj, mdot_kg_s=share_m, pulse_mass_kg=share_p)
    return out


# Defaults for timed (local-CA) injection when the target is cylinder-connected.
DEFAULT_DI_PULSE_START_DEG = -40.0  # deg aTDC (local)
DEFAULT_DI_PULSE_DURATION_DEG = 25.0
DEFAULT_RUNNER_PULSE_START_DEG = 360.0  # early intake stroke (local)
DEFAULT_RUNNER_PULSE_DURATION_DEG = 120.0


def is_cylinder_connected_target(target: str) -> bool:
    """True for port / DI targets that should use a timed pulse, not continuous ṁ."""
    t = str(target or "").strip().lower()
    return t in ("in_cylinder", "intake_runner") or t.startswith("cylinder_")


def default_pulse_schedule(target: str) -> tuple[float, float]:
    """Return (pulse_start_deg, pulse_duration_deg) defaults for ``target``."""
    t = str(target or "").strip().lower()
    if t == "intake_runner":
        return DEFAULT_RUNNER_PULSE_START_DEG, DEFAULT_RUNNER_PULSE_DURATION_DEG
    return DEFAULT_DI_PULSE_START_DEG, DEFAULT_DI_PULSE_DURATION_DEG


def cycle_period_s(speed_rpm: float) -> float:
    """4-stroke engine cycle period [s] at ``speed_rpm``."""
    return 120.0 / float(max(speed_rpm, 1e-9))


def continuous_mdot_to_pulse_mass_kg(mdot_kg_s: float, speed_rpm: float) -> float:
    """Mass delivered once per engine cycle for a continuous rate [kg]."""
    return float(max(mdot_kg_s, 0.0)) * cycle_period_s(speed_rpm)


def ensure_timed_cylinder_injection(
    *,
    target: str,
    mdot_kg_s: float,
    pulse_mass_kg: float,
    pulse_start_deg: float,
    pulse_duration_deg: float,
    angle_basis: str,
    speed_rpm: float,
) -> dict[str, float | str]:
    """Normalize a cylinder-connected injector to a local-CA timed pulse.

    Continuous ṁ is converted to ``pulse_mass_kg`` (= ṁ · t_cycle) and cleared so
    the dose is not double-counted. Missing timing gets DI / runner defaults.
    """
    if not is_cylinder_connected_target(target):
        return {}
    start = float(pulse_start_deg)
    dur = float(pulse_duration_deg)
    if dur <= 0.0:
        start, dur = default_pulse_schedule(target)
    mdot = float(max(mdot_kg_s, 0.0))
    pulse = float(max(pulse_mass_kg, 0.0))
    if mdot > 0.0 and pulse <= 0.0:
        pulse = continuous_mdot_to_pulse_mass_kg(mdot, speed_rpm)
    # Timed delivery only — clear continuous baseline.
    return {
        "angle_basis": "local",
        "pulse_start_deg": float(start),
        "pulse_duration_deg": float(dur),
        "pulse_mass_kg": float(pulse),
        "mdot_kg_s": 0.0,
    }


def apply_timed_injection_to_config_list(
    injections: list,
    *,
    speed_rpm: float,
):
    """Return a new injections list with cylinder-connected entries timed."""
    out = []
    for inj in injections:
        upd = ensure_timed_cylinder_injection(
            target=str(inj.target),
            mdot_kg_s=float(inj.mdot_kg_s),
            pulse_mass_kg=float(inj.pulse_mass_kg),
            pulse_start_deg=float(inj.pulse_start_deg),
            pulse_duration_deg=float(inj.pulse_duration_deg),
            angle_basis=str(inj.angle_basis),
            speed_rpm=float(speed_rpm),
        )
        out.append(inj.model_copy(update=upd) if upd else inj)
    return out


_MW_H2O = 18.01528
_R_H2O = 461.52  # J/(kg·K)
_T_CRIT_H2O = 647.096
_H_FG_REF = 2.45e6  # J/kg near 0 °C
_H_FG_BOIL = 2.257e6  # J/kg at 100 °C


@dataclass(frozen=True)
class InjectorRuntime:
    """Precomputed continuous/pulsed injector ready for the gas-exchange ODE."""

    id: str
    # intake_manifold | intake_runner | in_cylinder | exhaust_manifold | cylinder_<id>
    target: str
    enabled: bool
    Y: dict[str, float]  # mass fractions
    h_J_per_kg: float
    temperature_K: float
    mdot_kg_s: float  # continuous baseline
    pulse_mass_kg: float
    pulse_start_deg: float
    pulse_duration_deg: float
    angle_basis: str  # global | local


@dataclass(frozen=True)
class WaterInjectorRuntime:
    """Per-cylinder liquid water injector + film evaporation parameters."""

    enabled: bool
    temperature_K: float
    mdot_kg_s: float  # per cylinder
    pulse_mass_kg: float  # per cylinder
    pulse_start_deg: float
    pulse_duration_deg: float
    angle_basis: str
    evaporation_time_constant_s: float
    max_evaporation_rate_1_per_s: float


def resolve_mechanism_path(mechanism: str, *, config_dir: str | None = None) -> str:
    """Resolve mechanism path: absolute, CWD, config-dir, repo root, then Cantera."""
    from pathlib import Path

    p = Path(mechanism)
    if p.is_file():
        return str(p.resolve())
    candidates: list[Path] = []
    if config_dir:
        cfg = Path(config_dir)
        candidates.append(cfg / mechanism)
        candidates.append(cfg.parent / mechanism)
        candidates.append(cfg.parent / "mechanisms" / Path(mechanism).name)
        candidates.append(cfg.parent / "mechanisms" / "wang_h2" / Path(mechanism).name)
    candidates.append(Path.cwd() / mechanism)
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    # Leave bare Cantera names (air.yaml, gri30.yaml) to Cantera
    return mechanism


def mole_to_mass_Y(backend: ThermoBackend, X: Mapping[str, float]) -> dict[str, float]:
    st = backend.set_TPX(300.0, 101325.0, dict(X), basis="mole")
    return dict(st.Y)


def injectant_enthalpy(
    backend: ThermoBackend,
    composition: Mapping[str, float],
    *,
    temperature_K: float,
    pressure_Pa: float = 101325.0,
    basis: str = "mole",
) -> tuple[dict[str, float], float]:
    st = backend.set_TPX(temperature_K, pressure_Pa, dict(composition), basis=basis)
    return dict(st.Y), float(st.h)


def build_tracked_species(
    backend: ThermoBackend,
    *compositions: Mapping[str, float] | None,
    preferred_balance: str = "N2",
) -> tuple[str, ...]:
    """Union of species appearing in compositions; balance species last."""
    names: list[str] = []
    available = set(backend.species_names)
    for comp in compositions:
        if not comp:
            continue
        for sp in comp:
            key = sp if sp in available else sp.upper()
            if key not in available:
                # Cantera air uses AR not Ar
                alts = [sp.upper(), sp.capitalize()]
                key = next((a for a in alts if a in available), None)  # type: ignore[assignment]
            if key and key not in names:
                names.append(key)
    bal = preferred_balance if preferred_balance in available else backend.species_names[-1]
    names = [n for n in names if n != bal]
    if not names:
        # Fallback minimal air pair
        if "O2" in available:
            names = ["O2"]
        else:
            names = [backend.species_names[0]]
    names.append(bal)
    return tuple(names)


def mdots_topup_o2_target(
    mdot_recycle: float,
    y_o2_recycle: float,
    y_o2_target: float,
    *,
    y_h2_recycle: float = 0.0,
    stoich_o2_per_h2: float = 8.0,
) -> tuple[float, float]:
    """Top-up (ṁ_H₂, ṁ_O₂) for load O₂ % and stoich H₂ with *total* oxygen.

    Combined stream = recycle + injected O₂ + injected H₂. Targets:

        Y_O₂ = y_target
        (recycle H₂ + injected H₂) · stoich = (recycle O₂ + injected O₂)

    Recycle O₂ and H₂ are both credited so neither oxidizer nor fuel is
    double-counted. Injected rates are clamped at ≥ 0.
    """
    m_r = float(max(mdot_recycle, 0.0))
    y = float(y_o2_target)
    if y < 0.0:
        y = 0.0
    if y > 0.999:
        y = 0.999
    y_o2_r = float(y_o2_recycle)
    if y_o2_r < 0.0:
        y_o2_r = 0.0
    if y_o2_r > 1.0:
        y_o2_r = 1.0
    y_h2_r = float(y_h2_recycle)
    if y_h2_r < 0.0:
        y_h2_r = 0.0
    if y_h2_r > 1.0:
        y_h2_r = 1.0
    if m_r <= 0.0 or y <= 0.0:
        return 0.0, 0.0
    # Dry non-reactant fraction of recycle (everything except O₂ and H₂)
    y_inert_r = max(0.0, 1.0 - y_o2_r - y_h2_r)
    denom = 1.0 - y * (1.0 + 1.0 / stoich_o2_per_h2)
    if denom <= 1e-12:
        return 0.0, 0.0
    # Combined mass flow that realises Y_O₂=y and stoich H₂ (crediting recycle)
    M = m_r * y_inert_r / denom
    mdot_o2 = y * M - m_r * y_o2_r
    mdot_h2 = (y / stoich_o2_per_h2) * M - m_r * y_h2_r
    return float(max(mdot_h2, 0.0)), float(max(mdot_o2, 0.0))


# 1 kg H2 + 8 kg O2 → 9 kg H2O (mass)
_H2O_PER_REACTANT_MASS = 9.0


def mdots_from_condensate_rate(
    mdot_water_kg_s: float,
    *,
    stoich_o2_per_h2: float = 8.0,
) -> tuple[float, float]:
    """Stoich H₂/O₂ injectant rates [kg/s] to balance liquid H₂O removal."""
    m_total = float(max(mdot_water_kg_s, 0.0))
    if m_total <= 0.0:
        return 0.0, 0.0
    denom = 1.0 + float(stoich_o2_per_h2)
    mdot_h2 = m_total / denom
    mdot_o2 = float(stoich_o2_per_h2) * m_total / denom
    return mdot_h2, mdot_o2


def average_recycle_flow_samples(
    samples: list[tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Flow-weighted mean (ṁ, Y_O₂, Y_H₂) over cycle samples ``(mdot, y_o2, y_h2)``."""
    if not samples:
        return 0.0, 0.0, 0.0
    m_sum = 0.0
    mo2 = 0.0
    mh2 = 0.0
    for mdot, y_o2, y_h2 in samples:
        m = float(max(mdot, 0.0))
        if m <= 0.0:
            continue
        m_sum += m
        mo2 += m * float(max(y_o2, 0.0))
        mh2 += m * float(max(y_h2, 0.0))
    if m_sum <= 1e-15:
        return 0.0, 0.0, 0.0
    n = float(len(samples))
    return m_sum / n, mo2 / m_sum, mh2 / m_sum


def reactant_mdot_from_fuel_burn_rate(
    mdot_fuel_h2_kg_s: float,
    *,
    stoich_o2_per_h2: float = 8.0,
) -> float:
    """Total stoich reactant mass flow (H₂ + O₂) for a H₂ burn rate [kg/s]."""
    m_h2 = float(max(mdot_fuel_h2_kg_s, 0.0))
    return m_h2 * (1.0 + float(stoich_o2_per_h2))


def instantaneous_mdot(inj: InjectorRuntime, angle_deg: float, omega_deg_s: float) -> float:
    """Return injectant mass-flow [kg/s] at the given angle."""
    if not inj.enabled:
        return 0.0
    mdot = max(inj.mdot_kg_s, 0.0)
    if inj.pulse_mass_kg > 0.0 and inj.pulse_duration_deg > 0.0 and omega_deg_s > 0.0:
        start = inj.pulse_start_deg
        dur = inj.pulse_duration_deg
        # Normalize angle into a window that may wrap
        a = angle_deg % 720.0
        s = start % 720.0
        e = (s + dur) % 720.0
        in_pulse = (s <= a < e) if e > s else (a >= s or a < e)
        if in_pulse:
            dt = dur / omega_deg_s
            mdot += inj.pulse_mass_kg / max(dt, 1e-12)
    return mdot


def instantaneous_water_mdot(
    water: WaterInjectorRuntime, angle_deg: float, omega_deg_s: float
) -> float:
    """Liquid water injection rate [kg/s] for one cylinder at ``angle_deg``."""
    if not water.enabled:
        return 0.0
    # Reuse gas pulse schedule via a thin adapter.
    proxy = InjectorRuntime(
        id="water",
        target="in_cylinder",
        enabled=True,
        Y={"H2O": 1.0},
        h_J_per_kg=0.0,
        temperature_K=water.temperature_K,
        mdot_kg_s=water.mdot_kg_s,
        pulse_mass_kg=water.pulse_mass_kg,
        pulse_start_deg=water.pulse_start_deg,
        pulse_duration_deg=water.pulse_duration_deg,
        angle_basis=water.angle_basis,
    )
    return instantaneous_mdot(proxy, angle_deg, omega_deg_s)


def water_psat_extended_Pa(T_K: float) -> float:
    """H₂O saturation pressure [Pa] for film evaporation (273–647 K)."""
    from noble_loop.condenser import water_psat_Pa

    T = float(T_K)
    if T < 273.16:
        return 0.0
    if T >= _T_CRIT_H2O:
        return 22.064e6
    if T <= 373.15:
        return float(water_psat_Pa(T))
    # Clausius–Clapeyron from the normal boiling point.
    return float(
        101325.0
        * math.exp(-_H_FG_BOIL / _R_H2O * (1.0 / T - 1.0 / 373.15))
    )


def water_h_fg_J_per_kg(T_K: float) -> float:
    """Latent heat of vaporization [J/kg], linearly tapered to zero at T_crit."""
    T = float(min(max(T_K, 273.16), _T_CRIT_H2O))
    return float(_H_FG_REF * (_T_CRIT_H2O - T) / (_T_CRIT_H2O - 273.16))


def h2o_partial_pressure_Pa(Y: Mapping[str, float], P_Pa: float) -> float:
    """Partial pressure of H₂O from mass fractions."""
    from noble_loop.condenser import mole_fractions

    X = mole_fractions(dict(Y))
    return float(max(P_Pa, 0.0)) * float(X.get("H2O", 0.0))


def liquid_water_evaporation_rate(
    m_liquid_kg: float,
    *,
    T_K: float,
    P_Pa: float,
    Y: Mapping[str, float],
    time_constant_s: float,
    max_rate_1_per_s: float = 200.0,
) -> float:
    """Film evaporation rate [kg/s]: (m/τ)·max(0,(P_sat−P_v)/P_sat)."""
    m = float(max(m_liquid_kg, 0.0))
    if m <= 1e-16:
        return 0.0
    tau = float(max(time_constant_s, 1e-9))
    P_sat = water_psat_extended_Pa(T_K)
    if P_sat <= 1.0:
        return 0.0
    P_v = h2o_partial_pressure_Pa(Y, P_Pa)
    drive = (P_sat - P_v) / P_sat
    if drive <= 0.0:
        return 0.0
    rate = (m / tau) * drive
    rate = min(rate, m * float(max(max_rate_1_per_s, 0.0)))
    return float(max(rate, 0.0))


def fold_liquid_evaporation(
    dm: float,
    dU: float,
    ds,
    *,
    mdot_evap: float,
    h_vap_J_per_kg: float,
    h_fg_J_per_kg: float,
    Y_h2o_unit,
    n_indep: int,
):
    """Add evaporated H₂O vapour to gas rates and remove latent heat from U."""
    if mdot_evap <= 0.0:
        return dm, dU, ds
    # Vapour mass enters with h_vap; latent heat is taken from the gas.
    dU = dU + mdot_evap * (float(h_vap_J_per_kg) - float(h_fg_J_per_kg))
    dm = dm + mdot_evap
    ds = ds + mdot_evap * Y_h2o_unit[:n_indep]
    return dm, dU, ds


def apply_direct_gas_injection_step(
    *,
    mass_kg: float,
    U_J: float,
    species_masses: dict[str, float],
    injectors: list[InjectorRuntime],
    angle_deg: float,
    omega_deg_s: float,
    dt_s: float,
) -> tuple[float, float, dict[str, float]]:
    """Add gaseous DI mass/enthalpy over ``dt_s`` into a closed-cycle charge."""
    if not injectors or dt_s <= 0.0:
        return float(mass_kg), float(U_J), species_masses
    masses = dict(species_masses)
    m = float(mass_kg)
    U = float(U_J)
    for inj in injectors:
        mdot = instantaneous_mdot(inj, float(angle_deg), float(omega_deg_s))
        dm = mdot * float(dt_s)
        if dm <= 0.0:
            continue
        U += dm * float(inj.h_J_per_kg)
        m += dm
        for sp, y in inj.Y.items():
            masses[sp] = float(masses.get(sp, 0.0)) + dm * float(y)
    return m, U, masses


def apply_liquid_evaporation_step(
    *,
    mass_kg: float,
    U_J: float,
    species_masses: dict[str, float],
    m_liquid_kg: float,
    T_K: float,
    P_Pa: float,
    dt_s: float,
    water: WaterInjectorRuntime,
    h_vap_J_per_kg: float,
    angle_deg: float | None = None,
    omega_deg_s: float = 0.0,
) -> tuple[float, float, dict[str, float], float, float, float]:
    """Explicit liquid inject + evaporate over ``dt_s`` (closed-cycle helper).

    Returns
    -------
    mass_kg, U_J, species_masses, m_liquid_kg, mdot_inj, mdot_evap
    """
    m_liq = float(max(m_liquid_kg, 0.0))
    mdot_inj = 0.0
    if angle_deg is not None and water.enabled:
        mdot_inj = instantaneous_water_mdot(water, float(angle_deg), float(omega_deg_s))
        m_liq += mdot_inj * float(max(dt_s, 0.0))

    Y = {}
    m = float(max(mass_kg, 0.0))
    if m > 1e-15:
        Y = {sp: float(ms) / m for sp, ms in species_masses.items() if ms > 0.0}

    mdot_evap = liquid_water_evaporation_rate(
        m_liq,
        T_K=T_K,
        P_Pa=P_Pa,
        Y=Y,
        time_constant_s=water.evaporation_time_constant_s,
        max_rate_1_per_s=water.max_evaporation_rate_1_per_s,
    )
    dm = mdot_evap * float(max(dt_s, 0.0))
    dm = min(dm, m_liq)
    if dm > 0.0:
        h_fg = water_h_fg_J_per_kg(T_K)
        U_J = float(U_J) + dm * (float(h_vap_J_per_kg) - h_fg)
        mass_kg = float(mass_kg) + dm
        species_masses = dict(species_masses)
        species_masses["H2O"] = float(species_masses.get("H2O", 0.0)) + dm
        m_liq = max(0.0, m_liq - dm)
        mdot_evap = dm / float(max(dt_s, 1e-15))
    else:
        mdot_evap = 0.0
    return float(mass_kg), float(U_J), species_masses, float(m_liq), float(mdot_inj), float(mdot_evap)
