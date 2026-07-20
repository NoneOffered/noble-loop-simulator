"""Mass / composition injectors (ports, manifolds, cylinders)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from noble_loop.thermo import ThermoBackend


@dataclass(frozen=True)
class InjectorRuntime:
    """Precomputed continuous/pulsed injector ready for the gas-exchange ODE."""

    id: str
    target: str  # intake_manifold | exhaust_manifold | intake_ambient | exhaust_ambient | cylinder_<id>
    enabled: bool
    Y: dict[str, float]  # mass fractions
    h_J_per_kg: float
    temperature_K: float
    mdot_kg_s: float  # continuous baseline
    pulse_mass_kg: float
    pulse_start_deg: float
    pulse_duration_deg: float
    angle_basis: str  # global | local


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
        candidates.append(cfg.parent / "mechanisms" / "burke_h2" / Path(mechanism).name)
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
