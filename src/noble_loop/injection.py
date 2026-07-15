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
