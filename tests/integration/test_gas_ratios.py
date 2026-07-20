"""Closed-loop gas composition and H₂/O₂ stoichiometry checks.

Verifies that pure-Ar loop fill, injector pairing, and in-cylinder states
maintain the expected mass ratios after the pure-Ar initial-fill change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine
from ui.sweep_runner import (
    PURE_AR_LOOP_COMPOSITION,
    STOICH_O2_PER_H2_MASS,
    apply_operating_point,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"

# Allow small numerical drift in mixed CVs and gas-exchange handover.
_PHI_RTOL = 0.08
_MIN_REACTANT_Y = 1e-4


def _phi_mass(*, h2: float, o2: float) -> float:
    """φ proxy from mass inventories: 1.0 when m_O₂ / m_H₂ = 8."""
    if h2 < 1e-15 and o2 < 1e-15:
        return float("nan")
    if o2 < 1e-15:
        return float("inf")
    return h2 * STOICH_O2_PER_H2_MASS / o2


def _phi_from_Y(Y: dict[str, float]) -> float:
    return _phi_mass(h2=float(Y.get("H2", 0.0)), o2=float(Y.get("O2", 0.0)))


def _phi_from_masses(masses: dict[str, float]) -> float:
    return _phi_mass(h2=float(masses.get("H2", 0.0)), o2=float(masses.get("O2", 0.0)))


def _nearest_local_index(cyl, target_deg: float) -> int:
    loc = np.asarray(cyl.history["theta_local"], dtype=float)
    return int(np.argmin(np.abs(loc - (target_deg % 720.0))))


def _injector_mdots(engine: Engine) -> tuple[float, float]:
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


def _ivc_masses(cyl, ivc_deg: float) -> dict[str, float]:
    idx = _nearest_local_index(cyl, ivc_deg)
    mass = float(cyl.history["mass"][idx])
    return {
        sp: float(cyl.species_history[sp][idx]) * mass
        for sp in cyl.species_history
        if len(cyl.species_history[sp]) > idx
    }


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.mark.integration
def test_yaml_loop_fill_is_pure_argon(cfg) -> None:
    assert cfg.thermo.intake_composition["AR"] == pytest.approx(1.0, rel=1e-12)
    assert cfg.thermo.intake_composition.get("O2", 0.0) == pytest.approx(0.0, abs=1e-12)
    assert cfg.thermo.exhaust_composition["AR"] == pytest.approx(1.0, rel=1e-12)
    assert cfg.thermo.exhaust_composition.get("O2", 0.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize("o2_pct", [10.0, 20.0, 30.0])
def test_operating_point_keeps_pure_ar_and_stoich_injectors(cfg, o2_pct: float) -> None:
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=o2_pct)
    assert pt.thermo.intake_composition == PURE_AR_LOOP_COMPOSITION
    assert pt.thermo.exhaust_composition == PURE_AR_LOOP_COMPOSITION

    eng = Engine(pt, mode="fired")
    h2, o2 = _injector_mdots(eng)
    assert h2 > 0.0
    assert o2 / h2 == pytest.approx(STOICH_O2_PER_H2_MASS, rel=1e-12)


@pytest.mark.integration
def test_initial_manifolds_pure_argon(cfg) -> None:
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    for cv in (eng.intake_manifold, eng.exhaust_manifold):
        assert cv.Y["AR"] == pytest.approx(1.0, rel=1e-9)
        assert cv.Y.get("O2", 0.0) == pytest.approx(0.0, abs=1e-9)
        assert cv.Y.get("H2", 0.0) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.integration
@pytest.mark.parametrize("o2_pct", [10.0, 20.0, 30.0])
def test_ivc_trapped_charge_stoichiometric(cfg, o2_pct: float) -> None:
    """At IVC, reactant mass ratio m_O₂/m_H₂ should match stoich (8:1)."""
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=o2_pct)
    result = Engine(pt, mode="fired").run()
    ivc_deg = float(pt.valves.intake.close_deg)

    for cyl in result.cylinders:
        masses = _ivc_masses(cyl, ivc_deg)
        h2 = masses.get("H2", 0.0)
        o2 = masses.get("O2", 0.0)
        assert h2 > 1e-9, "IVC charge must contain injected H₂"
        assert o2 > 1e-9, "IVC charge must contain injected O₂"
        assert o2 / h2 == pytest.approx(STOICH_O2_PER_H2_MASS, rel=_PHI_RTOL)


@pytest.mark.integration
def test_intake_manifold_reactants_stoichiometric_after_run(cfg) -> None:
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    eng.run()

    Y = eng.intake_manifold.Y
    assert Y.get("H2", 0.0) > _MIN_REACTANT_Y
    assert Y.get("O2", 0.0) > _MIN_REACTANT_Y
    phi = _phi_from_Y(Y)
    assert phi == pytest.approx(1.0, rel=_PHI_RTOL)


@pytest.mark.integration
def test_cylinder_phi_near_stoich_through_closed_cycle(cfg) -> None:
    """IVC, firing TDC, and EVO should retain stoich reactant ratio pre/post burn."""
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    result = Engine(pt, mode="fired").run()
    cyl = result.cylinders[0]
    ivc_deg = float(pt.valves.intake.close_deg)
    evo_deg = float(pt.valves.exhaust.open_deg)

    for label, angle in (("IVC", ivc_deg), ("firing_TDC", 0.0), ("EVO", evo_deg)):
        masses = _ivc_masses(cyl, angle)
        h2 = masses.get("H2", 0.0)
        o2 = masses.get("O2", 0.0)
        if h2 < 1e-9 or o2 < 1e-9:
            continue
        phi = _phi_from_masses(masses)
        assert phi == pytest.approx(1.0, rel=_PHI_RTOL), f"{label} phi={phi:.3f}"


@pytest.mark.integration
def test_exhaust_products_dominate_after_burn(cfg) -> None:
    """Exhaust-side CV should show burned products (H₂O) with Ar still dominant."""
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    eng.run()

    Y = eng.exhaust_manifold.Y
    assert Y.get("H2O", 0.0) > 0.01
    assert Y.get("H2", 0.0) < 0.05
    # Some fresh-charge short-circuit into EM is expected with valve overlap;
    # burned gas still keeps O₂ well below the intake target (~0.20).
    assert Y.get("O2", 0.0) < 0.15
    assert Y.get("AR", 0.0) > 0.5
    assert Y.get("H2O", 0.0) > eng.intake_manifold.Y.get("H2O", 0.0)


@pytest.mark.integration
def test_condenser_strips_water_from_recycle(cfg) -> None:
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    eng.run()

    y_em_h2o = float(eng.exhaust_manifold.Y.get("H2O", 0.0))
    y_cd_h2o = float(eng.condenser.Y.get("H2O", 0.0))
    assert y_cd_h2o < y_em_h2o


def _system_h2o_mass(eng) -> float:
    m = 0.0
    for cyl in eng.cylinders:
        m += cyl.cv.mass_kg * float(cyl.cv.state.Y.get("H2O", 0.0))
    for cv in (eng.intake_manifold, eng.exhaust_manifold, eng.condenser):
        m += cv.mass_kg * float(cv.state.Y.get("H2O", 0.0))
    return m


def _system_total_mass(eng) -> float:
    m = sum(cyl.cv.mass_kg for cyl in eng.cylinders)
    m += eng.intake_manifold.mass_kg + eng.exhaust_manifold.mass_kg + eng.condenser.mass_kg
    return m


@pytest.mark.integration
def test_condenser_balances_combustion_water(cfg) -> None:
    """Condensate drain must keep loop H₂O inventory from runaway growth."""
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0, max_cycles=20)

    eng = Engine(pt, mode="fired")
    result = eng.run(max_cycles=20, ca_step_deg=4.0)

    m_h2o = _system_h2o_mass(eng)
    m_tot = _system_total_mass(eng)
    cond = float(result.summary.get("condensate_kg_last_cycle") or 0.0)
    fuel = float(
        (result.summary.get("engine_performance") or {}).get("fuel_mass_kg_cycle")
        or result.summary.get("fuel_mass_kg_cycle")
        or 0.0
    )
    # Stoich: 1 kg H2 → 9 kg H2O; allow slack for incomplete burn / top-up
    h2o_prod = max(fuel, 1e-12) * 9.0

    assert cond > 0.15 * h2o_prod
    assert m_h2o / m_tot < 0.12
