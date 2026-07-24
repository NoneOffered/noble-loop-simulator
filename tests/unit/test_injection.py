"""Injection of H2 / O2 / water into manifolds and cylinders."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import InjectionConfig, WaterInjectionConfig, load_config
from noble_loop.engine import Engine
from noble_loop.injection import (
    InjectorRuntime,
    WaterInjectorRuntime,
    apply_liquid_evaporation_step,
    instantaneous_mdot,
    liquid_water_evaporation_rate,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_pulse_mdot_fires_inside_window() -> None:
    inj = InjectorRuntime(
        id="p",
        target="cylinder_1",
        enabled=True,
        Y={"H2": 1.0},
        h_J_per_kg=0.0,
        temperature_K=300.0,
        mdot_kg_s=0.0,
        pulse_mass_kg=1e-4,
        pulse_start_deg=-20.0,
        pulse_duration_deg=20.0,
        angle_basis="local",
    )
    omega = 2000.0 * 360.0 / 60.0
    assert instantaneous_mdot(inj, -10.0, omega) > 0.0
    assert instantaneous_mdot(inj, 30.0, omega) == 0.0


@pytest.mark.unit
def test_injection_targets_accepted() -> None:
    for tgt in ("intake_manifold", "intake_runner", "in_cylinder", "cylinder_2"):
        inj = InjectionConfig(
            id="t",
            target=tgt,
            composition={"H2": 1.0},
            mdot_kg_s=1e-4,
        )
        assert inj.target == tgt


@pytest.mark.unit
def test_liquid_evaporation_adds_h2o_and_cools() -> None:
    water = WaterInjectorRuntime(
        enabled=True,
        temperature_K=300.0,
        mdot_kg_s=0.0,
        pulse_mass_kg=0.0,
        pulse_start_deg=0.0,
        pulse_duration_deg=0.0,
        angle_basis="local",
        evaporation_time_constant_s=0.005,
        max_evaporation_rate_1_per_s=500.0,
    )
    m0 = 1.0e-3
    U0 = 500.0  # J
    species = {"AR": m0}
    m_liq = 2.0e-5
    rate = liquid_water_evaporation_rate(
        m_liq,
        T_K=400.0,
        P_Pa=5.0e5,
        Y={"AR": 1.0},
        time_constant_s=0.005,
    )
    assert rate > 0.0
    m1, U1, sp1, m_liq1, _inj, ev = apply_liquid_evaporation_step(
        mass_kg=m0,
        U_J=U0,
        species_masses=species,
        m_liquid_kg=m_liq,
        T_K=400.0,
        P_Pa=5.0e5,
        dt_s=1.0e-3,
        water=water,
        h_vap_J_per_kg=-1.3e7,
        angle_deg=0.0,
        omega_deg_s=1.0e4,
    )
    assert ev > 0.0
    assert m1 > m0
    assert sp1.get("H2O", 0.0) > 0.0
    assert m_liq1 < m_liq
    assert U1 < U0 + (m1 - m0) * (-1.3e7) + 1.0


@pytest.mark.integration
def test_h2_injection_into_intake_manifold_raises_h2_mass() -> None:
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 2
    cfg.numerics.ca_step_deg = 4.0
    cfg.injections = [
        InjectionConfig(
            id="h2_im",
            enabled=True,
            target="intake_manifold",
            composition={"H2": 1.0},
            mdot_kg_s=5e-4,
            temperature_K=300.0,
        )
    ]
    assert "H2" in (cfg.thermo.tracked_species or [])
    eng = Engine(cfg, mode="motored")
    r = eng.run(max_cycles=2, ca_step_deg=4.0)
    y_h2 = float(eng.intake_manifold.Y.get("H2", 0.0))
    assert y_h2 > 1e-4
    assert r.cycles_run >= 1


@pytest.mark.unit
def test_mdot_h2_from_o2_and_config_sync() -> None:
    from noble_loop.config import InjectionConfig, SimulatorConfig, load_config
    from noble_loop.injection import STOICH_O2_PER_H2_MASS, mdot_h2_from_o2

    assert mdot_h2_from_o2(0.008) == pytest.approx(0.008 / STOICH_O2_PER_H2_MASS)

    base = load_config(ROOT / "config" / "conventional_engine.yaml")
    raw = base.model_dump(mode="python")
    raw["stoich_injection"] = True
    raw["injections"] = [
        InjectionConfig(
            id="h2",
            enabled=True,
            target="intake_manifold",
            composition={"H2": 1.0},
            mdot_kg_s=9.99,  # nonsense — must be overwritten
            temperature_K=300.0,
        ).model_dump(mode="python"),
        InjectionConfig(
            id="o2",
            enabled=True,
            target="intake_manifold",
            composition={"O2": 1.0},
            mdot_kg_s=0.001,
            temperature_K=300.0,
        ).model_dump(mode="python"),
    ]
    cfg = SimulatorConfig.model_validate(raw)
    h2 = next(i for i in cfg.injections if "h2" in i.id.lower())
    o2 = next(i for i in cfg.injections if "o2" in i.id.lower())
    assert o2.mdot_kg_s == pytest.approx(0.001)
    assert h2.mdot_kg_s == pytest.approx(mdot_h2_from_o2(0.001))


@pytest.mark.unit
def test_engine_enforce_stoich_derives_h2_from_o2() -> None:
    from noble_loop.config import InjectionConfig, load_config
    from noble_loop.engine import Engine
    from noble_loop.injection import STOICH_O2_PER_H2_MASS, mdot_h2_from_o2

    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 1
    cfg.numerics.ca_step_deg = 4.0
    cfg.fixed_injection_mdot = True
    cfg.stoich_injection = True
    cfg.injections = [
        InjectionConfig(
            id="h2",
            enabled=True,
            target="intake_manifold",
            composition={"H2": 1.0},
            mdot_kg_s=1.0,  # wrong on purpose
            temperature_K=300.0,
        ),
        InjectionConfig(
            id="o2",
            enabled=True,
            target="intake_manifold",
            composition={"O2": 1.0},
            mdot_kg_s=8.0e-4,
            temperature_K=300.0,
        ),
    ]
    # model_validator already syncs on assignment via model_copy path;
    # rebuild through validate to mimic load.
    cfg = type(cfg).model_validate(cfg.model_dump(mode="python"))
    eng = Engine(cfg, mode="motored")
    h2 = next(i for i in eng.injector_runtime if float(i.Y.get("H2", 0.0)) > 0.9)
    o2 = next(i for i in eng.injector_runtime if float(i.Y.get("O2", 0.0)) > 0.9)
    assert o2.mdot_kg_s == pytest.approx(8.0e-4)
    assert h2.mdot_kg_s == pytest.approx(mdot_h2_from_o2(8.0e-4))
    assert o2.mdot_kg_s / h2.mdot_kg_s == pytest.approx(STOICH_O2_PER_H2_MASS)


@pytest.mark.unit
def test_cylinder_target_becomes_timed_pulse() -> None:
    from noble_loop.injection import ensure_timed_cylinder_injection

    upd = ensure_timed_cylinder_injection(
        target="in_cylinder",
        mdot_kg_s=0.001,
        pulse_mass_kg=0.0,
        pulse_start_deg=0.0,
        pulse_duration_deg=0.0,
        angle_basis="global",
        speed_rpm=2000.0,
    )
    assert upd["angle_basis"] == "local"
    assert upd["mdot_kg_s"] == 0.0
    assert upd["pulse_duration_deg"] > 0.0
    # 0.001 kg/s × (120/2000) s/cycle
    assert abs(float(upd["pulse_mass_kg"]) - 0.001 * 120.0 / 2000.0) < 1e-12


@pytest.mark.integration
def test_intake_runner_and_water_injection_smoke() -> None:
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 1
    cfg.numerics.ca_step_deg = 4.0
    cfg.fixed_injection_mdot = True
    cfg.stoich_injection = True
    cfg.injections = [
        InjectionConfig(
            id="h2",
            enabled=True,
            target="intake_runner",
            composition={"H2": 1.0},
            mdot_kg_s=1.25e-4,
            temperature_K=320.0,
            pulse_start_deg=360.0,
            pulse_duration_deg=90.0,
            angle_basis="local",
        ),
        InjectionConfig(
            id="o2",
            enabled=True,
            target="in_cylinder",
            composition={"O2": 1.0},
            mdot_kg_s=1.0e-3,
            temperature_K=310.0,
            pulse_start_deg=-40.0,
            pulse_duration_deg=25.0,
            angle_basis="local",
        ),
    ]
    cfg.water_injection = WaterInjectionConfig(
        enabled=True,
        temperature_K=300.0,
        pulse_mass_kg=5.0e-6,
        pulse_start_deg=-40.0,
        pulse_duration_deg=30.0,
        angle_basis="local",
        evaporation_time_constant_s=0.005,
    )
    eng = Engine(cfg, mode="motored")
    assert eng.water_injector_runtime is not None
    assert any(i.target == "intake_runner" for i in eng.injector_runtime)
    assert any(i.target.startswith("cylinder_") for i in eng.injector_runtime)
    for inj in eng.injector_runtime:
        if inj.target == "intake_runner" or inj.target.startswith("cylinder_"):
            assert inj.pulse_duration_deg > 0.0
            assert inj.angle_basis == "local"
            assert inj.mdot_kg_s == 0.0
            assert inj.pulse_mass_kg > 0.0
    r = eng.run(max_cycles=1, ca_step_deg=4.0)
    assert r.cycles_run >= 1
    y_h2o = float(eng.exhaust_manifold.Y.get("H2O", 0.0))
    assert y_h2o >= 0.0
