"""Injection of H2 / O2 / water into manifolds and cylinders."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import InjectionConfig, load_config
from noble_loop.engine import Engine
from noble_loop.injection import instantaneous_mdot
from noble_loop.injection import InjectorRuntime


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
    # ensure H2 tracked
    assert "H2" in (cfg.thermo.tracked_species or [])
    eng = Engine(cfg, mode="motored")
    r = eng.run(max_cycles=2, ca_step_deg=4.0)
    y_h2 = float(eng.intake_manifold.Y.get("H2", 0.0))
    assert y_h2 > 1e-4
    assert r.cycles_run >= 1
