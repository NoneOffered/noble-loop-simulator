"""Gate 5: Wiebe fired coupling smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
@pytest.mark.gate5
def test_fired_wiebe_runs_finite() -> None:
    """Fired placeholder must produce finite states and consume fuel.

    Not a combustion-validation test — software coupling only.
    """
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 3
    cfg.numerics.ca_step_deg = 2.0
    cfg.numerics.convergence_rel_tol = 5e-2
    result = Engine(cfg, mode="fired").run(max_cycles=3, ca_step_deg=2.0)
    for c in result.cylinders:
        assert np.all(np.isfinite(c.history["P"]))
        assert np.all(np.asarray(c.history["P"]) > 0)
    pmax = max(max(c.history["P"]) for c in result.cylinders)
    assert pmax > 5e5


@pytest.mark.integration
@pytest.mark.gate5
def test_fired_history_shows_combustion_peak_pressure() -> None:
    """Fired run must reach higher peak temperature than motored once charge has fuel.

    Combustion is charge-limited: injectors must deliver H₂/O₂ into the trapped
    charge before the Wiebe model can burn anything (no φ/AFR phantom fuel).
    """
    from ui.sweep_runner import apply_operating_point

    cfg = apply_operating_point(
        load_config(ROOT / "config" / "conventional_engine.yaml"),
        speed_rpm=2000.0,
        o2_mass_pct=20.0,
        max_cycles=30,
        ca_step_deg=2.0,
    )
    cfg.numerics = cfg.numerics.model_copy(update={"convergence_rel_tol": 5e-2})
    cfg.valve_timing_opt = cfg.valve_timing_opt.model_copy(update={"enabled": False})
    fired = Engine(cfg, mode="fired").run(max_cycles=30, ca_step_deg=2.0)
    motored = Engine(cfg, mode="motored").run(max_cycles=30, ca_step_deg=2.0)
    t_fired = max(max(c.history["T"]) for c in fired.cylinders)
    t_mot = max(max(c.history["T"]) for c in motored.cylinders)
    assert t_fired > 1.1 * t_mot
    p_fired = max(max(c.history["P"]) for c in fired.cylinders)
    assert p_fired > 5e5
    assert fired.summary.get("Q_comb_J_total", 0.0) > 0.0
    assert fired.summary.get("fuel_consumed_kg_total", 0.0) > 0.0
