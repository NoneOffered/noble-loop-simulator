"""Mass-balanced closed-loop injection."""

from __future__ import annotations

import pytest

from noble_loop.injection import (
    mdots_from_condensate_rate,
    reactant_mdot_from_fuel_burn_rate,
)


@pytest.mark.unit
def test_mdots_from_condensate_rate_stoich_mass() -> None:
    mdot_h2, mdot_o2 = mdots_from_condensate_rate(0.009)
    assert mdot_h2 == pytest.approx(0.001, rel=1e-12)
    assert mdot_o2 == pytest.approx(0.008, rel=1e-12)
    assert mdot_h2 + mdot_o2 == pytest.approx(0.009, rel=1e-12)


@pytest.mark.unit
def test_reactant_mdot_from_fuel_burn() -> None:
    assert reactant_mdot_from_fuel_burn_rate(0.001) == pytest.approx(0.009, rel=1e-12)


@pytest.mark.integration
@pytest.mark.skip(reason="Opt-in feedback mode; injection is the default control input")
def test_mass_balance_closes_boundary_after_warmup() -> None:
    from pathlib import Path

    from noble_loop.config import load_config
    from noble_loop.engine import Engine
    from ui.sweep_runner import apply_operating_point

    cfg = apply_operating_point(
        load_config(Path("config/conventional_engine.yaml")),
        speed_rpm=2000.0,
        o2_mass_pct=20.0,
        max_cycles=50,
        ca_step_deg=2.0,
    )
    cfg = cfg.model_copy(update={"mass_balanced_injection": True})
    cfg.valve_timing_opt = cfg.valve_timing_opt.model_copy(update={"enabled": False})
    result = Engine(cfg, mode="fired").run(lite_logging=True)
    hist = result.convergence_history
    assert len(hist) >= 20
    tail = hist[-10:]
    nets = [float(h["boundary_net_kg"]) for h in tail if h.get("cycle_condensate_kg", 0) > 0]
    assert nets, "expected condensate in late cycles"
    mean_net = sum(nets) / len(nets)
    mean_in = sum(float(h["cycle_mass_in_kg"]) for h in tail) / len(tail)
    mean_cond = sum(float(h["cycle_condensate_kg"]) for h in tail) / len(tail)
    assert abs(mean_net) < 0.25 * mean_cond
    assert mean_in == pytest.approx(mean_cond, rel=0.25)
