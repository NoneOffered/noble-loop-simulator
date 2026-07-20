"""Unit tests for mass/energy Sankey balance builders."""

from __future__ import annotations

from noble_loop.energy_balance import build_energy_ledger, build_energy_sankey
from noble_loop.mass_balance import build_mass_sankey


def test_energy_sankey_cascade_links():
    perf = {
        "Q_fuel_J_cycle": 1000.0,
        "Q_released_J_cycle": 900.0,
        "indicated_work_J_total": 360.0,
        "closed_cycle_work_J_total": 400.0,
        "pumping_work_J_total": -40.0,
        "cycle_rate_Hz": 20.0,
        "friction_power_W": 800.0,  # 800/20 = 40 J/cycle
        "brake_power_W": 6400.0,  # 6400/20 = 320 J/cycle
        "electric_power_est_kW": 0.304,  # 304 J/cycle
    }
    summary = {
        "Q_wall_loss_J": 200.0,
        "Q_condenser_latent_est_J": 150.0,
        "dU_J_last_cycle": 50.0,
    }
    ledger = build_energy_ledger(performance=perf, mass_flow={}, summary=summary)
    assert abs(ledger["Q_incomplete_J"] - 100.0) < 1e-9
    assert abs(ledger["W_friction_J"] - 40.0) < 1e-9
    assert abs(ledger["W_brake_J"] - 320.0) < 1e-9
    assert abs(ledger["Q_unresolved_J"] - 540.0) < 1e-9
    assert abs(ledger["Q_wall_loss_J"] - 200.0) < 1e-9
    assert abs(ledger["Q_condenser_latent_est_J"] - 150.0) < 1e-9
    assert abs(ledger["dU_alloc_J"] - 50.0) < 1e-9
    assert abs(ledger["Q_other_J"] - 140.0) < 1e-9  # 540-200-150-50

    sankey = build_energy_sankey(ledger)
    assert sankey["chart_id"] == "NL-CH-24"
    assert len(sankey["nodes"]) == 12
    assert sankey["links"]
    from_released = [L for L in sankey["links"] if L["source"] == 1]
    assert abs(sum(L["value"] for L in from_released) - 900.0) < 1e-6
    assert any(L["target"] == 4 for L in sankey["links"])  # wall
    assert any(L["target"] == 5 for L in sankey["links"])  # condenser


def test_energy_sankey_conserves_when_friction_exceeds_indicated():
    """Negative brake must not create non-conserving Sankey outflows."""
    ledger = {
        "Q_fuel_J": 500.0,
        "Q_released_J": 450.0,
        "Q_incomplete_J": 50.0,
        "W_indicated_J": 100.0,
        "W_friction_J": 250.0,  # > indicated
        "W_brake_J": -150.0,
        "W_electric_J": -140.0,
        "Q_unresolved_J": 350.0,
        "Q_wall_loss_J": 200.0,
        "Q_condenser_latent_est_J": 100.0,
        "dU_alloc_J": 0.0,
        "Q_other_J": 50.0,
    }
    sankey = build_energy_sankey(ledger)
    from_ind = [L for L in sankey["links"] if L["source"] == 3]
    assert abs(sum(L["value"] for L in from_ind) - 100.0) < 1e-9
    assert not any(L["target"] == 9 for L in sankey["links"])  # brake
    assert not any(L["target"] == 11 for L in sankey["links"])  # electric
    from_rel = [L for L in sankey["links"] if L["source"] == 1]
    assert abs(sum(L["value"] for L in from_rel) - 450.0) < 1e-9


def test_mass_sankey_boundary_and_recycle():
    flow = {
        "system_mass_in_kg": 0.0018,
        "system_mass_out_kg": 0.0018,
        "system_net_kg": 0.0,
        "system_balance_rel": 0.0,
        "valve_intake_sum_kg": 0.012,
        "valve_exhaust_sum_kg": 0.012,
        "rows": [
            {"stream": "inject:H2", "direction": "in", "mass_kg_cycle": 0.0002},
            {"stream": "inject:O2", "direction": "in", "mass_kg_cycle": 0.0016},
            {"stream": "condensate:H2O(l)", "direction": "out", "mass_kg_cycle": 0.0018},
        ],
    }
    species = {
        "last_cycle": {
            "h2_in_kg": 0.0002,
            "o2_in_kg": 0.0016,
            "condensate_out_kg": 0.0018,
            "fuel_burned_kg": 0.0002,
            "h2o_from_combustion_kg": 0.0018,
        }
    }
    sankey = build_mass_sankey(mass_flow=flow, species_summary=species)
    assert sankey["chart_id"] == "NL-CH-15S"
    assert sankey["totals"]["recycle_est_kg"] == 0.0102  # 0.012 - 0.0018
    assert any(L["source"] == 0 and L["target"] == 3 for L in sankey["links"])
    assert any(L["label"] == "liquid drain" for L in sankey["links"])
