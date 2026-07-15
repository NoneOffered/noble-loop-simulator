"""Unit tests for exhaust water condenser / knockout."""

from __future__ import annotations

import pytest

from noble_loop.condenser import CondenserModel, water_psat_Pa, y_h2o_sat


@pytest.mark.unit
def test_water_psat_near_boil():
    p100 = water_psat_Pa(373.15)
    assert 0.9e5 < p100 < 1.2e5
    p20 = water_psat_Pa(293.15)
    assert 1.5e3 < p20 < 3.0e3


@pytest.mark.unit
def test_knockout_when_supersaturated():
    model = CondenserModel(time_constant_s=0.1, efficiency=1.0, wall_temperature_K=320.0)
    Y = {"H2O": 0.25, "N2": 0.75}
    # Hot bulk but cold wall + wet gas → film condensation
    mdot, h = model.condensate_mdot(mass=0.01, Y=Y, T=600.0, P=1.05e5)
    assert mdot > 0.0
    assert h > 1e5  # liquid enthalpy at ~320 K, not latent heat
    # Dry enough at cold Wall → no condensate
    Y_dry = {"H2O": 0.001, "N2": 0.999}
    mdot_dry, _ = model.condensate_mdot(mass=0.01, Y=Y_dry, T=600.0, P=1.05e5)
    assert mdot_dry == 0.0


@pytest.mark.unit
def test_y_sat_below_input_when_wet():
    Y = {"H2O": 0.30, "N2": 0.70}
    y_sat = y_h2o_sat(Y, T=320.0, P=1.05e5)
    assert 0.0 <= y_sat < 0.30
