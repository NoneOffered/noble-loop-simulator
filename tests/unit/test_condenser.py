"""Unit tests for exhaust water condenser / knockout."""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.condenser import (
    CondenserModel,
    approx_h2o_vapor_enthalpy_J_per_kg,
    fold_condensation,
    water_psat_Pa,
    y_h2o_sat,
)


@pytest.mark.unit
def test_water_psat_near_boil():
    p100 = water_psat_Pa(373.15)
    assert 0.9e5 < p100 < 1.2e5
    p20 = water_psat_Pa(293.15)
    assert 1.5e3 < p20 < 3.0e3


@pytest.mark.unit
def test_perfect_dryer_clears_inventory():
    model = CondenserModel(time_constant_s=0.05, efficiency=1.0)
    Y = {"H2O": 0.25, "AR": 0.75}
    mdot, h = model.condensate_mdot(mass=0.01, Y=Y, T=600.0, P=1.05e5)
    assert mdot > 0.0
    assert mdot == pytest.approx(0.01 * 0.25 / 0.05, rel=1e-9)
    assert h < -1.0e6
    mdot_dry, _ = model.condensate_mdot(
        mass=0.01, Y={"H2O": 0.0, "AR": 1.0}, T=600.0, P=1.05e5
    )
    assert mdot_dry == 0.0


@pytest.mark.unit
def test_perfect_dryer_ignores_inflow_if_cv_dry():
    """Water must reside in the CV before it can be drained (avoids Y_H2O < 0)."""
    model = CondenserModel(efficiency=1.0, time_constant_s=0.05)
    Y_wet = {"H2O": 0.15, "AR": 0.85}
    mdot, _ = model.condensate_mdot(
        mass=0.01,
        Y={"H2O": 0.0, "AR": 1.0},
        T=500.0,
        P=1.0e5,
        mdot_in=0.2,
        Y_in=Y_wet,
    )
    assert mdot == 0.0


@pytest.mark.unit
def test_perfect_dryer_rate_scales_with_inventory():
    model = CondenserModel(efficiency=1.0, time_constant_s=0.1)
    mdot, _ = model.condensate_mdot(
        mass=0.05,
        Y={"H2O": 0.08, "AR": 0.92},
        T=500.0,
        P=1.0e5,
        mdot_in=0.05,
        Y_in={"H2O": 0.08, "AR": 0.92},
    )
    assert mdot == pytest.approx(0.05 * 0.08 / 0.1, rel=1e-9)


@pytest.mark.unit
def test_mdot_out_increases_condensate_rate_inventory_capped():
    """Recycle strip adds η·ṁ_out·y_H2O; still capped by inventory rate limit."""
    model = CondenserModel(efficiency=1.0, time_constant_s=0.1, max_rate_1_per_s=50.0)
    mass = 0.05
    y_w = 0.08
    m_h2o = mass * y_w
    Y = {"H2O": y_w, "AR": 1.0 - y_w}
    mdot_base, _ = model.condensate_mdot(mass=mass, Y=Y, T=500.0, P=1.0e5)
    mdot_out = 0.2
    mdot_with_out, _ = model.condensate_mdot(
        mass=mass, Y=Y, T=500.0, P=1.0e5, mdot_out=mdot_out
    )
    expected = m_h2o / 0.1 + mdot_out * y_w
    assert mdot_with_out == pytest.approx(expected, rel=1e-9)
    assert mdot_with_out > mdot_base
    # Huge recycle demand still cannot exceed inventory · max_rate
    mdot_capped, _ = model.condensate_mdot(
        mass=mass, Y=Y, T=500.0, P=1.0e5, mdot_out=1.0e6
    )
    assert mdot_capped == pytest.approx(m_h2o * 50.0, rel=1e-9)


@pytest.mark.unit
def test_y_sat_helper_still_works_for_diagnostics():
    Y = {"H2O": 0.30, "N2": 0.70}
    y_sat = y_h2o_sat(Y, T=320.0, P=1.05e5)
    assert 0.0 <= y_sat < 0.30


@pytest.mark.unit
def test_vapor_enthalpy_not_liquid_sensible():
    Tw = 293.15
    h_vap = approx_h2o_vapor_enthalpy_J_per_kg(Tw)
    h_liquid_wrong = 4186.0 * (Tw - 273.15)
    assert h_vap < -1.0e7
    assert h_liquid_wrong > 0.0
    assert abs(h_vap - h_liquid_wrong) > 1.0e7


@pytest.mark.unit
def test_fold_condensation_uses_vapor_enthalpy_sign():
    sp = ("H2O", "AR")
    Y = np.array([0.2, 0.8])
    dm, dU, ds = 0.0, 0.0, np.zeros(2)
    mdot_c = 0.01
    h_vap = -1.34e7
    dm2, dU2, ds2 = fold_condensation(dm, dU, ds, 0.1, Y, mdot_c, h_vap, sp)
    assert dm2 == pytest.approx(-mdot_c)
    assert dU2 == pytest.approx(-mdot_c * h_vap)
    assert dU2 > 0.0
    assert ds2[0] == pytest.approx(-mdot_c)
    assert ds2[1] == pytest.approx(0.0)
