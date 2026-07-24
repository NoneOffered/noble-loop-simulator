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
    dm2, dU2, ds2, mdot_app = fold_condensation(dm, dU, ds, 0.1, Y, mdot_c, h_vap, sp)
    assert mdot_app == pytest.approx(mdot_c)
    assert dm2 == pytest.approx(-mdot_c)
    assert dU2 == pytest.approx(-mdot_c * h_vap)
    assert dU2 > 0.0
    assert ds2[0] == pytest.approx(-mdot_c)


@pytest.mark.unit
def test_fold_condensation_cannot_exceed_inventory_in_dt():
    """Over-requested condensate is clamped to m_H2O/dt — AR rate untouched."""
    sp = ("H2O", "AR")
    mass = 0.1
    Y = np.array([0.05, 0.95])  # 5 g water inventory
    m_h2o = mass * Y[0]
    dm, dU, ds = 0.0, 0.0, np.zeros(2)
    # Request far more water than exists in dt=1e-3 s
    dm2, dU2, ds2, mdot_app = fold_condensation(
        dm,
        dU,
        ds,
        mass,
        Y,
        mdot_c=1.0e3,
        h_remove=-1.34e7,
        sp=sp,
        dt_s=1.0e-3,
        max_rate_1_per_s=1.0e6,
    )
    assert mdot_app == pytest.approx(m_h2o / 1.0e-3, rel=1e-12)
    assert dm2 == pytest.approx(-mdot_app)
    assert ds2[0] == pytest.approx(-mdot_app)
    assert ds2[1] == pytest.approx(0.0)


@pytest.mark.unit
def test_condensate_mdot_dt_ceiling():
    model = CondenserModel(efficiency=1.0, time_constant_s=1e-6, max_rate_1_per_s=1e6)
    mass = 0.02
    Y = {"H2O": 0.1, "AR": 0.9}
    m_h2o = mass * 0.1
    mdot, _ = model.condensate_mdot(mass=mass, Y=Y, T=400.0, P=1e5, dt_s=1e-3)
    assert mdot == pytest.approx(m_h2o / 1e-3, rel=1e-12)


@pytest.mark.unit
def test_fold_condensation_never_touches_argon_rate():
    """Even an absurd condensate request must leave d(m_AR)/dt = 0."""
    sp = ("H2O", "O2", "AR")
    mass = 0.05
    Y = np.array([0.02, 0.10, 0.88])
    ds0 = np.array([0.01, -0.02, 0.03])  # preexisting rates
    _, _, ds2, mdot_app = fold_condensation(
        0.0,
        0.0,
        ds0,
        mass,
        Y,
        mdot_c=1.0e6,
        h_remove=-1.34e7,
        sp=sp,
        dt_s=1.0e-4,
        max_rate_1_per_s=1.0e9,
    )
    assert mdot_app == pytest.approx(mass * Y[0] / 1.0e-4, rel=1e-12)
    assert ds2[1] == pytest.approx(ds0[1])
    assert ds2[2] == pytest.approx(ds0[2])
    assert ds2[0] == pytest.approx(ds0[0] - mdot_app)


@pytest.mark.unit
def test_project_species_mass_preserves_argon_when_h2o_clipped():
    """Negative H2O clip must raise mass to Σ m_i, not rescale AR away."""
    from noble_loop.ode_system import GasExchangeODE

    # Minimal stand-in: exercise the static projection helper via a tiny fake.
    class _Proj:
        stride = 5
        n_sp_indep = 3
        n_cyl = 0
        n_extra = 1

        def _project_species_mass(self, y):
            return GasExchangeODE._project_species_mass(self, y)

    y = np.array([-0.01, 100.0, -0.002, 0.001, 0.004], dtype=float)  # m, U, H2O, O2, AR
    out = _Proj()._project_species_mass(y)
    assert out[2] == pytest.approx(0.0)
    assert out[3] == pytest.approx(0.001)
    assert out[4] == pytest.approx(0.004)
    assert out[0] == pytest.approx(0.005)


@pytest.mark.unit
def test_condenser_reverse_to_em_uses_wet_y_not_dry_recycle():
    """CD→EM reverse must not use Y_dry (that destroys AR / invents H2O)."""
    from noble_loop.ode_system import FastState, _rates_condenser, strip_water_y

    sp = ("H2O", "O2", "AR")
    cd_Y = np.array([0.20, 0.10, 0.70])
    em_Y = np.array([0.05, 0.15, 0.80])
    Y_dry = strip_water_y(cd_Y, sp, water="H2O")
    assert Y_dry[0] == pytest.approx(0.0)
    assert Y_dry[2] > cd_Y[2]

    def _fst(Y, P=1.2e5, T=400.0):
        return FastState(
            T=T, P=P, density=1.0, u=1e5, h=2e5, cp=1000.0, cv=700.0, gamma=1.4, R=287.0, Y=Y
        )

    cd_fast = _fst(cd_Y)
    em_fast = _fst(em_Y)
    # Reverse: CD → EM at 0.05 kg/s; no recycle
    mdot_em_cd = -0.05
    dm_cd, _dU_cd, ds_cd = _rates_condenser(
        0.1, 1e4, cd_fast, cd_Y, mdot_em_cd, em_fast, em_Y, 0.0, cd_fast, 3, 0.0,
        Y_out_recycle=Y_dry,
    )
    # EM side of the same reverse stream
    from noble_loop.ode_system import _rates_em

    dm_em, _dU_em, ds_em = _rates_em(
        0.1, 1e4, em_fast, em_Y, mdot_em_cd, cd_fast, [], 3, 0.0
    )
    # Species fluxes must cancel (AR conserved across the port)
    assert ds_cd + ds_em == pytest.approx(np.zeros(3), abs=1e-14)
    assert dm_cd + dm_em == pytest.approx(0.0, abs=1e-14)
    # And CD must actually export wet water (not Y_dry)
    assert ds_cd[0] == pytest.approx(mdot_em_cd * cd_Y[0], rel=1e-12)
    assert ds_cd[2] == pytest.approx(mdot_em_cd * cd_Y[2], rel=1e-12)
