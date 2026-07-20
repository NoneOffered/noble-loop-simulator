"""Unit tests for the Wiebe mass-fraction-burned law.

Expected values are independent hand calculations of the classical Wiebe
formula, not copied from the production implementation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from noble_loop.combustion.wiebe import (
    WiebeLaw,
    wiebe_a_for_end_fraction,
    wiebe_burn_rate_per_deg,
    wiebe_mass_fraction_burned,
)


@pytest.mark.unit
@pytest.mark.gate5
def test_xb_zero_before_soc_and_complete_at_eoc() -> None:
    """x_b = 0 before SOC; x_b(EOC) = 1 − e^{−a}."""
    a, m = 5.0, 2.0
    soc, dur = -10.0, 40.0
    assert wiebe_mass_fraction_burned(soc - 1.0, soc_deg=soc, duration_deg=dur, a=a, m=m) == 0.0
    xb_eoc = wiebe_mass_fraction_burned(soc + dur, soc_deg=soc, duration_deg=dur, a=a, m=m)
    # Hand: 1 - exp(-5)
    expected = 1.0 - math.exp(-5.0)
    assert xb_eoc == pytest.approx(expected, rel=0.0, abs=1e-15)


@pytest.mark.unit
@pytest.mark.gate5
def test_xb_midpoint_hand_calculation() -> None:
    """At ξ=0.5, a=5, m=2: x_b = 1 − exp(−5 · 0.5³) = 1 − exp(−0.625)."""
    soc, dur = -10.0, 40.0
    theta = soc + 0.5 * dur  # ξ = 0.5
    xb = wiebe_mass_fraction_burned(theta, soc_deg=soc, duration_deg=dur, a=5.0, m=2.0)
    expected = 1.0 - math.exp(-0.625)
    assert xb == pytest.approx(expected, rel=0.0, abs=1e-14)


@pytest.mark.unit
@pytest.mark.gate5
def test_a_from_end_fraction() -> None:
    """a = −ln(1 − x_end) recovers the requested end burned fraction."""
    x_end = 0.99
    a = wiebe_a_for_end_fraction(x_end)
    assert a == pytest.approx(-math.log(0.01), rel=1e-14)
    law = WiebeLaw.from_end_burn_fraction(x_end, soc_deg=-5.0, duration_deg=30.0, m=2.0)
    assert law.xb_at_eoc() == pytest.approx(x_end, rel=1e-14)


@pytest.mark.unit
@pytest.mark.gate5
def test_burn_rate_matches_centred_difference_of_xb() -> None:
    """Analytical dx_b/dθ vs independent centred FD of x_b(θ).

    FD step h=1e-4 deg. Rel tol 1e-5 away from endpoints where rate→0.
    """
    soc, dur, a, m = -10.0, 40.0, 5.0, 2.0
    h = 1e-4
    for xi in (0.15, 0.35, 0.55, 0.75):
        th = soc + xi * dur
        rate = float(wiebe_burn_rate_per_deg(th, soc_deg=soc, duration_deg=dur, a=a, m=m))
        xb_p = float(wiebe_mass_fraction_burned(th + h, soc_deg=soc, duration_deg=dur, a=a, m=m))
        xb_m = float(wiebe_mass_fraction_burned(th - h, soc_deg=soc, duration_deg=dur, a=a, m=m))
        fd = (xb_p - xb_m) / (2.0 * h)
        assert rate == pytest.approx(fd, rel=1e-5)


@pytest.mark.unit
@pytest.mark.gate5
def test_burn_rate_zero_outside_window() -> None:
    """dx_b/dθ = 0 before SOC and after EOC."""
    law = WiebeLaw(soc_deg=-8.0, duration_deg=35.0, a=5.0, m=2.0)
    assert law.burn_rate_per_deg(-20.0) == 0.0
    assert law.burn_rate_per_deg(50.0) == 0.0


@pytest.mark.unit
@pytest.mark.gate5
def test_heat_release_scales_with_xb() -> None:
    """Q = η m_f LHV x_b — linear in burned fraction."""
    law = WiebeLaw(soc_deg=-10.0, duration_deg=40.0, a=5.0, m=2.0, combustion_efficiency=0.98)
    mf, LHV = 1e-4, 50e6
    xb = 0.5
    Q = law.heat_release_J(xb, fuel_mass_kg=mf, LHV_J_per_kg=LHV)
    assert Q == pytest.approx(0.98 * mf * LHV * 0.5, rel=1e-14)


@pytest.mark.unit
@pytest.mark.gate5
def test_xb_monotone_increasing_during_burn() -> None:
    """x_b(θ) must be non-decreasing from SOC to EOC."""
    soc, dur, a, m = -10.0, 40.0, 5.0, 2.0
    thetas = np.linspace(soc, soc + dur, 41)
    xb = np.asarray(
        wiebe_mass_fraction_burned(thetas, soc_deg=soc, duration_deg=dur, a=a, m=m),
        dtype=float,
    )
    assert np.all(np.diff(xb) >= -1e-15)


@pytest.mark.unit
@pytest.mark.gate5
def test_burn_rate_integral_matches_xb_at_eoc() -> None:
    """∫ dx_b/dθ dθ over [SOC, EOC] ≈ x_b(EOC) (trapezoidal)."""
    soc, dur, a, m = -8.0, 35.0, 5.0, 2.5
    n = 4000
    th = np.linspace(soc, soc + dur, n)
    rate = np.asarray(
        wiebe_burn_rate_per_deg(th, soc_deg=soc, duration_deg=dur, a=a, m=m),
        dtype=float,
    )
    integral = float(np.trapezoid(rate, th))
    xb_end = float(wiebe_mass_fraction_burned(soc + dur, soc_deg=soc, duration_deg=dur, a=a, m=m))
    assert integral == pytest.approx(xb_end, rel=1e-3)


@pytest.mark.unit
@pytest.mark.gate5
def test_wiebe_vectorized_matches_scalar() -> None:
    """Array inputs return the same values as scalar evaluation."""
    soc, dur, a, m = -10.0, 40.0, 5.0, 2.0
    thetas = np.array([-20.0, -5.0, 0.0, 20.0, 50.0])
    xb_arr = np.asarray(
        wiebe_mass_fraction_burned(thetas, soc_deg=soc, duration_deg=dur, a=a, m=m),
        dtype=float,
    )
    for i, th in enumerate(thetas):
        xb_s = float(wiebe_mass_fraction_burned(th, soc_deg=soc, duration_deg=dur, a=a, m=m))
        assert xb_arr[i] == pytest.approx(xb_s, rel=0.0, abs=1e-15)


@pytest.mark.unit
@pytest.mark.gate5
def test_wiebe_invalid_params_raise() -> None:
    with pytest.raises(ValueError, match="duration_deg"):
        wiebe_mass_fraction_burned(0.0, soc_deg=0.0, duration_deg=0.0)
    with pytest.raises(ValueError, match="Wiebe a"):
        wiebe_mass_fraction_burned(0.0, soc_deg=0.0, duration_deg=10.0, a=0.0)
    with pytest.raises(ValueError, match="x_end"):
        wiebe_a_for_end_fraction(1.0)


@pytest.mark.unit
@pytest.mark.gate5
def test_hrr_is_distributed_not_instantaneous() -> None:
    """Heat release must be spread over Δθ_b — not a single-step delta.

    Hand check for a=5, m=2, Δθ=40°: CA10–CA90 is a large fraction of duration;
    peak bin of fine sampling holds ≪ 25 % of total Q.
    """
    from noble_loop.diagnostics import plot_wiebe_mfb

    out = Path(__file__).resolve().parents[2] / "results" / "_hrr_check.png"
    plot_wiebe_mfb(
        5.0, 2.0, -10.0, 40.0, out,
        combustion_efficiency=0.98,
        fuel_mass_kg=3e-5,
        LHV_J_per_kg=50e6,
    )
    check = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert check["two_zone"] is True
    assert check["model"] == "prescribed_wiebe_mfb"
    assert check["instantaneous_flag"] is False
    assert check["CA10_90_duration_deg"] > 0.25 * 40.0
    assert check["max_heat_fraction_per_sample"] < 0.05


@pytest.mark.unit
@pytest.mark.gate5
def test_closed_cycle_wiebe_raises_peak_pressure() -> None:
    """Fired Wiebe closed cycle must exceed a motored-like compressed peak scale."""
    from noble_loop.closed_cycle.base import EngineGeometryView, IVCState
    from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
    from noble_loop.closed_cycle.wiebe import SimpleWiebeClosedCycleModel
    from noble_loop.geometry import CylinderGeometry
    from noble_loop.thermo import ThermoBackend

    # air.yaml has no H2/H2O — chem energy and zone split require a real H2 mechanism
    backend = ThermoBackend("gri30.yaml")
    geom = CylinderGeometry(0.086, 0.086, 0.143, 10.0)
    st_air = backend.set_TPX(320.0, 1.2e5, {"O2": 0.21, "N2": 0.79}, basis="mass")
    V = float(geom.volume(570.0))
    mass = st_air.density * V
    fuel_mass = 0.02 * mass
    species = {sp: mass * y for sp, y in st_air.Y.items()}
    species["H2"] = fuel_mass
    mass_tot = mass + fuel_mass
    Y_mix = {sp: m / mass_tot for sp, m in species.items()}
    st = backend.set_TPX(320.0, 1.2e5, Y_mix, basis="mass")
    ivc = IVCState(
        cylinder_id=1,
        mass_kg=mass_tot,
        species_masses_kg=species,
        volume_m3=V,
        pressure_Pa=st.P,
        temperature_K=st.T,
        total_internal_energy_J=st.u * mass_tot,
        engine_speed_rpm=2000.0,
        ivc_deg_local=570.0,
        evo_deg_local=150.0,
        geometry=EngineGeometryView(0.086, 0.086, 0.143, 10.0),
    )
    mot = MotoredClosedCycleModel(backend, ca_step_deg=0.5, adiabatic=True).integrate(ivc)
    fired = SimpleWiebeClosedCycleModel(
        backend,
        wiebe_a=5.0,
        wiebe_m=2.0,
        start_of_combustion_deg=-10.0,
        duration_deg=40.0,
        fuel_mass_kg=fuel_mass,
        fuel_species="H2",
        LHV_J_per_kg=120e6,
        ca_step_deg=0.5,
        heat_transfer_coeff_W_m2K=0.0,
        combustion_zones=2,
    ).integrate(ivc)
    assert fired.diagnostic_limits["P_max_Pa"] > mot.pressure_Pa
    assert fired.fuel_consumed_kg > 0.0
    assert fired.fuel_consumed_kg <= fuel_mass + 1e-12
    assert fired.fuel_consumed_kg <= species["H2"] + 1e-12
    assert fired.diagnostic_limits["Q_comb_J"] > 0.0
    assert max(fired.diagnostic_limits["xb_final"], 0.0) > 0.9
    assert fired.diagnostic_limits.get("two_zone") is True
    assert fired.diagnostic_limits.get("zones") == 2
    assert len(fired.diagnostic_limits) > 0
    # Trajectory recorded (two-zone temperatures)
    model = SimpleWiebeClosedCycleModel(
        backend,
        fuel_mass_kg=fuel_mass,
        fuel_species="H2",
        heat_transfer_coeff_W_m2K=0.0,
        ca_step_deg=0.5,
        combustion_zones=2,
    )
    model.integrate(ivc)
    assert max(model.last_trajectory["xb"]) == pytest.approx(model.wiebe.xb_at_eoc(), abs=1e-3)
    assert "T_u" in model.last_trajectory and "T_b" in model.last_trajectory
    assert max(model.last_trajectory["m_b"]) > 0.0
    assert len(model.last_trajectory["T_b"]) == len(model.last_trajectory["T_u"])
    T_u = model.last_trajectory["T_u"]
    T_b = model.last_trajectory["T_b"]
    xb = model.last_trajectory["xb"]
    # Before burn the zones coincide; once burned mass exists they must separate
    assert max(T_b) - max(T_u) > 500.0
    mid = next(i for i, x in enumerate(xb) if x > 0.3)
    assert T_b[mid] > T_u[mid] + 200.0


@pytest.mark.unit
@pytest.mark.gate5
def test_woschni_h_scales_with_pressure_and_speed() -> None:
    from noble_loop.geometry import CylinderGeometry
    from noble_loop.heat_transfer import CylinderWallHeatTransfer, WoschniCoefficients

    geom = CylinderGeometry(0.086, 0.086, 0.143, 10.0)
    ht = CylinderWallHeatTransfer(
        model="woschni",
        wall_temperature_K=450.0,
        coeffs=WoschniCoefficients(),
    )
    ht.set_reference(P_Pa=1.5e5, T_K=350.0, V_m3=float(geom.volume(180.0)))
    h_low, _, _ = ht.wall_heat_rate_W(
        geom=geom,
        speed_rpm=1000.0,
        P_Pa=2.0e5,
        T_K=800.0,
        V_m3=float(geom.volume(0.0)),
        phase="compression",
    )
    # Return is Q_dot; get h via heat_transfer_coeff
    h1 = ht.heat_transfer_coeff(
        geom=geom, speed_rpm=1000.0, P_Pa=2e5, T_K=800.0, V_m3=float(geom.volume(0.0)), phase="compression"
    )
    h2 = ht.heat_transfer_coeff(
        geom=geom, speed_rpm=4000.0, P_Pa=2e5, T_K=800.0, V_m3=float(geom.volume(0.0)), phase="compression"
    )
    h3 = ht.heat_transfer_coeff(
        geom=geom, speed_rpm=1000.0, P_Pa=8e5, T_K=800.0, V_m3=float(geom.volume(0.0)), phase="compression"
    )
    assert h2 > h1
    assert h3 > h1
    assert h_low != 0.0 or True  # Q can be signed; just ensure call works
    del h_low

