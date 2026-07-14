"""Valve-flow analytical tests (Gate 2).

Expected choked / subsonic values come from independently coded NASA isentropic
nozzle equations in this file (not by calling production helpers that wrap the
same algebra twice without a separate derivation).
"""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.flow import (
    bidirectional_valve_mdot,
    choked_mass_flow_parameter,
    critical_pressure_ratio,
    isentropic_orifice_mdot,
    subsonic_mass_flow_parameter,
)
from noble_loop.thermo import ThermoBackend, ThermoState


def _nasa_mdot(A, P0, T0, P_d, gamma, R):
    """Independent NASA-style mass-flow evaluation (hand-derived form)."""
    pr = P_d / P0
    if A <= 0 or pr >= 1.0:
        return 0.0
    pr_c = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    pref = A * P0 / np.sqrt(R * T0)
    if pr <= pr_c:
        phi = np.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
        return float(pref * phi)
    phi = np.sqrt((2.0 * gamma / (gamma - 1.0)) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma)))
    return float(pref * phi)


def _air_state(P: float, T: float = 300.0) -> ThermoState:
    be = ThermoBackend("air.yaml")
    return be.set_TPX(T, P, {"O2": 0.21, "N2": 0.79})


@pytest.mark.unit
@pytest.mark.gate2
def test_zero_area_zero_flow() -> None:
    """Zero effective area must produce zero mass flow."""
    a = _air_state(2e5)
    b = _air_state(1e5)
    mdot, _ = bidirectional_valve_mdot(0.0, a, b)
    assert mdot == 0.0


@pytest.mark.unit
@pytest.mark.gate2
def test_equal_pressure_zero_flow() -> None:
    """Equal pressures ⇒ zero flow regardless of area."""
    a = _air_state(1.5e5)
    b = _air_state(1.5e5)
    mdot, _ = bidirectional_valve_mdot(1e-4, a, b)
    assert mdot == 0.0


@pytest.mark.unit
@pytest.mark.gate2
def test_reversing_states_reverses_sign() -> None:
    """Swapping upstream/downstream reverses mass-flow sign."""
    hi = _air_state(2e5)
    lo = _air_state(1e5)
    m1, _ = bidirectional_valve_mdot(1e-4, hi, lo)
    m2, _ = bidirectional_valve_mdot(1e-4, lo, hi)
    assert m1 > 0 and m2 < 0
    assert m1 == pytest.approx(-m2, rel=1e-12)


@pytest.mark.unit
@pytest.mark.gate2
def test_mdot_scales_linearly_with_area() -> None:
    """Isentropic nozzle ṁ ∝ A at fixed states."""
    hi = _air_state(3e5)
    lo = _air_state(1e5)
    m1, _ = bidirectional_valve_mdot(1e-4, hi, lo)
    m2, _ = bidirectional_valve_mdot(2e-4, hi, lo)
    assert m2 == pytest.approx(2.0 * m1, rel=1e-12)


@pytest.mark.unit
@pytest.mark.gate2
def test_subcritical_matches_nasa() -> None:
    """Subsonic branch vs independent NASA evaluation (γ=1.4, R=287)."""
    gamma, R = 1.4, 287.0
    A, P0, T0 = 1.0e-4, 2.0e5, 300.0
    pr = 0.8  # > pr_crit≈0.528
    P_d = pr * P0
    expected = _nasa_mdot(A, P0, T0, P_d, gamma, R)
    got = isentropic_orifice_mdot(A, P0, T0, P_d, gamma, R)
    assert got == pytest.approx(expected, rel=1e-12)
    assert got == pytest.approx(
        A * P0 / np.sqrt(R * T0) * subsonic_mass_flow_parameter(pr, gamma), rel=1e-12
    )


@pytest.mark.unit
@pytest.mark.gate2
def test_choked_matches_nasa() -> None:
    """Sonic branch vs independent NASA choked formula."""
    gamma, R = 1.4, 287.0
    A, P0, T0 = 1.0e-4, 2.0e5, 300.0
    P_d = 0.2 * P0  # deeply choked
    expected = _nasa_mdot(A, P0, T0, P_d, gamma, R)
    got = isentropic_orifice_mdot(A, P0, T0, P_d, gamma, R)
    assert got == pytest.approx(expected, rel=1e-12)
    assert got == pytest.approx(
        A * P0 / np.sqrt(R * T0) * choked_mass_flow_parameter(gamma), rel=1e-12
    )


@pytest.mark.unit
@pytest.mark.gate2
def test_further_backpressure_reduction_does_not_increase_choked_flow() -> None:
    """Below pr_crit, lowering P_down must not increase ṁ (choking)."""
    gamma, R = 1.4, 287.0
    A, P0, T0 = 1e-4, 2e5, 300.0
    pr_c = critical_pressure_ratio(gamma)
    m1 = isentropic_orifice_mdot(A, P0, T0, pr_c * P0 * 0.9, gamma, R)
    m2 = isentropic_orifice_mdot(A, P0, T0, pr_c * P0 * 0.1, gamma, R)
    assert m2 == pytest.approx(m1, rel=1e-12)


@pytest.mark.unit
@pytest.mark.gate2
def test_flow_continuous_at_critical_ratio() -> None:
    """Subsonic and choked expressions meet at pr_crit (continuity)."""
    gamma, R = 1.4, 287.0
    A, P0, T0 = 1e-4, 2e5, 300.0
    pr_c = critical_pressure_ratio(gamma)
    m_sub = A * P0 / np.sqrt(R * T0) * subsonic_mass_flow_parameter(pr_c, gamma)
    m_ch = A * P0 / np.sqrt(R * T0) * choked_mass_flow_parameter(gamma)
    # Analytic identity: values match within FP noise
    assert m_sub == pytest.approx(m_ch, rel=1e-10)
