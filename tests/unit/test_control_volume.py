"""Control-volume conservation tests (Gate 2)."""

from __future__ import annotations

import pytest

from noble_loop.manifold import ControlVolume
from noble_loop.thermo import ThermoBackend


@pytest.fixture
def backend() -> ThermoBackend:
    return ThermoBackend("air.yaml")


@pytest.mark.unit
@pytest.mark.gate2
def test_adiabatic_fixed_volume_no_flow_conserves(backend: ThermoBackend) -> None:
    """No flow, fixed V, adiabatic ⇒ mass, species and U constant."""
    cv = ControlVolume.from_TPY(
        "cv", 0.001, 300.0, 1e5, {"O2": 0.21, "N2": 0.79}, backend, basis="mole"
    )
    m0, U0, Y0 = cv.mass_kg, cv.U_J, dict(cv.Y)
    for _ in range(50):
        cv.apply_flux(1e-4, mdot_in=0.0, h_in=cv.state.h, Y_in=cv.Y, mdot_out=0.0)
    assert cv.mass_kg == pytest.approx(m0, rel=1e-14)
    assert cv.U_J == pytest.approx(U0, rel=1e-14)
    for sp in Y0:
        assert cv.Y[sp] == pytest.approx(Y0[sp], abs=1e-14)


@pytest.mark.unit
@pytest.mark.gate2
def test_prescribed_inlet_mass_and_energy(backend: ThermoBackend) -> None:
    """With prescribed inlet, Δm = ∫ṁ dt and ΔU = ∫ṁ h dt (adiabatic, fixed V)."""
    cv = ControlVolume.from_TPY(
        "cv", 0.001, 300.0, 1e5, {"O2": 0.21, "N2": 0.79}, backend, basis="mole"
    )
    m0, U0 = cv.mass_kg, cv.U_J
    mdot = 0.01
    h_in = cv.state.h + 5.0e4  # prescribed hotter enthalpy
    Y_in = {"O2": 1.0, "N2": 0.0}
    dt = 1e-3
    n = 20
    for _ in range(n):
        cv.apply_flux(dt, mdot_in=mdot, h_in=h_in, Y_in=Y_in, mdot_out=0.0)
    assert cv.mass_kg == pytest.approx(m0 + mdot * dt * n, rel=1e-12)
    assert cv.U_J == pytest.approx(U0 + mdot * h_in * dt * n, rel=1e-12)
    # Inlet O2 appears
    assert cv.Y["O2"] > Y_in["O2"] * 0.1  # enriched


@pytest.mark.unit
@pytest.mark.gate2
def test_outflow_uses_current_enthalpy(backend: ThermoBackend) -> None:
    """Outflow removes internal energy at the CV's current h (upstream of exit)."""
    cv = ControlVolume.from_TPY(
        "cv", 0.001, 400.0, 2e5, {"O2": 0.21, "N2": 0.79}, backend, basis="mole"
    )
    m0, U0 = cv.mass_kg, cv.U_J
    h0 = cv.state.h
    mdot = 0.005
    dt = 1e-3
    cv.apply_flux(dt, mdot_in=0.0, h_in=h0, Y_in=cv.Y, mdot_out=mdot)
    assert cv.mass_kg == pytest.approx(m0 - mdot * dt, rel=1e-12)
    assert cv.U_J == pytest.approx(U0 - mdot * h0 * dt, rel=1e-10)
