"""Cantera thermodynamic inversion tests.

Property verified: setting a state with (T, P, X), reading (ρ, u), then
reconstructing with (ρ, u, X) recovers T and P. Mass fractions remain
non-negative and sum to one.

Expected values are taken from the *forward* Cantera Evaluation of the
reference (T,P,X) states only for establishing ρ,u; the reconstruction path
under test is independent. Tolerances are tight floating-point / Newton
solver residuals for GRI-Mech 3.0 under Cantera 3.x (rel 1e-8 on T,P away
from singular regimes; verified against Cantera round-trip practice).
"""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.thermo import ThermoBackend


# Representative conventional-engine compositions (mole fractions).
AIR = {"O2": 0.21, "N2": 0.79}
# Approximate stoichiometric CH4/air products (major species only; remainder N2).
# Hand-balanced CH4 + 2 O2 + 7.52 N2 → CO2 + 2 H2O + 7.52 N2 (mole):
#   total moles products ≈ 1+2+7.52 = 10.52
BURNED = {
    "CO2": 1.0 / 10.52,
    "H2O": 2.0 / 10.52,
    "N2": 7.52 / 10.52,
}
EXHAUST_WET = {
    "CO2": 0.12,
    "H2O": 0.12,
    "O2": 0.02,
    "N2": 0.74,
}


def _round_trip(backend: ThermoBackend, T: float, P: float, X: dict[str, float]) -> None:
    fwd = backend.set_TPX(T, P, X)
    rho, u = fwd.density, fwd.u
    rev = backend.set_density_u_X(rho, u, X)
    # Tight FP tolerances: Cantera UV Newton typically recovers machine-accurate T,P
    # for these smooth ideal-gas states. 1e-8 relative ~ ~3 µK at 300 K / 1 mPa at 1 bar.
    assert rev.T == pytest.approx(T, rel=1e-8, abs=1e-6)
    assert rev.P == pytest.approx(P, rel=1e-8, abs=1e-4)
    Y = backend.mass_fractions_dict()
    assert all(y >= -1e-15 for y in Y.values())
    assert sum(Y.values()) == pytest.approx(1.0, abs=1e-12)
    backend.validate_mass_fractions(Y)


@pytest.fixture(scope="module")
def backend() -> ThermoBackend:
    return ThermoBackend("gri30.yaml")


@pytest.mark.unit
@pytest.mark.gate1
def test_round_trip_ambient_air(backend: ThermoBackend) -> None:
    """Ambient: 300 K, 1 bar, dry air."""
    _round_trip(backend, 300.0, 1.0e5, AIR)


@pytest.mark.unit
@pytest.mark.gate1
def test_round_trip_compressed_unburned(backend: ThermoBackend) -> None:
    """Compressed unburned charge approx.: 700 K, 25 bar, air."""
    _round_trip(backend, 700.0, 25.0e5, AIR)


@pytest.mark.unit
@pytest.mark.gate1
def test_round_trip_hot_burned(backend: ThermoBackend) -> None:
    """High-temperature burned gas: 2200 K, 40 bar, stoichiometric products."""
    _round_trip(backend, 2200.0, 40.0e5, BURNED)


@pytest.mark.unit
@pytest.mark.gate1
def test_round_trip_exhaust_with_h2o_co2(backend: ThermoBackend) -> None:
    """Exhaust containing water and carbon dioxide: 900 K, 1.05 bar."""
    _round_trip(backend, 900.0, 1.05e5, EXHAUST_WET)


@pytest.mark.unit
@pytest.mark.gate1
def test_thermo_snapshot_contains_required_properties(backend: ThermoBackend) -> None:
    """Backend exposes P, T, ρ, u, h, cp, cv, γ, a, species properties."""
    s = backend.set_TPX(300.0, 1.0e5, AIR)
    assert s.T > 0 and s.P > 0 and s.density > 0
    assert np.isfinite(s.u) and np.isfinite(s.h)
    assert s.cp > s.cv > 0
    assert s.gamma == pytest.approx(s.cp / s.cv, rel=1e-14)
    assert s.speed_of_sound > 0
    assert s.mean_molecular_weight > 0
    assert "O2" in s.X and "N2" in s.X
