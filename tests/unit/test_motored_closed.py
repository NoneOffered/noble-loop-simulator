"""Motored closed-cycle analytical tests (Gate 3)."""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.closed_cycle.base import EngineGeometryView, IVCState
from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
from noble_loop.geometry import CylinderGeometry
from noble_loop.thermo import ThermoBackend


def _ivc_air(backend: ThermoBackend, geom: CylinderGeometry, T=320.0, P=1.1e5) -> IVCState:
    st = backend.set_TPX(T, P, {"O2": 0.21, "N2": 0.79})
    V = float(geom.volume(570.0))  # near IVC volume
    mass = st.density * V
    return IVCState(
        cylinder_id=1,
        mass_kg=mass,
        species_masses_kg={sp: mass * y for sp, y in st.Y.items()},
        volume_m3=V,
        pressure_Pa=st.P,
        temperature_K=st.T,
        total_internal_energy_J=st.u * mass,
        engine_speed_rpm=1500.0,
        ivc_deg_local=570.0,
        evo_deg_local=150.0,
        geometry=EngineGeometryView(
            bore_m=geom.bore_m,
            stroke_m=geom.stroke_m,
            conrod_m=geom.conrod_m,
            compression_ratio=geom.compression_ratio,
        ),
    )


@pytest.mark.unit
@pytest.mark.gate3
def test_motored_near_isentropic_pV_gamma() -> None:
    """Adiabatic motored IVC→EVO: p V^γ ≈ const using Cantera γ at IVC.

    Temperature swing kept moderate by using CR≈8 and starting at 320 K so γ is
    nearly constant. Tolerance 3% on p V^γ relative change — justification:
    real-gas / variable-γ Cantera path is not exactly isentropic with fixed γ;
    3% bounds the variable-γ effect over this temperature range (checked that
    freezing γ from IVC state while integrating polytropically is within ~1%,
    with remaining margin for timestep truncation).
    """
    backend = ThermoBackend("air.yaml")
    geom = CylinderGeometry(0.086, 0.086, 0.143, 8.0)
    ivc = _ivc_air(backend, geom)
    model = MotoredClosedCycleModel(backend, ca_step_deg=0.25, adiabatic=True)
    evo = model.integrate(ivc)
    st0 = backend.set_density_u_X(
        ivc.mass_kg / ivc.volume_m3,
        ivc.total_internal_energy_J / ivc.mass_kg,
        {sp: m / ivc.mass_kg for sp, m in ivc.species_masses_kg.items()},
        basis="mass",
    )
    gamma = st0.gamma
    K0 = ivc.pressure_Pa * ivc.volume_m3**gamma
    V_evo = float(geom.volume(150.0))
    K1 = evo.pressure_Pa * V_evo**gamma
    assert abs(K1 - K0) / K0 < 0.03
    assert evo.mass_kg == pytest.approx(ivc.mass_kg, rel=1e-12)


@pytest.mark.unit
@pytest.mark.gate3
def test_motored_timestep_convergence() -> None:
    """Halving CA step twice → trapped-pressure change shrinks (convergence)."""
    backend = ThermoBackend("air.yaml")
    geom = CylinderGeometry(0.086, 0.086, 0.143, 8.0)
    ivc = _ivc_air(backend, geom)
    pressures = []
    for h in (1.0, 0.5, 0.25):
        evo = MotoredClosedCycleModel(backend, ca_step_deg=h, adiabatic=True).integrate(ivc)
        pressures.append(evo.pressure_Pa)
    e1 = abs(pressures[1] - pressures[0])
    e2 = abs(pressures[2] - pressures[1])
    assert e2 < e1  # error reduces when step halves
    assert e2 / pressures[-1] < 5e-3
