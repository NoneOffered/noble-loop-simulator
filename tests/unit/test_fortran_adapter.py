"""Gate 6: Fortran adapter schema / NotImplemented behaviour."""

from __future__ import annotations

import pytest

from noble_loop.closed_cycle.base import EngineGeometryView, IVCState
from noble_loop.closed_cycle.fortran_adapter import FortranClosedCycleModel


@pytest.mark.unit
@pytest.mark.gate6
def test_fortran_adapter_raises() -> None:
    """Fortran adapter must not invent results."""
    model = FortranClosedCycleModel("lusie_closed.dll")
    ivc = IVCState(
        cylinder_id=1,
        mass_kg=0.001,
        species_masses_kg={"N2": 0.001},
        volume_m3=5e-5,
        pressure_Pa=1e5,
        temperature_K=300.0,
        total_internal_energy_J=-50.0,
        engine_speed_rpm=2000.0,
        ivc_deg_local=570.0,
        evo_deg_local=150.0,
        geometry=EngineGeometryView(0.086, 0.086, 0.143, 10.0),
    )
    with pytest.raises(NotImplementedError):
        model.integrate(ivc)
