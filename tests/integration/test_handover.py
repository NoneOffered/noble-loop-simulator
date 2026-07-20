"""IVC/EVO handover and conservation-error rejection (Gate 3)."""

from __future__ import annotations

import pytest

from pathlib import Path

from noble_loop.closed_cycle.base import ClosedCycleModel, EngineGeometryView, EVOState, IVCState
from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
from noble_loop.config import load_config
from noble_loop.engine import Engine
from noble_loop.geometry import CylinderGeometry
from noble_loop.thermo import ThermoBackend


ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


class BadMassAdapter(ClosedCycleModel):
    """Intentionally returns inconsistent species / mass."""

    def integrate(self, ivc: IVCState) -> EVOState:
        return EVOState(
            mass_kg=ivc.mass_kg,
            species_masses_kg={"N2": 0.5 * ivc.mass_kg},  # sum != mass
            pressure_Pa=ivc.pressure_Pa,
            temperature_K=ivc.temperature_K,
            total_internal_energy_J=ivc.total_internal_energy_J,
            indicated_work_J=0.0,
            wall_heat_transfer_J=0.0,
            fuel_consumed_kg=0.0,
        )


@pytest.mark.unit
@pytest.mark.gate3
def test_inconsistent_adapter_rejected() -> None:
    """Closed-cycle responses that break species mass accounting must raise."""
    cfg = load_config(CONFIG)
    eng = Engine(cfg, closed_cycle=BadMassAdapter())
    cyl = eng.cylinders[0]
    with pytest.raises(ValueError, match="conservation error"):
        eng._apply_evo(
            cyl,
            BadMassAdapter().integrate(
                IVCState(
                    cylinder_id=1,
                    mass_kg=0.001,
                    species_masses_kg={"N2": 0.001},
                    volume_m3=cyl.cv.volume_m3,
                    pressure_Pa=1e5,
                    temperature_K=300.0,
                    total_internal_energy_J=cyl.cv.U_J,
                    engine_speed_rpm=2000.0,
                    ivc_deg_local=570.0,
                    evo_deg_local=150.0,
                    geometry=EngineGeometryView(
                        bore_m=cfg.geometry.bore_m,
                        stroke_m=cfg.geometry.stroke_m,
                        conrod_m=cfg.geometry.conrod_m,
                        compression_ratio=cfg.geometry.compression_ratio,
                    ),
                )
            ),
        )


@pytest.mark.unit
@pytest.mark.gate3
def test_motored_adapter_mass_continuity() -> None:
    """Motored adapter returns identical mass and consistent species inventory."""
    backend = ThermoBackend("air.yaml")
    geom = CylinderGeometry(0.086, 0.086, 0.143, 10.0)
    st = backend.set_TPX(320.0, 1.2e5, {"O2": 0.21, "N2": 0.79})
    V = float(geom.volume(570.0))
    mass = st.density * V
    ivc = IVCState(
        cylinder_id=2,
        mass_kg=mass,
        species_masses_kg={sp: mass * y for sp, y in st.Y.items()},
        volume_m3=V,
        pressure_Pa=st.P,
        temperature_K=st.T,
        total_internal_energy_J=st.u * mass,
        engine_speed_rpm=2000.0,
        ivc_deg_local=570.0,
        evo_deg_local=150.0,
        geometry=EngineGeometryView(
            bore_m=0.086, stroke_m=0.086, conrod_m=0.143, compression_ratio=10.0
        ),
    )
    evo = MotoredClosedCycleModel(backend, ca_step_deg=0.5).integrate(ivc)
    assert evo.mass_kg == pytest.approx(mass, rel=1e-12)
    assert sum(evo.species_masses_kg.values()) == pytest.approx(mass, rel=1e-12)


@pytest.mark.integration
@pytest.mark.gate3
def test_four_cylinders_call_adapter_independently() -> None:
    """Each cylinder ID is passed to the closed-cycle model on IVC."""

    class Spy(MotoredClosedCycleModel):
        def __init__(self, backend):
            super().__init__(backend, ca_step_deg=1.0)
            self.ids: list[int] = []

        def integrate(self, ivc: IVCState) -> EVOState:
            self.ids.append(ivc.cylinder_id)
            return super().integrate(ivc)

    cfg = load_config(CONFIG)
    cfg.numerics.max_cycles = 1
    cfg.numerics.ca_step_deg = 2.0
    mech = cfg.thermo.mechanism_path or cfg.thermo.mechanism
    if not Path(mech).is_absolute():
        mech = str(ROOT / mech)
    backend = ThermoBackend(mech)
    spy = Spy(backend)
    eng = Engine(cfg, closed_cycle=spy)
    eng.run(max_cycles=1, ca_step_deg=2.0)
    assert sorted(set(spy.ids)) == [1, 2, 3, 4]
