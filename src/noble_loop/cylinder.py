"""Open-valve cylinder control volume (gas-exchange phase)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from noble_loop.geometry import CylinderGeometry
from noble_loop.manifold import ControlVolume
from noble_loop.thermo import ThermoBackend
from noble_loop.valve import CylinderValves


@dataclass
class Cylinder:
    """One cylinder: geometry, valves, and a variable-volume ControlVolume."""

    cylinder_id: int
    geometry: CylinderGeometry
    valves: CylinderValves
    cv: ControlVolume
    phase_deg: float
    closed_pending: object | None = None
    ivc_latched: bool = False
    evo_applied: bool = False
    indicated_work_closed_J: float = 0.0
    fuel_consumed_kg: float = 0.0
    history: dict[str, list[float]] = field(
        default_factory=lambda: {
            "theta_global": [],
            "theta_local": [],
            "P": [],
            "T": [],
            "mass": [],
            "V": [],
            "mdot_int": [],
            "mdot_exh": [],
        }
    )

    def volume_at_local(self, local_deg: float) -> float:
        return float(self.geometry.volume(local_deg))

    def dV_dtheta_deg(self, local_deg: float) -> float:
        return float(self.geometry.dvolume_dtheta_deg(local_deg))

    def set_volume(self, local_deg: float) -> None:
        self.cv.volume_m3 = self.volume_at_local(local_deg)
        self.cv.refresh_state()

    def record(self, theta_g: float, theta_l: float, mdot_i: float, mdot_e: float) -> None:
        st = self.cv.state
        self.history["theta_global"].append(theta_g)
        self.history["theta_local"].append(theta_l)
        self.history["P"].append(st.P)
        self.history["T"].append(st.T)
        self.history["mass"].append(self.cv.mass_kg)
        self.history["V"].append(self.cv.volume_m3)
        self.history["mdot_int"].append(mdot_i)
        self.history["mdot_exh"].append(mdot_e)

    def clear_history(self) -> None:
        for k in self.history:
            self.history[k].clear()


def make_cylinder(
    cylinder_id: int,
    phase_deg: float,
    geometry: CylinderGeometry,
    valves: CylinderValves,
    backend: ThermoBackend,
    T: float,
    P: float,
    composition: dict[str, float],
    *,
    wall_temperature_K: float = 450.0,
    heat_transfer_coeff_W_m2K: float = 200.0,
) -> Cylinder:
    V = float(geometry.volume(0.0))
    wall_area = float(
        np.pi * geometry.bore_m * geometry.stroke_m + 2.0 * geometry.piston_area_m2
    )
    cv = ControlVolume.from_TPY(
        name=f"cyl{cylinder_id}",
        volume_m3=V,
        T=T,
        P=P,
        Y_or_X=composition,
        backend=backend,
        basis="mole",
        wall_area_m2=wall_area,
        wall_temperature_K=wall_temperature_K,
        heat_transfer_coeff_W_m2K=heat_transfer_coeff_W_m2K,
    )
    return Cylinder(
        cylinder_id=cylinder_id,
        geometry=geometry,
        valves=valves,
        cv=cv,
        phase_deg=phase_deg,
    )
