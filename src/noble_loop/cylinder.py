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
    closed_trajectory: dict[str, list[float]] | None = None
    ivc_latched: bool = False
    evo_applied: bool = False
    indicated_work_closed_J: float = 0.0
    fuel_consumed_kg: float = 0.0
    heat_release_J: float = 0.0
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
    # Mass fractions vs time (species name → samples aligned with history)
    species_history: dict[str, list[float]] = field(default_factory=dict)

    def volume_at_local(self, local_deg: float) -> float:
        return float(self.geometry.volume(local_deg))

    def dV_dtheta_deg(self, local_deg: float) -> float:
        return float(self.geometry.dvolume_dtheta_deg(local_deg))

    def set_volume(self, local_deg: float) -> None:
        self.cv.volume_m3 = self.volume_at_local(local_deg)
        self.cv.refresh_state()

    def record(
        self,
        theta_g: float,
        theta_l: float,
        mdot_i: float,
        mdot_e: float,
        *,
        ivc_deg: float | None = None,
        evo_deg: float | None = None,
        record_species: bool = True,
    ) -> None:
        st = self.cv.state
        P, T, mass, V = st.P, st.T, self.cv.mass_kg, self.cv.volume_m3
        Y_src = dict(self.cv.Y) if record_species else {}
        # During IVC→EVO, prefer closed-cycle trajectory (includes Wiebe burn).
        if self.ivc_latched and self.closed_trajectory and ivc_deg is not None and evo_deg is not None:
            hit = _sample_closed_trajectory(self.closed_trajectory, theta_l, ivc_deg, evo_deg)
            if hit is not None:
                P, T, V, Y_hit = hit
                if record_species and Y_hit:
                    Y_src = dict(Y_hit)
                if self.closed_trajectory.get("mass"):
                    mass = float(self.closed_trajectory["mass"][0])
        self.history["theta_global"].append(theta_g)
        self.history["theta_local"].append(theta_l)
        self.history["P"].append(P)
        self.history["T"].append(T)
        self.history["mass"].append(mass)
        self.history["V"].append(V)
        self.history["mdot_int"].append(mdot_i)
        self.history["mdot_exh"].append(mdot_e)
        if not record_species:
            return
        for sp, yv in Y_src.items():
            self.species_history.setdefault(sp, []).append(float(yv))
        # Keep aligned length for previously seen species that drop to ~0
        n = len(self.history["P"])
        for sp, series in self.species_history.items():
            while len(series) < n:
                series.append(float(Y_src.get(sp, 0.0)))

    def clear_history(self) -> None:
        for k in self.history:
            self.history[k].clear()
        for series in self.species_history.values():
            series.clear()


def _sample_closed_trajectory(
    traj: dict[str, list],
    local_deg: float,
    ivc_deg: float,
    evo_deg: float,
) -> tuple[float, float, float, dict[str, float] | None] | None:
    """Interpolate P, T, V (and Y) on the unwrapped IVC→EVO path."""
    path = traj.get("theta_path")
    if not path or "P" not in traj or "T" not in traj:
        return None
    th_path = np.asarray(path, dtype=float)
    start = float(ivc_deg)
    end = float(evo_deg)
    if end <= start:
        end += 720.0
    local = float(local_deg) % 720.0
    query = local
    if query < start - 1e-9:
        query += 720.0
    # Clamp to recorded path (avoids one-sample None at exact EVO → cold CV spike)
    q0 = float(th_path[0])
    q1 = float(th_path[-1])
    query = float(np.clip(query, q0, q1))
    P = float(np.interp(query, th_path, np.asarray(traj["P"], dtype=float)))
    T = float(np.interp(query, th_path, np.asarray(traj["T"], dtype=float)))
    if "V" in traj and traj["V"]:
        V = float(np.interp(query, th_path, np.asarray(traj["V"], dtype=float)))
    else:
        V = float("nan")
    Y_hit: dict[str, float] | None = None
    y_list = traj.get("Y")
    if y_list:
        # Nearest recorded composition (Y are dicts — no linear interpolate)
        idx = int(np.argmin(np.abs(th_path - query)))
        raw = y_list[idx]
        if isinstance(raw, dict):
            Y_hit = {sp: float(v) for sp, v in raw.items()}
    return P, T, V, Y_hit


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
