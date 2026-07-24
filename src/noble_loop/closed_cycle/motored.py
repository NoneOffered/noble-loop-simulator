"""Motored closed-cycle adapter (IVC → EVO), adiabatic reversible checkable.

Integrates valves-closed mass and energy balances with piston work and
optional wall heat transfer (default adiabatic for analytical tests).
Uses Cantera properties throughout — no constant-γ production model.
"""

from __future__ import annotations

import numpy as np

from noble_loop.closed_cycle.base import (
    ClosedCycleModel,
    EngineGeometryView,
    EVOState,
    IVCState,
)
from noble_loop.condenser import approx_h2o_vapor_enthalpy_J_per_kg
from noble_loop.geometry import CylinderGeometry
from noble_loop.injection import (
    apply_direct_gas_injection_step,
    apply_liquid_evaporation_step,
)
from noble_loop.thermo import ThermoBackend


class MotoredClosedCycleModel(ClosedCycleModel):
    """Compression–expansion without combustion."""

    def __init__(
        self,
        backend: ThermoBackend,
        *,
        ca_step_deg: float = 0.25,
        heat_transfer_coeff_W_m2K: float = 0.0,
        wall_temperature_K: float = 450.0,
        adiabatic: bool = True,
        record_trajectory: bool = True,
    ) -> None:
        self.backend = backend
        self.ca_step_deg = ca_step_deg
        self.heat_transfer_coeff_W_m2K = 0.0 if adiabatic else heat_transfer_coeff_W_m2K
        self.wall_temperature_K = wall_temperature_K
        self.adiabatic = adiabatic
        self.record_trajectory = record_trajectory
        self.last_trajectory: dict[str, list[float]] = {}
        self.water_injector = None
        self.direct_injectors: dict[int, list] = {}

    def integrate(self, ivc: IVCState) -> EVOState:
        geom = CylinderGeometry(
            bore_m=ivc.geometry.bore_m,
            stroke_m=ivc.geometry.stroke_m,
            conrod_m=ivc.geometry.conrod_m,
            compression_ratio=ivc.geometry.compression_ratio,
        )
        mass = ivc.mass_kg
        if mass <= 0.0:
            raise ValueError("IVC mass must be positive")
        species_masses = {sp: float(m) for sp, m in ivc.species_masses_kg.items()}
        Y = {sp: m / mass for sp, m in species_masses.items()}
        U = ivc.total_internal_energy_J
        V = ivc.volume_m3
        m_liq = float(getattr(ivc, "liquid_h2o_kg", 0.0) or 0.0)

        omega_deg_s = ivc.engine_speed_rpm * 360.0 / 60.0  # deg/s crank
        # Local path from IVC → 720/0 → EVO
        start = ivc.ivc_deg_local
        end = ivc.evo_deg_local
        if end <= start:
            end += 720.0

        theta = start
        W_ind = 0.0
        Q_wall = 0.0
        dtheta = self.ca_step_deg
        traj: dict[str, list[float]] = {
            "theta_local": [],
            "theta_path": [],
            "P": [],
            "T": [],
            "V": [],
            "mass": [],
        }
        di = list((getattr(self, "direct_injectors", {}) or {}).get(ivc.cylinder_id, []))
        water = getattr(self, "water_injector", None)

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            th_mid = theta + 0.5 * step
            V_old = float(geom.volume(theta % 720.0))
            V_new = float(geom.volume((theta + step) % 720.0))
            # Prefer geometric volumes over stored V on first step
            if abs(theta - start) < 1e-12:
                V_old = V
            dt = step / omega_deg_s
            dV_dt = (V_new - V_old) / dt

            if di:
                mass, U, species_masses = apply_direct_gas_injection_step(
                    mass_kg=mass,
                    U_J=U,
                    species_masses=species_masses,
                    injectors=di,
                    angle_deg=th_mid % 720.0,
                    omega_deg_s=omega_deg_s,
                    dt_s=dt,
                )
                Y = {sp: m / mass for sp, m in species_masses.items() if mass > 1e-15}

            rho = mass / V_old
            u = U / mass
            st = self.backend.set_density_u_X(rho, u, Y, basis="mass")
            P = st.P
            T = st.T

            if water is not None and getattr(water, "enabled", False):
                h_vap = approx_h2o_vapor_enthalpy_J_per_kg(T)
                mass, U, species_masses, m_liq, _inj, _ev = apply_liquid_evaporation_step(
                    mass_kg=mass,
                    U_J=U,
                    species_masses=species_masses,
                    m_liquid_kg=m_liq,
                    T_K=T,
                    P_Pa=P,
                    dt_s=dt,
                    water=water,
                    h_vap_J_per_kg=h_vap,
                    angle_deg=th_mid % 720.0,
                    omega_deg_s=omega_deg_s,
                )
                Y = {sp: m / mass for sp, m in species_masses.items() if mass > 1e-15}

            if self.record_trajectory:
                traj["theta_local"].append(theta % 720.0)
                traj["theta_path"].append(theta)
                traj["P"].append(P)
                traj["T"].append(T)
                traj["V"].append(V_old)
                traj["mass"].append(mass)

            wall_area = np.pi * geom.bore_m * geom.stroke_m + 2.0 * geom.piston_area_m2
            Q_dot = 0.0
            if self.heat_transfer_coeff_W_m2K > 0.0:
                Q_dot = self.heat_transfer_coeff_W_m2K * wall_area * (
                    self.wall_temperature_K - T
                )

            dU = -P * dV_dt * dt + Q_dot * dt
            U += dU
            V = V_new
            W_ind += -P * (V_new - V_old)  # ∫ −P dV on gas (indicated from fluid)
            # Convention: indicated work on piston is ∫ P dV; report piston indicated
            Q_wall += Q_dot * dt
            theta += step

        # Rebuild state at EVO
        rho = mass / V
        u = U / mass
        st = self.backend.set_density_u_X(rho, u, Y, basis="mass")
        # Convert fluid −∫P dV into piston +∫P dV
        W_piston = -W_ind
        self.last_trajectory = traj if self.record_trajectory else {}

        return EVOState(
            mass_kg=mass,
            # Bookkeeping Y (not Cantera snapshot) so untracked mechanism
            # species cannot leak into gas-exchange ballast on pack.
            species_masses_kg={sp: mass * y for sp, y in Y.items() if y > 0.0},
            pressure_Pa=st.P,
            temperature_K=st.T,
            total_internal_energy_J=U,
            indicated_work_J=W_piston,
            wall_heat_transfer_J=Q_wall,
            fuel_consumed_kg=0.0,
            diagnostic_limits={"model": "motored", "adiabatic": self.adiabatic},
            liquid_h2o_kg=float(m_liq),
        )
