"""Simple Wiebe heat-release closed-cycle placeholder (Gate 5).

Software-coupling demonstration only — not combustion validation.
Heat release is added as an energy source with prescribed Wiebe law; fuel
mass is reduced proportionally. Chemistry is not integrated.
"""

from __future__ import annotations

import numpy as np

from noble_loop.closed_cycle.base import ClosedCycleModel, EVOState, IVCState
from noble_loop.geometry import CylinderGeometry
from noble_loop.thermo import ThermoBackend


def wiebe_burned_fraction(frac: float, a: float, m: float) -> float:
    """Cumulative burned mass fraction xb(θ). ``frac`` in [0,1]."""
    frac = float(np.clip(frac, 0.0, 1.0))
    return float(1.0 - np.exp(-a * frac ** (m + 1.0)))


class SimpleWiebeClosedCycleModel(ClosedCycleModel):
    def __init__(
        self,
        backend: ThermoBackend,
        *,
        wiebe_a: float = 5.0,
        wiebe_m: float = 2.0,
        start_of_combustion_deg: float = -10.0,  # relative to firing TDC (0)
        duration_deg: float = 40.0,
        fuel_species: str = "CH4",
        fuel_mass_kg: float | None = None,
        equivalence_ratio: float = 1.0,
        LHV_J_per_kg: float = 50.0e6,  # CH4 approx
        ca_step_deg: float = 0.25,
        heat_transfer_coeff_W_m2K: float = 300.0,
        wall_temperature_K: float = 450.0,
    ) -> None:
        self.backend = backend
        self.wiebe_a = wiebe_a
        self.wiebe_m = wiebe_m
        self.soc_deg = start_of_combustion_deg
        self.duration_deg = duration_deg
        self.fuel_species = fuel_species
        self.fuel_mass_kg = fuel_mass_kg
        self.equivalence_ratio = equivalence_ratio
        self.LHV = LHV_J_per_kg
        self.ca_step_deg = ca_step_deg
        self.h_ht = heat_transfer_coeff_W_m2K
        self.Tw = wall_temperature_K

    def integrate(self, ivc: IVCState) -> EVOState:
        geom = CylinderGeometry(
            bore_m=ivc.geometry.bore_m,
            stroke_m=ivc.geometry.stroke_m,
            conrod_m=ivc.geometry.conrod_m,
            compression_ratio=ivc.geometry.compression_ratio,
        )
        mass = ivc.mass_kg
        Y = {sp: m / mass for sp, m in ivc.species_masses_kg.items()}
        U = ivc.total_internal_energy_J
        V = ivc.volume_m3

        # Estimate fuel mass if not provided: φ with air from O2 content
        fuel_mass = self.fuel_mass_kg
        if fuel_mass is None:
            # Approximate: stoichiometric AFR CH4 ~ 17.2; fuel = m_air / AFR * φ
            y_o2 = Y.get("O2", 0.0)
            m_air_approx = mass  # whole charge treated as air-ish for placeholder
            fuel_mass = (m_air_approx / 17.2) * self.equivalence_ratio * max(y_o2 / 0.233, 0.1)
            fuel_mass = min(fuel_mass, 0.05 * mass)

        omega_deg_s = ivc.engine_speed_rpm * 360.0 / 60.0
        start = ivc.ivc_deg_local
        end = ivc.evo_deg_local
        if end <= start:
            end += 720.0

        theta = start
        W_fluid = 0.0  # ∫ −P dV
        Q_wall = 0.0
        Q_comb = 0.0
        xb_prev = 0.0
        fuel_burned = 0.0
        dtheta = self.ca_step_deg

        # Map local angle into combustion window relative to TDC (0 / 720)
        def local_for_wiebe(th: float) -> float:
            return ((th % 720.0) + 360.0) % 720.0 - 360.0  # ∈ (−360, 360]

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            V_old = float(geom.volume(theta % 720.0)) if abs(theta - start) > 1e-12 else V
            V_new = float(geom.volume((theta + step) % 720.0))
            dt = step / omega_deg_s
            dV_dt = (V_new - V_old) / dt

            rho = mass / V_old
            st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
            P, T = st.P, st.T

            wall_area = np.pi * geom.bore_m * geom.stroke_m + 2.0 * geom.piston_area_m2
            Q_dot_w = self.h_ht * wall_area * (self.Tw - T)

            # Wiebe heat release
            th_w = local_for_wiebe(theta + 0.5 * step)
            if self.soc_deg <= th_w <= self.soc_deg + self.duration_deg:
                frac = (th_w - self.soc_deg) / self.duration_deg
                xb = wiebe_burned_fraction(frac, self.wiebe_a, self.wiebe_m)
            elif th_w > self.soc_deg + self.duration_deg:
                xb = 1.0
            else:
                xb = 0.0
            dxb = max(0.0, xb - xb_prev)
            xb_prev = xb
            dQ_comb = dxb * fuel_mass * self.LHV
            fuel_burned += dxb * fuel_mass
            Q_comb += dQ_comb

            dU = -P * dV_dt * dt + Q_dot_w * dt + dQ_comb
            U += dU
            V = V_new
            W_fluid += -P * (V_new - V_old)
            Q_wall += Q_dot_w * dt
            theta += step

        rho = mass / V
        st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
        return EVOState(
            mass_kg=mass,
            species_masses_kg={sp: mass * y for sp, y in st.Y.items()},
            pressure_Pa=st.P,
            temperature_K=st.T,
            total_internal_energy_J=U,
            indicated_work_J=-W_fluid,
            wall_heat_transfer_J=Q_wall,
            fuel_consumed_kg=fuel_burned,
            diagnostic_limits={
                "model": "wiebe_placeholder",
                "Q_comb_J": Q_comb,
                "note": "coupling-only; not combustion validation",
            },
        )
