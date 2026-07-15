"""Wiebe mass-fraction-burned closed-cycle model (IVC → EVO).

Uses :class:`noble_loop.combustion.wiebe.WiebeLaw` for prescribed burned-mass
fraction and heat release. Chemistry is not integrated — heat is deposited
as an energy source with Cantera properties for the cylinder state.

This is an engineering MFB model, not experimental combustion validation.
"""

from __future__ import annotations

import numpy as np

from noble_loop.closed_cycle.base import ClosedCycleModel, EVOState, IVCState
from noble_loop.combustion.stoich_burn import apply_burn_masses, masses_to_Y
from noble_loop.combustion.wiebe import WiebeLaw
from noble_loop.geometry import CylinderGeometry
from noble_loop.thermo import ThermoBackend


def _angle_relative_to_firing_tdc(theta_local_deg: float) -> float:
    """Map local 0–720° angle to (−360, 360] with firing TDC at 0."""
    return ((theta_local_deg % 720.0) + 360.0) % 720.0 - 360.0


def estimate_fuel_mass_kg(
    *,
    trapped_mass_kg: float,
    Y: dict[str, float],
    equivalence_ratio: float,
    stoichiometric_AFR: float = 17.23,  # CH4/air mass
    fuel_species: str = "H2",
    max_fuel_fraction: float = 0.08,
) -> float:
    """Fuel mass available to burn from trapped charge.

    Prefers the configured fuel species mass fraction. Falls back to a φ/AFR
    estimate only when that species is absent (legacy premixed start).
    """
    y_fuel = float(Y.get(fuel_species, 0.0))
    if y_fuel > 1e-8:
        return float(min(y_fuel * trapped_mass_kg, max_fuel_fraction * trapped_mass_kg))
    for cand in ("H2", "CH4", "C3H8", "C8H18"):
        if cand != fuel_species and cand in Y and Y[cand] > 1e-8:
            return float(min(Y[cand] * trapped_mass_kg, max_fuel_fraction * trapped_mass_kg))

    if stoichiometric_AFR <= 0.0:
        raise ValueError("stoichiometric_AFR must be positive")
    m_fuel = trapped_mass_kg * equivalence_ratio / (equivalence_ratio + stoichiometric_AFR)
    return float(min(max(m_fuel, 0.0), max_fuel_fraction * trapped_mass_kg))


class SimpleWiebeClosedCycleModel(ClosedCycleModel):
    """Closed-cycle compression / Wiebe burn / expansion."""

    def __init__(
        self,
        backend: ThermoBackend,
        *,
        wiebe: WiebeLaw | None = None,
        wiebe_a: float = 5.0,
        wiebe_m: float = 2.0,
        start_of_combustion_deg: float = -10.0,
        duration_deg: float = 40.0,
        combustion_efficiency: float = 0.98,
        fuel_species: str = "H2",
        fuel_mass_kg: float | None = None,
        equivalence_ratio: float = 1.0,
        LHV_J_per_kg: float = 120.0e6,
        stoichiometric_AFR: float = 34.3,
        ca_step_deg: float = 0.25,
        heat_transfer_coeff_W_m2K: float = 300.0,
        wall_temperature_K: float = 450.0,
        record_trajectory: bool = True,
    ) -> None:
        self.backend = backend
        self.wiebe = wiebe or WiebeLaw(
            soc_deg=start_of_combustion_deg,
            duration_deg=duration_deg,
            a=wiebe_a,
            m=wiebe_m,
            combustion_efficiency=combustion_efficiency,
        )
        self.fuel_species = fuel_species
        self.fuel_mass_kg = fuel_mass_kg
        self.equivalence_ratio = equivalence_ratio
        self.LHV = LHV_J_per_kg
        self.stoichiometric_AFR = stoichiometric_AFR
        self.ca_step_deg = ca_step_deg
        self.h_ht = heat_transfer_coeff_W_m2K
        self.Tw = wall_temperature_K
        self.record_trajectory = record_trajectory
        self.last_trajectory: dict[str, list[float]] = {}

    def integrate(self, ivc: IVCState) -> EVOState:
        geom = CylinderGeometry(
            bore_m=ivc.geometry.bore_m,
            stroke_m=ivc.geometry.stroke_m,
            conrod_m=ivc.geometry.conrod_m,
            compression_ratio=ivc.geometry.compression_ratio,
        )
        mass = ivc.mass_kg
        masses = {sp: float(m) for sp, m in ivc.species_masses_kg.items()}
        Y = masses_to_Y(masses)
        U = ivc.total_internal_energy_J
        V = ivc.volume_m3

        fuel_mass = self.fuel_mass_kg
        if fuel_mass is None:
            fuel_mass = estimate_fuel_mass_kg(
                trapped_mass_kg=mass,
                Y=Y,
                equivalence_ratio=self.equivalence_ratio,
                stoichiometric_AFR=self.stoichiometric_AFR,
                fuel_species=self.fuel_species,
            )

        omega_deg_s = ivc.engine_speed_rpm * 360.0 / 60.0
        start = ivc.ivc_deg_local
        end = ivc.evo_deg_local
        if end <= start:
            end += 720.0

        theta = start
        W_fluid = 0.0
        Q_wall = 0.0
        Q_comb = 0.0
        xb_prev = 0.0
        fuel_burned = 0.0
        dtheta = self.ca_step_deg
        p_max = 0.0
        t_max = 0.0

        traj: dict[str, list[float]] = {
            "theta_local": [],
            "theta_path": [],
            "theta_tdc": [],
            "P": [],
            "T": [],
            "V": [],
            "mass": [],
            "xb": [],
            "dxb_dtheta": [],
            "dQ_comb_J": [],
            "dQ_dtheta_J_per_deg": [],
            "Y": [],  # list[dict] aligned with path
        }

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            V_old = float(geom.volume(theta % 720.0)) if abs(theta - start) > 1e-12 else V
            V_new = float(geom.volume((theta + step) % 720.0))
            dt = step / omega_deg_s
            dV_dt = (V_new - V_old) / dt

            rho = mass / V_old
            st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
            P, T = st.P, st.T
            p_max = max(p_max, P)
            t_max = max(t_max, T)

            wall_area = np.pi * geom.bore_m * geom.stroke_m + 2.0 * geom.piston_area_m2
            Q_dot_w = self.h_ht * wall_area * (self.Tw - T)

            th_mid = _angle_relative_to_firing_tdc(theta + 0.5 * step)
            xb = float(self.wiebe.mass_fraction_burned(th_mid))
            dxb_dtheta = float(self.wiebe.burn_rate_per_deg(th_mid))
            # Advance burned fraction from analytical x_b (monotone)
            dxb = max(0.0, xb - xb_prev)
            xb_prev = xb

            dm_fuel_target = fuel_mass * dxb
            masses_before = dict(masses)
            masses = apply_burn_masses(
                masses,
                fuel_species=self.fuel_species,
                fuel_burned_kg=dm_fuel_target,
            )
            dm_fuel_actual = max(
                0.0,
                masses_before.get(self.fuel_species, 0.0) - masses.get(self.fuel_species, 0.0),
            )
            fuel_burned += dm_fuel_actual
            # Bookkeeping heat for η_i (fuel LHV). Do NOT also add this to U:
            # changing H2+O2→H2O in Cantera already liberates chemical energy when
            # the state is re-evaluated at the updated U (avoids double-counting LHV).
            dQ_book = self.wiebe.combustion_efficiency * dm_fuel_actual * self.LHV
            Q_comb += dQ_book
            if dm_fuel_actual > 1e-16:
                Y = masses_to_Y(masses)

            dU = -P * dV_dt * dt + Q_dot_w * dt
            U += dU
            V = V_new
            W_fluid += -P * (V_new - V_old)
            Q_wall += Q_dot_w * dt

            if self.record_trajectory:
                traj["theta_local"].append(theta % 720.0)
                traj["theta_path"].append(theta)
                traj["theta_tdc"].append(th_mid)
                traj["P"].append(P)
                traj["T"].append(T)
                traj["V"].append(V_old)
                traj["mass"].append(mass)
                traj["xb"].append(xb)
                traj["dxb_dtheta"].append(dxb_dtheta)
                traj["dQ_comb_J"].append(dQ_book)
                traj["dQ_dtheta_J_per_deg"].append(
                    (dQ_book / step) if step > 0.0 else 0.0
                )
                traj["Y"].append(dict(Y))

            theta += step

        # Do not invent burned mass beyond what chemistry removed
        fuel_burned = min(fuel_burned, float(fuel_mass) + 1e-15)
        rho = mass / V
        st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
        self.last_trajectory = traj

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
                "model": "wiebe_mfb",
                "wiebe_a": self.wiebe.a,
                "wiebe_m": self.wiebe.m,
                "soc_deg": self.wiebe.soc_deg,
                "duration_deg": self.wiebe.duration_deg,
                "combustion_efficiency": self.wiebe.combustion_efficiency,
                "xb_final": float(self.wiebe.xb_at_eoc()),
                "Q_comb_J": Q_comb,
                "fuel_mass_kg": fuel_mass,
                "fuel_species": self.fuel_species,
                "P_max_Pa": p_max,
                "T_max_K": t_max,
                "note": (
                    "Stoich composition update releases chem energy via Cantera; "
                    "Q_comb is eta_c*m_fuel*LHV bookkeeping only (not double-added to U)"
                ),
            },
        )
