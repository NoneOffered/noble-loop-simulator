"""Zero-dimensional well-mixed manifold / reservoir control volumes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from noble_loop.thermo import ThermoBackend, ThermoState


@dataclass
class ControlVolume:
    """Fixed or variable-volume 0-D gas CV with Cantera thermodynamics."""

    name: str
    volume_m3: float
    mass_kg: float
    U_J: float  # total internal energy
    Y: dict[str, float]  # mass fractions
    backend: ThermoBackend
    wall_area_m2: float = 0.0
    wall_temperature_K: float = 400.0
    heat_transfer_coeff_W_m2K: float = 0.0  # 0 = adiabatic unless set
    # Optional Woschni fields (cylinders); manifolds leave model="constant"
    ht_model: str = "constant"
    ht_bore_m: float = 0.0
    ht_stroke_m: float = 0.0
    ht_displacement_m3: float = 0.0
    ht_speed_rpm: float = 0.0
    ht_woschni_C1_ge: float = 6.18
    ht_woschni_C1_comp: float = 2.28
    ht_woschni_gamma: float = 1.30
    ht_ref_P_Pa: float = 0.0
    ht_ref_T_K: float = 0.0
    ht_ref_V_m3: float = 0.0
    fixed_boundaries: bool = False  # True for infinite reservoirs

    # Accumulators for conservation checks (per cycle)
    mass_in_kg: float = 0.0
    mass_out_kg: float = 0.0
    enthalpy_in_J: float = 0.0
    enthalpy_out_J: float = 0.0
    heat_J: float = 0.0
    work_J: float = 0.0

    _state: ThermoState | None = field(default=None, repr=False)

    def species_masses(self) -> dict[str, float]:
        return {sp: self.mass_kg * y for sp, y in self.Y.items()}

    def refresh_state(self) -> ThermoState:
        if self.mass_kg <= 0.0 or self.volume_m3 <= 0.0:
            raise ValueError(
                f"{self.name}: non-positive mass/volume "
                f"(m={self.mass_kg}, V={self.volume_m3})"
            )
        rho = self.mass_kg / self.volume_m3
        u = self.U_J / self.mass_kg
        # Normalise Y
        total = sum(max(0.0, y) for y in self.Y.values())
        if total <= 0.0:
            raise ValueError(f"{self.name}: invalid composition")
        Yn = {sp: max(0.0, y) / total for sp, y in self.Y.items()}
        self.Y = Yn
        self._state = self.backend.set_density_u_X(rho, u, Yn, basis="mass")
        return self._state

    @property
    def state(self) -> ThermoState:
        if self._state is None:
            return self.refresh_state()
        return self._state

    @classmethod
    def from_TPY(
        cls,
        name: str,
        volume_m3: float,
        T: float,
        P: float,
        Y_or_X: dict[str, float],
        backend: ThermoBackend,
        *,
        basis: str = "mole",
        **kwargs,
    ) -> ControlVolume:
        st = backend.set_TPX(T, P, Y_or_X, basis=basis)
        mass = st.density * volume_m3
        U = st.u * mass
        return cls(
            name=name,
            volume_m3=volume_m3,
            mass_kg=mass,
            U_J=U,
            Y=dict(st.Y),
            backend=backend,
            **kwargs,
        )

    def wall_heat_rate(self) -> float:
        """Q_dot into the gas [W] (constant-h or Woschni)."""
        st = self.state
        if self.ht_model == "woschni" and self.ht_bore_m > 0.0 and self.ht_stroke_m > 0.0:
            from noble_loop.heat_transfer import (
                mean_piston_speed_m_s,
                motored_pressure_Pa,
                woschni_characteristic_velocity_m_s,
                woschni_heat_transfer_coeff_W_m2K,
            )

            A_w = self.wall_area_m2
            if A_w <= 0.0:
                return 0.0
            Cm = mean_piston_speed_m_s(self.ht_stroke_m, self.ht_speed_rpm)
            Pref = self.ht_ref_P_Pa if self.ht_ref_P_Pa > 0.0 else st.P
            Tref = self.ht_ref_T_K if self.ht_ref_T_K > 0.0 else st.T
            Vref = self.ht_ref_V_m3 if self.ht_ref_V_m3 > 0.0 else self.volume_m3
            P_m = motored_pressure_Pa(
                P_ref_Pa=Pref,
                V_ref_m3=Vref,
                V_m3=self.volume_m3,
                gamma=self.ht_woschni_gamma,
            )
            w = woschni_characteristic_velocity_m_s(
                mean_piston_speed_m_s=Cm,
                C1=self.ht_woschni_C1_ge,
                C2=0.0,
                P_Pa=st.P,
                P_motored_Pa=P_m,
                T_ref_K=Tref,
                V_d_m3=self.ht_displacement_m3 or self.volume_m3,
                V_ref_m3=Vref,
                P_ref_Pa=Pref,
            )
            h = woschni_heat_transfer_coeff_W_m2K(
                bore_m=self.ht_bore_m,
                P_Pa=st.P,
                T_K=st.T,
                velocity_m_s=w,
            )
            return h * A_w * (self.wall_temperature_K - st.T)
        if self.heat_transfer_coeff_W_m2K <= 0.0 or self.wall_area_m2 <= 0.0:
            return 0.0
        return self.heat_transfer_coeff_W_m2K * self.wall_area_m2 * (
            self.wall_temperature_K - st.T
        )

    def apply_flux(
        self,
        dt: float,
        mdot_in: float,
        h_in: float,
        Y_in: dict[str, float],
        mdot_out: float,
        *,
        dV_dt: float = 0.0,
        Q_dot: float | None = None,
    ) -> None:
        """Advance mass and energy for one timestep (explicit Euler).

        ``mdot_in`` / ``mdot_out`` are non-negative magnitudes.
        Piston work uses −P dV (first-law CV form for internal energy).
        Reservoirs with ``fixed_boundaries`` ignore accumulation.
        """
        if self.fixed_boundaries:
            return
        if Q_dot is None:
            Q_dot = self.wall_heat_rate()

        P = self.state.P
        dm = (mdot_in - mdot_out) * dt
        # Species: inbound with Y_in, outbound with current Y
        new_species: dict[str, float] = {}
        keys = set(self.Y) | set(Y_in)
        for sp in keys:
            m_sp = self.mass_kg * self.Y.get(sp, 0.0)
            m_sp += mdot_in * Y_in.get(sp, 0.0) * dt
            m_sp -= mdot_out * self.Y.get(sp, 0.0) * dt
            new_species[sp] = m_sp

        dU = (
            -P * dV_dt * dt
            + mdot_in * h_in * dt
            - mdot_out * self.state.h * dt
            + Q_dot * dt
        )

        self.mass_kg += dm
        self.U_J += dU
        self.volume_m3 += dV_dt * dt

        if self.mass_kg <= 0.0:
            raise ValueError(f"{self.name}: mass became non-positive ({self.mass_kg})")

        total_m = sum(max(0.0, m) for m in new_species.values())
        if total_m <= 0.0:
            raise ValueError(f"{self.name}: species mass sum non-positive")
        # Species masses are conserved; total mass follows Σ m_i (do not rescale
        # species onto an inconsistent mass slot — that steals/creates ballast).
        self.mass_kg = total_m
        self.Y = {sp: max(0.0, m) / self.mass_kg for sp, m in new_species.items()}

        self.mass_in_kg += mdot_in * dt
        self.mass_out_kg += mdot_out * dt
        self.enthalpy_in_J += mdot_in * h_in * dt
        self.enthalpy_out_J += mdot_out * self.state.h * dt
        self.heat_J += Q_dot * dt
        self.work_J += -P * dV_dt * dt

        self.refresh_state()

    def reset_accumulators(self) -> None:
        self.mass_in_kg = 0.0
        self.mass_out_kg = 0.0
        self.enthalpy_in_J = 0.0
        self.enthalpy_out_J = 0.0
        self.heat_J = 0.0
        self.work_J = 0.0
