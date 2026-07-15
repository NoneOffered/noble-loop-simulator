"""Lumped runner: inertia + Darcy–Weisbach friction + minor losses.

Interface is intentionally narrow so a later 1-D Euler pipe can replace this
without changing the engine assembly API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noble_loop.flow import bidirectional_valve_mdot
from noble_loop.manifold import ControlVolume
from noble_loop.thermo import ThermoState


@dataclass
class LumpedRunner:
    """Gas column with effective length/area between two control volumes.

    Momentum (quasi-1D lumped)::

        (L/A) dṁ/dt = (P_up − P_down) − (f L/D + K) · (ρ u |u| / 2)

    with u = ṁ / (ρ A), using mean density of the two ends.
    Friction factor: Haaland approximation with relative roughness ε/D.

    Wall heat transfer acts on the flowing stream (ε–NTU duct):
    h_out = h_in + cp · ε · (Tw − T_in), ε = 1 − exp(−h Aw / (|ṁ| cp)).
    """

    name: str
    length_m: float
    diameter_m: float
    roughness_m: float = 5.0e-5
    minor_loss_K: float = 1.5
    mdot: float = 0.0  # kg/s, positive from port_a → port_b
    wall_temperature_K: float = 400.0
    heat_transfer_coeff_W_m2K: float = 0.0

    @property
    def area_m2(self) -> float:
        return 0.25 * np.pi * self.diameter_m**2

    @property
    def wall_area_m2(self) -> float:
        return float(np.pi * self.diameter_m * self.length_m)

    def correct_stream_enthalpy(
        self,
        h_in_J_per_kg: float,
        T_in_K: float,
        mdot_kg_s: float,
        cp_J_per_kgK: float,
    ) -> float:
        """Return duct-exit specific enthalpy after wall heat transfer."""
        h_coeff = self.heat_transfer_coeff_W_m2K
        if h_coeff <= 0.0 or self.wall_area_m2 <= 0.0:
            return h_in_J_per_kg
        mabs = abs(mdot_kg_s)
        if mabs < 1e-12:
            return h_in_J_per_kg
        cp = max(cp_J_per_kgK, 100.0)
        ntu = h_coeff * self.wall_area_m2 / (mabs * cp)
        eff = 1.0 - float(np.exp(-ntu))
        return h_in_J_per_kg + cp * eff * (self.wall_temperature_K - T_in_K)

    def friction_factor(self, Re: float) -> float:
        """Darcy friction factor (Haaland). Laminar fallback 64/Re."""
        if Re < 1.0:
            return 0.05
        if Re < 2300.0:
            return 64.0 / max(Re, 1.0)
        eps_d = self.roughness_m / self.diameter_m
        # 1/sqrt(f) ≈ −1.8 log10( (ε/D/3.7)**1.11 + 6.9/Re )
        inv_sqrt_f = -1.8 * np.log10((eps_d / 3.7) ** 1.11 + 6.9 / Re)
        return float(1.0 / inv_sqrt_f**2)

    def step_momentum(
        self,
        dt: float,
        state_a: ThermoState,
        state_b: ThermoState,
    ) -> float:
        """Advance ṁ; returns updated ṁ (a→b positive)."""
        A = self.area_m2
        L = self.length_m
        D = self.diameter_m
        rho = max(0.5 * (state_a.density + state_b.density), 1e-6)
        mu_approx = 1.8e-5
        # Soft limiter on existing mdot to prevent blow-up
        mdot_max = 5.0  # kg/s hard cap for lumped column
        self.mdot = float(np.clip(self.mdot, -mdot_max, mdot_max))
        u = self.mdot / max(rho * A, 1e-12)
        u = float(np.clip(u, -200.0, 200.0))
        Re = abs(rho * u * D) / mu_approx
        f = self.friction_factor(Re)
        loss = (f * L / D + self.minor_loss_K) * (0.5 * rho * u * abs(u))
        dP = state_a.P - state_b.P
        if abs(u) < 1e-6:
            dmdot_dt = (A / L) * dP
        else:
            dmdot_dt = (A / L) * (dP - np.sign(u) * loss)
        # Under-relax for explicit Euler stability
        self.mdot = float(np.clip(self.mdot + 0.5 * dmdot_dt * dt, -mdot_max, mdot_max))
        return self.mdot


def connect_volumes_quasi_steady(
    A_eff: float,
    cv_a: ControlVolume,
    cv_b: ControlVolume,
) -> tuple[float, float, dict[str, float]]:
    """Quasi-steady orifice between two CVs.

    Returns (mdot_a_to_b, h_up, Y_up).
    """
    mdot, _ = bidirectional_valve_mdot(A_eff, cv_a.state, cv_b.state)
    if mdot >= 0.0:
        return mdot, cv_a.state.h, dict(cv_a.state.Y)
    return mdot, cv_b.state.h, dict(cv_b.state.Y)
