"""Compressible orifice / valve mass-flow (NASA isentropic nozzle).

Sign convention
---------------
Positive ``mdot`` means flow from the *upstream* stagnation state toward the
downstream pressure (into the downstream control volume).

Critical pressure ratio (perfect gas, isentropic):

    pr_crit = (2 / (γ + 1)) ** (γ / (γ − 1))

Subsonic (pr_crit < P_down/P_up ≤ 1):

    mdot = (A P0 / sqrt(R T0)) * sqrt( (2γ/(γ−1))
            * (pr**(2/γ) − pr**((γ+1)/γ)) )

Choked (P_down/P_up ≤ pr_crit):

    mdot = (A P0 / sqrt(R T0)) * sqrt(γ) * (2/(γ+1))**((γ+1)/(2(γ−1)))

References: NASA Glenn mass-flow / isentropic relations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noble_loop.thermo import ThermoState


_EPS_PRESSURE = 1.0  # Pa — treat |ΔP| below this as zero flow


def critical_pressure_ratio(gamma: float) -> float:
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")
    return float((2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0)))


def choked_mass_flow_parameter(gamma: float) -> float:
    """Nondimensional choked mass-flow factor Φ* such that
    mdot = A P0 / sqrt(R T0) * Φ*.
    """
    return float(
        np.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    )


def subsonic_mass_flow_parameter(pr: float, gamma: float) -> float:
    """Nondimensional subsonic mass-flow factor Φ(pr)."""
    if pr <= 0.0 or pr > 1.0:
        raise ValueError(f"pressure ratio pr=P_down/P0 must be in (0,1], got {pr}")
    g = gamma
    return float(
        np.sqrt((2.0 * g / (g - 1.0)) * (pr ** (2.0 / g) - pr ** ((g + 1.0) / g)))
    )


def isentropic_orifice_mdot(
    A_eff: float,
    P0: float,
    T0: float,
    P_down: float,
    gamma: float,
    R_specific: float,
) -> float:
    """Unsigned mass flow [kg/s] for flow from stagnation (P0,T0) to P_down.

    Returns 0 if A_eff≤0, P_down≥P0, or non-physical inputs.
    """
    if A_eff <= 0.0 or P0 <= 0.0 or T0 <= 0.0 or R_specific <= 0.0:
        return 0.0
    if P_down >= P0 - _EPS_PRESSURE:
        return 0.0
    pr = P_down / P0
    pr = max(pr, 1.0e-12)
    pr_c = critical_pressure_ratio(gamma)
    pref = A_eff * P0 / np.sqrt(R_specific * T0)
    if pr <= pr_c:
        return float(pref * choked_mass_flow_parameter(gamma))
    return float(pref * subsonic_mass_flow_parameter(pr, gamma))


def bidirectional_valve_mdot(
    A_eff: float,
    state_a: ThermoState,
    state_b: ThermoState,
) -> tuple[float, bool]:
    """Mass flow from a→b positive when flowing a to b.

    Uses upstream static state as stagnation (0-D, quiescent CVs — Gate 2/3
    approximation). Downstream pressure is the other CV's static pressure.
    Upstream R and γ from Cantera properties: R = cp − cv (mass basis).
    """
    if A_eff <= 0.0:
        return 0.0, False
    if abs(state_a.P - state_b.P) < _EPS_PRESSURE:
        return 0.0, False

    if state_a.P >= state_b.P:
        up, down = state_a, state_b
        sign = +1.0
    else:
        up, down = state_b, state_a
        sign = -1.0

    R = up.cp - up.cv  # J/(kg·K)
    gamma = up.gamma
    mdot_mag = isentropic_orifice_mdot(A_eff, up.P, up.T, down.P, gamma, R)
    pr = down.P / up.P
    choked = pr <= critical_pressure_ratio(gamma) + 1e-12
    return float(sign * mdot_mag), choked


def upstream_enthalpy_and_Y(
    mdot_a_to_b: float,
    state_a: ThermoState,
    state_b: ThermoState,
) -> tuple[float, dict[str, float]]:
    """Enthalpy and mass fractions carried by the stream (upstream of flow)."""
    if mdot_a_to_b >= 0.0:
        return state_a.h, dict(state_a.Y)
    return state_b.h, dict(state_b.Y)
