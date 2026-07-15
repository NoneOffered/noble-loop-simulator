"""Numba-accelerated scalar kernels for gas-exchange RHS hot path.

Falls back to pure NumPy/math if Numba is unavailable.
"""

from __future__ import annotations

from math import sqrt, tanh

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*_args, **_kwargs):  # type: ignore[misc]
        def deco(fn):
            return fn

        return deco


_EPS_P = 1.0


@njit(cache=True)
def critical_pr(gamma: float) -> float:
    return (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))


@njit(cache=True)
def isentropic_orifice_mdot_jit(
    A_eff: float,
    P0: float,
    T0: float,
    P_down: float,
    gamma: float,
    R: float,
) -> float:
    """Unsigned choked/subsonic orifice mass flow [kg/s]."""
    if A_eff <= 0.0 or P0 <= 0.0 or T0 <= 0.0 or R <= 0.0:
        return 0.0
    if P_down >= P0 - _EPS_P:
        return 0.0
    pr = P_down / P0
    if pr < 1.0e-12:
        pr = 1.0e-12
    g = gamma
    if g <= 1.0:
        return 0.0
    pr_c = critical_pr(g)
    pref = A_eff * P0 / sqrt(R * T0)
    if pr <= pr_c:
        return pref * sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    return pref * sqrt((2.0 * g / (g - 1.0)) * (pr ** (2.0 / g) - pr ** ((g + 1.0) / g)))


@njit(cache=True)
def soft_orifice_mdot_jit(
    A_eff: float,
    Pa: float,
    Ta: float,
    ga: float,
    Ra: float,
    Pb: float,
    Tb: float,
    gb: float,
    Rb: float,
) -> float:
    """Signed mass flow a→b with soft tanh direction (no sign flicker)."""
    if A_eff <= 0.0:
        return 0.0
    dP = Pa - Pb
    P_ref = 0.01 * max(Pa, Pb)
    if P_ref < 50.0:
        P_ref = 50.0
    w = tanh(dP / P_ref)
    if abs(w) < 1e-10:
        return 0.0
    if w > 0.0:
        return w * isentropic_orifice_mdot_jit(A_eff, Pa, Ta, Pb, ga, Ra)
    return w * isentropic_orifice_mdot_jit(A_eff, Pb, Tb, Pa, gb, Rb)


@njit(cache=True)
def lut_interp(theta_deg: float, dtheta: float, values: np.ndarray) -> float:
    """Periodic linear interp on [0, 720) LUT with constant spacing dtheta."""
    n = values.shape[0]
    if n <= 0 or dtheta <= 0.0:
        return 0.0
    th = theta_deg % 720.0
    if th < 0.0:
        th += 720.0
    x = th / dtheta
    i0 = int(x)
    if i0 >= n:
        i0 = 0
    i1 = i0 + 1
    if i1 >= n:
        i1 = 0
    f = x - float(i0)
    return (1.0 - f) * values[i0] + f * values[i1]


def numba_enabled() -> bool:
    return bool(_HAS_NUMBA)
