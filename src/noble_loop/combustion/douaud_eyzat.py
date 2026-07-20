"""Douaud–Eyzat (1978) gasoline autoignition-delay correlation.

Retained as a selectable comparison model against the chemistry-derived
H2/O2/Ar/H2O lookup table. This correlation is **gasoline-oriented** and is
not calibrated for hydrogen mixtures.

Reference
---------
Douaud, A. M. & Eyzat, P., "Four-Octane-Number Method for Predicting the
Anti-Knock Behavior of Fuels and Engines", SAE 780080 (1978).

Primary form (τ in milliseconds, p in atm, T in K)::

    τ_ms = 17.68 * (ON/100)^3.402 * p_atm^(-1.7) * exp(3800 / T_u)

The implementation returns τ in **seconds** for Livengood–Wu integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# Default research-octane number when not specified in config
DEFAULT_OCTANE_NUMBER = 90.0

# Correlation constants (Douaud–Eyzat 1978)
_A_MS = 17.68
_ON_EXP = 3.402
_P_EXP = 1.7
_B_K = 3800.0


@dataclass(frozen=True)
class DouaudEyzatParams:
    """Parameters for the Douaud–Eyzat ignition-delay correlation."""

    octane_number: float = DEFAULT_OCTANE_NUMBER
    A_ms: float = _A_MS
    on_exponent: float = _ON_EXP
    pressure_exponent: float = _P_EXP
    activation_temperature_K: float = _B_K


def douaud_eyzat_tau_s(
    T_u_K: float,
    p_Pa: float,
    *,
    params: DouaudEyzatParams | None = None,
) -> float:
    """Return autoignition delay [s] from Douaud–Eyzat.

    Parameters
    ----------
    T_u_K:
        Unburned end-gas temperature [K].
    p_Pa:
        End-gas pressure [Pa] (converted internally to atm).
    """
    p = DouaudEyzatParams() if params is None else params
    T = float(T_u_K)
    p_atm = float(p_Pa) / 101325.0
    if T <= 0.0:
        raise ValueError(f"T_u must be > 0 K, got {T_u_K}")
    if p_atm <= 0.0:
        raise ValueError(f"Pressure must be > 0 Pa, got {p_Pa}")
    on = max(float(p.octane_number), 1e-6)
    tau_ms = (
        float(p.A_ms)
        * (on / 100.0) ** float(p.on_exponent)
        * p_atm ** (-float(p.pressure_exponent))
        * math.exp(float(p.activation_temperature_K) / T)
    )
    return float(tau_ms) * 1.0e-3
