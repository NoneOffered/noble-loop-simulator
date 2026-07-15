"""Wiebe mass-fraction-burned (MFB) combustion model.

Single-Wiebe cumulative burned mass fraction (SI CA degrees)::

    x_b(θ) = 1 − exp[ −a ((θ − θ_SOC) / Δθ_b)^{m+1} ]    for θ_SOC ≤ θ ≤ θ_SOC+Δθ_b
    x_b     = 0                                           for θ < θ_SOC
    x_b     = 1 − exp(−a)                                 for θ > θ_SOC+Δθ_b
              (≈ 1 if a is chosen for nearly complete burn)

Standard efficiency form used for heat release::

    Q_comb(θ) = η_c · m_fuel · LHV · x_b(θ)

Analytical burn rate (CA basis)::

    dx_b/dθ = (a (m+1) / Δθ_b) · ξ^m · exp(−a ξ^{m+1})
            = (a (m+1) / Δθ_b) · ξ^m · (1 − x_b)

where ξ = (θ − θ_SOC) / Δθ_b ∈ [0, 1] during combustion.

Parameters
----------
a : efficiency / completeness factor. Common choices:
    - a ≈ 5      → x_b(Δθ_b) = 1 − e^{−5} ≈ 0.993 (≈99.3 % burned)
    - a = −ln(1 − x_end) for a prescribed end-of-burn fraction x_end
m : form factor (shape). Typical SI spark-ignition range ≈ 2–3.

References: Heywood, *Internal Combustion Engine Fundamentals*;
Wiebe (Vibe), combustion progress functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wiebe_a_for_end_fraction(x_end: float) -> float:
    """Return ``a = −ln(1 − x_end)`` so that x_b(Δθ_b) = x_end.

    Example: x_end=0.999 → a ≈ 6.907; x_end=0.99 → a ≈ 4.605.
    """
    if not (0.0 < x_end < 1.0):
        raise ValueError(f"x_end must be in (0,1), got {x_end}")
    return float(-np.log(1.0 - x_end))


def wiebe_mass_fraction_burned(
    theta_deg: float | np.ndarray,
    *,
    soc_deg: float,
    duration_deg: float,
    a: float = 5.0,
    m: float = 2.0,
) -> float | np.ndarray:
    """Cumulative Wiebe burned mass fraction x_b(θ).

    ``theta_deg`` is local crank angle relative to the same origin as
    ``soc_deg`` (firing TDC = 0 for this package).
    """
    if duration_deg <= 0.0:
        raise ValueError("duration_deg must be positive")
    if a <= 0.0:
        raise ValueError("Wiebe a must be positive")
    if m < 0.0:
        raise ValueError("Wiebe m must be non-negative")

    th = np.asarray(theta_deg, dtype=float)
    scalar = th.ndim == 0
    th = np.atleast_1d(th)

    xb = np.zeros_like(th, dtype=float)
    xi = (th - soc_deg) / duration_deg
    burning = (xi > 0.0) & (xi < 1.0)
    done = xi >= 1.0
    xb[burning] = 1.0 - np.exp(-a * xi[burning] ** (m + 1.0))
    xb[done] = 1.0 - np.exp(-a)
    return float(xb[0]) if scalar else xb


def wiebe_burn_rate_per_deg(
    theta_deg: float | np.ndarray,
    *,
    soc_deg: float,
    duration_deg: float,
    a: float = 5.0,
    m: float = 2.0,
) -> float | np.ndarray:
    """Analytical dx_b / dθ [1/deg CA]. Zero outside the burn window."""
    if duration_deg <= 0.0:
        raise ValueError("duration_deg must be positive")

    th = np.asarray(theta_deg, dtype=float)
    scalar = th.ndim == 0
    th = np.atleast_1d(th)

    rate = np.zeros_like(th, dtype=float)
    xi = (th - soc_deg) / duration_deg
    burning = (xi > 0.0) & (xi < 1.0)
    xi_b = xi[burning]
    # Avoid 0^m when m>0 at ξ→0+: rate → 0 for m>0
    rate[burning] = (
        (a * (m + 1.0) / duration_deg)
        * (xi_b**m)
        * np.exp(-a * xi_b ** (m + 1.0))
    )
    return float(rate[0]) if scalar else rate


@dataclass(frozen=True)
class WiebeLaw:
    """Parameterized single-Wiebe MFB law."""

    soc_deg: float = -10.0
    duration_deg: float = 40.0
    a: float = 5.0
    m: float = 2.0
    combustion_efficiency: float = 0.98  # η_c multiplying LHV heat release

    def __post_init__(self) -> None:
        if self.duration_deg <= 0.0:
            raise ValueError("duration_deg must be positive")
        if self.a <= 0.0:
            raise ValueError("a must be positive")
        if self.m < 0.0:
            raise ValueError("m must be non-negative")
        if not (0.0 < self.combustion_efficiency <= 1.0):
            raise ValueError("combustion_efficiency must be in (0, 1]")

    @classmethod
    def from_end_burn_fraction(
        cls,
        x_end: float,
        *,
        soc_deg: float,
        duration_deg: float,
        m: float = 2.0,
        combustion_efficiency: float = 0.98,
    ) -> WiebeLaw:
        return cls(
            soc_deg=soc_deg,
            duration_deg=duration_deg,
            a=wiebe_a_for_end_fraction(x_end),
            m=m,
            combustion_efficiency=combustion_efficiency,
        )

    def mass_fraction_burned(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        return wiebe_mass_fraction_burned(
            theta_deg,
            soc_deg=self.soc_deg,
            duration_deg=self.duration_deg,
            a=self.a,
            m=self.m,
        )

    def burn_rate_per_deg(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        return wiebe_burn_rate_per_deg(
            theta_deg,
            soc_deg=self.soc_deg,
            duration_deg=self.duration_deg,
            a=self.a,
            m=self.m,
        )

    def heat_release_J(
        self,
        xb: float,
        *,
        fuel_mass_kg: float,
        LHV_J_per_kg: float,
    ) -> float:
        """Cumulative chemical heat release corresponding to burned fraction xb."""
        return float(self.combustion_efficiency * fuel_mass_kg * LHV_J_per_kg * xb)

    def heat_release_rate_J_per_deg(
        self,
        theta_deg: float,
        *,
        fuel_mass_kg: float,
        LHV_J_per_kg: float,
    ) -> float:
        """dQ/dθ [J/deg CA]."""
        return float(
            self.combustion_efficiency
            * fuel_mass_kg
            * LHV_J_per_kg
            * self.burn_rate_per_deg(theta_deg)
        )

    def eoc_deg(self) -> float:
        """End-of-combustion crank angle (SOC + duration)."""
        return self.soc_deg + self.duration_deg

    def xb_at_eoc(self) -> float:
        return float(1.0 - np.exp(-self.a))
