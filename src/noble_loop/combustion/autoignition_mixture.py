"""H2/O2/Ar/H2O mixture parameterisation for autoignition-delay tables.

Composition definition (wet mole fractions)
-------------------------------------------
Dilution fractions are **wet mole fractions of the unburned mixture**, not
ratios relative to H2/O2 and not dry-basis argon::

    X_H2O = water dilution   (wet mole fraction)
    X_Ar  = argon dilution   (wet mole fraction)
    r     = 1 - X_H2O - X_Ar   (reactive H2+O2 mole fraction; must be > 0)

Hydrogen equivalence ratio (mole basis)::

    φ = (X_H2 / X_O2) / 2     with stoich H2:O2 = 2:1

Given (φ, X_H2O, X_Ar)::

    X_H2 = r * (2 φ) / (1 + 2 φ)
    X_O2 = r * 1     / (1 + 2 φ)

Constraints enforced by :func:`build_mixture` / :func:`validate_dilution`:

- X_H2O ≥ 0, X_Ar ≥ 0, φ > 0
- X_H2O + X_Ar < 1  (no negative reactive fraction)
- all species ≥ 0 and sum to 1 within tolerance

This differs from the flame-speed table axes (dry O2 + wet H2O at φ ≡ 1)
because autoignition tables also vary φ and treat argon as an explicit wet
dilution coordinate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from noble_loop.condenser import mole_fractions, mw

# Species keys accepted for argon in mass/mole dicts
_AR_KEYS = ("AR", "Ar")


@dataclass(frozen=True)
class AutoignitionMixture:
    """Wet H2/O2/Ar/H2O mole fractions plus lookup axes."""

    phi: float
    X_H2O: float
    X_Ar: float
    X_H2: float
    X_O2: float

    def as_dict(self) -> dict[str, float]:
        return {
            "H2": self.X_H2,
            "O2": self.X_O2,
            "AR": self.X_Ar,
            "H2O": self.X_H2O,
        }

    @property
    def reactive_fraction(self) -> float:
        return self.X_H2 + self.X_O2


def validate_dilution(phi: float, X_H2O: float, X_Ar: float) -> None:
    """Reject non-physical dilution / equivalence-ratio combinations."""
    if not (phi > 0.0):
        raise ValueError(f"phi must be > 0, got {phi}")
    if X_H2O < -1e-15 or X_Ar < -1e-15:
        raise ValueError(
            f"Dilution mole fractions must be ≥ 0; got X_H2O={X_H2O}, X_Ar={X_Ar}"
        )
    if X_H2O + X_Ar >= 1.0 - 1e-15:
        raise ValueError(
            f"X_H2O + X_Ar must be < 1 (reactive fraction > 0); "
            f"got X_H2O={X_H2O}, X_Ar={X_Ar}, sum={X_H2O + X_Ar}"
        )


def build_mixture(phi: float, X_H2O: float, X_Ar: float) -> AutoignitionMixture:
    """Build a normalised wet H2/O2/Ar/H2O mixture from lookup axes."""
    validate_dilution(phi, X_H2O, X_Ar)
    w = float(X_H2O)
    a = float(X_Ar)
    r = 1.0 - w - a
    denom = 1.0 + 2.0 * float(phi)
    x_h2 = r * (2.0 * float(phi)) / denom
    x_o2 = r / denom
    mix = AutoignitionMixture(
        phi=float(phi),
        X_H2O=w,
        X_Ar=a,
        X_H2=x_h2,
        X_O2=x_o2,
    )
    validate_mixture(mix)
    return mix


def validate_mixture(mix: AutoignitionMixture, *, atol: float = 1e-12) -> None:
    """Assert non-negative normalised mole fractions consistent with φ."""
    vals = (mix.X_H2, mix.X_O2, mix.X_Ar, mix.X_H2O)
    if any(v < -atol for v in vals):
        raise ValueError(f"Negative mole fraction in {mix}")
    total = sum(vals)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Mole fractions sum to {total}, not 1.0: {mix}")
    if mix.X_O2 > atol:
        phi = (mix.X_H2 / mix.X_O2) / 2.0
        if abs(phi - mix.phi) > 1e-8:
            raise ValueError(f"Inconsistent phi: stored {mix.phi}, from X {phi}")
    elif mix.X_H2 > atol:
        raise ValueError("O2 is ~0 but H2 is not")


def h2_o2_equivalence_ratio_mole(X: Mapping[str, float]) -> float:
    """Mole-based φ = (X_H2 / X_O2) / 2. Returns 0 if both absent."""
    x_h2 = float(X.get("H2", 0.0))
    x_o2 = float(X.get("O2", 0.0))
    if x_o2 <= 1e-16:
        return 0.0 if x_h2 <= 1e-16 else float("inf")
    return float((x_h2 / x_o2) / 2.0)


def _argon_mole_fraction(X: Mapping[str, float]) -> float:
    return float(sum(float(X.get(k, 0.0)) for k in _AR_KEYS))


def quaternary_from_mole_fractions(
    X: Mapping[str, float],
) -> AutoignitionMixture:
    """Project a wet charge onto the H2/O2/Ar/H2O quaternary and table axes.

    Minor species (HO2, N2, …) are excluded; the four retained mole fractions
    are renormalised to sum to one. Raises if the reactive (H2+O2) fraction
    vanishes or dilution would be non-physical.
    """
    x_h2 = float(X.get("H2", 0.0))
    x_o2 = float(X.get("O2", 0.0))
    x_ar = _argon_mole_fraction(X)
    x_h2o = float(X.get("H2O", 0.0))
    total = x_h2 + x_o2 + x_ar + x_h2o
    if total <= 1e-15:
        raise ValueError(
            "Cannot form autoignition mixture: H2/O2/Ar/H2O mole fractions "
            f"are all ~0 (input keys={sorted(X)})"
        )
    x_h2 /= total
    x_o2 /= total
    x_ar /= total
    x_h2o /= total
    if x_h2 + x_o2 <= 1e-15:
        raise ValueError(
            "Cannot form autoignition mixture: no H2/O2 after quaternary "
            f"renormalisation (X_Ar={x_ar}, X_H2O={x_h2o})"
        )
    phi = h2_o2_equivalence_ratio_mole({"H2": x_h2, "O2": x_o2})
    if not math.isfinite(phi) or phi <= 0.0:
        raise ValueError(f"Invalid equivalence ratio from mixture: phi={phi}")
    mix = AutoignitionMixture(
        phi=float(phi),
        X_H2O=x_h2o,
        X_Ar=x_ar,
        X_H2=x_h2,
        X_O2=x_o2,
    )
    validate_mixture(mix)
    return mix


def axes_from_mass_fractions(Y: Mapping[str, float]) -> AutoignitionMixture:
    """Convert mass fractions → mole fractions → autoignition lookup axes."""
    Y_pos = {sp: float(y) for sp, y in Y.items() if float(y) > 0.0}
    if not Y_pos:
        raise ValueError("Empty mass-fraction dict")
    X = mole_fractions(Y_pos)
    return quaternary_from_mole_fractions(X)


def mixture_to_mass_fractions(mix: AutoignitionMixture) -> dict[str, float]:
    """Convert a wet mole mixture to mass fractions (H2/O2/AR/H2O only)."""
    X = mix.as_dict()
    moles_mass = {sp: float(X[sp]) * mw(sp) for sp in X}
    total = sum(moles_mass.values())
    if total <= 0.0:
        raise ValueError(f"Cannot convert mixture to mass fractions: {mix}")
    return {sp: m / total for sp, m in moles_mass.items()}
