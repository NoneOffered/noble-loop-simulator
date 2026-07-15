"""Exhaust water condenser / knockout (0-D).

Cool gas in a control volume after the exhaust manifold; remove H2O mass
when partial pressure exceeds saturation at the local gas temperature.
Liquid condensate is drained (mass + energy sink).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Approximate molecular weights [kg/kmol] for mole-fraction conversion
_MW: dict[str, float] = {
    "H2": 2.016,
    "H": 1.008,
    "O": 16.0,
    "O2": 31.999,
    "OH": 17.007,
    "HO2": 33.007,
    "H2O": 18.01528,
    "H2O2": 34.015,
    "N2": 28.014,
    "AR": 39.948,
    "Ar": 39.948,
    "CO": 28.01,
    "CO2": 44.01,
    "CH4": 16.043,
}


def mw(species: str) -> float:
    if species in _MW:
        return _MW[species]
    # Fallback: treat unknown as N2-like
    return 28.0


def water_psat_Pa(T_K: float) -> float:
    """Saturation vapour pressure of pure water [Pa] (Antoine, ~1–100 °C; clipped)."""
    T = float(np.clip(T_K, 273.16, 373.15))
    Tc = T - 273.15
    # Antoine: log10(P / mmHg) = A - B / (C + T_C)
    log10_mmHg = 8.07131 - 1730.63 / (233.426 + Tc)
    return float(10.0**log10_mmHg * 133.322368)


def mole_fractions(Y: dict[str, float]) -> dict[str, float]:
    inv = 0.0
    n: dict[str, float] = {}
    for sp, y in Y.items():
        yi = max(0.0, float(y))
        if yi <= 0.0:
            continue
        ni = yi / mw(sp)
        n[sp] = ni
        inv += ni
    if inv <= 0.0:
        return {sp: 0.0 for sp in Y}
    return {sp: ni / inv for sp, ni in n.items()}


def y_h2o_sat(Y: dict[str, float], T: float, P: float, water: str = "H2O") -> float:
    """Mass fraction of water at vapour–liquid equilibrium (dry-gas frame)."""
    P = max(float(P), 1.0)
    Psat = water_psat_Pa(T)
    X_sat = min(0.999, max(0.0, Psat / P))
    if X_sat <= 1e-12:
        return 0.0
    # Build dry composition (no water), then set X_water = X_sat
    Y_dry = {sp: max(0.0, y) for sp, y in Y.items() if sp != water}
    s_dry = sum(Y_dry.values())
    if s_dry <= 1e-15:
        return float(X_sat)  # pure steam → mass ≈ mole for order-of-magnitude
    Y_dry = {sp: y / s_dry for sp, y in Y_dry.items()}
    X_dry = mole_fractions(Y_dry)
    # Mean MW of dry gas
    W_dry = 0.0
    for sp, x in X_dry.items():
        W_dry += x * mw(sp)
    W_dry = max(W_dry, 1.0)
    W_w = mw(water)
    # X_w * W_w / (X_w*W_w + (1-X_w)*W_dry)
    return float(X_sat * W_w / (X_sat * W_w + (1.0 - X_sat) * W_dry))


@dataclass
class CondenserModel:
    """First-order knockout of super-saturated water vapour."""

    water_species: str = "H2O"
    time_constant_s: float = 0.1
    efficiency: float = 1.0
    wall_temperature_K: float = 320.0
    # Never remove more than this fraction of water inventory per second
    max_rate_1_per_s: float = 20.0

    def condensate_mdot(
        self,
        *,
        mass: float,
        Y: dict[str, float],
        T: float,
        P: float,
    ) -> tuple[float, float]:
        """Return (mdot_liquid_kg_s, h_removed_J_per_kg of condensate).

        Film-condensation model: vapour–liquid equilibrium is judged at the cold
        wall temperature (Tw), so liquid drains even while bulk gas is still warm.
        Liquid enthalpy leaves at Tw; latent heat is left for wall cooling to remove.
        """
        water = self.water_species
        y_w = float(Y.get(water, 0.0))
        if y_w <= 1e-12 or mass <= 1e-12 or self.efficiency <= 0.0:
            return 0.0, 0.0
        Tw = float(self.wall_temperature_K)
        if Tw < 273.16:
            y_sat = 0.0
        elif Tw >= 373.0:
            return 0.0, 0.0
        else:
            y_sat = y_h2o_sat(Y, Tw, P, water=water)
        excess = y_w - y_sat
        if excess <= 1e-12:
            return 0.0, 0.0
        tau = max(float(self.time_constant_s), 1e-3)
        mdot = float(self.efficiency) * mass * excess / tau
        mdot = min(mdot, mass * y_w * float(self.max_rate_1_per_s))
        mdot = min(mdot, mass * 0.5)  # hard safety: ≤ half CV mass per second
        h_f = 4186.0 * max(Tw - 273.15, 0.0)  # liquid from 0 °C ref
        return max(mdot, 0.0), h_f


def fold_condensation(
    dm: float,
    dU: float,
    dY: np.ndarray,
    mass: float,
    Y: dict[str, float],
    mdot_c: float,
    h_remove: float,
    sp: tuple[str, ...],
    water: str = "H2O",
) -> tuple[float, float, np.ndarray]:
    """Apply pure-H2O condensate drain to CV rates (outflow of liquid water)."""
    if mdot_c <= 0.0:
        return dm, dU, dY
    m = max(mass, 1e-12)
    d_mY = {
        name: float(dY[k]) * m + Y.get(name, 0.0) * dm for k, name in enumerate(sp[:-1])
    }
    dm2 = dm - mdot_c
    dU2 = dU - mdot_c * h_remove
    dY2 = np.zeros_like(dY)
    for k, name in enumerate(sp[:-1]):
        remove = mdot_c if name == water else 0.0
        d_mY2 = d_mY[name] - remove
        dY2[k] = (d_mY2 - Y.get(name, 0.0) * dm2) / m
    return dm2, dU2, dY2
