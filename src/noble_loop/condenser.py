"""Exhaust water condenser / knockout (0-D).

Simplified **perfect dryer** for the closed noble loop: remove all H₂O from the
condenser control volume (and strip wet EM→CD inflow). No saturation / VLE
residual — that leftover vapour was the main reason injectant outpaced
condensate and loop mass grew.

Energy: the gas CV loses the *vapour* enthalpy of the H₂O removed (same thermo
reference as Cantera). Do **not** use liquid sensible enthalpy (cp·ΔT), which is
~13 MJ/kg too high vs NASA/Cantera H₂O(g) and collapses CV temperature.

Wall heat transfer on the condenser CV is optional and separate; defaults are
adiabatic on the gas side so a cold wall does not reverse-cool the EM.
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

# Fallback when no thermo backend is supplied: Cantera-like H₂O(g) near 298 K
_H2O_VAPOR_H_REF_J_PER_KG = -1.342e7  # ≈ Cantera h at 298.15 K, 1 bar
_H2O_VAPOR_CP_J_PER_KG_K = 1860.0
_H2O_VAPOR_T_REF_K = 298.15


def mw(species: str) -> float:
    if species in _MW:
        return _MW[species]
    return 28.0


def approx_h2o_vapor_enthalpy_J_per_kg(T_K: float) -> float:
    """Rough Cantera-compatible H₂O(g) enthalpy [J/kg] (no mechanism load)."""
    return _H2O_VAPOR_H_REF_J_PER_KG + _H2O_VAPOR_CP_J_PER_KG_K * (
        float(T_K) - _H2O_VAPOR_T_REF_K
    )


def water_psat_Pa(T_K: float) -> float:
    """Saturation vapour pressure of pure water [Pa] (Antoine, ~1–100 °C; clipped).

    Kept for diagnostic plots only — the knockout model no longer uses VLE.
    """
    T = float(np.clip(T_K, 273.16, 373.15))
    Tc = T - 273.15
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
    """Mass fraction of water at VLE (diagnostic helper only)."""
    P = max(float(P), 1.0)
    Psat = water_psat_Pa(T)
    X_sat = min(0.999, max(0.0, Psat / P))
    if X_sat <= 1e-12:
        return 0.0
    Y_dry = {sp: max(0.0, y) for sp, y in Y.items() if sp != water}
    s_dry = sum(Y_dry.values())
    if s_dry <= 1e-15:
        return float(X_sat)
    Y_dry = {sp: y / s_dry for sp, y in Y_dry.items()}
    X_dry = mole_fractions(Y_dry)
    W_dry = 0.0
    for sp, x in X_dry.items():
        W_dry += x * mw(sp)
    W_dry = max(W_dry, 1.0)
    W_w = mw(water)
    return float(X_sat * W_w / (X_sat * W_w + (1.0 - X_sat) * W_dry))


@dataclass
class CondenserModel:
    """Perfect H₂O stripper (no saturation residual).

    - Drain CV inventory toward dry: ``η · m_H2O / τ``
    - Strip water that would leave with CD→IM recycle: ``η · ṁ_out · y_H2O``
      so wet gas cannot bypass the knockout into the intake manifold
    - Cap by inventory: ``min(…, m_H2O · max_rate_1_per_s)``
    """

    water_species: str = "H2O"
    time_constant_s: float = 0.5
    efficiency: float = 1.0
    wall_temperature_K: float = 320.0
    max_rate_1_per_s: float = 50.0
    # Cantera H₂O(g) enthalpy at Tw (engine sets this); None → approx fallback
    h_vapor_at_wall_J_per_kg: float | None = None

    def enthalpy_removed_J_per_kg(self, T_gas_K: float) -> float:
        """Enthalpy leaving the gas CV with condensate [J/kg] (vapour reference)."""
        Tw = float(self.wall_temperature_K)
        if self.h_vapor_at_wall_J_per_kg is not None:
            h_tw = float(self.h_vapor_at_wall_J_per_kg)
        else:
            h_tw = approx_h2o_vapor_enthalpy_J_per_kg(Tw)
        return h_tw + _H2O_VAPOR_CP_J_PER_KG_K * (float(T_gas_K) - Tw)

    def condensate_mdot(
        self,
        *,
        mass: float,
        Y: dict[str, float],
        T: float,
        P: float,
        mdot_in: float = 0.0,
        Y_in: dict[str, float] | None = None,
        mdot_out: float = 0.0,
        dt_s: float | None = None,
    ) -> tuple[float, float]:
        """Return (mdot_liquid_kg_s, h_removed_J_per_kg).

        Perfect dryer: drain CV water on timescale ``τ``, and also strip any
        water that would leave with a recycle outflow (``mdot_out · y_H2O``)
        so wet gas cannot bypass the knockout into the intake manifold.

        Rate is hard-capped so one integration step cannot remove more H₂O than
        exists in the CV (``min(m_H2O·max_rate, m_H2O/dt)`` when ``dt_s`` is
        given). That preserves molecule/mass conservation: condensate is only
        water that is actually present.

        ``mdot_in`` / ``Y_in`` / ``P`` kept for call-site compatibility.
        """
        del P, mdot_in, Y_in
        water = self.water_species
        if self.efficiency <= 0.0:
            return 0.0, 0.0

        y_w = max(0.0, float(Y.get(water, 0.0)))
        m_h2o = float(mass) * y_w
        if m_h2o <= 1e-15:
            return 0.0, 0.0

        eta = float(self.efficiency)
        tau = max(float(self.time_constant_s), 1e-4)
        mdot_out = max(float(mdot_out), 0.0)
        # Inventory drain + prevent wet recycle bypass
        mdot = eta * (m_h2o / tau + mdot_out * y_w)
        mdot = min(mdot, m_h2o * float(self.max_rate_1_per_s))
        if dt_s is not None and float(dt_s) > 0.0:
            # Explicit-step ceiling: cannot empty more than the inventory in dt.
            mdot = min(mdot, m_h2o / float(dt_s))

        if mdot <= 1e-12:
            return 0.0, 0.0
        return max(mdot, 0.0), self.enthalpy_removed_J_per_kg(T)


def fold_condensation(
    dm: float,
    dU: float,
    ds: np.ndarray,
    mass: float,
    Y: dict[str, float] | np.ndarray,
    mdot_c: float,
    h_remove: float,
    sp: tuple[str, ...],
    water: str = "H2O",
    *,
    dt_s: float | None = None,
    max_rate_1_per_s: float = 50.0,
) -> tuple[float, float, np.ndarray, float]:
    """Apply pure-H2O condensate drain to CV rates (outflow of condensed water).

    ``ds`` are per-species *mass* rates (all tracked species). ``h_remove`` must
    be the vapour specific enthalpy in the same reference as the CV internal
    energy (typically Cantera H₂O(g) at the bulk gas T).

    ``mdot_c`` is clamped to the H₂O actually present so the drain cannot drive
    water negative and steal mass from other species on the next pack/unpack.

    Returns ``(dm, dU, ds, mdot_applied)``.
    """
    if mdot_c <= 0.0:
        return dm, dU, ds, 0.0

    if isinstance(Y, dict):
        y_w = max(0.0, float(Y.get(water, 0.0)))
    else:
        Y_arr = np.asarray(Y, dtype=float)
        try:
            wi = sp.index(water)
            y_w = max(0.0, float(Y_arr[wi])) if wi < Y_arr.shape[0] else 0.0
        except ValueError:
            y_w = 0.0
    m_h2o = max(0.0, float(mass) * y_w)
    if m_h2o <= 1e-15:
        return dm, dU, ds, 0.0

    mdot_c = min(float(mdot_c), m_h2o * float(max_rate_1_per_s))
    if dt_s is not None and float(dt_s) > 0.0:
        mdot_c = min(mdot_c, m_h2o / float(dt_s))
    if mdot_c <= 1e-12:
        return dm, dU, ds, 0.0

    ds2 = np.asarray(ds, dtype=float).copy()
    water_idx = next((i for i, name in enumerate(sp) if name == water), -1)
    if water_idx >= 0:
        ds2[water_idx] -= mdot_c
    return dm - mdot_c, dU - mdot_c * h_remove, ds2, float(mdot_c)
