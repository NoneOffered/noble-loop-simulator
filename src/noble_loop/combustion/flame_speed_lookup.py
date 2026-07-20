"""Offline laminar flame-speed lookup and Wiebe duration correction.

This module does **not** solve flames online. It interpolates a precomputed
H2–O2–AR–H2O laminar flame-speed table and maps that speed onto a gasoline
reference Wiebe combustion duration.

Mixture definition (mole fractions)
-----------------------------------
For dry oxygen mole fraction ``X_O2_dry`` (stoichiometric H2:O2 = 2:1)::

    X_H2_dry = 2 * X_O2_dry
    X_Ar_dry = 1 - X_H2_dry - X_O2_dry

With wet water mole fraction ``w = X_H2O_wet``::

    X_H2  = (1 - w) * X_H2_dry
    X_O2  = (1 - w) * X_O2_dry
    X_Ar  = (1 - w) * X_Ar_dry
    X_H2O = w

Wiebe mixture correction (calibration model)
--------------------------------------------
The reference flame speed is **stoichiometric gasoline–air**, not an H2
mixture. Default ``0.40 m/s`` is a configurable engineering assumption for
ambient conditions; it is not an exact universal gasoline flame speed.

``alpha`` is a **calibration parameter**, not a validated physical constant::

    F_mixture = (S_L_gasoline_ref / S_L_H2_mixture) ** alpha
    Δθ_H2 = Δθ_gasoline_ref * F_mixture * (N / N_gasoline_ref)

Configurable min/max crank-angle duration limits prevent unphysically large
(or tiny) burn durations when the H2 mixture flame speed is very small
(or very large).

Evaluate the lookup and duration once at the start of each combustion event;
hold the resulting Wiebe duration constant during that event.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import numpy as np
import pandas as pd

OutOfBoundsMode = Literal["raise", "clamp"]


# ---------------------------------------------------------------------------
# Mixture helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MixtureComposition:
    """Wet H2/O2/Ar/H2O mole fractions for a stoichiometric dry charge."""

    X_O2_dry: float
    X_H2O_wet: float
    X_H2: float
    X_O2: float
    X_Ar: float
    X_H2O: float

    def as_dict(self) -> dict[str, float]:
        return {
            "H2": self.X_H2,
            "O2": self.X_O2,
            "AR": self.X_Ar,
            "H2O": self.X_H2O,
        }


def dry_mole_fractions(X_O2_dry: float) -> tuple[float, float, float]:
    """Return ``(X_H2_dry, X_O2_dry, X_Ar_dry)`` for stoichiometric H2:O2 = 2:1."""
    x_o2 = float(X_O2_dry)
    if not (0.0 < x_o2 <= 1.0 / 3.0 + 1e-15):
        raise ValueError(
            f"X_O2_dry must be in (0, 1/3], got {X_O2_dry}. "
            "At stoichiometry X_H2_dry = 2*X_O2_dry so X_O2_dry cannot exceed 1/3."
        )
    x_h2 = 2.0 * x_o2
    x_ar = 1.0 - x_h2 - x_o2
    if x_ar < -1e-12:
        raise ValueError(f"Negative dry argon fraction for X_O2_dry={X_O2_dry}")
    x_ar = max(0.0, x_ar)
    return x_h2, x_o2, x_ar


def wet_mole_fractions(X_O2_dry: float, X_H2O_wet: float) -> MixtureComposition:
    """Build wet mole fractions from dry oxygen and wet water fractions."""
    w = float(X_H2O_wet)
    if not (0.0 <= w < 1.0):
        raise ValueError(f"X_H2O_wet must be in [0, 1), got {X_H2O_wet}")

    x_h2_dry, x_o2_dry, x_ar_dry = dry_mole_fractions(X_O2_dry)
    scale = 1.0 - w
    mix = MixtureComposition(
        X_O2_dry=x_o2_dry,
        X_H2O_wet=w,
        X_H2=scale * x_h2_dry,
        X_O2=scale * x_o2_dry,
        X_Ar=scale * x_ar_dry,
        X_H2O=w,
    )
    validate_mole_fractions(mix)
    return mix


def validate_mole_fractions(mix: MixtureComposition, *, atol: float = 1e-12) -> None:
    """Assert non-negative mole fractions that sum to one and H2:O2 = 2:1."""
    vals = (mix.X_H2, mix.X_O2, mix.X_Ar, mix.X_H2O)
    if any(v < -atol for v in vals):
        raise ValueError(f"Negative mole fraction in {mix}")
    total = sum(vals)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Mole fractions sum to {total}, not 1.0: {mix}")
    if mix.X_O2 > atol:
        ratio = mix.X_H2 / mix.X_O2
        if abs(ratio - 2.0) > 1e-9:
            raise ValueError(f"H2:O2 ratio is {ratio}, expected 2.0")
    elif mix.X_H2 > atol:
        raise ValueError("O2 is ~0 but H2 is not")


# ---------------------------------------------------------------------------
# Lookup result / table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlameSpeedLookupResult:
    flame_speed_m_per_s: float | None
    was_clamped: bool
    interpolation_successful: bool
    warning_message: str


@dataclass
class FlameSpeedTable:
    """Rectangular flame-speed table indexed by dry O2 and wet H2O."""

    X_O2_dry: np.ndarray
    X_H2O_wet: np.ndarray
    speed: np.ndarray  # shape (n_water, n_o2); NaN where not converged
    converged: np.ndarray  # bool, same shape
    source_csv: Path | None = None

    @property
    def n_o2(self) -> int:
        return int(self.X_O2_dry.size)

    @property
    def n_water(self) -> int:
        return int(self.X_H2O_wet.size)


def load_flame_speed_table(csv_path: str | Path) -> FlameSpeedTable:
    """Load the long-form generated CSV into a rectangular lookup table."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    required = {
        "X_O2_dry",
        "X_H2O_wet",
        "flame_speed_m_per_s",
        "converged",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns {sorted(missing)}: {path}")

    x_o2 = np.array(sorted(df["X_O2_dry"].unique()), dtype=float)
    x_w = np.array(sorted(df["X_H2O_wet"].unique()), dtype=float)
    speed = np.full((x_w.size, x_o2.size), np.nan, dtype=float)
    converged = np.zeros((x_w.size, x_o2.size), dtype=bool)

    o2_index = {float(v): i for i, v in enumerate(x_o2)}
    w_index = {float(v): i for i, v in enumerate(x_w)}

    for row in df.itertuples(index=False):
        i = w_index[float(row.X_H2O_wet)]
        j = o2_index[float(row.X_O2_dry)]
        ok = bool(row.converged) if not isinstance(row.converged, str) else str(row.converged).strip().lower() in {
            "1",
            "true",
            "yes",
        }
        # pandas may read bools as True/False or 0/1
        if isinstance(row.converged, (int, np.integer)):
            ok = bool(row.converged)
        elif isinstance(row.converged, str):
            ok = row.converged.strip().lower() in {"1", "true", "yes"}
        else:
            ok = bool(row.converged)
        converged[i, j] = ok
        val = float(row.flame_speed_m_per_s)
        if ok and np.isfinite(val):
            speed[i, j] = val
        else:
            # Failed solutions must never be treated as zero flame speed.
            speed[i, j] = np.nan

    return FlameSpeedTable(
        X_O2_dry=x_o2,
        X_H2O_wet=x_w,
        speed=speed,
        converged=converged,
        source_csv=path,
    )


def _bracket_index(grid: np.ndarray, value: float) -> tuple[int, int, float, bool]:
    """Return (i0, i1, t, was_clamped) for linear interpolation on a 1-D grid."""
    g = np.asarray(grid, dtype=float)
    if g.size < 1:
        raise ValueError("Empty interpolation grid")
    if g.size == 1:
        if abs(value - g[0]) > 1e-15:
            return 0, 0, 0.0, True
        return 0, 0, 0.0, False

    if value < g[0] or value > g[-1]:
        if value < g[0]:
            return 0, 0, 0.0, True
        return g.size - 1, g.size - 1, 0.0, True

    i1 = int(np.searchsorted(g, value, side="right"))
    i0 = max(0, i1 - 1)
    i1 = min(g.size - 1, i1)
    if i0 == i1:
        return i0, i1, 0.0, False
    span = g[i1] - g[i0]
    t = 0.0 if abs(span) < 1e-18 else (value - g[i0]) / span
    return i0, i1, float(t), False


def lookup_flame_speed(
    X_O2_dry: float,
    X_H2O_wet: float,
    *,
    table: FlameSpeedTable | None = None,
    csv_path: str | Path | None = None,
    out_of_bounds: OutOfBoundsMode = "clamp",
) -> FlameSpeedLookupResult:
    """Bounded bilinear interpolation of laminar flame speed [m/s].

    Parameters
    ----------
    out_of_bounds:
        ``"raise"`` — raise ``ValueError`` if outside the table domain.
        ``"clamp"`` — clamp to the nearest table edge and set ``was_clamped``.

    Failed surrounding nodes are never replaced by zero; interpolation is
    rejected and ``interpolation_successful`` is False.
    """
    if table is None:
        if csv_path is None:
            raise ValueError("Provide either table= or csv_path=")
        table = load_flame_speed_table(csv_path)

    x = float(X_O2_dry)
    w = float(X_H2O_wet)
    j0, j1, tx, clamp_x = _bracket_index(table.X_O2_dry, x)
    i0, i1, tw, clamp_w = _bracket_index(table.X_H2O_wet, w)
    was_clamped = clamp_x or clamp_w

    if was_clamped and out_of_bounds == "raise":
        raise ValueError(
            f"({X_O2_dry}, {X_H2O_wet}) is outside table domain "
            f"X_O2_dry=[{table.X_O2_dry[0]}, {table.X_O2_dry[-1]}], "
            f"X_H2O_wet=[{table.X_H2O_wet[0]}, {table.X_H2O_wet[-1]}]"
        )

    nodes = {(i0, j0), (i0, j1), (i1, j0), (i1, j1)}
    for ii, jj in nodes:
        if not table.converged[ii, jj] or not np.isfinite(table.speed[ii, jj]):
            return FlameSpeedLookupResult(
                flame_speed_m_per_s=None,
                was_clamped=was_clamped,
                interpolation_successful=False,
                warning_message=(
                    "Interpolation rejected: one or more surrounding table "
                    f"nodes failed to converge (near X_O2_dry={x}, X_H2O_wet={w}). "
                    "Failed flame solutions are not treated as zero speed."
                ),
            )

    s00 = table.speed[i0, j0]
    s01 = table.speed[i0, j1]
    s10 = table.speed[i1, j0]
    s11 = table.speed[i1, j1]
    s0 = (1.0 - tx) * s00 + tx * s01
    s1 = (1.0 - tx) * s10 + tx * s11
    speed = float((1.0 - tw) * s0 + tw * s1)

    warning = ""
    if was_clamped:
        x_used = float(table.X_O2_dry[j0] if tx <= 0.0 else (
            table.X_O2_dry[j1] if tx >= 1.0 else (1.0 - tx) * table.X_O2_dry[j0] + tx * table.X_O2_dry[j1]
        ))
        w_used = float(table.X_H2O_wet[i0] if tw <= 0.0 else (
            table.X_H2O_wet[i1] if tw >= 1.0 else (1.0 - tw) * table.X_H2O_wet[i0] + tw * table.X_H2O_wet[i1]
        ))
        # Boundary box actually used for interpolation after clamp
        x_lo, x_hi = float(table.X_O2_dry[j0]), float(table.X_O2_dry[j1])
        w_lo, w_hi = float(table.X_H2O_wet[i0]), float(table.X_H2O_wet[i1])
        warning = (
            "FLAME-SPEED TABLE CLAMP: requested composition "
            f"(X_O2_dry={X_O2_dry:g}, X_H2O_wet={X_H2O_wet:g}) is outside the table; "
            f"using boundary cell X_O2_dry∈[{x_lo:g},{x_hi:g}], "
            f"X_H2O_wet∈[{w_lo:g},{w_hi:g}] "
            f"(query point after clamp ≈ ({x_used:g}, {w_used:g})); "
            f"returned S_L={speed:g} m/s."
        )

    return FlameSpeedLookupResult(
        flame_speed_m_per_s=speed,
        was_clamped=was_clamped,
        interpolation_successful=True,
        warning_message=warning,
    )


def h2_o2_equivalence_ratio_mole(X: Mapping[str, float]) -> float:
    """Return mole-based φ = (X_H2 / X_O2) / 2 for an H2–O2 charge.

    Stoichiometric H2:O2 = 2:1 ⇒ φ = 1. Returns 0 if O2 is absent.
    """
    x_h2 = float(X.get("H2", 0.0))
    x_o2 = float(X.get("O2", 0.0))
    if x_o2 <= 1e-16:
        return 0.0 if x_h2 <= 1e-16 else float("inf")
    return float((x_h2 / x_o2) / 2.0)


def charge_lookup_axes_from_mole_fractions(
    X: Mapping[str, float],
    *,
    argon_keys: tuple[str, ...] = ("AR", "Ar"),
    stoich_phi_tol: float = 0.05,
) -> tuple[float, float, str]:
    """Map wet charge onto table axes ``(X_O2_dry, X_H2O_wet)`` at **φ = 1**.

    The offline flame-speed table is built for stoichiometric H2:O2 = 2:1 only.
    Dry oxygen is therefore taken from the argon diluent balance at stoichiometry,
    not from a free (possibly off-stoich) O2 fraction::

        w = X_H2O
        X_Ar_dry = X_Ar / (X_H2 + X_O2 + X_Ar)
        X_O2_dry = (1 - X_Ar_dry) / 3     # forces H2:O2 = 2:1 on the dry axes

    Excess H2 or O2 does not shift the table axes. If the charge mole ratio is
    off stoichiometry by more than ``stoich_phi_tol``, a warning string is
    returned (third element); otherwise the warning is empty.

    Raises ``ValueError`` if water is ≥ 1 or the dry H2/O2/Ar sum is ~0.
    """
    x = {str(k): float(v) for k, v in X.items() if float(v) > 0.0}
    x_h2o = float(x.get("H2O", 0.0))
    x_h2 = float(x.get("H2", 0.0))
    x_o2 = float(x.get("O2", 0.0))
    x_ar = 0.0
    for key in argon_keys:
        x_ar += float(x.get(key, 0.0))

    dry = x_h2 + x_o2 + x_ar
    if x_h2o >= 1.0 - 1e-12:
        raise ValueError(f"X_H2O={x_h2o} leaves no dry charge for flame-speed lookup")
    if dry <= 1e-12:
        raise ValueError(
            "Dry H2+O2+Ar mole fraction sum is ~0; cannot form X_O2_dry for lookup"
        )

    x_ar_dry = x_ar / dry
    # Stoichiometric dry oxygen: X_H2_dry = 2*X_O2_dry, X_Ar_dry = 1 - 3*X_O2_dry
    x_o2_dry = (1.0 - x_ar_dry) / 3.0
    if x_o2_dry <= 0.0 or x_o2_dry > 1.0 / 3.0 + 1e-12:
        raise ValueError(
            f"Stoich dry oxygen fraction {x_o2_dry} is outside (0, 1/3]; "
            f"check argon dilution (X_Ar_dry={x_ar_dry}). "
            "Pure-Ar / no H2–O2 charge cannot be mapped onto the flame-speed table."
        )

    warning = ""
    phi = h2_o2_equivalence_ratio_mole({"H2": x_h2, "O2": x_o2})
    if np.isfinite(phi) and abs(phi - 1.0) > stoich_phi_tol:
        warning = (
            f"Charge H2/O2 mole ratio implies phi={phi:.3f} (expected 1.0). "
            "Flame-speed lookup still uses stoichiometric dry axes from argon "
            "dilution (table is phi=1 only)."
        )
    return float(x_o2_dry), float(x_h2o), warning


# ---------------------------------------------------------------------------
# Gasoline reference + hydrogen Wiebe duration correction
# ---------------------------------------------------------------------------


# alpha is a calibration knob only — not a validated physical constant.
from noble_loop.combustion.hydrogen_defaults import (
    FLAME_SPEED_DURATION_EXPONENT as DEFAULT_ALPHA,
    GASOLINE_REFERENCE_LAMINAR_FLAME_SPEED_M_PER_S as DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S,
    GASOLINE_REFERENCE_SPEED_RPM,
    MAXIMUM_DURATION_DEG_CA as DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    MINIMUM_DURATION_DEG_CA as DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    REFERENCE_DURATION_DEG_CA,
)


@dataclass(frozen=True)
class GasolineReferenceConditions:
    """Reference conditions belonging to the stoichiometric gasoline–air model.

    ``reference_laminar_flame_speed_m_per_s`` is a configurable engineering
    assumption (default 0.40 m/s), not a claim of a unique gasoline flame speed.
    """

    reference_fuel: str = "gasoline-air"
    reference_equivalence_ratio: float = 1.0
    reference_temperature_K: float = 298.15
    reference_pressure_Pa: float = 101325.0
    reference_laminar_flame_speed_m_per_s: float = DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
    gasoline_reference_combustion_duration_degCA: float = REFERENCE_DURATION_DEG_CA
    gasoline_reference_speed_rpm: float = GASOLINE_REFERENCE_SPEED_RPM


@dataclass(frozen=True)
class WiebeDurationCorrectionResult:
    """Once-per-combustion-event duration correction (gasoline → hydrogen).

    Quantities are kept distinct:
    1. gasoline reference laminar flame speed
    2. H2/O2/Ar/H2O lookup-table flame speed
    3. gasoline reference Wiebe combustion duration
    4. corrected hydrogen-mixture Wiebe combustion duration
    """

    # Distinct flame speeds
    gasoline_reference_laminar_flame_speed_m_per_s: float
    hydrogen_mixture_flame_speed_m_per_s: float | None
    # Distinct durations [deg CA]
    gasoline_reference_combustion_duration_degCA: float
    hydrogen_combustion_duration_degCA: float
    # Correction diagnostics
    F_mixture: float
    alpha: float
    engine_speed_rpm: float
    gasoline_reference_speed_rpm: float
    engine_speed_scale: float
    duration_limited: bool
    lookup: FlameSpeedLookupResult | None
    warning_message: str

    # Backwards-compatible aliases used by earlier Phase-A helpers/tests
    @property
    def combustion_duration(self) -> float:
        return self.hydrogen_combustion_duration_degCA

    @property
    def S_L_current(self) -> float | None:
        return self.hydrogen_mixture_flame_speed_m_per_s

    @property
    def S_L_reference(self) -> float:
        return self.gasoline_reference_laminar_flame_speed_m_per_s


def mixture_correction_factor(
    gasoline_reference_flame_speed: float,
    hydrogen_mixture_flame_speed: float,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Return ``F_mixture = (S_L_gasoline / S_L_H2) ** alpha``.

    The numerator is the gasoline–air reference flame speed. The denominator is
    the current H2/O2/Ar/H2O lookup-table flame speed. Do **not** use an H2
    mixture as the reference.

    ``alpha`` is a calibration parameter linking planar laminar flame speed to
    turbulent engine combustion duration. It is **not** a validated physical
    constant.
    """
    if gasoline_reference_flame_speed <= 0.0 or hydrogen_mixture_flame_speed <= 0.0:
        raise ValueError(
            "Flame speeds must be positive "
            f"(got gasoline_ref={gasoline_reference_flame_speed}, "
            f"H2_mixture={hydrogen_mixture_flame_speed})"
        )
    if alpha < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    return float((gasoline_reference_flame_speed / hydrogen_mixture_flame_speed) ** alpha)


def apply_duration_limits(
    duration_degCA: float,
    *,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
) -> tuple[float, bool, str]:
    """Clamp combustion duration to [min, max]; return (value, limited, warning)."""
    if min_duration_degCA <= 0.0 or max_duration_degCA <= 0.0:
        raise ValueError("duration limits must be positive")
    if min_duration_degCA > max_duration_degCA:
        raise ValueError(
            f"min_duration_degCA ({min_duration_degCA}) > "
            f"max_duration_degCA ({max_duration_degCA})"
        )
    if duration_degCA < min_duration_degCA:
        return (
            float(min_duration_degCA),
            True,
            (
                f"Hydrogen combustion duration {duration_degCA:.4g} degCA "
                f"below minimum {min_duration_degCA:g} degCA; clamped."
            ),
        )
    if duration_degCA > max_duration_degCA:
        return (
            float(max_duration_degCA),
            True,
            (
                f"Hydrogen combustion duration {duration_degCA:.4g} degCA "
                f"above maximum {max_duration_degCA:g} degCA; clamped."
            ),
        )
    return float(duration_degCA), False, ""


def corrected_combustion_duration(
    *,
    gasoline_reference_combustion_duration_degCA: float,
    gasoline_reference_flame_speed_m_per_s: float,
    hydrogen_mixture_flame_speed_m_per_s: float,
    alpha: float = DEFAULT_ALPHA,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    # Deprecated / ignored (N/N_ref scaling removed)
    engine_speed_rpm: float | None = None,
    gasoline_reference_speed_rpm: float | None = None,
) -> tuple[float, float, bool, str]:
    """Map gasoline reference duration onto a hydrogen-mixture duration.

    ::

        Δθ_H2 = Δθ_gasoline * F_mixture

    Returns
    -------
    hydrogen_duration_degCA, F_mixture, duration_limited, warning_message
    """
    del engine_speed_rpm, gasoline_reference_speed_rpm
    if gasoline_reference_combustion_duration_degCA <= 0.0:
        raise ValueError("gasoline_reference_combustion_duration_degCA must be positive")

    f_mix = mixture_correction_factor(
        gasoline_reference_flame_speed_m_per_s,
        hydrogen_mixture_flame_speed_m_per_s,
        alpha=alpha,
    )
    raw = gasoline_reference_combustion_duration_degCA * f_mix
    limited, was_limited, warn = apply_duration_limits(
        raw,
        min_duration_degCA=min_duration_degCA,
        max_duration_degCA=max_duration_degCA,
    )
    return limited, f_mix, was_limited, warn


def hydrogen_combustion_duration_from_flame_speed(
    hydrogen_mixture_flame_speed_m_per_s: float,
    *,
    gasoline: GasolineReferenceConditions | None = None,
    engine_speed_rpm: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
) -> WiebeDurationCorrectionResult:
    """Correct gasoline Wiebe duration using a known H2-mixture flame speed.

    Does not touch the H2 lookup table; use when ``S_L`` is already available.
    Engine-speed scaling is not applied.
    """
    gas = gasoline or GasolineReferenceConditions()
    n_eng = float(
        engine_speed_rpm if engine_speed_rpm is not None else gas.gasoline_reference_speed_rpm
    )
    duration, f_mix, limited, warn = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=gas.gasoline_reference_combustion_duration_degCA,
        gasoline_reference_flame_speed_m_per_s=gas.reference_laminar_flame_speed_m_per_s,
        hydrogen_mixture_flame_speed_m_per_s=hydrogen_mixture_flame_speed_m_per_s,
        alpha=alpha,
        min_duration_degCA=min_duration_degCA,
        max_duration_degCA=max_duration_degCA,
    )
    return WiebeDurationCorrectionResult(
        gasoline_reference_laminar_flame_speed_m_per_s=gas.reference_laminar_flame_speed_m_per_s,
        hydrogen_mixture_flame_speed_m_per_s=float(hydrogen_mixture_flame_speed_m_per_s),
        gasoline_reference_combustion_duration_degCA=gas.gasoline_reference_combustion_duration_degCA,
        hydrogen_combustion_duration_degCA=duration,
        F_mixture=f_mix,
        alpha=alpha,
        engine_speed_rpm=n_eng,
        gasoline_reference_speed_rpm=gas.gasoline_reference_speed_rpm,
        engine_speed_scale=1.0,
        duration_limited=limited,
        lookup=None,
        warning_message=warn,
    )


def combustion_duration_from_lookup(
    X_O2_dry: float,
    X_H2O_wet: float,
    *,
    gasoline: GasolineReferenceConditions | None = None,
    gasoline_reference_combustion_duration_degCA: float | None = None,
    engine_speed_rpm: float | None = None,
    gasoline_reference_speed_rpm: float | None = None,
    gasoline_reference_flame_speed_m_per_s: float | None = None,
    table: FlameSpeedTable | None = None,
    csv_path: str | Path | None = None,
    alpha: float = DEFAULT_ALPHA,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    out_of_bounds: OutOfBoundsMode = "clamp",
) -> WiebeDurationCorrectionResult:
    """Lookup H2-mixture ``S_L`` once; correct gasoline reference Wiebe duration.

    The reference flame speed is **gasoline–air** (configurable engineering
    assumption), never an H2/O2/Ar/H2O table point.

    Intended to be called **once at the start of each combustion event**.
    Do not call from every crank-angle timestep.
    """
    gas = gasoline or GasolineReferenceConditions()
    sl_gas = float(
        gasoline_reference_flame_speed_m_per_s
        if gasoline_reference_flame_speed_m_per_s is not None
        else gas.reference_laminar_flame_speed_m_per_s
    )
    dur_gas = float(
        gasoline_reference_combustion_duration_degCA
        if gasoline_reference_combustion_duration_degCA is not None
        else gas.gasoline_reference_combustion_duration_degCA
    )
    n_ref = float(
        gasoline_reference_speed_rpm
        if gasoline_reference_speed_rpm is not None
        else gas.gasoline_reference_speed_rpm
    )
    n_eng = float(engine_speed_rpm if engine_speed_rpm is not None else n_ref)

    current = lookup_flame_speed(
        X_O2_dry,
        X_H2O_wet,
        table=table,
        csv_path=csv_path,
        out_of_bounds=out_of_bounds,
    )
    warnings: list[str] = []
    if current.warning_message:
        warnings.append(current.warning_message)

    if not current.interpolation_successful or current.flame_speed_m_per_s is None:
        return WiebeDurationCorrectionResult(
            gasoline_reference_laminar_flame_speed_m_per_s=sl_gas,
            hydrogen_mixture_flame_speed_m_per_s=None,
            gasoline_reference_combustion_duration_degCA=dur_gas,
            hydrogen_combustion_duration_degCA=float("nan"),
            F_mixture=float("nan"),
            alpha=alpha,
            engine_speed_rpm=n_eng,
            gasoline_reference_speed_rpm=n_ref,
            engine_speed_scale=1.0,
            duration_limited=False,
            lookup=current,
            warning_message="; ".join(warnings)
            or "H2 flame-speed lookup failed; duration not corrected.",
        )

    sl_h2 = float(current.flame_speed_m_per_s)
    duration, f_mix, limited, lim_warn = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=dur_gas,
        gasoline_reference_flame_speed_m_per_s=sl_gas,
        hydrogen_mixture_flame_speed_m_per_s=sl_h2,
        alpha=alpha,
        min_duration_degCA=min_duration_degCA,
        max_duration_degCA=max_duration_degCA,
    )
    if lim_warn:
        warnings.append(lim_warn)

    return WiebeDurationCorrectionResult(
        gasoline_reference_laminar_flame_speed_m_per_s=sl_gas,
        hydrogen_mixture_flame_speed_m_per_s=sl_h2,
        gasoline_reference_combustion_duration_degCA=dur_gas,
        hydrogen_combustion_duration_degCA=duration,
        F_mixture=f_mix,
        alpha=alpha,
        engine_speed_rpm=n_eng,
        gasoline_reference_speed_rpm=n_ref,
        engine_speed_scale=1.0,
        duration_limited=limited,
        lookup=current,
        warning_message="; ".join(warnings),
    )


class OncePerEventFlameSpeedDuration:
    """Helper that caches the corrected duration for one combustion event.

    Call :meth:`begin_event` once when combustion starts; subsequent
    :meth:`duration` calls reuse the cached value (no further table lookups).
    """

    def __init__(self) -> None:
        self._duration: float | None = None
        self._result: WiebeDurationCorrectionResult | None = None
        self._lookup_count: int = 0

    @property
    def lookup_count(self) -> int:
        return self._lookup_count

    @property
    def last_result(self) -> WiebeDurationCorrectionResult | None:
        return self._result

    def begin_event(self, **kwargs) -> WiebeDurationCorrectionResult:
        """Perform the H2 flame-speed lookup once and cache the duration."""
        result = combustion_duration_from_lookup(**kwargs)
        self._lookup_count += 1
        self._result = result
        self._duration = result.hydrogen_combustion_duration_degCA
        return result

    def duration(self) -> float:
        """Return the cached hydrogen combustion duration (no lookup)."""
        if self._duration is None:
            raise RuntimeError("begin_event() must be called before duration()")
        return float(self._duration)

    def clear(self) -> None:
        self._duration = None
        self._result = None
