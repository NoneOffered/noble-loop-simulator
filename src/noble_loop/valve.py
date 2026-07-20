"""Valve kinematics: overhead-cam lift, curtain area and discharge.

Default lift model is a **cycloidal OHC lobe** (opening flank → optional nose
dwell → closing flank) with valve lash, not a binary open/closed schedule.
``open_deg`` / ``close_deg`` mark the design cam-event window on the *local*
crank-angle cycle (four-stroke: camshaft turns at half crank speed; timings
remain in crank-angle degrees).

Cycloidal rise of height ``h`` over flank angle ``β`` (Norton / standard cam)::

    s(φ) = h [ φ/β − sin(2π φ/β) / (2π) ]    ,  0 ≤ φ ≤ β

Valve lift after lash ``δ``::

    ℓ = max(0, s_cam − δ)

Half-sine and tabulated lifts remain available for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi, sin
from typing import Any, Literal, Sequence

import numpy as np

from noble_loop.config import ValveSideConfig


def wrap_angle(theta_deg: float, period: float = 720.0) -> float:
    th = float(theta_deg) % period
    if th < 0.0:
        th += period
    return th


def is_angle_in_open_interval(
    theta_deg: float,
    open_deg: float,
    close_deg: float,
    *,
    period: float = 720.0,
) -> bool:
    """True if θ is in the half-open design window [open, close).

    Handles events that cross the 720/0 boundary (close < open after wrap).
    Closing angle itself is outside the window.
    """
    th = wrap_angle(theta_deg, period)
    o = wrap_angle(open_deg, period)
    c = wrap_angle(close_deg, period)
    if abs(o - c) < 1e-12:
        return False
    if o < c:
        return (th >= o) and (th < c)
    return (th >= o) or (th < c)


def open_duration_deg(open_deg: float, close_deg: float, *, period: float = 720.0) -> float:
    o = wrap_angle(open_deg, period)
    c = wrap_angle(close_deg, period)
    if o < c:
        return c - o
    return (period - o) + c


def close_from_open_duration(
    open_deg: float,
    duration_deg: float,
    *,
    period: float = 720.0,
) -> float:
    """Close angle = open + duration, wrapped onto ``[0, period)``."""
    dur = float(duration_deg)
    if dur <= 0.0 or dur >= period:
        raise ValueError(f"duration_deg must be in (0, {period}), got {dur}")
    return wrap_angle(float(open_deg) + dur, period)


def open_from_close_duration(
    close_deg: float,
    duration_deg: float,
    *,
    period: float = 720.0,
) -> float:
    """Open angle = close − duration, wrapped onto ``[0, period)``."""
    dur = float(duration_deg)
    if dur <= 0.0 or dur >= period:
        raise ValueError(f"duration_deg must be in (0, {period}), got {dur}")
    return wrap_angle(float(close_deg) - dur, period)


def shift_valve_pair_fixed_duration(
    open_deg: float,
    close_deg: float,
    *,
    new_open_deg: float | None = None,
    new_close_deg: float | None = None,
    duration_deg: float | None = None,
    period: float = 720.0,
) -> tuple[float, float]:
    """Return (open, close) with open duration held fixed.

    Specify exactly one of ``new_open_deg`` / ``new_close_deg``. If neither is
    given, return the current pair (optionally re-wrapped). ``duration_deg``
    defaults to the current open−close span.
    """
    dur = (
        float(duration_deg)
        if duration_deg is not None
        else open_duration_deg(open_deg, close_deg, period=period)
    )
    if new_open_deg is not None and new_close_deg is not None:
        raise ValueError("specify only one of new_open_deg / new_close_deg")
    if new_open_deg is not None:
        o = wrap_angle(float(new_open_deg), period)
        return o, close_from_open_duration(o, dur, period=period)
    if new_close_deg is not None:
        c = wrap_angle(float(new_close_deg), period)
        return open_from_close_duration(c, dur, period=period), c
    return wrap_angle(float(open_deg), period), wrap_angle(float(close_deg), period)


def shift_events_fixed_duration(
    *,
    intake_open_deg: float,
    intake_close_deg: float,
    exhaust_open_deg: float,
    exhaust_close_deg: float,
    new_ivc_deg: float | None = None,
    new_evo_deg: float | None = None,
    new_ivo_deg: float | None = None,
    new_evc_deg: float | None = None,
    intake_duration_deg: float | None = None,
    exhaust_duration_deg: float | None = None,
    period: float = 720.0,
) -> tuple[float, float, float, float]:
    """Return (IVO, IVC, EVO, EVC) with open durations unchanged.

    Free coordinates default to IVC and EVO (legacy seeker / map). You may
    instead pass ``new_ivo_deg`` and/or ``new_evc_deg``; do not mix open and
    close for the same valve in one call. Durations default to the current
    intake/exhaust open periods.
    """
    if new_ivo_deg is not None and new_ivc_deg is not None:
        raise ValueError("intake: specify only one of new_ivo_deg / new_ivc_deg")
    if new_evo_deg is not None and new_evc_deg is not None:
        raise ValueError("exhaust: specify only one of new_evo_deg / new_evc_deg")

    dur_in = (
        float(intake_duration_deg)
        if intake_duration_deg is not None
        else open_duration_deg(intake_open_deg, intake_close_deg, period=period)
    )
    dur_ex = (
        float(exhaust_duration_deg)
        if exhaust_duration_deg is not None
        else open_duration_deg(exhaust_open_deg, exhaust_close_deg, period=period)
    )

    if new_ivo_deg is not None:
        ivo, ivc = shift_valve_pair_fixed_duration(
            intake_open_deg,
            intake_close_deg,
            new_open_deg=new_ivo_deg,
            duration_deg=dur_in,
            period=period,
        )
    elif new_ivc_deg is not None:
        ivo, ivc = shift_valve_pair_fixed_duration(
            intake_open_deg,
            intake_close_deg,
            new_close_deg=new_ivc_deg,
            duration_deg=dur_in,
            period=period,
        )
    else:
        ivo = wrap_angle(float(intake_open_deg), period)
        ivc = wrap_angle(float(intake_close_deg), period)

    if new_evo_deg is not None:
        evo, evc = shift_valve_pair_fixed_duration(
            exhaust_open_deg,
            exhaust_close_deg,
            new_open_deg=new_evo_deg,
            duration_deg=dur_ex,
            period=period,
        )
    elif new_evc_deg is not None:
        evo, evc = shift_valve_pair_fixed_duration(
            exhaust_open_deg,
            exhaust_close_deg,
            new_close_deg=new_evc_deg,
            duration_deg=dur_ex,
            period=period,
        )
    else:
        evo = wrap_angle(float(exhaust_open_deg), period)
        evc = wrap_angle(float(exhaust_close_deg), period)

    return ivo, ivc, evo, evc


def apply_independent_ivc_evo(
    *,
    intake_open_deg: float,
    intake_close_deg: float,
    exhaust_open_deg: float,
    exhaust_close_deg: float,
    new_ivc_deg: float,
    new_evo_deg: float,
    period: float = 720.0,
) -> tuple[float, float, float, float]:
    """Return (IVO, IVC, EVO, EVC) changing only IVC and EVO (duration may change)."""
    return (
        wrap_angle(float(intake_open_deg), period),
        wrap_angle(float(new_ivc_deg), period),
        wrap_angle(float(new_evo_deg), period),
        wrap_angle(float(exhaust_close_deg), period),
    )


def valve_timing_sweep_points(
    values_deg: Sequence[float],
    *,
    axis: Literal["ivo", "ivc", "evo", "evc"],
    intake_open_deg: float,
    intake_close_deg: float,
    exhaust_open_deg: float,
    exhaust_close_deg: float,
    intake_duration_deg: float | None = None,
    exhaust_duration_deg: float | None = None,
    period: float = 720.0,
) -> list[dict[str, Any]]:
    """Build fixed-duration timing rows for a 1-D open/close sweep.

    Each row has IVO/IVC/EVO/EVC plus the swept coordinate. Duration for the
    swept valve is held fixed; the other valve stays at baseline.
    """
    axis_l = str(axis).lower()
    if axis_l not in {"ivo", "ivc", "evo", "evc"}:
        raise ValueError(f"axis must be ivo|ivc|evo|evc, got {axis!r}")
    rows: list[dict[str, Any]] = []
    for raw in values_deg:
        v = float(raw)
        ivo_n = v if axis_l == "ivo" else None
        ivc_n = v if axis_l == "ivc" else None
        evo_n = v if axis_l == "evo" else None
        evc_n = v if axis_l == "evc" else None
        ivo, ivc, evo, evc = shift_events_fixed_duration(
            intake_open_deg=intake_open_deg,
            intake_close_deg=intake_close_deg,
            exhaust_open_deg=exhaust_open_deg,
            exhaust_close_deg=exhaust_close_deg,
            new_ivo_deg=ivo_n,
            new_ivc_deg=ivc_n,
            new_evo_deg=evo_n,
            new_evc_deg=evc_n,
            intake_duration_deg=intake_duration_deg,
            exhaust_duration_deg=exhaust_duration_deg,
            period=period,
        )
        rows.append(
            {
                "axis": axis_l,
                "sweep_deg": v,
                "IVO_deg": ivo,
                "IVC_deg": ivc,
                "EVO_deg": evo,
                "EVC_deg": evc,
                "intake_duration_deg": open_duration_deg(ivo, ivc, period=period),
                "exhaust_duration_deg": open_duration_deg(evo, evc, period=period),
            }
        )
    return rows


def elapsed_since_open_deg(
    theta_deg: float,
    open_deg: float,
    close_deg: float,
    *,
    period: float = 720.0,
) -> float | None:
    """Degrees since opening if inside the design window; otherwise None."""
    if not is_angle_in_open_interval(theta_deg, open_deg, close_deg, period=period):
        return None
    th = wrap_angle(theta_deg, period)
    o = wrap_angle(open_deg, period)
    if th >= o:
        return th - o
    return (period - o) + th


def cycloidal_rise(phi_deg: float, beta_deg: float, height_m: float) -> float:
    """Cycloidal cam rise ``s(φ)`` for 0 ≤ φ ≤ β (zero outside)."""
    if beta_deg <= 0.0 or height_m <= 0.0 or phi_deg <= 0.0:
        return 0.0
    if phi_deg >= beta_deg:
        return float(height_m)
    x = phi_deg / beta_deg
    return float(height_m * (x - sin(2.0 * pi * x) / (2.0 * pi)))


def ohc_cycloidal_cam_lift(
    elapsed_deg: float,
    duration_deg: float,
    max_lift_m: float,
    *,
    open_ramp_fraction: float = 0.42,
    dwell_fraction: float = 0.16,
) -> float:
    """Symmetric-style OHC lobe: cycloidal open → dwell → cycloidal close.

    Fractions of the IVO–IVC (or EVO–EVC) window. Closing flank takes the
    remainder ``1 − open_ramp − dwell``.
    """
    if duration_deg <= 0.0 or max_lift_m <= 0.0:
        return 0.0
    if elapsed_deg <= 0.0 or elapsed_deg >= duration_deg:
        return 0.0

    open_f = min(max(float(open_ramp_fraction), 0.05), 0.9)
    dwell_f = min(max(float(dwell_fraction), 0.0), 0.9)
    if open_f + dwell_f >= 0.98:
        dwell_f = max(0.0, 0.98 - open_f)
    close_f = 1.0 - open_f - dwell_f

    open_beta = open_f * duration_deg
    dwell_len = dwell_f * duration_deg
    close_beta = close_f * duration_deg

    if elapsed_deg <= open_beta:
        return cycloidal_rise(elapsed_deg, open_beta, max_lift_m)
    if elapsed_deg <= open_beta + dwell_len:
        return float(max_lift_m)
    # Closing flank: reverse cycloidal from max → 0
    phi_close = elapsed_deg - open_beta - dwell_len
    if close_beta <= 0.0:
        return 0.0
    # rise from 0 to max over close_beta would be cycloidal_rise(phi);
    # closing is max − rise(phi)
    return float(max_lift_m - cycloidal_rise(phi_close, close_beta, max_lift_m))


@dataclass
class Valve:
    """Single OHC valve: cam lift → curtain / effective flow area."""

    name: str
    open_deg: float
    close_deg: float
    max_lift_m: float
    diameter_m: float
    discharge_coefficient: float = 0.7
    lift_model: Literal["ohc_cycloidal", "half_sine", "table"] = "ohc_cycloidal"
    lift_table: Sequence[Sequence[float]] | None = None
    period_deg: float = 720.0
    lash_m: float = 0.0002
    open_ramp_fraction: float = 0.42
    dwell_fraction: float = 0.16
    # Effective-area LUT (built lazily or via build_area_lut)
    _lut_dtheta: float = 0.25
    _lut_A: np.ndarray | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_config(cls, name: str, cfg: ValveSideConfig, period_deg: float = 720.0) -> Valve:
        v = cls(
            name=name,
            open_deg=cfg.open_deg,
            close_deg=cfg.close_deg,
            max_lift_m=cfg.max_lift_m,
            diameter_m=cfg.diameter_m,
            discharge_coefficient=cfg.discharge_coefficient,
            lift_model=cfg.lift_model,
            lift_table=cfg.lift_table,
            period_deg=period_deg,
            lash_m=cfg.lash_m,
            open_ramp_fraction=cfg.open_ramp_fraction,
            dwell_fraction=cfg.dwell_fraction,
        )
        v.build_area_lut()
        return v

    def cam_lift(self, local_deg: float) -> float:
        """Raw cam lift before lash [m]. Zero outside the design event window."""
        elapsed = elapsed_since_open_deg(
            local_deg, self.open_deg, self.close_deg, period=self.period_deg
        )
        if elapsed is None:
            return 0.0
        duration = open_duration_deg(self.open_deg, self.close_deg, period=self.period_deg)
        if duration <= 0.0:
            return 0.0

        if self.lift_model == "table":
            return self._lift_from_table(local_deg)
        if self.lift_model == "half_sine":
            frac = elapsed / duration
            return float(self.max_lift_m * sin(pi * frac))
        # default: ohc_cycloidal
        return ohc_cycloidal_cam_lift(
            elapsed,
            duration,
            self.max_lift_m,
            open_ramp_fraction=self.open_ramp_fraction,
            dwell_fraction=self.dwell_fraction,
        )

    def lift(self, local_deg: float) -> float:
        """Valve lift after lash [m]."""
        return float(max(0.0, self.cam_lift(local_deg) - self.lash_m))

    def is_open(self, local_deg: float) -> bool:
        """Open when valve lift is positive (lash taken up)."""
        return self.lift(local_deg) > 1e-9

    def _lift_from_table(self, local_deg: float) -> float:
        if not self.lift_table:
            raise ValueError(f"valve {self.name}: lift_model=table but no lift_table provided")
        angles = np.asarray([row[0] for row in self.lift_table], dtype=float)
        lifts = np.asarray([row[1] for row in self.lift_table], dtype=float)
        th = wrap_angle(local_deg, self.period_deg)
        return float(np.interp(th, angles, lifts, left=0.0, right=0.0))

    def curtain_area(self, local_deg: float) -> float:
        """A_curtain = π D_v ℓ [m²]."""
        return float(pi * self.diameter_m * self.lift(local_deg))

    def geometric_area(self, local_deg: float) -> float:
        """min(curtain, port throat area π D_v²/4)."""
        curtain = self.curtain_area(local_deg)
        throat = 0.25 * pi * self.diameter_m**2
        return float(min(curtain, throat))

    def effective_area_analytic(self, local_deg: float) -> float:
        """C_d · A_geom from cam model (used to build LUT)."""
        lift = self.lift(local_deg)
        if lift <= 1e-9:
            return 0.0
        return float(self.discharge_coefficient * self.geometric_area(local_deg))

    def build_area_lut(self, dtheta_deg: float = 0.25) -> None:
        """Precompute effective area on a uniform crank-angle grid."""
        dtheta_deg = float(max(dtheta_deg, 0.05))
        n = int(round(720.0 / dtheta_deg))
        dtheta_deg = 720.0 / n
        A = np.empty(n, dtype=np.float64)
        for i in range(n):
            A[i] = self.effective_area_analytic(i * dtheta_deg)
        self._lut_dtheta = dtheta_deg
        self._lut_A = A

    def effective_area(self, local_deg: float) -> float:
        """C_d · A_geom via LUT (fast path for gas-exchange RHS)."""
        if self._lut_A is None:
            self.build_area_lut()
        from noble_loop.kernels_numba import lut_interp

        return float(lut_interp(float(local_deg), self._lut_dtheta, self._lut_A))


@dataclass
class CylinderValves:
    intake: Valve
    exhaust: Valve

    def events(self) -> dict[str, float]:
        return {
            "EVO": self.exhaust.open_deg,
            "EVC": self.exhaust.close_deg,
            "IVO": self.intake.open_deg,
            "IVC": self.intake.close_deg,
        }

    def build_luts(self, dtheta_deg: float = 0.25) -> None:
        self.intake.build_area_lut(dtheta_deg)
        self.exhaust.build_area_lut(dtheta_deg)
