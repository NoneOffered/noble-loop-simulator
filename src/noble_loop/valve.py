"""Valve timing, lift and geometric area (Gate 1).

Compressible nozzle flow is Gate 2 and is intentionally not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from noble_loop.config import ValveSideConfig


def wrap_angle(theta_deg: float, period: float = 720.0) -> float:
    return float(np.mod(theta_deg, period))


def is_angle_in_open_interval(
    theta_deg: float,
    open_deg: float,
    close_deg: float,
    *,
    period: float = 720.0,
) -> bool:
    """Return True if θ is in the half-open open interval [open, close).

    Handles events that cross the 720/0 boundary (close < open after wrap).
    Closing angle itself is treated as closed (zero lift).
    """
    th = wrap_angle(theta_deg, period)
    o = wrap_angle(open_deg, period)
    c = wrap_angle(close_deg, period)
    if np.isclose(o, c):
        return False
    if o < c:
        return (th >= o) and (th < c)
    # wrap-around: open on [o, period) U [0, c)
    return (th >= o) or (th < c)


def open_duration_deg(open_deg: float, close_deg: float, *, period: float = 720.0) -> float:
    o = wrap_angle(open_deg, period)
    c = wrap_angle(close_deg, period)
    if o < c:
        return c - o
    return (period - o) + c


def elapsed_since_open_deg(
    theta_deg: float,
    open_deg: float,
    close_deg: float,
    *,
    period: float = 720.0,
) -> float | None:
    """Degrees since opening if the valve is open; otherwise None."""
    if not is_angle_in_open_interval(theta_deg, open_deg, close_deg, period=period):
        return None
    th = wrap_angle(theta_deg, period)
    o = wrap_angle(open_deg, period)
    if th >= o:
        return th - o
    return (period - o) + th


@dataclass
class Valve:
    """Single valve kinematic / geometric model (no mass flow in Gate 1)."""

    name: str
    open_deg: float
    close_deg: float
    max_lift_m: float
    diameter_m: float
    discharge_coefficient: float = 0.7
    lift_model: Literal["half_sine", "table"] = "half_sine"
    lift_table: Sequence[Sequence[float]] | None = None
    period_deg: float = 720.0

    @classmethod
    def from_config(cls, name: str, cfg: ValveSideConfig, period_deg: float = 720.0) -> Valve:
        return cls(
            name=name,
            open_deg=cfg.open_deg,
            close_deg=cfg.close_deg,
            max_lift_m=cfg.max_lift_m,
            diameter_m=cfg.diameter_m,
            discharge_coefficient=cfg.discharge_coefficient,
            lift_model=cfg.lift_model,
            lift_table=cfg.lift_table,
            period_deg=period_deg,
        )

    def is_open(self, local_deg: float) -> bool:
        return is_angle_in_open_interval(
            local_deg, self.open_deg, self.close_deg, period=self.period_deg
        )

    def lift(self, local_deg: float) -> float:
        """Valve lift [m]. Zero when closed."""
        if not self.is_open(local_deg):
            return 0.0
        if self.lift_model == "table":
            return self._lift_from_table(local_deg)
        elapsed = elapsed_since_open_deg(
            local_deg, self.open_deg, self.close_deg, period=self.period_deg
        )
        duration = open_duration_deg(self.open_deg, self.close_deg, period=self.period_deg)
        if elapsed is None or duration <= 0.0:
            return 0.0
        frac = elapsed / duration
        return float(self.max_lift_m * np.sin(np.pi * frac))

    def _lift_from_table(self, local_deg: float) -> float:
        if not self.lift_table:
            raise ValueError(f"valve {self.name}: lift_model=table but no lift_table provided")
        angles = np.asarray([row[0] for row in self.lift_table], dtype=float)
        lifts = np.asarray([row[1] for row in self.lift_table], dtype=float)
        th = wrap_angle(local_deg, self.period_deg)
        return float(np.interp(th, angles, lifts, left=0.0, right=0.0))

    def curtain_area(self, local_deg: float) -> float:
        """A_curtain = π D_v ℓ [m²]."""
        return float(np.pi * self.diameter_m * self.lift(local_deg))

    def geometric_area(self, local_deg: float) -> float:
        """min(curtain, port throat area π D_v²/4)."""
        curtain = self.curtain_area(local_deg)
        throat = 0.25 * np.pi * self.diameter_m**2
        return float(min(curtain, throat))

    def effective_area(self, local_deg: float) -> float:
        """C_d · A_geom. Zero when closed."""
        if not self.is_open(local_deg):
            return 0.0
        return float(self.discharge_coefficient * self.geometric_area(local_deg))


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
