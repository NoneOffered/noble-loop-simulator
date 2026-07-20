"""Empirical mechanical friction (FMEP) for brake-power estimates.

These are correlation-based models (mean piston speed, optional IMEP load
sensitivity), not first-principles ring/skirt lubrication physics.

Chen–Flynn (1965): FMEP_bar = c0 + c1·U_p + c2·U_p² with U_p = 2LN/60 [m/s].
Default c0/c1/c2 are the usual SI adaptation of the classic quadratic fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from noble_loop.config import FrictionConfig


def mean_piston_speed_m_s(stroke_m: float, speed_rpm: float) -> float:
    """Mean piston speed U_p = 2 L N / 60 [m/s] (four-stroke)."""
    return 2.0 * float(stroke_m) * float(speed_rpm) / 60.0


def fmep_bar(
    cfg: FrictionConfig,
    *,
    stroke_m: float,
    speed_rpm: float,
    imep_bar: float = 0.0,
) -> float:
    """Return FMEP [bar] from the configured empirical model."""
    up = max(mean_piston_speed_m_s(stroke_m, speed_rpm), 0.0)
    model = cfg.model

    if model == "chen_flynn":
        fmep = (
            float(cfg.c0_bar)
            + float(cfg.c1_bar_per_m_s) * up
            + float(cfg.c2_bar_per_m_s2) * up * up
        )
    elif model == "heywood_power_law":
        ratio = up / max(float(cfg.up_ref_m_s), 1e-9)
        fmep = float(cfg.a_bar) + float(cfg.b_bar) * ratio ** float(cfg.exponent)
    elif model == "linear_up":
        fmep = float(cfg.c0_bar) + float(cfg.c1_bar_per_m_s) * up
    elif model == "fixed_fraction":
        fmep = float(cfg.imep_fraction) * max(float(imep_bar), 0.0)
    else:
        raise ValueError(f"unknown friction model: {model}")

    if float(cfg.k_imep) != 0.0:
        load_excess = max(float(imep_bar) - float(cfg.imep_ref_bar), 0.0)
        fmep += float(cfg.k_imep) * load_excess

    return max(fmep, 0.0)


@dataclass(frozen=True)
class FrictionEstimate:
    mean_piston_speed_m_s: float
    fmep_bar: float
    fmep_Pa: float
    friction_work_J_per_cyl: float
    friction_power_W: float


def friction_estimate(
    cfg: FrictionConfig,
    *,
    stroke_m: float,
    speed_rpm: float,
    displacement_m3_per_cyl: float,
    cycle_rate_Hz: float,
    imep_bar: float = 0.0,
) -> FrictionEstimate:
    """FMEP and friction power from stroke, speed, and per-cylinder displacement."""
    up = mean_piston_speed_m_s(stroke_m, speed_rpm)
    fmep_b = fmep_bar(cfg, stroke_m=stroke_m, speed_rpm=speed_rpm, imep_bar=imep_bar)
    fmep_pa = fmep_b * 1.0e5
    v_d = float(displacement_m3_per_cyl)
    w_fric = fmep_pa * v_d
    return FrictionEstimate(
        mean_piston_speed_m_s=up,
        fmep_bar=fmep_b,
        fmep_Pa=fmep_pa,
        friction_work_J_per_cyl=w_fric,
        friction_power_W=w_fric * float(cycle_rate_Hz),
    )
