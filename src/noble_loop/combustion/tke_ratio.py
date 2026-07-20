"""Relative unburned-charge TKE model around firing TDC.

This is an **engineering assumption** for relative turbulence intensity near
firing TDC. Peak location and growth/decay scales require calibration on the
actual engine; they are not validated physical constants.

    if θ < θ_peak:
        k_ratio = exp((θ − θ_peak) / τ_pre)
    else:
        k_ratio = exp(−(θ − θ_peak) / τ_post)

``k_ratio`` is normalised so that ``k_ratio(θ_peak) = 1``. Absolute TKE is not
predicted — only relative intensity for duration scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp


# Initial engineering assumptions — calibrate for the target engine.
from noble_loop.combustion.hydrogen_defaults import (
    MINIMUM_TKE_RATIO as DEFAULT_MINIMUM_TKE_RATIO,
    POST_TDC_DECAY_SCALE_DEG as DEFAULT_POST_TDC_DECAY_SCALE_DEG,
    PRE_TDC_RISE_SCALE_DEG as DEFAULT_PRE_TDC_GROWTH_SCALE_DEG,
    THETA_TKE_PEAK_DEG_ATDC as DEFAULT_THETA_TKE_PEAK_DEG_ATDC,
)


@dataclass(frozen=True)
class TKERatioParams:
    """Configurable relative-TKE shape around firing TDC."""

    theta_tke_peak_deg_aTDC: float = DEFAULT_THETA_TKE_PEAK_DEG_ATDC
    pre_tdc_growth_scale_deg: float = DEFAULT_PRE_TDC_GROWTH_SCALE_DEG
    post_tdc_decay_scale_deg: float = DEFAULT_POST_TDC_DECAY_SCALE_DEG
    minimum_tke_ratio: float = DEFAULT_MINIMUM_TKE_RATIO


def calculate_tke_ratio(
    theta_deg_aTDC: float,
    *,
    params: TKERatioParams | None = None,
    theta_tke_peak_deg_aTDC: float | None = None,
    pre_tdc_growth_scale_deg: float | None = None,
    post_tdc_decay_scale_deg: float | None = None,
    minimum_tke_ratio: float | None = None,
) -> tuple[float, bool]:
    """Return ``(k_ratio, was_tke_limited)`` at crank angle θ [deg aTDC].

    Values below ``minimum_tke_ratio`` are clamped and flagged.
    """
    p = params or TKERatioParams()
    peak = (
        float(theta_tke_peak_deg_aTDC)
        if theta_tke_peak_deg_aTDC is not None
        else p.theta_tke_peak_deg_aTDC
    )
    tau_pre = (
        float(pre_tdc_growth_scale_deg)
        if pre_tdc_growth_scale_deg is not None
        else p.pre_tdc_growth_scale_deg
    )
    tau_post = (
        float(post_tdc_decay_scale_deg)
        if post_tdc_decay_scale_deg is not None
        else p.post_tdc_decay_scale_deg
    )
    k_min = (
        float(minimum_tke_ratio)
        if minimum_tke_ratio is not None
        else p.minimum_tke_ratio
    )
    if tau_pre <= 0.0 or tau_post <= 0.0:
        raise ValueError("TKE growth/decay scales must be positive")
    if k_min <= 0.0:
        raise ValueError("minimum_tke_ratio must be positive")

    th = float(theta_deg_aTDC)
    if th < peak:
        k = exp((th - peak) / tau_pre)
    else:
        k = exp(-(th - peak) / tau_post)

    if k < k_min:
        return k_min, True
    return float(k), False
