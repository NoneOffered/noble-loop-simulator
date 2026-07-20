"""Hydrogen Wiebe duration scaling (flame-speed + relative turbulence).

Separates composition-based ambient flame-speed scaling from a relative-TKE
turbulence correction. The ambient hydrogen flame speed from the lookup table
is a **composition scaling property** at the table conditions (298.15 K,
101325 Pa, φ = 1) — not the actual in-cylinder flame speed.

Gasoline reference (preserved calibration)
-----------------------------------------
    a = 5, m = 2, SOC = −10° aTDC, duration = 40° CA
    S_L,gasoline = 0.40 m/s

Flame-speed factor
------------------
    F_SL = (S_L,gasoline / S_L,H2_ambient) ** α
    duration_base = Δθ_ref · F_SL

Turbulence (intensity ∝ √TKE)
-----------------------------
    turbulence_factor = √(k_ref / k_H2)
where ``k_ref`` is evaluated at the gasoline **reference-effective** angle
(SOC_ref + early_burn_fraction · Δθ_ref), not at peak TKE.

Because the hydrogen effective angle depends on duration, solve with
relaxed fixed-point iteration (once per combustion event).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path

from noble_loop.combustion.flame_speed_lookup import (
    DEFAULT_ALPHA,
    DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S,
    DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    FlameSpeedTable,
    OutOfBoundsMode,
    apply_duration_limits,
    lookup_flame_speed,
)
from noble_loop.combustion.hydrogen_defaults import (
    EARLY_BURN_FRACTION as DEFAULT_EARLY_BURN_FRACTION,
    REFERENCE_DURATION_DEG_CA as DEFAULT_REFERENCE_DURATION_DEG,
    REFERENCE_SOC_DEG_ATDC as DEFAULT_REFERENCE_SOC_DEG_ATDC,
    TURBULENCE_CONVERGENCE_TOL_DEG_CA as DEFAULT_CONVERGENCE_TOLERANCE_DEG,
    TURBULENCE_MAX_ITERATIONS as DEFAULT_MAX_ITERATIONS,
    TURBULENCE_RELAXATION_FACTOR as DEFAULT_RELAXATION_FACTOR,
)
from noble_loop.combustion.tke_ratio import (
    TKERatioParams,
    calculate_tke_ratio,
)


@dataclass(frozen=True)
class HydrogenDurationDiagnostics:
    """Diagnostic bundle for one combustion-event duration solve."""

    # Flame-speed path
    hydrogen_lookup_flame_speed_m_per_s: float | None
    flame_speed_factor: float
    duration_without_turbulence_degCA: float
    # Timing / TKE
    SOC_deg_aTDC: float
    effective_angle_deg_aTDC: float
    reference_effective_angle_deg_aTDC: float
    reference_effective_tke: float
    new_effective_tke: float
    turbulence_duration_factor: float
    # Duration after iteration / limits
    unrestricted_final_duration_degCA: float
    limited_final_duration_degCA: float
    iteration_count: int
    convergence_status: bool
    flame_speed_clamped: bool
    TKE_limited: bool
    duration_limited: bool
    gasoline_fallback_used: bool = False
    warning_messages: list[str] = field(default_factory=list)
    # Distinct gasoline reference quantities
    gasoline_reference_laminar_flame_speed_m_per_s: float = (
        DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
    )
    gasoline_reference_duration_degCA: float = DEFAULT_REFERENCE_DURATION_DEG
    gasoline_reference_SOC_deg_aTDC: float = DEFAULT_REFERENCE_SOC_DEG_ATDC
    flame_speed_duration_exponent: float = DEFAULT_ALPHA

    # --- Backwards-compatible aliases ---
    @property
    def SL_hydrogen_ambient_m_per_s(self) -> float | None:
        return self.hydrogen_lookup_flame_speed_m_per_s

    @property
    def hydrogen_effective_angle_deg_aTDC(self) -> float:
        return self.effective_angle_deg_aTDC

    @property
    def reference_k_ratio(self) -> float:
        return self.reference_effective_tke

    @property
    def hydrogen_k_ratio(self) -> float:
        return self.new_effective_tke

    @property
    def final_duration_degCA(self) -> float:
        return self.limited_final_duration_degCA

    @property
    def converged(self) -> bool:
        return self.convergence_status

    @property
    def was_flame_speed_clamped(self) -> bool:
        return self.flame_speed_clamped

    @property
    def was_tke_limited(self) -> bool:
        return self.TKE_limited

    @property
    def was_duration_limited(self) -> bool:
        return self.duration_limited

    @property
    def hydrogen_SOC_deg_aTDC(self) -> float:
        return self.SOC_deg_aTDC


def reference_effective_angle_deg_aTDC(
    *,
    reference_SOC_deg_aTDC: float = DEFAULT_REFERENCE_SOC_DEG_ATDC,
    reference_duration_degCA: float = DEFAULT_REFERENCE_DURATION_DEG,
    early_burn_fraction: float = DEFAULT_EARLY_BURN_FRACTION,
) -> float:
    """Gasoline early-burn representative angle (default: −10 + 0.25·40 = 0)."""
    return float(
        reference_SOC_deg_aTDC + early_burn_fraction * reference_duration_degCA
    )


def scale_hydrogen_duration(
    *,
    SL_hydrogen_ambient_m_per_s: float,
    hydrogen_SOC_deg_aTDC: float,
    reference_gasoline_laminar_flame_speed_m_per_s: float = (
        DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
    ),
    reference_duration_degCA: float = DEFAULT_REFERENCE_DURATION_DEG,
    reference_SOC_deg_aTDC: float = DEFAULT_REFERENCE_SOC_DEG_ATDC,
    flame_speed_duration_exponent: float = DEFAULT_ALPHA,
    early_burn_fraction: float = DEFAULT_EARLY_BURN_FRACTION,
    tke: TKERatioParams | None = None,
    relaxation_factor: float = DEFAULT_RELAXATION_FACTOR,
    maximum_iterations: int = DEFAULT_MAX_ITERATIONS,
    convergence_tolerance_degCA: float = DEFAULT_CONVERGENCE_TOLERANCE_DEG,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    was_flame_speed_clamped: bool = False,
    flame_speed_warning: str = "",
    gasoline_fallback_used: bool = False,
    # Deprecated / ignored (kept so old call sites do not break)
    engine_speed_rpm: float | None = None,
    reference_engine_speed_rpm: float | None = None,
) -> HydrogenDurationDiagnostics:
    """Solve hydrogen Wiebe duration with flame-speed and turbulence factors.

    Turbulence is applied **once** via the fixed-point loop (not again later).
    Engine-speed scaling (N/N_ref) is not used.
    """
    del engine_speed_rpm, reference_engine_speed_rpm
    warnings: list[str] = []
    if flame_speed_warning:
        warnings.append(flame_speed_warning)
    if gasoline_fallback_used:
        warnings.append(
            "GASOLINE FALLBACK ACTIVATED: hydrogen duration lookup/solve failed; "
            "using fixed gasoline reference Wiebe duration. This is not a silent "
            "substitution — inspect composition / table coverage."
        )

    if SL_hydrogen_ambient_m_per_s is None or SL_hydrogen_ambient_m_per_s <= 0.0:
        raise ValueError(
            "SL_hydrogen_ambient_m_per_s must be positive "
            f"(got {SL_hydrogen_ambient_m_per_s})"
        )
    if not (0.0 < early_burn_fraction < 1.0):
        raise ValueError("early_burn_fraction must be in (0, 1)")
    if not (0.0 < relaxation_factor <= 1.0):
        raise ValueError("relaxation_factor must be in (0, 1]")
    if flame_speed_duration_exponent == 0.0:
        warnings.append(
            "flame_speed_duration_exponent is 0: lookup-table flame-speed "
            "correction is disabled (F_SL = 1)."
        )

    tke_params = tke or TKERatioParams()

    f_sl = (
        reference_gasoline_laminar_flame_speed_m_per_s / SL_hydrogen_ambient_m_per_s
    ) ** flame_speed_duration_exponent
    duration_base = reference_duration_degCA * f_sl

    ref_angle = reference_effective_angle_deg_aTDC(
        reference_SOC_deg_aTDC=reference_SOC_deg_aTDC,
        reference_duration_degCA=reference_duration_degCA,
        early_burn_fraction=early_burn_fraction,
    )
    k_ref, tke_lim_ref = calculate_tke_ratio(ref_angle, params=tke_params)
    was_tke_limited = tke_lim_ref
    if tke_lim_ref:
        warnings.append(
            f"TKE limited at gasoline reference effective angle {ref_angle:g}° aTDC "
            f"(clamped to minimum_tke_ratio={tke_params.minimum_tke_ratio:g})."
        )

    duration = float(duration_base)
    converged = False
    iteration_count = 0
    k_h2 = k_ref
    turb_factor = 1.0
    h2_angle = float(hydrogen_SOC_deg_aTDC + early_burn_fraction * duration)
    unrestricted = float(duration_base)

    for iteration_count in range(1, int(maximum_iterations) + 1):
        h2_angle = float(hydrogen_SOC_deg_aTDC + early_burn_fraction * duration)
        k_h2, tke_lim = calculate_tke_ratio(h2_angle, params=tke_params)
        if tke_lim and not was_tke_limited:
            warnings.append(
                f"TKE limited at hydrogen effective angle {h2_angle:g}° aTDC "
                f"(clamped to minimum_tke_ratio={tke_params.minimum_tke_ratio:g})."
            )
        was_tke_limited = was_tke_limited or tke_lim
        turb_factor = sqrt(k_ref / k_h2)
        unrestricted = duration_base * turb_factor
        # relaxed = 0.5 * calculated + 0.5 * previous  (when relaxation_factor=0.5)
        new_duration = (
            relaxation_factor * unrestricted + (1.0 - relaxation_factor) * duration
        )
        if abs(new_duration - duration) < convergence_tolerance_degCA:
            duration = new_duration
            converged = True
            break
        duration = new_duration
    else:
        warnings.append(
            f"Hydrogen duration iteration did not converge within "
            f"{maximum_iterations} iterations (last Δθ={duration:.4g} degCA)."
        )

    unrestricted_final = float(duration)
    limited_duration, was_duration_limited, lim_warn = apply_duration_limits(
        duration,
        min_duration_degCA=min_duration_degCA,
        max_duration_degCA=max_duration_degCA,
    )
    if lim_warn:
        warnings.append(lim_warn)

    # Recompute final effective angle / factors at the accepted (limited) duration
    h2_angle = float(hydrogen_SOC_deg_aTDC + early_burn_fraction * limited_duration)
    k_h2, tke_lim_final = calculate_tke_ratio(h2_angle, params=tke_params)
    if tke_lim_final and not was_tke_limited:
        warnings.append(
            f"TKE limited at final hydrogen effective angle {h2_angle:g}° aTDC "
            f"(clamped to minimum_tke_ratio={tke_params.minimum_tke_ratio:g})."
        )
    was_tke_limited = was_tke_limited or tke_lim_final
    turb_factor = sqrt(k_ref / k_h2)

    return HydrogenDurationDiagnostics(
        hydrogen_lookup_flame_speed_m_per_s=float(SL_hydrogen_ambient_m_per_s),
        flame_speed_factor=float(f_sl),
        duration_without_turbulence_degCA=float(duration_base),
        SOC_deg_aTDC=float(hydrogen_SOC_deg_aTDC),
        effective_angle_deg_aTDC=float(h2_angle),
        reference_effective_angle_deg_aTDC=float(ref_angle),
        reference_effective_tke=float(k_ref),
        new_effective_tke=float(k_h2),
        turbulence_duration_factor=float(turb_factor),
        unrestricted_final_duration_degCA=unrestricted_final,
        limited_final_duration_degCA=float(limited_duration),
        iteration_count=int(iteration_count),
        convergence_status=bool(converged),
        flame_speed_clamped=bool(was_flame_speed_clamped),
        TKE_limited=bool(was_tke_limited),
        duration_limited=bool(was_duration_limited),
        gasoline_fallback_used=bool(gasoline_fallback_used),
        warning_messages=warnings,
        gasoline_reference_laminar_flame_speed_m_per_s=float(
            reference_gasoline_laminar_flame_speed_m_per_s
        ),
        gasoline_reference_duration_degCA=float(reference_duration_degCA),
        gasoline_reference_SOC_deg_aTDC=float(reference_SOC_deg_aTDC),
        flame_speed_duration_exponent=float(flame_speed_duration_exponent),
    )


def hydrogen_duration_from_lookup(
    X_O2_dry: float,
    X_H2O_wet: float,
    *,
    hydrogen_SOC_deg_aTDC: float,
    table: FlameSpeedTable | None = None,
    csv_path: str | Path | None = None,
    out_of_bounds: OutOfBoundsMode = "clamp",
    reference_gasoline_laminar_flame_speed_m_per_s: float = (
        DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
    ),
    reference_duration_degCA: float = DEFAULT_REFERENCE_DURATION_DEG,
    reference_SOC_deg_aTDC: float = DEFAULT_REFERENCE_SOC_DEG_ATDC,
    flame_speed_duration_exponent: float = DEFAULT_ALPHA,
    early_burn_fraction: float = DEFAULT_EARLY_BURN_FRACTION,
    tke: TKERatioParams | None = None,
    relaxation_factor: float = DEFAULT_RELAXATION_FACTOR,
    maximum_iterations: int = DEFAULT_MAX_ITERATIONS,
    convergence_tolerance_degCA: float = DEFAULT_CONVERGENCE_TOLERANCE_DEG,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    # Deprecated / ignored
    engine_speed_rpm: float | None = None,
    reference_engine_speed_rpm: float | None = None,
) -> HydrogenDurationDiagnostics:
    """Lookup ambient H2 flame speed once, then solve scaled duration."""
    del engine_speed_rpm, reference_engine_speed_rpm
    lookup = lookup_flame_speed(
        X_O2_dry,
        X_H2O_wet,
        table=table,
        csv_path=csv_path,
        out_of_bounds=out_of_bounds,
    )
    if not lookup.interpolation_successful or lookup.flame_speed_m_per_s is None:
        raise RuntimeError(
            "H2 flame-speed lookup failed; refusing to invent a duration. "
            f"{lookup.warning_message}"
        )
    return scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=float(lookup.flame_speed_m_per_s),
        hydrogen_SOC_deg_aTDC=hydrogen_SOC_deg_aTDC,
        reference_gasoline_laminar_flame_speed_m_per_s=(
            reference_gasoline_laminar_flame_speed_m_per_s
        ),
        reference_duration_degCA=reference_duration_degCA,
        reference_SOC_deg_aTDC=reference_SOC_deg_aTDC,
        flame_speed_duration_exponent=flame_speed_duration_exponent,
        early_burn_fraction=early_burn_fraction,
        tke=tke,
        relaxation_factor=relaxation_factor,
        maximum_iterations=maximum_iterations,
        convergence_tolerance_degCA=convergence_tolerance_degCA,
        min_duration_degCA=min_duration_degCA,
        max_duration_degCA=max_duration_degCA,
        was_flame_speed_clamped=lookup.was_clamped,
        flame_speed_warning=lookup.warning_message,
    )
