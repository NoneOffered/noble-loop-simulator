"""Single source of truth for hydrogen-scaled Wiebe calibration defaults.

Frontend (Streamlit), ``CombustionPlaceholderConfig``, closed-cycle model
constructors, and unit tests must import from here so they cannot drift.
"""

from __future__ import annotations

# Gasoline Wiebe reference calibration (fixed shape; duration may be scaled)
WIEBE_A = 5.0
WIEBE_M = 2.0
REFERENCE_SOC_DEG_ATDC = -10.0
REFERENCE_DURATION_DEG_CA = 40.0
GASOLINE_REFERENCE_LAMINAR_FLAME_SPEED_M_PER_S = 0.40

# Unused by the duration model (N/N_ref scaling removed).
GASOLINE_REFERENCE_SPEED_RPM = 2000.0

# Flame-speed → duration exponent. Zero disables the lookup-table correction.
FLAME_SPEED_DURATION_EXPONENT = 0.70

# Relative TKE shape (engineering assumptions — calibrate on engine)
EARLY_BURN_FRACTION = 0.25
THETA_TKE_PEAK_DEG_ATDC = -5.0
PRE_TDC_RISE_SCALE_DEG = 60.0
POST_TDC_DECAY_SCALE_DEG = 45.5
MINIMUM_TKE_RATIO = 0.10

# Numerical safety limits on scaled duration (not calibrated combustion limits)
MINIMUM_DURATION_DEG_CA = 3.0
MAXIMUM_DURATION_DEG_CA = 120.0

# Fixed-point iteration
TURBULENCE_RELAXATION_FACTOR = 0.5
TURBULENCE_MAX_ITERATIONS = 20
TURBULENCE_CONVERGENCE_TOL_DEG_CA = 0.01

# Off-table / fallback
FLAME_SPEED_OUT_OF_BOUNDS = "clamp"
FLAME_SPEED_FALLBACK_TO_FIXED_DURATION = True
FLAME_SPEED_TABLE_CSV = "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv"
COMBUSTION_DURATION_MODEL = "hydrogen_scaled_wiebe"

# Streamlit number_input min_value pollution (widget mins that looked like defaults)
UI_WIDGET_MIN_POLLUTION: dict[str, float] = {
    "tun_flame_alpha": 0.0,
    "tun_early_burn_frac": 0.05,
    "tun_tke_peak": -40.0,
    "tun_tke_pre": 5.0,
    "tun_tke_post": 5.0,
    "tun_tke_min": 0.01,
    "tun_min_dur": 1.0,
    "tun_max_dur": 20.0,
}


def as_combustion_config_kwargs() -> dict[str, float | str | bool | int]:
    """Keyword defaults matching ``CombustionPlaceholderConfig`` field names."""
    return {
        "wiebe_a": WIEBE_A,
        "wiebe_m": WIEBE_M,
        "start_of_combustion_deg": REFERENCE_SOC_DEG_ATDC,
        "duration_deg": REFERENCE_DURATION_DEG_CA,
        "gasoline_reference_laminar_flame_speed_m_per_s": (
            GASOLINE_REFERENCE_LAMINAR_FLAME_SPEED_M_PER_S
        ),
        "gasoline_reference_speed_rpm": GASOLINE_REFERENCE_SPEED_RPM,
        "flame_speed_duration_exponent": FLAME_SPEED_DURATION_EXPONENT,
        "min_combustion_duration_deg": MINIMUM_DURATION_DEG_CA,
        "max_combustion_duration_deg": MAXIMUM_DURATION_DEG_CA,
        "early_burn_fraction": EARLY_BURN_FRACTION,
        "theta_tke_peak_deg_aTDC": THETA_TKE_PEAK_DEG_ATDC,
        "pre_tdc_growth_scale_deg": PRE_TDC_RISE_SCALE_DEG,
        "post_tdc_decay_scale_deg": POST_TDC_DECAY_SCALE_DEG,
        "minimum_tke_ratio": MINIMUM_TKE_RATIO,
        "turbulence_relaxation_factor": TURBULENCE_RELAXATION_FACTOR,
        "turbulence_max_iterations": TURBULENCE_MAX_ITERATIONS,
        "turbulence_convergence_tol_degCA": TURBULENCE_CONVERGENCE_TOL_DEG_CA,
        "flame_speed_out_of_bounds": FLAME_SPEED_OUT_OF_BOUNDS,
        "flame_speed_fallback_to_fixed_duration": (
            FLAME_SPEED_FALLBACK_TO_FIXED_DURATION
        ),
        "flame_speed_table_csv": FLAME_SPEED_TABLE_CSV,
        "combustion_duration_model": COMBUSTION_DURATION_MODEL,
    }
