"""Combustion submodels (Wiebe MFB, flame-speed lookup, duration correction)."""

from noble_loop.combustion.flame_speed_lookup import (
    FlameSpeedLookupResult,
    GasolineReferenceConditions,
    OncePerEventFlameSpeedDuration,
    charge_lookup_axes_from_mole_fractions,
    combustion_duration_from_lookup,
    corrected_combustion_duration,
    h2_o2_equivalence_ratio_mole,
    hydrogen_combustion_duration_from_flame_speed,
    lookup_flame_speed,
    mixture_correction_factor,
    wet_mole_fractions,
)
from noble_loop.combustion.hydrogen_duration import (
    HydrogenDurationDiagnostics,
    hydrogen_duration_from_lookup,
    scale_hydrogen_duration,
)
from noble_loop.combustion.tke_ratio import TKERatioParams, calculate_tke_ratio
from noble_loop.combustion.wiebe import (
    WiebeLaw,
    wiebe_a_for_end_fraction,
    wiebe_burn_rate_per_deg,
    wiebe_mass_fraction_burned,
)

__all__ = [
    "WiebeLaw",
    "wiebe_a_for_end_fraction",
    "wiebe_burn_rate_per_deg",
    "wiebe_mass_fraction_burned",
    "FlameSpeedLookupResult",
    "GasolineReferenceConditions",
    "OncePerEventFlameSpeedDuration",
    "HydrogenDurationDiagnostics",
    "TKERatioParams",
    "calculate_tke_ratio",
    "charge_lookup_axes_from_mole_fractions",
    "combustion_duration_from_lookup",
    "corrected_combustion_duration",
    "h2_o2_equivalence_ratio_mole",
    "hydrogen_combustion_duration_from_flame_speed",
    "hydrogen_duration_from_lookup",
    "lookup_flame_speed",
    "mixture_correction_factor",
    "scale_hydrogen_duration",
    "wet_mole_fractions",
]
