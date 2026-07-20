"""Combustion submodels (Wiebe MFB, flame-speed lookup, duration correction)."""

from noble_loop.combustion.autoignition_delay_table import (
    AutoignitionDelayTable,
    DouaudEyzatDelayModel,
    TableDelayModel,
    load_autoignition_table,
    lookup_autoignition_delay,
    make_synthetic_table,
    save_autoignition_table,
)
from noble_loop.combustion.autoignition_mixture import (
    AutoignitionMixture,
    axes_from_mass_fractions,
    build_mixture,
    quaternary_from_mole_fractions,
    validate_dilution,
)
from noble_loop.combustion.douaud_eyzat import douaud_eyzat_tau_s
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
from noble_loop.combustion.livengood_wu import (
    LivengoodWuResult,
    ca_step_to_dt_s,
    integrate_livengood_wu,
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
    "AutoignitionMixture",
    "AutoignitionDelayTable",
    "TableDelayModel",
    "DouaudEyzatDelayModel",
    "LivengoodWuResult",
    "build_mixture",
    "validate_dilution",
    "axes_from_mass_fractions",
    "quaternary_from_mole_fractions",
    "load_autoignition_table",
    "save_autoignition_table",
    "lookup_autoignition_delay",
    "make_synthetic_table",
    "douaud_eyzat_tau_s",
    "ca_step_to_dt_s",
    "integrate_livengood_wu",
]
