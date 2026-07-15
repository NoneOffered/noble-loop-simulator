"""Combustion submodels (Wiebe MFB and related)."""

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
]
