"""Fortran closed-cycle adapter — Gate 6 readiness (empty).

Raises ``NotImplementedError``. Does not invent physics or wrap the user's
scientific Fortran until a shared library is supplied.

Proposed flat C-compatible IVC/EVO layout for ``ISO_C_BINDING`` / ``ctypes``
(all SI units):

IVC input (proposed ``lusie_ivc_t``)::

    int32  cylinder_id
    double mass_kg
    double volume_m3
    double pressure_Pa
    double temperature_K
    double total_internal_energy_J
    double engine_speed_rpm
    double ivc_deg_local
    double evo_deg_local
    double bore_m, stroke_m, conrod_m, compression_ratio
    int32  n_species
    double Y[n_species_max]   # mass fractions, fixed mechanism order
    # fuel/injection block (doubles): equivalence_ratio, fuel_mass_kg, ...

EVO output (proposed ``lusie_evo_t``)::

    double mass_kg
    double pressure_Pa
    double temperature_K
    double total_internal_energy_J
    double indicated_work_J
    double wall_heat_transfer_J
    double fuel_consumed_kg
    double Y[n_species_max]
    int32  error_code   # 0 = success

Composition ordering must match the Cantera mechanism species list used by
the gas-exchange solver. This adapter will load a once-compiled shared library;
Fortran is never compiled during each simulation.
"""

from __future__ import annotations

from noble_loop.closed_cycle.base import ClosedCycleModel, EVOState, IVCState


class FortranClosedCycleModel(ClosedCycleModel):
    """Documented stub. Never returns fabricated EVO states."""

    def __init__(self, shared_library_path: str | None = None) -> None:
        self.shared_library_path = shared_library_path

    def integrate(self, ivc: IVCState) -> EVOState:
        raise NotImplementedError(
            "FortranClosedCycleModel: awaiting compiled shared library and "
            "Gate 6 schema freeze. Refusing to invent closed-cycle results."
        )
