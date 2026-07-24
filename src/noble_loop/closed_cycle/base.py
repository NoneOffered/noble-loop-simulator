"""Closed-cycle model adapters (IVC → EVO).

The gas-exchange solver must depend only on ``ClosedCycleModel``. Concrete
physics (motored, Wiebe, Fortran) live behind this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EngineGeometryView:
    bore_m: float
    stroke_m: float
    conrod_m: float
    compression_ratio: float


@dataclass
class IVCState:
    """State handed to the closed-cycle model at intake-valve closure."""

    cylinder_id: int
    mass_kg: float
    species_masses_kg: dict[str, float]
    volume_m3: float
    pressure_Pa: float
    temperature_K: float
    total_internal_energy_J: float
    engine_speed_rpm: float
    ivc_deg_local: float
    evo_deg_local: float
    geometry: EngineGeometryView
    fuel_parameters: dict[str, Any] = field(default_factory=dict)
    # Optional liquid water film carried into the closed period [kg]
    liquid_h2o_kg: float = 0.0


@dataclass
class EVOState:
    """State returned by the closed-cycle model at exhaust-valve opening."""

    mass_kg: float
    species_masses_kg: dict[str, float]
    pressure_Pa: float
    temperature_K: float
    total_internal_energy_J: float
    indicated_work_J: float
    wall_heat_transfer_J: float
    fuel_consumed_kg: float
    diagnostic_limits: dict[str, Any] = field(default_factory=dict)
    # Remaining liquid film at EVO [kg]
    liquid_h2o_kg: float = 0.0


class ClosedCycleModel(ABC):
    """Abstract IVC→EVO closed-cycle calculation."""

    @abstractmethod
    def integrate(self, ivc: IVCState) -> EVOState:
        """Advance the closed cycle from IVC to EVO and return the EVO state."""
