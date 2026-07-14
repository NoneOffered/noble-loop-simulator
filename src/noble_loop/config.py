"""Pydantic-validated configuration for the conventional engine simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class MetaConfig(BaseModel):
    name: str
    description: str = ""
    version: str = "0.1.0"


class EngineConfig(BaseModel):
    n_cylinders: Annotated[int, Field(ge=1)] = 4
    firing_order: list[int]
    firing_phases_deg: dict[int, float]
    speed_rpm: Annotated[float, Field(gt=0)]
    cycle_degrees: Annotated[float, Field(gt=0)] = 720.0

    @field_validator("firing_order")
    @classmethod
    def _order_unique(cls, v: list[int]) -> list[int]:
        if len(v) != len(set(v)):
            raise ValueError("firing_order must contain unique cylinder IDs")
        return v

    @model_validator(mode="after")
    def _phases_match_order(self) -> EngineConfig:
        if set(self.firing_order) != set(self.firing_phases_deg.keys()):
            raise ValueError("firing_phases_deg keys must match firing_order")
        if self.n_cylinders != len(self.firing_order):
            raise ValueError("n_cylinders must equal len(firing_order)")
        return self


class GeometryConfig(BaseModel):
    bore_m: Annotated[float, Field(gt=0)]
    stroke_m: Annotated[float, Field(gt=0)]
    conrod_m: Annotated[float, Field(gt=0)]
    compression_ratio: Annotated[float, Field(gt=1.0)]

    @model_validator(mode="after")
    def _conrod_vs_crank(self) -> GeometryConfig:
        if self.conrod_m <= self.stroke_m / 2.0:
            raise ValueError("conrod_m must exceed half stroke (crank radius)")
        return self


class ValveSideConfig(BaseModel):
    open_deg: float
    close_deg: float
    max_lift_m: Annotated[float, Field(ge=0)]
    diameter_m: Annotated[float, Field(gt=0)]
    discharge_coefficient: Annotated[float, Field(gt=0, le=1.5)] = 0.7
    lift_model: Literal["half_sine", "table"] = "half_sine"
    lift_table: list[list[float]] | None = None


class ValvesConfig(BaseModel):
    intake: ValveSideConfig
    exhaust: ValveSideConfig


class PipesConfig(BaseModel):
    intake_manifold_volume_m3: Annotated[float, Field(gt=0)] = 0.002
    exhaust_manifold_volume_m3: Annotated[float, Field(gt=0)] = 0.003
    runner_length_m: Annotated[float, Field(gt=0)] = 0.35
    runner_diameter_m: Annotated[float, Field(gt=0)] = 0.035
    roughness_m: Annotated[float, Field(ge=0)] = 5.0e-5
    minor_loss_K: Annotated[float, Field(ge=0)] = 1.5
    intake_boundary_diameter_m: Annotated[float, Field(gt=0)] = 0.05
    exhaust_boundary_diameter_m: Annotated[float, Field(gt=0)] = 0.045


class ThermoConfig(BaseModel):
    mechanism: str = "air.yaml"
    intake_composition: dict[str, float]
    intake_pressure_Pa: Annotated[float, Field(gt=0)]
    intake_temperature_K: Annotated[float, Field(gt=0)]
    exhaust_pressure_Pa: Annotated[float, Field(gt=0)]
    exhaust_temperature_K: Annotated[float, Field(gt=0)]
    exhaust_composition: dict[str, float] | None = None

    @field_validator("intake_composition")
    @classmethod
    def _comp_positive(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("intake_composition must be non-empty")
        if any(x < 0.0 for x in v.values()):
            raise ValueError("composition mole fractions must be non-negative")
        return v


class HeatTransferConfig(BaseModel):
    cylinder_Tw_K: float = 450.0
    cylinder_h_W_m2K: float = 200.0
    intake_manifold_Tw_K: float = 350.0
    intake_manifold_h_W_m2K: float = 50.0
    exhaust_manifold_Tw_K: float = 500.0
    exhaust_manifold_h_W_m2K: float = 80.0


class CombustionPlaceholderConfig(BaseModel):
    wiebe_a: float = 5.0
    wiebe_m: float = 2.0
    start_of_combustion_deg: float = -10.0
    duration_deg: Annotated[float, Field(gt=0)] = 40.0
    fuel_species: str = "CH4"
    equivalence_ratio: Annotated[float, Field(gt=0)] = 1.0
    LHV_J_per_kg: float = 50.0e6


class NumericsConfig(BaseModel):
    ca_step_deg: Annotated[float, Field(gt=0)] = 1.0
    max_cycles: Annotated[int, Field(ge=1)] = 12
    convergence_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-3
    mass_residual_rel_tol: Annotated[float, Field(gt=0)] = 1.0e-4
    energy_residual_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-2


class SimulatorConfig(BaseModel):
    meta: MetaConfig
    engine: EngineConfig
    geometry: GeometryConfig
    valves: ValvesConfig
    thermo: ThermoConfig
    pipes: PipesConfig = Field(default_factory=PipesConfig)
    heat_transfer: HeatTransferConfig = Field(default_factory=HeatTransferConfig)
    combustion_placeholder: CombustionPlaceholderConfig = Field(
        default_factory=CombustionPlaceholderConfig
    )
    numerics: NumericsConfig = Field(default_factory=NumericsConfig)


def load_config(path: str | Path) -> SimulatorConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SimulatorConfig.model_validate(raw)
