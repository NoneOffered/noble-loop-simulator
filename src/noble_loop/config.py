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
    lift_model: Literal["ohc_cycloidal", "half_sine", "table"] = "ohc_cycloidal"
    lift_table: list[list[float]] | None = None
    # OHC geometry: valve clearance and lobe flank/dwell split of the event window
    lash_m: Annotated[float, Field(ge=0)] = 0.0002
    open_ramp_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.42
    dwell_fraction: Annotated[float, Field(ge=0, lt=1)] = 0.16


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
    # Closed-loop orifice: condenser → intake manifold
    recycle_diameter_m: Annotated[float, Field(gt=0)] = 0.045
    # Optional legacy aliases (used if recycle/em diameters omitted in older YAML)
    intake_boundary_diameter_m: Annotated[float, Field(gt=0)] | None = None
    exhaust_boundary_diameter_m: Annotated[float, Field(gt=0)] | None = None


class ThermoConfig(BaseModel):
    mechanism: str = "gri30.yaml"
    # Optional absolute/relative path override; if set, preferred over mechanism name.
    mechanism_path: str | None = None
    # Species tracked in the gas-exchange ODE (balance species must be last).
    # If omitted, union of boundary + injector species is used (N2 last when present).
    tracked_species: list[str] | None = None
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


class InjectionConfig(BaseModel):
    """Inject O2 / H2 / fuel / water (etc.) into a port, manifold, or cylinder."""

    id: str
    enabled: bool = True
    # intake_ambient | exhaust_ambient | intake_manifold | exhaust_manifold | cylinder_1 …
    target: str
    composition: dict[str, float]
    basis: Literal["mole", "mass"] = "mole"
    temperature_K: Annotated[float, Field(gt=0)] = 300.0
    # Continuous mass flow [kg/s]
    mdot_kg_s: Annotated[float, Field(ge=0)] = 0.0
    # Optional CA pulse (mass delivered over pulse_duration_deg)
    pulse_mass_kg: Annotated[float, Field(ge=0)] = 0.0
    pulse_start_deg: float = 0.0
    pulse_duration_deg: Annotated[float, Field(ge=0)] = 0.0
    # global = manifold/port schedule; local = cylinder CA (firing TDC = 0)
    angle_basis: Literal["global", "local"] = "global"

    @field_validator("composition")
    @classmethod
    def _inj_comp(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("injection composition must be non-empty")
        if any(x < 0.0 for x in v.values()):
            raise ValueError("injection composition fractions must be non-negative")
        return v

    @field_validator("target")
    @classmethod
    def _target(cls, v: str) -> str:
        t = v.strip().lower().replace(" ", "_")
        t = t.replace("cylinder:", "cylinder_")
        if t in ("intake_port", "intake_ambient"):
            t = "intake_manifold"
        if t in ("exhaust_port", "exhaust_ambient"):
            t = "exhaust_manifold"
        allowed = {
            "intake_manifold",
            "exhaust_manifold",
        }
        if t in allowed or t.startswith("cylinder_"):
            return t
        raise ValueError(f"unknown injection target: {v}")


class HeatTransferConfig(BaseModel):
    cylinder_Tw_K: float = 450.0
    cylinder_h_W_m2K: float = 200.0
    intake_manifold_Tw_K: float = 350.0
    intake_manifold_h_W_m2K: float = 50.0
    exhaust_manifold_Tw_K: float = 500.0
    exhaust_manifold_h_W_m2K: float = 80.0
    # Lumped runners (duct wall ↔ gas stream)
    intake_runner_Tw_K: float = 340.0
    intake_runner_h_W_m2K: float = 80.0
    exhaust_runner_Tw_K: float = 550.0
    exhaust_runner_h_W_m2K: float = 120.0


class CombustionPlaceholderConfig(BaseModel):
    wiebe_a: float = 5.0
    wiebe_m: float = 2.0
    start_of_combustion_deg: float = -10.0
    duration_deg: Annotated[float, Field(gt=0)] = 40.0
    combustion_efficiency: Annotated[float, Field(gt=0, le=1.0)] = 0.98
    fuel_species: str = "CH4"
    equivalence_ratio: Annotated[float, Field(gt=0)] = 1.0
    LHV_J_per_kg: float = 50.0e6
    stoichiometric_AFR: Annotated[float, Field(gt=0)] = 17.23


class NumericsConfig(BaseModel):
    ca_step_deg: Annotated[float, Field(gt=0)] = 1.0
    max_cycles: Annotated[int, Field(ge=1)] = 12
    convergence_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-3
    mass_residual_rel_tol: Annotated[float, Field(gt=0)] = 1.0e-4
    energy_residual_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-2
    # Gas-exchange ODE. Prefer fixed_rk4 (no adaptive solve_ivp overhead).
    # RK23/RK45 use SciPy with looser default tolerances for rare stiff cases.
    ode_method: str = "fixed_rk4"
    ode_rtol: Annotated[float, Field(gt=0)] = 1.0e-3
    ode_atol: Annotated[float, Field(gt=0)] = 1.0e-6
    # Substeps per CA sample for fixed_rk4 / fixed_euler (1 = one RK4 over Δt_CA).
    fixed_substeps: Annotated[int, Field(ge=1)] = 1


class CondenserConfig(BaseModel):
    """Water condenser / knockout after the exhaust manifold."""

    enabled: bool = True
    volume_m3: Annotated[float, Field(gt=0)] = 0.002
    wall_area_m2: Annotated[float, Field(gt=0)] = 0.8
    Tw_K: Annotated[float, Field(gt=0)] = 320.0
    h_W_m2K: Annotated[float, Field(ge=0)] = 500.0
    # Orifice between EM and condenser (defaults to exhaust_boundary_diameter if None)
    em_to_condenser_diameter_m: Annotated[float, Field(gt=0)] | None = None
    water_species: str = "H2O"
    # First-order relaxation of excess vapour toward saturation
    time_constant_s: Annotated[float, Field(gt=0)] = 0.1
    efficiency: Annotated[float, Field(ge=0, le=1.0)] = 1.0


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
    injections: list[InjectionConfig] = Field(default_factory=list)
    condenser: CondenserConfig = Field(default_factory=CondenserConfig)
    # Closed argon loop: condenser → intake; no ambient reservoirs.
    closed_loop: bool = True
    # Keep H2/O2 injectors into the intake at stoich mass ratio (8 kg O2 / kg H2).
    stoich_injection: bool = True

    @model_validator(mode="after")
    def _closed_loop_needs_condenser(self) -> SimulatorConfig:
        if self.closed_loop and not self.condenser.enabled:
            raise ValueError("closed_loop requires condenser.enabled = true")
        # Prefer recycle diameter; fall back to legacy exhaust boundary size
        if self.pipes.exhaust_boundary_diameter_m and self.pipes.recycle_diameter_m == 0.045:
            # keep explicit recycle if user set it; otherwise copy legacy
            pass
        return self


def load_config(path: str | Path) -> SimulatorConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SimulatorConfig.model_validate(raw)
