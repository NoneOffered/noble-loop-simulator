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
    intake_manifold_volume_m3: Annotated[float, Field(gt=0)] = 0.012
    exhaust_manifold_volume_m3: Annotated[float, Field(gt=0)] = 0.012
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
    mechanism: str = "wang_h2.yaml"
    # Optional absolute/relative path override; if set, preferred over mechanism name.
    mechanism_path: str | None = "mechanisms/wang_h2/wang_h2.yaml"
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
    """Gaseous O₂ / H₂ / fuel injectors into manifold, runner, or cylinder.

    ``target`` locations:
    - ``intake_manifold`` — shared intake plenum (default / current layout)
    - ``intake_runner`` — port injection: per-cylinder share enters the cylinder
      while the intake valve is open, otherwise the intake manifold (runners are
      not separate control volumes)
    - ``in_cylinder`` — direct injection into every cylinder (ṁ split equally)
    - ``cylinder_<id>`` — direct injection into one cylinder
    - ``exhaust_manifold`` — exhaust plenum (diagnostics / special cases)
    """

    id: str
    enabled: bool = True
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
        if t in ("intake_port", "intake_ambient", "manifold", "im"):
            t = "intake_manifold"
        if t in ("exhaust_port", "exhaust_ambient", "em"):
            t = "exhaust_manifold"
        if t in ("runner", "port", "intake_port_injection"):
            t = "intake_runner"
        if t in ("cylinder", "di", "direct", "direct_injection"):
            t = "in_cylinder"
        allowed = {
            "intake_manifold",
            "intake_runner",
            "in_cylinder",
            "exhaust_manifold",
        }
        if t in allowed or t.startswith("cylinder_"):
            return t
        raise ValueError(f"unknown injection target: {v}")


class WaterInjectionConfig(BaseModel):
    """Optional liquid water injector into each cylinder (film + evaporation).

    Liquid is tracked as an in-cylinder film mass. Evaporation adds H₂O vapour to
    the gas and removes latent heat, cooling the charge and changing composition.
    Rates / pulse masses are **per cylinder**.
    """

    enabled: bool = False
    temperature_K: Annotated[float, Field(gt=0)] = 300.0
    # Continuous liquid rate per cylinder [kg/s]
    mdot_kg_s: Annotated[float, Field(ge=0)] = 0.0
    # Optional CA pulse per cylinder (local CA unless angle_basis=global)
    pulse_mass_kg: Annotated[float, Field(ge=0)] = 0.0
    pulse_start_deg: float = -60.0
    pulse_duration_deg: Annotated[float, Field(ge=0)] = 20.0
    angle_basis: Literal["global", "local"] = "local"
    # First-order film evaporation: ṁ = (m_liq/τ) · (P_sat − P_v)/P_sat
    evaporation_time_constant_s: Annotated[float, Field(gt=0)] = 0.01
    max_evaporation_rate_1_per_s: Annotated[float, Field(gt=0)] = 200.0


class HeatTransferConfig(BaseModel):
    """Wall heat transfer for cylinders (and constant-h for manifolds/runners).

    ``cylinder_model``:
    - ``constant`` — Newton cooling with ``cylinder_h_W_m2K``
    - ``woschni`` — instantaneous Woschni ``h(P,T,w)`` (manifolds stay constant-h)
    """

    cylinder_model: Literal["constant", "woschni"] = "woschni"
    cylinder_Tw_K: float = 450.0
    cylinder_h_W_m2K: float = 200.0
    # Woschni coefficients (used when cylinder_model == woschni)
    woschni_C1_gas_exchange: float = 6.18
    woschni_C1_compression: float = 2.28
    woschni_C1_combustion: float = 2.28
    woschni_C2_combustion: float = 3.24e-3
    woschni_polytropic_gamma: Annotated[float, Field(gt=1.0)] = 1.30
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
    """Closed-cycle combustion (Wiebe MFB family, two-zone by default).

    ``combustion_duration_model`` selects burn-duration treatment:
    - ``hydrogen_scaled_wiebe`` — once-per-event H2 flame-speed + TKE scaling (default)
    - ``fixed_wiebe`` — fixed ``duration_deg`` (gasoline calibration)

    ``combustion_zones``:
    - ``2`` — unburned + burned zones at equal pressure (default)
    - ``1`` — single well-mixed zone (legacy)

    Legacy aliases ``model: wiebe | flame_speed_wiebe`` remain accepted.
    """

    combustion_duration_model: Literal["fixed_wiebe", "hydrogen_scaled_wiebe"] = (
        "hydrogen_scaled_wiebe"
    )
    combustion_zones: Literal[1, 2] = 2
    # Legacy alias; synchronised with combustion_duration_model in validator
    model: Literal["wiebe", "flame_speed_wiebe", "fixed_wiebe", "hydrogen_scaled_wiebe"] | None = (
        None
    )
    wiebe_a: float = 5.0
    wiebe_m: float = 2.0
    # Gasoline reference SOC / hydrogen SOC when spark+delay not used
    start_of_combustion_deg: float = -10.0
    # Optional spark / ignition-delay split (SOC = spark + delay when spark set)
    spark_timing_deg_aTDC: float | None = None
    ignition_delay_degCA: float = 0.0
    # Gasoline / fixed-Wiebe reference burn duration [deg CA]
    duration_deg: Annotated[float, Field(gt=0)] = 40.0
    combustion_efficiency: Annotated[float, Field(gt=0, le=1.0)] = 0.98
    fuel_species: str = "CH4"
    equivalence_ratio: Annotated[float, Field(gt=0)] = 1.0
    # H2–O2 operation is always stoichiometric (φ = 1); AFR is diagnostic only.
    LHV_J_per_kg: float = 50.0e6
    stoichiometric_AFR: Annotated[float, Field(gt=0)] = 17.23

    # --- hydrogen_scaled_wiebe options ---
    flame_speed_table_csv: str = "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv"
    flame_speed_out_of_bounds: Literal["raise", "clamp"] = "clamp"
    # Gasoline–air reference (engineering assumption; not a universal SL)
    gasoline_reference_fuel: str = "gasoline-air"
    gasoline_reference_equivalence_ratio: Annotated[float, Field(gt=0)] = 1.0
    gasoline_reference_temperature_K: Annotated[float, Field(gt=0)] = 298.15
    gasoline_reference_pressure_Pa: Annotated[float, Field(gt=0)] = 101325.0
    gasoline_reference_laminar_flame_speed_m_per_s: Annotated[float, Field(gt=0)] = 0.40
    # Unused by the duration model (N/N_ref scaling removed). Kept for YAML compat.
    gasoline_reference_speed_rpm: Annotated[float, Field(gt=0)] = 2000.0
    flame_speed_duration_exponent: Annotated[float, Field(ge=0)] = 0.70
    # Legacy name kept in sync with flame_speed_duration_exponent
    flame_speed_alpha: Annotated[float, Field(ge=0)] | None = None
    min_combustion_duration_deg: Annotated[float, Field(gt=0)] = 3.0
    max_combustion_duration_deg: Annotated[float, Field(gt=0)] = 120.0
    flame_speed_fallback_to_fixed_duration: bool = True
    # Relative TKE model (engineering assumptions — calibrate on engine)
    early_burn_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.25
    theta_tke_peak_deg_aTDC: float = -5.0
    pre_tdc_growth_scale_deg: Annotated[float, Field(gt=0)] = 60.0
    post_tdc_decay_scale_deg: Annotated[float, Field(gt=0)] = 45.5
    minimum_tke_ratio: Annotated[float, Field(gt=0)] = 0.10
    turbulence_relaxation_factor: Annotated[float, Field(gt=0, le=1)] = 0.5
    turbulence_max_iterations: Annotated[int, Field(ge=1)] = 20
    turbulence_convergence_tol_degCA: Annotated[float, Field(gt=0)] = 0.01

    @field_validator("combustion_zones", mode="before")
    @classmethod
    def _coerce_zones(cls, v: object) -> int:
        return int(v)

    @model_validator(mode="after")
    def _sync_duration_model_aliases(self) -> CombustionPlaceholderConfig:
        alias_map = {
            "wiebe": "fixed_wiebe",
            "fixed_wiebe": "fixed_wiebe",
            "flame_speed_wiebe": "hydrogen_scaled_wiebe",
            "hydrogen_scaled_wiebe": "hydrogen_scaled_wiebe",
        }
        if self.model is not None:
            mapped = alias_map[self.model]
            object.__setattr__(self, "combustion_duration_model", mapped)
        # Keep legacy model field populated for older readers
        legacy = (
            "wiebe"
            if self.combustion_duration_model == "fixed_wiebe"
            else "flame_speed_wiebe"
        )
        object.__setattr__(self, "model", legacy)
        if self.flame_speed_alpha is not None:
            object.__setattr__(
                self, "flame_speed_duration_exponent", float(self.flame_speed_alpha)
            )
        else:
            object.__setattr__(
                self, "flame_speed_alpha", float(self.flame_speed_duration_exponent)
            )
        return self

    def resolved_soc_deg_aTDC(self) -> float:
        """SOC = spark + ignition delay when spark is set; else start_of_combustion."""
        if self.spark_timing_deg_aTDC is not None:
            return float(self.spark_timing_deg_aTDC) + float(self.ignition_delay_degCA)
        return float(self.start_of_combustion_deg)


class NumericsConfig(BaseModel):
    ca_step_deg: Annotated[float, Field(gt=0)] = 0.25
    max_cycles: Annotated[int, Field(ge=1)] = 50
    convergence_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-3
    # If True, exit the cycle loop once state convergence is met; if False, run to max_cycles.
    stop_on_convergence: bool = True
    mass_residual_rel_tol: Annotated[float, Field(gt=0)] = 1.0e-4
    energy_residual_rel_tol: Annotated[float, Field(gt=0)] = 5.0e-2
    # Gas-exchange ODE. Prefer fixed_rk4 (no adaptive solve_ivp overhead).
    # RK23/RK45 use SciPy with looser default tolerances for rare stiff cases.
    ode_method: str = "fixed_rk4"
    ode_rtol: Annotated[float, Field(gt=0)] = 1.0e-3
    ode_atol: Annotated[float, Field(gt=0)] = 1.0e-6
    # Substeps per CA sample for fixed_rk4 / fixed_euler (1 = one RK4 over Δt_CA).
    fixed_substeps: Annotated[int, Field(ge=1)] = 1
    # Path to a previous run's hot_start_state.json (file or directory). None = cold start.
    hot_start_path: str | None = None
    # Write hot_start_state.json on export so the next run can resume.
    save_hot_start: bool = True


class ValveTimingOptConfig(BaseModel):
    """Seek valve *phase* (IVC & EVO) for max thermal efficiency after warmup.

    ``mode``:
    - ``fixed_duration`` (default): shifting IVC also shifts IVO; shifting EVO
      also shifts EVC so each valve's open period stays constant.
    - ``independent_events``: only IVC and EVO move; IVO/EVC stay put (open
      duration may change).

    Bounds below apply to IVC/EVO (the free coordinates).

    Strategy (coarse → fine):
    - Parallel star map with ``step_deg`` (and optional ``star_multiples``), then
      further rounds at ``fine_step_deg``.
    - Optional serial polish after maps.
    - Noise-aware accept: Δη > max(accept_tol, scatter_k · η_std).

    ``objective`` selects which efficiency KPI to maximise:
    - ``indicated_efficiency`` → η_i (indicated thermal)
    - ``brake_efficiency`` → η_b (brake thermal = brake work / Q_comb)
    """

    enabled: bool = False
    mode: Literal["fixed_duration", "independent_events"] = "fixed_duration"
    objective: Literal["indicated_efficiency", "brake_efficiency"] = (
        "brake_efficiency"
    )
    warmup_cycles: Annotated[int, Field(ge=0)] = 100
    # Mean objective over this many trailing cycles (noise from cycle-to-cycle solver error).
    average_cycles: Annotated[int, Field(ge=1)] = 5
    # Coarse star half-width (first map round).
    step_deg: Annotated[float, Field(gt=0)] = 10.0
    # Later map rounds + serial polish step.
    fine_step_deg: Annotated[float, Field(gt=0)] = 2.0
    min_step_deg: Annotated[float, Field(gt=0)] = 0.5
    max_probes_without_gain: Annotated[int, Field(ge=1)] = 6
    # Absolute IVC/EVO bounds (≈ ±45° around conventional 570 / 150).
    ivc_min_deg: float = 525.0
    ivc_max_deg: float = 615.0
    evo_min_deg: float = 105.0
    evo_max_deg: float = 195.0
    accept_tol: Annotated[float, Field(ge=0)] = 1.0e-4
    # Margin = max(accept_tol, scatter_k * η_std of averaging window).
    scatter_k: Annotated[float, Field(ge=0)] = 1.0
    # Reject map candidates whose trailing η std exceeds this (None = off).
    max_eta_scatter: Annotated[float, Field(gt=0)] | None = 0.02
    # Coarse star radii as multiples of step_deg (e.g. [1, 2] → ±step and ±2·step).
    star_multiples: list[float] = Field(default_factory=lambda: [1.0, 2.0])
    # After warmup: evaluate baseline ± IVC/EVO phase in parallel, then apply best.
    parallel_map: bool = True
    # Each parallel candidate needs enough cycles so η is not dominated by solver noise.
    parallel_eval_cycles: Annotated[int, Field(ge=2)] = 15
    parallel_map_rounds: Annotated[int, Field(ge=1)] = 2
    n_workers: Annotated[int, Field(ge=1)] | None = None
    # If True with parallel_map, also run the serial ±fine_step seeker after maps.
    serial_polish: bool = True


class FrictionConfig(BaseModel):
    """Empirical mechanical friction (FMEP) for brake / BMEP estimates."""

    model: Literal["chen_flynn", "heywood_power_law", "linear_up", "fixed_fraction"] = (
        "chen_flynn"
    )
    # chen_flynn / linear_up: FMEP_bar = c0 + c1*U_p + c2*U_p²  (linear_up: c2=0)
    c0_bar: Annotated[float, Field(ge=0)] = 0.97
    c1_bar_per_m_s: Annotated[float, Field(ge=0)] = 0.015
    c2_bar_per_m_s2: Annotated[float, Field(ge=0)] = 0.00025
    # heywood_power_law: FMEP_bar = a + b * (U_p / U_ref)^n
    a_bar: Annotated[float, Field(ge=0)] = 0.40
    b_bar: Annotated[float, Field(ge=0)] = 1.10
    up_ref_m_s: Annotated[float, Field(gt=0)] = 11.0
    exponent: Annotated[float, Field(gt=0)] = 0.85
    # fixed_fraction: FMEP_bar = imep_fraction * max(IMEP_bar, 0)
    imep_fraction: Annotated[float, Field(ge=0, le=1.0)] = 0.12
    # Optional load sensitivity: FMEP += k_imep * max(IMEP_bar - imep_ref_bar, 0)
    k_imep: Annotated[float, Field(ge=0)] = 0.0
    imep_ref_bar: Annotated[float, Field(ge=0)] = 0.0
    # Electric output estimate (generator / inverter), applied after brake power
    eta_generator: Annotated[float, Field(gt=0, le=1.0)] = 0.94


class CondenserConfig(BaseModel):
    """Water condenser / knockout after the exhaust manifold."""

    enabled: bool = True
    volume_m3: Annotated[float, Field(gt=0)] = 0.002
    wall_area_m2: Annotated[float, Field(gt=0)] = 0.4
    Tw_K: Annotated[float, Field(gt=0)] = 300.0
    h_W_m2K: Annotated[float, Field(ge=0)] = 0.0
    # Orifice between EM and condenser (defaults to exhaust_boundary_diameter if None)
    em_to_condenser_diameter_m: Annotated[float, Field(gt=0)] | None = None
    # Optional hard diode on EM→condenser (usually worse than soft reverse throttle).
    em_to_condenser_check_valve: bool = False
    # Scale CD→EM reverse flow (1 = fully bidirectional, 0 = check valve).
    em_to_condenser_reverse_factor: Annotated[float, Field(ge=0, le=1.0)] = 1.0
    water_species: str = "H2O"
    # Perfect-dryer inventory drain timescale (larger → damps EM–CD chatter).
    time_constant_s: Annotated[float, Field(gt=0)] = 0.5
    efficiency: Annotated[float, Field(ge=0, le=1.0)] = 1.0


class AutoignitionConfig(BaseModel):
    """Livengood–Wu end-gas autoignition overlay (enabled by default).

    Computed only during Wiebe closed-cycle combustion (fired). Motored /
    gas-exchange-only runs skip the integral entirely.

    Uses unburned-zone ``T_u`` and shared two-zone pressure ``P`` from the
    closed-cycle trajectory when ``combustion_zones: 2``. Does not replace
    Wiebe combustion. When ``I`` crosses 1, crank-angle plots mark **AI**.

    ``model``:
    - ``lookup_table`` — chemistry-derived H2/O2/Ar/H2O τ table (NPZ)
    - ``douaud_eyzat`` — gasoline Douaud–Eyzat correlation (comparison only)

    Dilution axes on the lookup table are **wet mole fractions** (see
    ``noble_loop.combustion.autoignition_mixture``).
    """

    enabled: bool = True
    model: Literal["lookup_table", "douaud_eyzat"] = "lookup_table"
    table_path: str | None = "data/autoignition/h2_o2_ar_h2o_autoignition_delay.npz"
    integral_start: Literal["intake_valve_closure", "spark_timing"] = (
        "intake_valve_closure"
    )
    out_of_range: Literal["error", "clamp"] = "clamp"
    no_ignition_policy: Literal["infinite_delay", "error"] = "infinite_delay"
    diagnostics: bool = True
    # Douaud–Eyzat only
    octane_number: Annotated[float, Field(gt=0)] = 90.0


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
    autoignition: AutoignitionConfig = Field(default_factory=AutoignitionConfig)
    numerics: NumericsConfig = Field(default_factory=NumericsConfig)
    valve_timing_opt: ValveTimingOptConfig = Field(default_factory=ValveTimingOptConfig)
    friction: FrictionConfig = Field(default_factory=FrictionConfig)
    injections: list[InjectionConfig] = Field(default_factory=list)
    water_injection: WaterInjectionConfig = Field(default_factory=WaterInjectionConfig)
    condenser: CondenserConfig = Field(default_factory=CondenserConfig)
    # Closed argon loop: condenser → intake; no ambient reservoirs.
    closed_loop: bool = True
    # Keep H₂/O₂ injectors at stoich mass ratio with O₂ as the load input
    # (ṁ_H₂ = ṁ_O₂ / stoich; users never set H₂ ṁ independently).
    stoich_injection: bool = True
    # Optional: feedback-sizes injectors to match condensate (off by default — injection is the input).
    mass_balanced_injection: bool = False
    # When True, hold configured O₂/H₂ injector ṁ (load = absolute O₂ rate).
    # When False, retarget to an implied intake O₂ mass fraction (legacy).
    fixed_injection_mdot: bool = False
    # Hold O₂/H₂ injector rates fixed within a cycle; retarget from recycle ṁ
    # averaged over the last N cycles (0 = legacy instantaneous ODE top-up).
    # Ignored when fixed_injection_mdot or mass_balanced_injection is True.
    injection_avg_cycles: Annotated[int, Field(ge=0, le=100)] = 5

    @model_validator(mode="after")
    def _closed_loop_needs_condenser(self) -> SimulatorConfig:
        if self.closed_loop and not self.condenser.enabled:
            raise ValueError("closed_loop requires condenser.enabled = true")
        # Prefer recycle diameter; fall back to legacy exhaust boundary size
        if self.pipes.exhaust_boundary_diameter_m and self.pipes.recycle_diameter_m == 0.045:
            # keep explicit recycle if user set it; otherwise copy legacy
            pass
        return self

    @model_validator(mode="after")
    def _derive_h2_mdot_from_o2(self) -> SimulatorConfig:
        """When stoich_injection is on, H₂ ṁ/pulse always follow O₂ (load)."""
        if not self.stoich_injection or not self.injections:
            return self
        from noble_loop.injection import sync_stoich_h2_from_o2_injections

        synced = sync_stoich_h2_from_o2_injections(list(self.injections))
        if synced is self.injections:
            return self
        # Only rewrite when values actually change (avoid churn).
        changed = False
        for a, b in zip(self.injections, synced):
            if float(a.mdot_kg_s) != float(b.mdot_kg_s) or float(a.pulse_mass_kg) != float(
                b.pulse_mass_kg
            ):
                changed = True
                break
        if not changed:
            return self
        return self.model_copy(update={"injections": synced})


def load_config(path: str | Path) -> SimulatorConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SimulatorConfig.model_validate(raw)
