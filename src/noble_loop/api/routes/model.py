"""Model explorer property schemas and validation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from noble_loop.api.routes.project import _get_project

router = APIRouter()


class FieldDef(BaseModel):
    key: str
    label: str
    path: str  # dotted path into config or case
    unit: str = ""
    type: str = "number"  # number | text | bool | select
    options: list[str] | None = None
    editable: bool = True
    advanced: bool = False
    description: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    # UI display = stored / scale; commit stores display * scale (e.g. bar ↔ Pa with 1e5)
    scale: float = 1.0


class SectionDef(BaseModel):
    id: str
    title: str
    fields: list[FieldDef] = Field(default_factory=list)


# Aliases so parent tree nodes still show useful editors
_SELECTION_ALIASES: dict[str, str] = {
    "operating": "operating_point",
    "geometry": "geometry_dims",
    "gas_path": "valves",
    "working_fluid": "thermo",
    "system": "meta",
    "cylinders": "engine",
    "results": "operating_point",
    "cases": "operating_point",
    "single_case": "operating_point",
    "sweeps": "operating_point",
    "sweep_full_load": "operating_point",
    "sweep_speed_load_map": "operating_point",
    "sweep_spark_timing": "operating_point",
    "sweep_valve_timing": "valves",
    "sweep_duration_map": "combustion",
    "cylinder_1": "engine",
    "cylinder_2": "engine",
    "cylinder_3": "engine",
    "cylinder_4": "engine",
}


# Selection → property sections
_SECTIONS: dict[str, list[SectionDef]] = {
    "operating_point": [
        SectionDef(
            id="op",
            title="Operating point",
            fields=[
                FieldDef(
                    key="speed_rpm",
                    label="Engine speed",
                    path="engine.speed_rpm",
                    unit="rpm",
                    description="Crankshaft speed for the active case.",
                    min=500,
                    max=8000,
                    step=100,
                ),
                FieldDef(
                    key="m_o2_g_cycle",
                    label="O₂ dose",
                    path="case.m_o2_g_cycle",
                    unit="g/cycle",
                    description=(
                        "O₂ mass injected per engine cycle. "
                        "H₂ = O₂/8 (stoich). ṁ = m × N / 120. "
                        "Full load = 0.78 g/cycle (≡ 13 g/s at 2000 rpm)."
                    ),
                    min=0.05,
                    max=2.0,
                    step=0.05,
                ),
                FieldDef(
                    key="intake_pressure_Pa",
                    label="Loop fill pressure",
                    path="thermo.intake_pressure_Pa",
                    unit="bar",
                    scale=1.0e5,
                    description=(
                        "Closed-loop initial fill pressure (absolute). "
                        "Sub-atmospheric values are allowed."
                    ),
                    min=0.05,
                    max=5.0,
                    step=0.05,
                ),
                FieldDef(
                    key="intake_temperature_K",
                    label="Loop fill temperature",
                    path="thermo.intake_temperature_K",
                    unit="K",
                    description="Closed-loop initial fill temperature.",
                    min=250,
                    max=450,
                    step=5,
                ),
            ],
        )
    ],
    "thermo": [
        SectionDef(
            id="th",
            title="Thermo / fill",
            fields=[
                FieldDef(
                    key="intake_pressure_Pa",
                    label="Intake / loop P",
                    path="thermo.intake_pressure_Pa",
                    unit="bar",
                    scale=1.0e5,
                    min=0.05,
                    max=5.0,
                    step=0.05,
                    description=(
                        "Absolute pressure (stored as Pa). Sub-atmospheric values allowed."
                    ),
                ),
                FieldDef(
                    key="intake_temperature_K",
                    label="Intake / loop T",
                    path="thermo.intake_temperature_K",
                    unit="K",
                    step=5,
                ),
                FieldDef(
                    key="exhaust_pressure_Pa",
                    label="Exhaust P",
                    path="thermo.exhaust_pressure_Pa",
                    unit="bar",
                    scale=1.0e5,
                    min=0.05,
                    max=5.0,
                    step=0.05,
                    advanced=True,
                    description="Absolute pressure (stored as Pa in the model).",
                ),
                FieldDef(
                    key="exhaust_temperature_K",
                    label="Exhaust T",
                    path="thermo.exhaust_temperature_K",
                    unit="K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="mechanism",
                    label="Mechanism name",
                    path="thermo.mechanism",
                    type="text",
                    description="Cantera mechanism filename (e.g. wang_h2.yaml).",
                ),
                FieldDef(
                    key="mechanism_path",
                    label="Mechanism path",
                    path="thermo.mechanism_path",
                    type="text",
                    advanced=True,
                    description="Optional path override; preferred over mechanism name.",
                ),
            ],
        )
    ],
    "pipes": [
        SectionDef(
            id="pipes",
            title="Manifolds / runners",
            fields=[
                FieldDef(
                    key="im_vol",
                    label="Intake manifold volume",
                    path="pipes.intake_manifold_volume_m3",
                    unit="m³",
                    step=0.001,
                ),
                FieldDef(
                    key="em_vol",
                    label="Exhaust manifold volume",
                    path="pipes.exhaust_manifold_volume_m3",
                    unit="m³",
                    step=0.001,
                ),
                FieldDef(
                    key="runner_L",
                    label="Runner length",
                    path="pipes.runner_length_m",
                    unit="m",
                    step=0.01,
                    advanced=True,
                ),
                FieldDef(
                    key="runner_D",
                    label="Runner diameter",
                    path="pipes.runner_diameter_m",
                    unit="m",
                    step=0.001,
                    advanced=True,
                ),
                FieldDef(
                    key="roughness",
                    label="Roughness",
                    path="pipes.roughness_m",
                    unit="m",
                    step=1e-5,
                    advanced=True,
                ),
                FieldDef(
                    key="minor_loss_K",
                    label="Minor loss K",
                    path="pipes.minor_loss_K",
                    unit="–",
                    step=0.1,
                    advanced=True,
                ),
                FieldDef(
                    key="recycle_D",
                    label="Recycle orifice Ø",
                    path="pipes.recycle_diameter_m",
                    unit="m",
                    step=0.001,
                    advanced=True,
                ),
            ],
        )
    ],
    "friction": [
        SectionDef(
            id="fr",
            title="Friction",
            fields=[
                FieldDef(
                    key="imep_fraction",
                    label="FMEP / IMEP fraction",
                    path="friction.imep_fraction",
                    unit="–",
                    step=0.01,
                    min=0,
                    max=1,
                ),
                FieldDef(
                    key="fric_model",
                    label="Friction model",
                    path="friction.model",
                    type="select",
                    options=["chen_flynn", "heywood_power_law", "linear_up", "fixed_fraction"],
                ),
                FieldDef(
                    key="eta_gen",
                    label="Generator efficiency",
                    path="friction.eta_generator",
                    unit="–",
                    step=0.01,
                    min=0.5,
                    max=1.0,
                    advanced=True,
                ),
            ],
        )
    ],
    "geometry_dims": [
        SectionDef(
            id="geo",
            title="Geometry",
            fields=[
                FieldDef(
                    key="bore_m",
                    label="Bore",
                    path="geometry.bore_m",
                    unit="m",
                    min=0.05,
                    max=0.2,
                ),
                FieldDef(
                    key="stroke_m",
                    label="Stroke",
                    path="geometry.stroke_m",
                    unit="m",
                    min=0.05,
                    max=0.2,
                ),
                FieldDef(
                    key="conrod_m",
                    label="Connecting rod",
                    path="geometry.conrod_m",
                    unit="m",
                    min=0.08,
                    max=0.3,
                ),
                FieldDef(
                    key="compression_ratio",
                    label="Compression ratio",
                    path="geometry.compression_ratio",
                    unit="–",
                    min=8,
                    max=20,
                ),
            ],
        )
    ],
    "combustion": [
        SectionDef(
            id="comb",
            title="Combustion",
            fields=[
                FieldDef(
                    key="spark_timing_deg_aTDC",
                    label="Spark timing",
                    path="combustion_placeholder.spark_timing_deg_aTDC",
                    unit="deg aTDC",
                    description="SOC = spark + ignition delay when spark is set.",
                    min=-40,
                    max=20,
                    step=1,
                ),
                FieldDef(
                    key="ignition_delay_degCA",
                    label="Ignition delay",
                    path="combustion_placeholder.ignition_delay_degCA",
                    unit="degCA",
                    advanced=True,
                    step=0.5,
                ),
                FieldDef(
                    key="wiebe_a",
                    label="Wiebe a",
                    path="combustion_placeholder.wiebe_a",
                    unit="–",
                    advanced=True,
                    step=0.1,
                ),
                FieldDef(
                    key="wiebe_m",
                    label="Wiebe m",
                    path="combustion_placeholder.wiebe_m",
                    unit="–",
                    advanced=True,
                    step=0.1,
                ),
                FieldDef(
                    key="duration_deg",
                    label="Fixed duration (fixed_wiebe)",
                    path="combustion_placeholder.duration_deg",
                    unit="degCA",
                    advanced=True,
                    step=1,
                    description="Used when combustion_duration_model is fixed_wiebe.",
                ),
                FieldDef(
                    key="duration_model",
                    label="Duration model",
                    path="combustion_placeholder.combustion_duration_model",
                    type="select",
                    options=["hydrogen_scaled_wiebe", "fixed_wiebe"],
                ),
                FieldDef(
                    key="combustion_zones",
                    label="Combustion zones",
                    path="combustion_placeholder.combustion_zones",
                    type="select",
                    options=["1", "2"],
                    description="2 = unburned+burned (default); 1 = legacy one-zone.",
                ),
                FieldDef(
                    key="soc",
                    label="SOC (if no spark)",
                    path="combustion_placeholder.start_of_combustion_deg",
                    unit="deg aTDC",
                    step=1,
                    advanced=True,
                ),
                FieldDef(
                    key="comb_eff",
                    label="Combustion efficiency",
                    path="combustion_placeholder.combustion_efficiency",
                    unit="–",
                    step=0.01,
                    min=0.5,
                    max=1.0,
                    advanced=True,
                ),
                FieldDef(
                    key="alpha",
                    label="Flame-speed exponent α",
                    path="combustion_placeholder.flame_speed_duration_exponent",
                    unit="–",
                    step=0.05,
                    advanced=True,
                ),
                FieldDef(
                    key="sl_gas",
                    label="Gasoline ref. S_L",
                    path="combustion_placeholder.gasoline_reference_laminar_flame_speed_m_per_s",
                    unit="m/s",
                    step=0.01,
                    advanced=True,
                ),
                FieldDef(
                    key="min_dur",
                    label="Min duration",
                    path="combustion_placeholder.min_combustion_duration_deg",
                    unit="deg",
                    step=0.5,
                    advanced=True,
                ),
                FieldDef(
                    key="max_dur",
                    label="Max duration",
                    path="combustion_placeholder.max_combustion_duration_deg",
                    unit="deg",
                    step=1,
                    advanced=True,
                ),
                FieldDef(
                    key="ai_enabled",
                    label="Enable autoignition",
                    path="autoignition.enabled",
                    type="bool",
                    description=(
                        "Optional Livengood–Wu end-gas knock integral. "
                        "Does not change Wiebe burn duration."
                    ),
                ),
                FieldDef(
                    key="ai_model",
                    label="Autoignition model",
                    path="autoignition.model",
                    type="select",
                    options=["lookup_table", "douaud_eyzat"],
                    description=(
                        "lookup_table = H2/O2/Ar/H2O chemistry τ table; "
                        "douaud_eyzat = gasoline correlation (comparison only)."
                    ),
                ),
            ],
        ),
        SectionDef(
            id="autoignition",
            title="Autoignition options",
            fields=[
                FieldDef(
                    key="ai_table",
                    label="τ table path",
                    path="autoignition.table_path",
                    type="text",
                    description="NPZ table for model=lookup_table.",
                ),
                FieldDef(
                    key="ai_start",
                    label="Integral start",
                    path="autoignition.integral_start",
                    type="select",
                    options=["intake_valve_closure", "spark_timing"],
                ),
                FieldDef(
                    key="ai_oor",
                    label="Out of range",
                    path="autoignition.out_of_range",
                    type="select",
                    options=["error", "clamp"],
                    advanced=True,
                ),
                FieldDef(
                    key="ai_no_ign",
                    label="No-ignition policy",
                    path="autoignition.no_ignition_policy",
                    type="select",
                    options=["infinite_delay", "error"],
                    advanced=True,
                ),
                FieldDef(
                    key="ai_on",
                    label="Octane number (Douaud–Eyzat)",
                    path="autoignition.octane_number",
                    unit="–",
                    min=60,
                    max=120,
                    step=1,
                    advanced=True,
                    description="Used only when Autoignition model = douaud_eyzat.",
                ),
                FieldDef(
                    key="ai_diag",
                    label="Diagnostics logging",
                    path="autoignition.diagnostics",
                    type="bool",
                    advanced=True,
                ),
            ],
        ),
    ],
    "numerics": [
        SectionDef(
            id="num",
            title="Solver",
            fields=[
                FieldDef(
                    key="max_cycles",
                    label="Max cycles",
                    path="numerics.max_cycles",
                    unit="–",
                    min=1,
                    max=200,
                    description="Used for single-case runs and every sweep operating point.",
                ),
                FieldDef(
                    key="ca_step_deg",
                    label="CA step",
                    path="numerics.ca_step_deg",
                    unit="deg",
                    min=0.25,
                    max=4,
                    step=0.25,
                    description="Crank-angle integration step for all simulations.",
                ),
                FieldDef(
                    key="convergence_rel_tol",
                    label="Convergence rel. tol.",
                    path="numerics.convergence_rel_tol",
                    unit="–",
                    advanced=True,
                ),
                FieldDef(
                    key="stop_on_convergence",
                    label="Stop on convergence",
                    path="numerics.stop_on_convergence",
                    type="bool",
                ),
                FieldDef(
                    key="mass_tol",
                    label="Mass residual tol",
                    path="numerics.mass_residual_rel_tol",
                    unit="–",
                    step=1e-5,
                    advanced=True,
                ),
                FieldDef(
                    key="energy_tol",
                    label="Energy residual tol",
                    path="numerics.energy_residual_rel_tol",
                    unit="–",
                    step=0.01,
                    advanced=True,
                ),
                FieldDef(
                    key="ode",
                    label="ODE method",
                    path="numerics.ode_method",
                    type="select",
                    options=["fixed_rk4", "RK23", "RK45"],
                    advanced=True,
                ),
                FieldDef(
                    key="substeps",
                    label="Fixed substeps",
                    path="numerics.fixed_substeps",
                    unit="–",
                    min=1,
                    max=20,
                    step=1,
                    advanced=True,
                ),
            ],
        )
    ],
    "heat_transfer": [
        SectionDef(
            id="ht",
            title="Heat transfer",
            fields=[
                FieldDef(
                    key="cylinder_model",
                    label="Cylinder HT model",
                    path="heat_transfer.cylinder_model",
                    unit="-",
                    type="select",
                    options=["constant", "woschni"],
                    description="constant-h Newton cooling or Woschni correlation.",
                ),
                FieldDef(
                    key="cylinder_Tw_K",
                    label="Cylinder wall T",
                    path="heat_transfer.cylinder_Tw_K",
                    unit="K",
                    description="Fixed cylinder wall temperature.",
                ),
                FieldDef(
                    key="cylinder_h_W_m2K",
                    label="Cylinder h (constant)",
                    path="heat_transfer.cylinder_h_W_m2K",
                    unit="W/m²K",
                    description="Used when cylinder_model=constant; fallback scale.",
                ),
                FieldDef(
                    key="woschni_C1_combustion",
                    label="Woschni C1 (combustion)",
                    path="heat_transfer.woschni_C1_combustion",
                    unit="-",
                    advanced=True,
                ),
                FieldDef(
                    key="woschni_C2_combustion",
                    label="Woschni C2 (combustion)",
                    path="heat_transfer.woschni_C2_combustion",
                    unit="m/(s·K)",
                    advanced=True,
                ),
                FieldDef(
                    key="intake_manifold_Tw_K",
                    label="IM wall T",
                    path="heat_transfer.intake_manifold_Tw_K",
                    unit="K",
                    advanced=True,
                ),
                FieldDef(
                    key="exhaust_manifold_Tw_K",
                    label="EM wall T",
                    path="heat_transfer.exhaust_manifold_Tw_K",
                    unit="K",
                    advanced=True,
                ),
                FieldDef(
                    key="im_h",
                    label="IM h",
                    path="heat_transfer.intake_manifold_h_W_m2K",
                    unit="W/m²K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="em_h",
                    label="EM h",
                    path="heat_transfer.exhaust_manifold_h_W_m2K",
                    unit="W/m²K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="ir_Tw",
                    label="Intake runner Tw",
                    path="heat_transfer.intake_runner_Tw_K",
                    unit="K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="er_Tw",
                    label="Exhaust runner Tw",
                    path="heat_transfer.exhaust_runner_Tw_K",
                    unit="K",
                    step=5,
                    advanced=True,
                ),
            ],
        )
    ],
    "valves": [
        SectionDef(
            id="iv",
            title="Intake valve",
            fields=[
                FieldDef(
                    key="iv_open",
                    label="IVO",
                    path="valves.intake.open_deg",
                    unit="deg",
                ),
                FieldDef(
                    key="iv_close",
                    label="IVC",
                    path="valves.intake.close_deg",
                    unit="deg",
                ),
                FieldDef(
                    key="iv_lift",
                    label="Max lift",
                    path="valves.intake.max_lift_m",
                    unit="m",
                ),
                FieldDef(
                    key="iv_diam",
                    label="Diameter (equiv.)",
                    path="valves.intake.diameter_m",
                    unit="m",
                    step=0.001,
                ),
                FieldDef(
                    key="iv_cd",
                    label="Discharge coeff.",
                    path="valves.intake.discharge_coefficient",
                    unit="–",
                    step=0.01,
                    min=0.1,
                    max=1.5,
                ),
                FieldDef(
                    key="iv_lash",
                    label="Lash",
                    path="valves.intake.lash_m",
                    unit="m",
                    step=1e-5,
                    advanced=True,
                ),
                FieldDef(
                    key="iv_ramp",
                    label="Open ramp fraction",
                    path="valves.intake.open_ramp_fraction",
                    unit="–",
                    step=0.01,
                    advanced=True,
                ),
                FieldDef(
                    key="iv_dwell",
                    label="Dwell fraction",
                    path="valves.intake.dwell_fraction",
                    unit="–",
                    step=0.01,
                    advanced=True,
                ),
            ],
        ),
        SectionDef(
            id="ev",
            title="Exhaust valve",
            fields=[
                FieldDef(
                    key="ev_open",
                    label="EVO",
                    path="valves.exhaust.open_deg",
                    unit="deg",
                ),
                FieldDef(
                    key="ev_close",
                    label="EVC",
                    path="valves.exhaust.close_deg",
                    unit="deg",
                ),
                FieldDef(
                    key="ev_lift",
                    label="Max lift",
                    path="valves.exhaust.max_lift_m",
                    unit="m",
                    step=0.0005,
                ),
                FieldDef(
                    key="ev_diam",
                    label="Diameter (equiv.)",
                    path="valves.exhaust.diameter_m",
                    unit="m",
                    step=0.001,
                ),
                FieldDef(
                    key="ev_cd",
                    label="Discharge coeff.",
                    path="valves.exhaust.discharge_coefficient",
                    unit="–",
                    step=0.01,
                    min=0.1,
                    max=1.5,
                ),
                FieldDef(
                    key="ev_lash",
                    label="Lash",
                    path="valves.exhaust.lash_m",
                    unit="m",
                    step=1e-5,
                    advanced=True,
                ),
            ],
        ),
    ],
    "condenser": [
        SectionDef(
            id="cd",
            title="Condenser",
            fields=[
                FieldDef(
                    key="enabled",
                    label="Enabled",
                    path="condenser.enabled",
                    type="bool",
                ),
                FieldDef(
                    key="volume_m3",
                    label="Volume",
                    path="condenser.volume_m3",
                    unit="m³",
                ),
                FieldDef(
                    key="Tw_K",
                    label="Wall temperature",
                    path="condenser.Tw_K",
                    unit="K",
                ),
                FieldDef(
                    key="wall_area",
                    label="Wall area",
                    path="condenser.wall_area_m2",
                    unit="m²",
                    step=0.05,
                ),
                FieldDef(
                    key="cd_h",
                    label="Heat-transfer coeff.",
                    path="condenser.h_W_m2K",
                    unit="W/m²K",
                    step=10,
                    advanced=True,
                ),
                FieldDef(
                    key="tau",
                    label="Time constant",
                    path="condenser.time_constant_s",
                    unit="s",
                    step=0.01,
                    advanced=True,
                ),
                FieldDef(
                    key="eff",
                    label="Efficiency",
                    path="condenser.efficiency",
                    unit="–",
                    step=0.01,
                    min=0,
                    max=1,
                    advanced=True,
                ),
                FieldDef(
                    key="check",
                    label="EM→CD check valve",
                    path="condenser.em_to_condenser_check_valve",
                    type="bool",
                    advanced=True,
                ),
            ],
        )
    ],
    "engine": [
        SectionDef(
            id="eng",
            title="Engine",
            fields=[
                FieldDef(
                    key="n_cylinders",
                    label="Cylinders",
                    path="engine.n_cylinders",
                    unit="–",
                    editable=False,
                    description="Fixed for this model topology.",
                ),
                FieldDef(
                    key="speed_rpm",
                    label="Speed",
                    path="engine.speed_rpm",
                    unit="rpm",
                ),
            ],
        )
    ],
    "meta": [
        SectionDef(
            id="meta",
            title="Project meta",
            fields=[
                FieldDef(key="name", label="Config name", path="meta.name", type="text"),
                FieldDef(key="desc", label="Description", path="meta.description", type="text"),
                FieldDef(key="ver", label="Version", path="meta.version", type="text", advanced=True),
            ],
        )
    ],
    "closed_loop": [
        SectionDef(
            id="loop",
            title="Loop topology",
            fields=[
                FieldDef(key="closed", label="Closed loop", path="closed_loop", type="bool"),
                FieldDef(
                    key="stoich",
                    label="Stoich H₂ from O₂",
                    path="stoich_injection",
                    type="bool",
                    description="When on, H₂ ṁ is always ṁ_O₂ / stoich (users set O₂ only).",
                ),
                FieldDef(key="fixed_mdot", label="Fixed injection ṁ", path="fixed_injection_mdot", type="bool"),
                FieldDef(
                    key="mass_bal",
                    label="Mass-balanced injection",
                    path="mass_balanced_injection",
                    type="bool",
                    advanced=True,
                ),
                FieldDef(
                    key="avg_cyc",
                    label="Injection avg cycles",
                    path="injection_avg_cycles",
                    unit="–",
                    min=0,
                    max=100,
                    step=1,
                    advanced=True,
                ),
            ],
        )
    ],
    "injections": [
        SectionDef(
            id="inj_h2",
            title="H₂ injector",
            fields=[
                FieldDef(key="h2_en", label="Enabled", path="injections.0.enabled", type="bool"),
                FieldDef(
                    key="h2_tgt",
                    label="Location",
                    path="injections.0.target",
                    type="select",
                    options=["intake_manifold", "intake_runner", "in_cylinder"],
                    description="Where gaseous H₂ is introduced.",
                ),
                FieldDef(
                    key="h2_mdot",
                    label="ṁ H₂",
                    path="injections.0.mdot_kg_s",
                    unit="kg/s",
                    step=1e-5,
                    description=(
                        "When stoich H₂-from-O₂ is on (default), this is derived as ṁ_O₂ / stoich "
                        "and not editable."
                    ),
                ),
                FieldDef(
                    key="h2_T",
                    label="Temperature",
                    path="injections.0.temperature_K",
                    unit="K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="h2_pstart",
                    label="Pulse start",
                    path="injections.0.pulse_start_deg",
                    unit="degCA",
                    step=5,
                    description="Local CA when location is intake_runner / in_cylinder (TDC=0).",
                ),
                FieldDef(
                    key="h2_pdur",
                    label="Pulse duration",
                    path="injections.0.pulse_duration_deg",
                    unit="degCA",
                    step=1,
                    description="Required for cylinder-connected injection; continuous ṁ is converted to pulse mass.",
                ),
            ],
        ),
        SectionDef(
            id="inj_o2",
            title="O₂ injector",
            fields=[
                FieldDef(key="o2_en", label="Enabled", path="injections.1.enabled", type="bool"),
                FieldDef(
                    key="o2_tgt",
                    label="Location",
                    path="injections.1.target",
                    type="select",
                    options=["intake_manifold", "intake_runner", "in_cylinder"],
                ),
                FieldDef(
                    key="o2_mdot",
                    label="ṁ O₂",
                    path="injections.1.mdot_kg_s",
                    unit="kg/s",
                    step=1e-4,
                    description=(
                        "Load input. When stoich_injection is on, H₂ ṁ is set to ṁ_O₂ / stoich automatically."
                    ),
                ),
                FieldDef(
                    key="o2_T",
                    label="Temperature",
                    path="injections.1.temperature_K",
                    unit="K",
                    step=5,
                    advanced=True,
                ),
                FieldDef(
                    key="o2_pstart",
                    label="Pulse start",
                    path="injections.1.pulse_start_deg",
                    unit="degCA",
                    step=5,
                ),
                FieldDef(
                    key="o2_pdur",
                    label="Pulse duration",
                    path="injections.1.pulse_duration_deg",
                    unit="degCA",
                    step=1,
                ),
            ],
        ),
        SectionDef(
            id="inj_water",
            title="Liquid water (per cylinder)",
            fields=[
                FieldDef(
                    key="w_en",
                    label="Enabled",
                    path="water_injection.enabled",
                    type="bool",
                ),
                FieldDef(
                    key="w_T",
                    label="Liquid T",
                    path="water_injection.temperature_K",
                    unit="K",
                    step=1,
                ),
                FieldDef(
                    key="w_pulse",
                    label="Pulse mass",
                    path="water_injection.pulse_mass_kg",
                    unit="kg/cyl",
                    step=1e-6,
                    description="Liquid mass injected per cylinder per pulse.",
                ),
                FieldDef(
                    key="w_start",
                    label="Pulse start",
                    path="water_injection.pulse_start_deg",
                    unit="degCA",
                    step=5,
                ),
                FieldDef(
                    key="w_dur",
                    label="Pulse duration",
                    path="water_injection.pulse_duration_deg",
                    unit="degCA",
                    step=1,
                ),
                FieldDef(
                    key="w_tau",
                    label="Evaporation τ",
                    path="water_injection.evaporation_time_constant_s",
                    unit="s",
                    step=0.001,
                    advanced=True,
                ),
            ],
        ),
    ],
    "valve_timing_opt": [
        SectionDef(
            id="vto",
            title="Valve-timing seeker",
            fields=[
                FieldDef(key="vto_en", label="Enabled", path="valve_timing_opt.enabled", type="bool"),
                FieldDef(
                    key="vto_obj",
                    label="Objective",
                    path="valve_timing_opt.objective",
                    type="select",
                    options=["indicated_efficiency", "brake_efficiency"],
                ),
                FieldDef(
                    key="vto_mode",
                    label="Mode",
                    path="valve_timing_opt.mode",
                    type="select",
                    options=["fixed_duration", "independent_events"],
                    advanced=True,
                ),
                FieldDef(
                    key="vto_warm",
                    label="Warmup cycles",
                    path="valve_timing_opt.warmup_cycles",
                    unit="–",
                    min=0,
                    max=200,
                    step=1,
                ),
            ],
        )
    ],
}


@router.get("/properties/{selection_id}")
def properties_for_selection(selection_id: str) -> dict[str, Any]:
    resolved = _SELECTION_ALIASES.get(selection_id, selection_id)
    sections = _SECTIONS.get(resolved)
    if sections is None:
        return {
            "selection_id": selection_id,
            "sections": [
                SectionDef(
                    id="info",
                    title=selection_id.replace("_", " ").title(),
                    fields=[],
                ).model_dump()
            ],
            "hint": "Select Operating conditions → Speed / load, Combustion, Geometry, or Numerics to edit parameters.",
        }
    # H₂ ṁ is locked while stoich_injection is on (default product behaviour).
    dumped = [s.model_dump() for s in sections]
    try:
        proj = _get_project()
        stoich = bool(getattr(proj.config, "stoich_injection", True))
    except Exception:  # noqa: BLE001
        stoich = True
    if resolved == "injections":
        for sec in dumped:
            for fld in sec.get("fields") or []:
                if fld.get("key") == "h2_mdot":
                    if stoich:
                        fld["editable"] = False
                        fld["label"] = "ṁ H₂ (from O₂)"
                        fld["description"] = (
                            "Derived as ṁ_O₂ / stoich (≈8). Not user-editable — set O₂ instead."
                        )
                    else:
                        fld["editable"] = True
                        fld["label"] = "ṁ H₂"
    return {
        "selection_id": selection_id,
        "resolved_id": resolved,
        "sections": dumped,
    }


class ValidateRequest(BaseModel):
    config_patch: dict[str, Any] | None = None


@router.post("/validate")
def validate_model(body: ValidateRequest) -> dict[str, Any]:
    """Validate current (optionally patched) config before Run."""
    from noble_loop.config import SimulatorConfig

    proj = _get_project()
    data = proj.config.model_dump(mode="python")
    if body.config_patch:
        for k, v in body.config_patch.items():
            if isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k] = {**data[k], **v}
            else:
                data[k] = v
    errors: list[dict[str, str]] = []
    try:
        SimulatorConfig.model_validate(data)
    except Exception as exc:  # noqa: BLE001
        errors.append({"path": "config", "message": str(exc)})
    # Operating sanity
    case = next((c for c in proj.cases if c.id == proj.active_case_id), None)
    if case is not None:
        dose = case.m_o2_g_cycle
        rate = case.mdot_o2_g_s
        if dose is not None and dose <= 0:
            errors.append({"path": "case.m_o2_g_cycle", "message": "O₂ dose must be > 0"})
        if dose is None and rate is not None and rate <= 0:
            errors.append({"path": "case.mdot_o2_g_s", "message": "O₂ rate must be > 0"})
    return {"valid": len(errors) == 0, "errors": errors}
