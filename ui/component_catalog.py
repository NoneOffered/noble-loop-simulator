"""Component definitions for the interactive engine explorer UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from noble_loop.config import SimulatorConfig


@dataclass(frozen=True)
class SeriesSpec:
    """One plotted series from cycle.csv (column name + display label)."""

    column: str
    label: str
    scale: float = 1.0
    unit: str = ""


@dataclass
class ComponentDef:
    id: str
    label: str
    kind: str  # manifold | cylinder | valve | runner | boundary | combustion | crank | numerics
    blurb: str
    params_fn: Callable[[SimulatorConfig], dict[str, Any]]
    series: list[SeriesSpec] = field(default_factory=list)
    extra_images: list[tuple[str, str]] = field(default_factory=list)  # (file, caption)


def _fmt_pa(p: float) -> str:
    return f"{p/1e5:.3f} bar ({p:.0f} Pa)"


def _fmt_m(m: float) -> str:
    if m >= 0.01:
        return f"{m*1e3:.2f} mm"
    return f"{m*1e6:.1f} µm"


def _species_list(cfg: SimulatorConfig) -> list[str]:
    if cfg.thermo.tracked_species:
        return list(cfg.thermo.tracked_species)
    return list(cfg.thermo.intake_composition.keys())


def _y_series(prefix: str, cfg: SimulatorConfig) -> list[SeriesSpec]:
    return [SeriesSpec(f"Y_{prefix}_{sp}", f"Y {sp}", unit="-") for sp in _species_list(cfg)]


def build_catalog(cfg: SimulatorConfig) -> dict[str, ComponentDef]:
    """All clickable engine components keyed by id."""
    phases = cfg.engine.firing_phases_deg

    items: list[ComponentDef] = [
        ComponentDef(
            id="intake_manifold",
            label="Intake manifold",
            kind="manifold",
            blurb="Shared 0-D CV: H2/O2 injectors (configurable location) + recycle. Initial P = loop fill.",
            params_fn=lambda c: {
                "volume_L": c.pipes.intake_manifold_volume_m3 * 1e3,
                "wall_T_K": c.heat_transfer.intake_manifold_Tw_K,
                "h_W_m2K": c.heat_transfer.intake_manifold_h_W_m2K,
                "initial_P": _fmt_pa(c.thermo.intake_pressure_Pa),
                "initial_T_K": c.thermo.intake_temperature_K,
                "initial_X": dict(c.thermo.intake_composition),
                "recycle_diameter_m": c.pipes.recycle_diameter_m,
            },
            series=[
                SeriesSpec("P_im_Pa", "Pressure", scale=1e-5, unit="bar"),
                SeriesSpec("T_im_K", "Temperature", unit="K"),
                *[
                    SeriesSpec(f"mdot_inj_{i.id}_kg_s", f"Inj {i.id}", unit="kg/s")
                    for i in cfg.injections
                    if i.enabled and i.target == "intake_manifold"
                ],
                *_y_series("im", cfg),
            ],
            extra_images=[
                ("manifold_pressure.png", "Cycle-mean IM / EM pressures"),
                ("compositions.png", "Local compositions (all CVs)"),
                ("composition_stack.png", "Composition stack (cyl1 / IM / EM)"),
            ],
        ),
        ComponentDef(
            id="exhaust_manifold",
            label="Exhaust manifold",
            kind="manifold",
            blurb="Shared 0-D CV collecting exhaust runners. Initial P = loop fill (same as IM).",
            params_fn=lambda c: {
                "volume_L": c.pipes.exhaust_manifold_volume_m3 * 1e3,
                "wall_T_K": c.heat_transfer.exhaust_manifold_Tw_K,
                "h_W_m2K": c.heat_transfer.exhaust_manifold_h_W_m2K,
                "initial_P": _fmt_pa(c.thermo.exhaust_pressure_Pa),
                "initial_T_K": c.thermo.exhaust_temperature_K,
                "composition": dict(c.thermo.exhaust_composition or c.thermo.intake_composition),
            },
            series=[
                SeriesSpec("P_em_Pa", "Pressure", scale=1e-5, unit="bar"),
                SeriesSpec("T_em_K", "Temperature", unit="K"),
                *_y_series("em", cfg),
            ],
            extra_images=[
                ("manifold_pressure.png", "Cycle-mean IM / EM / condenser pressures"),
                ("convergence.png", "Convergence (state + η_i + IVC/EVO + mean P)"),
                ("compositions.png", "Local compositions (all CVs)"),
                ("composition_stack.png", "Composition stack (cyl1 / IM / EM)"),
            ],
        ),
        ComponentDef(
            id="condenser",
            label="Condenser",
            kind="manifold",
            blurb="Perfect H2O stripper after the EM; dry gas recycles to the intake manifold.",
            params_fn=lambda c: {
                "enabled": getattr(getattr(c, "condenser", None), "enabled", False),
                "volume_L": getattr(getattr(c, "condenser", None), "volume_m3", 0.0) * 1e3,
                "wall_area_m2": getattr(getattr(c, "condenser", None), "wall_area_m2", None),
                "Tw_K": getattr(getattr(c, "condenser", None), "Tw_K", None),
                "h_W_m2K": getattr(getattr(c, "condenser", None), "h_W_m2K", None),
                "time_constant_s": getattr(getattr(c, "condenser", None), "time_constant_s", None),
                "efficiency": getattr(getattr(c, "condenser", None), "efficiency", None),
                "water_species": getattr(getattr(c, "condenser", None), "water_species", "H2O"),
                "recycle_diameter_m": c.pipes.recycle_diameter_m,
            },
            series=[
                SeriesSpec("P_cd_Pa", "Pressure", scale=1e-5, unit="bar"),
                SeriesSpec("T_cd_K", "Temperature", unit="K"),
                SeriesSpec("mdot_condensate_kg_s", "Condensate ṁ", unit="kg/s"),
                *_y_series("cd", cfg),
            ],
            extra_images=[
                ("condensate_mdot.png", "Liquid H2O knockout rate"),
                ("injection_vs_condensate.png", "Injection vs condensate removed (per cycle)"),
                ("compositions.png", "Local compositions (all CVs)"),
                ("composition_stack.png", "Composition stack"),
            ],
        ),
        ComponentDef(
            id="intake_runners",
            label="Intake runners",
            kind="runner",
            blurb="Lumped compressible runners (one per cylinder) from IM → intake valve, with duct wall heat transfer.",
            params_fn=lambda c: {
                "length_m": c.pipes.runner_length_m,
                "diameter_m": c.pipes.runner_diameter_m,
                "roughness_m": c.pipes.roughness_m,
                "minor_loss_K": c.pipes.minor_loss_K,
                "wall_T_K": c.heat_transfer.intake_runner_Tw_K,
                "h_W_m2K": c.heat_transfer.intake_runner_h_W_m2K,
                "count": c.engine.n_cylinders,
            },
            series=[
                SeriesSpec("mdot_int1", "ṁ cyl1", unit="kg/s"),
                SeriesSpec("mdot_int2", "ṁ cyl2", unit="kg/s"),
                SeriesSpec("mdot_int3", "ṁ cyl3", unit="kg/s"),
                SeriesSpec("mdot_int4", "ṁ cyl4", unit="kg/s"),
            ],
        ),
        ComponentDef(
            id="exhaust_runners",
            label="Exhaust runners",
            kind="runner",
            blurb="Lumped runners (shorter / slightly smaller) from exhaust valve → EM, with duct wall heat transfer.",
            params_fn=lambda c: {
                "length_m": c.pipes.runner_length_m * 0.8,
                "diameter_m": c.pipes.runner_diameter_m * 0.9,
                "roughness_m": c.pipes.roughness_m,
                "minor_loss_K": c.pipes.minor_loss_K,
                "wall_T_K": c.heat_transfer.exhaust_runner_Tw_K,
                "h_W_m2K": c.heat_transfer.exhaust_runner_h_W_m2K,
                "count": c.engine.n_cylinders,
            },
            series=[
                SeriesSpec("mdot_exh1", "ṁ cyl1", unit="kg/s"),
                SeriesSpec("mdot_exh2", "ṁ cyl2", unit="kg/s"),
                SeriesSpec("mdot_exh3", "ṁ cyl3", unit="kg/s"),
                SeriesSpec("mdot_exh4", "ṁ cyl4", unit="kg/s"),
            ],
        ),
        ComponentDef(
            id="intake_valve",
            label="Intake valves",
            kind="valve",
            blurb="OHC cycloidal lift (+ lash). Compressible bidirectional orifice flow.",
            params_fn=lambda c: {
                "IVO_deg": c.valves.intake.open_deg,
                "IVC_deg": c.valves.intake.close_deg,
                "max_lift": _fmt_m(c.valves.intake.max_lift_m),
                "diameter_m": c.valves.intake.diameter_m,
                "Cd": c.valves.intake.discharge_coefficient,
                "lift_model": c.valves.intake.lift_model,
                "lash": _fmt_m(c.valves.intake.lash_m),
                "open_ramp_fraction": c.valves.intake.open_ramp_fraction,
                "dwell_fraction": c.valves.intake.dwell_fraction,
            },
            series=[
                SeriesSpec("mdot_int1", "ṁ through IV (cyl1)", unit="kg/s"),
            ],
            extra_images=[("four_cylinder_event_diagram.png", "Valve / firing event diagram")],
        ),
        ComponentDef(
            id="exhaust_valve",
            label="Exhaust valves",
            kind="valve",
            blurb="OHC cycloidal lift (+ lash). Compressible bidirectional orifice flow.",
            params_fn=lambda c: {
                "EVO_deg": c.valves.exhaust.open_deg,
                "EVC_deg": c.valves.exhaust.close_deg,
                "max_lift": _fmt_m(c.valves.exhaust.max_lift_m),
                "diameter_m": c.valves.exhaust.diameter_m,
                "Cd": c.valves.exhaust.discharge_coefficient,
                "lift_model": c.valves.exhaust.lift_model,
                "lash": _fmt_m(c.valves.exhaust.lash_m),
                "open_ramp_fraction": c.valves.exhaust.open_ramp_fraction,
                "dwell_fraction": c.valves.exhaust.dwell_fraction,
            },
            series=[
                SeriesSpec("mdot_exh1", "ṁ through EV (cyl1)", unit="kg/s"),
            ],
            extra_images=[("four_cylinder_event_diagram.png", "Valve / firing event diagram")],
        ),
        ComponentDef(
            id="combustion",
            label="Combustion (Wiebe)",
            kind="combustion",
            blurb=(
                "One-zone Wiebe MFB closed-cycle heat release (IVC→EVO). "
                "hydrogen_scaled_wiebe uses data/flame_speed/… CSV + relative TKE; "
                "gasoline reference SL is fixed at 0.40 m/s."
            ),
            params_fn=lambda c: {
                "duration_model": c.combustion_placeholder.combustion_duration_model,
                "wiebe_a": c.combustion_placeholder.wiebe_a,
                "wiebe_m": c.combustion_placeholder.wiebe_m,
                "SOC_deg_aTDC": c.combustion_placeholder.resolved_soc_deg_aTDC(),
                "reference_duration_deg": c.combustion_placeholder.duration_deg,
                "combustion_efficiency": c.combustion_placeholder.combustion_efficiency,
                "phi": c.combustion_placeholder.equivalence_ratio,
                "fuel_species": c.combustion_placeholder.fuel_species,
                "LHV_MJ_per_kg": c.combustion_placeholder.LHV_J_per_kg / 1e6,
                "stoich_AFR": c.combustion_placeholder.stoichiometric_AFR,
                "gasoline_ref_SL_m_s": 0.40,
                "flame_speed_table": c.combustion_placeholder.flame_speed_table_csv,
                "autoignition_enabled": c.autoignition.enabled,
                "autoignition_model": c.autoignition.model,
            },
            extra_images=[
                ("wiebe_mfb.png", "Wiebe MFB / HRR as run (last-cycle SOC & Δθ)"),
                (
                    "flame_speed_burn_duration.png",
                    "Ambient S_L and burn duration vs cycle",
                ),
                ("autoignition_delay.png", "End-gas ignition delay τ vs CA"),
                ("livengood_wu.png", "Livengood–Wu integral I vs CA"),
                ("cylinder_heat_transfer.png", "Cylinder wall heat transfer vs CA"),
            ],
        ),
        ComponentDef(
            id="crankshaft",
            label="Crankshaft / firing",
            kind="crank",
            blurb="Four-stroke phasing. Local CA = global − phase (mod 720°).",
            params_fn=lambda c: {
                "speed_rpm": c.engine.speed_rpm,
                "cycle_degrees": c.engine.cycle_degrees,
                "firing_order": " → ".join(str(i) for i in c.engine.firing_order),
                "phases_deg": {str(k): v for k, v in c.engine.firing_phases_deg.items()},
                "bore_mm": c.geometry.bore_m * 1e3,
                "stroke_mm": c.geometry.stroke_m * 1e3,
                "conrod_mm": c.geometry.conrod_m * 1e3,
                "compression_ratio": c.geometry.compression_ratio,
            },
            extra_images=[
                ("engine_layout.png", "Engine layout schematic"),
                ("four_cylinder_event_diagram.png", "Event diagram"),
            ],
        ),
        ComponentDef(
            id="friction",
            label="Friction (FMEP)",
            kind="numerics",
            blurb=(
                "Chen–Flynn FMEP vs mean piston speed. "
                "BMEP = IMEP − FMEP; IMEP = CMEP + PMEP from simulation."
            ),
            params_fn=lambda c: {
                "model": c.friction.model,
                "c0_bar": c.friction.c0_bar,
                "c1_bar_per_m_s": c.friction.c1_bar_per_m_s,
                "c2_bar_per_m_s2": c.friction.c2_bar_per_m_s2,
                "k_imep": c.friction.k_imep,
                "eta_generator": c.friction.eta_generator,
            },
            extra_images=[("engine_kpis.png", "IMEP / FMEP / BMEP and power cascade")],
        ),
        ComponentDef(
            id="numerics",
            label="Numerics / solver",
            kind="numerics",
            blurb="Crank-angle marching with fixed RK4 (default) or SciPy adaptive ODE substeps.",
            params_fn=lambda c: {
                "ca_step_deg": c.numerics.ca_step_deg,
                "max_cycles": c.numerics.max_cycles,
                "convergence_rel_tol": c.numerics.convergence_rel_tol,
                "mass_residual_rel_tol": c.numerics.mass_residual_rel_tol,
                "ode_method": c.numerics.ode_method,
                "ode_rtol": c.numerics.ode_rtol,
                "ode_atol": c.numerics.ode_atol,
                "fixed_substeps": c.numerics.fixed_substeps,
            },
            extra_images=[
                ("convergence.png", "Cycle-to-cycle convergence + η_i + IVC/EVO + mean P"),
                ("manifold_pressure.png", "Cycle-mean manifold pressures"),
            ],
        ),
        ComponentDef(
            id="thermo",
            label="Thermo / kinetics / injectors",
            kind="thermo",
            blurb=(
                "Wang–Slavinskaya–Haidn 2022 H₂ Cantera mechanism (kinetics + thermo; AR included). "
                "Inject O2, H2, or water into ports, manifolds, or cylinders."
            ),
            params_fn=lambda c: {
                "mechanism": c.thermo.mechanism,
                "mechanism_path": c.thermo.mechanism_path,
                "tracked_species": c.thermo.tracked_species,
                "intake_X": dict(c.thermo.intake_composition),
                "exhaust_X": dict(c.thermo.exhaust_composition or {}),
                "n_injectors": len(c.injections),
                "injectors_enabled": [i.id for i in c.injections if i.enabled],
                "injector_targets": {
                    i.id: f"{i.target} mdot={i.mdot_kg_s} pulse={i.pulse_mass_kg}"
                    for i in c.injections
                },
            },
            series=[
                SeriesSpec(f"mdot_inj_{i.id}_kg_s", f"Inj {i.id}", unit="kg/s")
                for i in cfg.injections
                if i.enabled
            ],
            extra_images=[("injection_mdot.png", "Injector mass flows")],
        ),
    ]

    for cid in sorted(phases.keys()):
        inj_series = [
            SeriesSpec(f"mdot_inj_{i.id}_kg_s", f"Inj {i.id}", unit="kg/s")
            for i in cfg.injections
            if i.enabled and i.target == f"cylinder_{cid}"
        ]
        items.append(
            ComponentDef(
                id=f"cylinder_{cid}",
                label=f"Cylinder {cid}",
                kind="cylinder",
                blurb=(
                    f"Variable-volume CV. Firing phase {phases[cid]:.0f}°. "
                    "IVC→EVO handed to closed-cycle (Wiebe / motored)."
                ),
                params_fn=lambda c, _cid=cid: {
                    "cylinder_id": _cid,
                    "firing_phase_deg": c.engine.firing_phases_deg[_cid],
                    "firing_rank": c.engine.firing_order.index(_cid) + 1,
                    "bore_mm": c.geometry.bore_m * 1e3,
                    "stroke_mm": c.geometry.stroke_m * 1e3,
                    "conrod_mm": c.geometry.conrod_m * 1e3,
                    "compression_ratio": c.geometry.compression_ratio,
                    "wall_T_K": c.heat_transfer.cylinder_Tw_K,
                    "h_W_m2K": c.heat_transfer.cylinder_h_W_m2K,
                    "IVO_IVC": f"{c.valves.intake.open_deg} → {c.valves.intake.close_deg}°",
                    "EVO_EVC": f"{c.valves.exhaust.open_deg} → {c.valves.exhaust.close_deg}°",
                },
                series=[
                    SeriesSpec(f"P_cyl{cid}_Pa", "Pressure", scale=1e-5, unit="bar"),
                    SeriesSpec(f"T_cyl{cid}_K", "Temperature", unit="K"),
                    SeriesSpec(f"m_cyl{cid}_kg", "Mass", unit="kg"),
                    SeriesSpec(f"mdot_int{cid}", "Intake ṁ", unit="kg/s"),
                    SeriesSpec(f"mdot_exh{cid}", "Exhaust ṁ", unit="kg/s"),
                    *inj_series,
                    *_y_series(f"cyl{cid}", cfg),
                ],
                extra_images=[
                    ("pv_diagram.png", "p–V diagram (all cylinders)"),
                    ("injection_mdot.png", "Injector mass flows"),
                    ("compositions.png", "Local compositions (all CVs)"),
                    ("composition_stack.png", "Composition stack (cyl1 / IM / EM)"),
                    ("cylinder_heat_transfer.png", "Cylinder wall heat transfer vs CA"),
                    ("autoignition_delay.png", "End-gas ignition delay τ vs CA"),
                    ("livengood_wu.png", "Livengood–Wu integral I vs CA"),
                ],
            )
        )

    return {c.id: c for c in items}


KIND_COLORS = {
    "boundary": "#5b7c99",
    "manifold": "#3d6b8c",
    "runner": "#6a8f71",
    "cylinder": "#4a4a4a",
    "valve": "#8b6b4a",
    "combustion": "#8b4513",
    "crank": "#5a5a6e",
    "numerics": "#666666",
    "thermo": "#5b4b8a",
}
