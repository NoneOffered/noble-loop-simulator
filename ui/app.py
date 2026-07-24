"""
Interactive Streamlit UI for the noble-loop gas-exchange simulator.

Three-column shell: Controls · Workspace · Results (sticky Run log at bottom).
Workspace tabs: Dashboard · Single point · Explore · Full-load curve · Speed–load map · Valve timing

    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from noble_loop.plotting import apply_theme, chart_caption, CHART_BY_FILENAME, CHARTS

apply_theme()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Plotly frame width inside the centre workspace column (keeps panel aspect).
WORKSPACE_CHART_WIDTH_PX = 720
# Larger frames for full-load curve + speed–load map (2x2 / contour).
SWEEP_CHART_WIDTH_PX = 1100


def _init_loop_fill_defaults(cfg) -> None:
    from ui.sweep_runner import intake_pressure_bar, intake_temperature_celsius

    if "system_P_bar" not in st.session_state:
        legacy = st.session_state.get("intake_P_bar")
        st.session_state["system_P_bar"] = (
            legacy if legacy is not None else intake_pressure_bar(cfg.thermo.intake_pressure_Pa)
        )
    if "system_T_C" not in st.session_state:
        legacy = st.session_state.get("intake_T_C")
        st.session_state["system_T_C"] = (
            legacy
            if legacy is not None
            else intake_temperature_celsius(cfg.thermo.intake_temperature_K)
        )


def _render_loop_fill_inputs(cfg) -> tuple[float, float]:
    """Closed-loop uniform initial fill (P, T). Returns (Pa, K)."""
    from ui.sweep_runner import (
        intake_pressure_from_bar,
        intake_temperature_from_celsius,
    )

    _init_loop_fill_defaults(cfg)
    st.subheader("Loop fill")
    # Defaults live in session_state only — do not also pass value= (Streamlit warns/conflicts).
    P_bar = st.number_input(
        "System pressure [bar abs]",
        min_value=0.05,
        max_value=5.0,
        step=0.05,
        key="system_P_bar",
        help=(
            "Uniform initial fill pressure for the sealed closed loop "
            "(manifolds, condenser, cylinders). Default ~1.013 bar. "
            "Sub-atmospheric values are allowed. "
            "Initial composition is pure argon; O₂/H₂ enter via injectors."
        ),
    )
    T_C = st.number_input(
        "Fill temperature [°C]",
        min_value=-40.0,
        max_value=150.0,
        step=1.0,
        key="system_T_C",
        help="Initial gas temperature at fill (intake side / cylinder charge reference).",
    )
    P_Pa = intake_pressure_from_bar(P_bar)
    T_K = intake_temperature_from_celsius(T_C)
    st.session_state["system_boundary_Pa"] = P_Pa
    st.session_state["system_boundary_T_K"] = T_K
    st.caption(
        f"{P_Pa / 1000:.1f} kPa abs · {float(T_C):.0f} °C · sealed loop (no turbo, no ambient ports)"
    )
    return P_Pa, T_K


def _render_load_input(cfg) -> float:
    """O₂ dose [g/cycle]; H₂ = ṁ_O₂ / 8 (stoich mass)."""
    from ui.sweep_runner import (
        STANDARD_O2_G_CYCLE,
        STANDARD_O2_MDOT_G_S,
        mdots_from_load,
        o2_g_cycle_from_g_s,
        o2_mass_fraction_in_intake_flow,
    )

    # Migrate old session keys (O₂ % or absolute g/s) if present from a prior UI version.
    if "m_o2_g_cycle" not in st.session_state:
        legacy_gs = st.session_state.pop("mdot_o2_g_s", None)
        legacy_pct = st.session_state.pop("load_pct", None)
        rpm = float(cfg.engine.speed_rpm)
        if legacy_gs is not None:
            st.session_state["m_o2_g_cycle"] = float(
                o2_g_cycle_from_g_s(float(legacy_gs), rpm)
            )
        elif legacy_pct is not None and float(legacy_pct) <= 80.0:
            st.session_state["m_o2_g_cycle"] = float(STANDARD_O2_G_CYCLE)
        else:
            st.session_state["m_o2_g_cycle"] = float(STANDARD_O2_G_CYCLE)

    o2_g_cyc = st.number_input(
        "O₂ dose [g/cycle]",
        min_value=0.0,
        max_value=5.0,
        step=0.05,
        key="m_o2_g_cycle",
        help=(
            "O₂ mass injected per engine cycle. H₂ is set to ṁ_O₂ / 8 (stoichiometric mass). "
            "Injector rates are held fixed so the integrated dose matches at the operating speed. "
            f"Default full load = {STANDARD_O2_G_CYCLE:.2f} g/cycle "
            f"(≡ {STANDARD_O2_MDOT_G_S:.0f} g/s at 2000 rpm)."
        ),
    )
    mh, mo, mloop = mdots_from_load(
        cfg,
        float(o2_g_cyc),
        speed_rpm=float(cfg.engine.speed_rpm),
        pressure_Pa=float(st.session_state.get("system_boundary_Pa", cfg.thermo.intake_pressure_Pa)),
        temperature_K=float(st.session_state.get("system_boundary_T_K", cfg.thermo.intake_temperature_K)),
    )
    achieved = o2_mass_fraction_in_intake_flow(mh, mo, mloop)
    st.caption(
        f"ṁ_O₂={mo * 1000:.2f} g/s · ṁ_H₂={mh * 1000:.3f} g/s (stoich) · "
        f"ṁ_loop≈{mloop:.3e} kg/s → ~{achieved:.1f}% O₂ in stream @ {cfg.engine.speed_rpm:.0f} rpm"
    )
    return float(o2_g_cyc)


def _render_solver_numerics_inputs(cfg) -> tuple[int, float]:
    """Shared convergence settings for all run modes."""
    st.subheader("Solver")
    if "max_cycles" not in st.session_state:
        st.session_state["max_cycles"] = int(cfg.numerics.max_cycles)
    if "ca_step_deg" not in st.session_state:
        st.session_state["ca_step_deg"] = float(cfg.numerics.ca_step_deg)
    if "conv_rel_tol" not in st.session_state:
        st.session_state["conv_rel_tol"] = float(cfg.numerics.convergence_rel_tol)
    if "run_to_max_cycles" not in st.session_state:
        st.session_state["run_to_max_cycles"] = not bool(
            getattr(cfg.numerics, "stop_on_convergence", True)
        )
    c1, c2 = st.columns(2)
    with c1:
        max_cycles = st.number_input(
            "Max cycles",
            min_value=1,
            max_value=300,
            step=1,
            key="max_cycles",
            help=(
                "Upper limit per operating point (all tabs). "
                "With valve-timing seeker enabled, allow ≥ warmup + search "
                "(default warmup 100). Otherwise the integrator may stop earlier "
                "when cycle-to-cycle state change falls below the tolerance below."
            ),
        )
    with c2:
        ca_step = st.number_input(
            "CA step [deg]",
            min_value=0.25,
            max_value=5.0,
            step=0.25,
            key="ca_step_deg",
            help="Crank-angle integration step for all runs.",
        )
    tol = st.number_input(
        "Convergence rel. tol",
        min_value=1.0e-6,
        max_value=1.0e-1,
        step=1.0e-3,
        format="%g",
        key="conv_rel_tol",
        help="Cycle-to-cycle relative state change threshold for early exit.",
    )
    run_to_max = st.checkbox(
        "Continue past convergence (run to max cycles)",
        key="run_to_max_cycles",
        help=(
            "When checked, keep integrating until Max cycles even after the "
            "cycle-to-cycle state tolerance is met. Useful for valve-timing "
            "optimisation and watching live trends."
        ),
    )
    if run_to_max:
        st.caption(
            f"Will run **all {int(max_cycles)} cycles** (tol {float(tol):g} still logged)."
        )
    else:
        st.caption(
            f"May finish in fewer than {int(max_cycles)} cycles when "
            f"state change < **{float(tol):g}**."
        )

    # Hot-start: resume from last exported CV snapshot in the results folder.
    if "hot_start_from_snapshot" not in st.session_state:
        # Default on: repeated fired runs reuse results/*/hot_start_state.json when present.
        st.session_state["hot_start_from_snapshot"] = True
    if "save_hot_start_snapshot" not in st.session_state:
        st.session_state["save_hot_start_snapshot"] = bool(
            getattr(cfg.numerics, "save_hot_start", True)
        )
    hs1, hs2 = st.columns(2)
    with hs1:
        st.checkbox(
            "Hot-start from snapshot",
            key="hot_start_from_snapshot",
            help=(
                "Load masses/U/Y for IM/EM/CD/cylinders from "
                "`hot_start_state.json` in the results folder (skips cold warmup). "
                "Falls back to cold start if missing or species layout changed."
            ),
        )
    with hs2:
        st.checkbox(
            "Save snapshot on completion",
            key="save_hot_start_snapshot",
            help="Write `hot_start_state.json` after export for the next run.",
        )
    return int(max_cycles), float(ca_step)


def _init_valve_timing_opt_defaults(cfg) -> None:
    v = cfg.valve_timing_opt
    defaults: dict[str, Any] = {
        "vto_enabled": bool(v.enabled),
        "vto_mode": str(getattr(v, "mode", "fixed_duration")),
        "vto_objective": str(getattr(v, "objective", "brake_efficiency")),
        "vto_warmup": int(v.warmup_cycles),
        "vto_avg": int(v.average_cycles),
        "vto_step": float(v.step_deg),
        "vto_fine_step": float(getattr(v, "fine_step_deg", 2.0)),
        "vto_ivc_min": float(v.ivc_min_deg),
        "vto_ivc_max": float(v.ivc_max_deg),
        "vto_evo_min": float(v.evo_min_deg),
        "vto_evo_max": float(v.evo_max_deg),
        "vto_scatter_k": float(getattr(v, "scatter_k", 1.0)),
        "vto_accept_tol": float(v.accept_tol),
        "vto_parallel": bool(v.parallel_map),
        "vto_serial_polish": bool(getattr(v, "serial_polish", True)),
        "vto_eval_cycles": int(v.parallel_eval_cycles),
        "vto_map_rounds": int(v.parallel_map_rounds),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _valve_timing_opt_snapshot() -> dict[str, Any]:
    """UI values to apply on the next run (queued in pending job payloads)."""
    return {
        "enabled": bool(st.session_state.get("vto_enabled", False)),
        "mode": str(st.session_state.get("vto_mode", "fixed_duration")),
        "objective": str(
            st.session_state.get("vto_objective", "brake_efficiency")
        ),
        "warmup_cycles": int(st.session_state.get("vto_warmup", 100)),
        "average_cycles": int(st.session_state.get("vto_avg", 5)),
        "step_deg": float(st.session_state.get("vto_step", 10.0)),
        "fine_step_deg": float(st.session_state.get("vto_fine_step", 2.0)),
        "ivc_min_deg": float(st.session_state.get("vto_ivc_min", 525.0)),
        "ivc_max_deg": float(st.session_state.get("vto_ivc_max", 615.0)),
        "evo_min_deg": float(st.session_state.get("vto_evo_min", 105.0)),
        "evo_max_deg": float(st.session_state.get("vto_evo_max", 195.0)),
        "scatter_k": float(st.session_state.get("vto_scatter_k", 1.0)),
        "accept_tol": float(st.session_state.get("vto_accept_tol", 1.0e-4)),
        "parallel_map": bool(st.session_state.get("vto_parallel", True)),
        "serial_polish": bool(st.session_state.get("vto_serial_polish", True)),
        "parallel_eval_cycles": int(st.session_state.get("vto_eval_cycles", 15)),
        "parallel_map_rounds": int(st.session_state.get("vto_map_rounds", 2)),
    }


def _render_valve_timing_opt_inputs(cfg) -> None:
    """IVC/EVO seeker bounds and parallel-map settings (Controls)."""
    _init_valve_timing_opt_defaults(cfg)
    st.subheader("Valve timing seeker")
    st.checkbox(
        "Enable IVC/EVO optimisation",
        key="vto_enabled",
        help="After warmup, seek valve phase for max η.",
    )
    with st.expander("Limits & search settings", expanded=bool(st.session_state.get("vto_enabled"))):
        st.selectbox(
            "Timing mode",
            options=["fixed_duration", "independent_events"],
            format_func=lambda x: (
                "Fixed open duration (shift whole window)"
                if x == "fixed_duration"
                else "Independent IVC/EVO (duration may change)"
            ),
            key="vto_mode",
            help=(
                "fixed_duration: IVO follows IVC and EVC follows EVO. "
                "independent_events: only IVC and EVO move."
            ),
        )
        st.selectbox(
            "Objective",
            options=["brake_efficiency", "indicated_efficiency"],
            format_func=lambda x: (
                "η_b brake thermal"
                if x == "brake_efficiency"
                else "ηᵢ indicated thermal"
            ),
            key="vto_objective",
            help="KPI maximised by the IVC/EVO seeker / timing map.",
        )
        mode_now = str(st.session_state.get("vto_mode", "fixed_duration"))
        if mode_now == "fixed_duration":
            st.caption(
                "Bounds apply to **IVC** and **EVO**. IVO/EVC shift with them "
                f"(intake {cfg.valves.intake.open_deg:.0f}→{cfg.valves.intake.close_deg:.0f}°, "
                f"exhaust {cfg.valves.exhaust.open_deg:.0f}→{cfg.valves.exhaust.close_deg:.0f}° in YAML). "
                "Coarse map uses step × {1,2}; later rounds + polish use fine step."
            )
        else:
            st.caption(
                "Bounds apply to **IVC** and **EVO** only — IVO/EVC stay at baseline "
                "(open duration can change). Coarse map uses step × {1,2}; later "
                "rounds + polish use fine step."
            )
        r1, r2 = st.columns(2)
        with r1:
            st.number_input(
                "IVC min [deg]",
                min_value=0.0,
                max_value=720.0,
                step=1.0,
                key="vto_ivc_min",
            )
            st.number_input(
                "EVO min [deg]",
                min_value=0.0,
                max_value=720.0,
                step=1.0,
                key="vto_evo_min",
            )
            st.number_input(
                "Coarse step [deg]",
                min_value=0.25,
                max_value=30.0,
                step=0.25,
                key="vto_step",
                help="First map round star half-width (±step and ±2·step).",
            )
            st.number_input(
                "Fine step [deg]",
                min_value=0.25,
                max_value=20.0,
                step=0.25,
                key="vto_fine_step",
                help="Later map rounds and serial polish step.",
            )
            st.number_input(
                "Warmup cycles",
                min_value=0,
                max_value=300,
                step=1,
                key="vto_warmup",
            )
        with r2:
            st.number_input(
                "IVC max [deg]",
                min_value=0.0,
                max_value=720.0,
                step=1.0,
                key="vto_ivc_max",
            )
            st.number_input(
                "EVO max [deg]",
                min_value=0.0,
                max_value=720.0,
                step=1.0,
                key="vto_evo_max",
            )
            st.number_input(
                "η average cycles",
                min_value=1,
                max_value=50,
                step=1,
                key="vto_avg",
                help="Trailing cycles averaged when ranking candidates (noise filter).",
            )
            st.number_input(
                "Eval cycles / candidate",
                min_value=2,
                max_value=50,
                step=1,
                key="vto_eval_cycles",
                help="Parallel map runs ≥10 cycles per candidate (solver noise).",
            )
            st.number_input(
                "Noise band k (scatter)",
                min_value=0.0,
                max_value=5.0,
                step=0.25,
                key="vto_scatter_k",
                help="Accept if Δη > max(accept_tol, k · η_std).",
            )
            st.number_input(
                "Accept tol (abs Δη)",
                min_value=0.0,
                max_value=0.01,
                step=1.0e-5,
                format="%.1e",
                key="vto_accept_tol",
            )
        st.checkbox("Parallel timing map", key="vto_parallel")
        st.checkbox(
            "Serial polish after map",
            key="vto_serial_polish",
            help="Local ±fine-step coordinate descent after map rounds.",
        )
        st.number_input(
            "Map rounds",
            min_value=1,
            max_value=5,
            step=1,
            key="vto_map_rounds",
            help="Round 1 = coarse star; later rounds = fine step around winner.",
        )
        snap = _valve_timing_opt_snapshot()
        if snap["ivc_min_deg"] >= snap["ivc_max_deg"]:
            st.warning("IVC min must be < IVC max.")
        if snap["evo_min_deg"] >= snap["evo_max_deg"]:
            st.warning("EVO min must be < EVO max.")
        if snap["enabled"]:
            obj_label = "η_b" if snap["objective"] == "brake_efficiency" else "ηᵢ"
            st.caption(
                f"Active ({obj_label}): IVC [{snap['ivc_min_deg']:.0f}, {snap['ivc_max_deg']:.0f}] · "
                f"EVO [{snap['evo_min_deg']:.0f}, {snap['evo_max_deg']:.0f}] · "
                f"coarse {snap['step_deg']:.1f}° / fine {snap['fine_step_deg']:.1f}° · "
                f"eval {max(10, snap['parallel_eval_cycles'])} cyc · "
                f"k={snap['scatter_k']:.2f}"
            )


def _init_tuning_param_defaults(cfg) -> None:
    """Session defaults for condenser / HT / combustion / valves / geometry."""
    cd = cfg.condenser
    ht = cfg.heat_transfer
    comb = cfg.combustion_placeholder
    iv = cfg.valves.intake
    ev = cfg.valves.exhaust
    inj_T = float(cfg.injections[0].temperature_K) if cfg.injections else 300.0
    h2_inj = next(
        (i for i in cfg.injections if i.composition.get("H2", 0.0) >= 0.5 or "h2" in i.id.lower()),
        None,
    )
    o2_inj = next(
        (i for i in cfg.injections if i.composition.get("O2", 0.0) >= 0.5 or "o2" in i.id.lower()),
        None,
    )
    w = getattr(cfg, "water_injection", None)
    defaults: dict[str, Any] = {
        "tun_CR": float(cfg.geometry.compression_ratio),
        "tun_inj_T_K": inj_T,
        "tun_h2_target": str(h2_inj.target if h2_inj else "intake_manifold"),
        "tun_o2_target": str(o2_inj.target if o2_inj else "intake_manifold"),
        "tun_h2_T_K": float(h2_inj.temperature_K if h2_inj else inj_T),
        "tun_o2_T_K": float(o2_inj.temperature_K if o2_inj else inj_T),
        "tun_h2_pulse_start": float(
            h2_inj.pulse_start_deg if h2_inj and h2_inj.pulse_duration_deg > 0 else -40.0
        ),
        "tun_h2_pulse_dur": float(
            h2_inj.pulse_duration_deg if h2_inj and h2_inj.pulse_duration_deg > 0 else 25.0
        ),
        "tun_o2_pulse_start": float(
            o2_inj.pulse_start_deg if o2_inj and o2_inj.pulse_duration_deg > 0 else -40.0
        ),
        "tun_o2_pulse_dur": float(
            o2_inj.pulse_duration_deg if o2_inj and o2_inj.pulse_duration_deg > 0 else 25.0
        ),
        "tun_water_en": bool(getattr(w, "enabled", False)) if w is not None else False,
        "tun_water_T_K": float(getattr(w, "temperature_K", 300.0)) if w is not None else 300.0,
        "tun_water_pulse_mg": (
            float(getattr(w, "pulse_mass_kg", 0.0)) * 1.0e6 if w is not None else 0.0
        ),
        "tun_water_start": float(getattr(w, "pulse_start_deg", -60.0)) if w is not None else -60.0,
        "tun_water_dur": float(getattr(w, "pulse_duration_deg", 20.0)) if w is not None else 20.0,
        "tun_water_tau": (
            float(getattr(w, "evaporation_time_constant_s", 0.01)) if w is not None else 0.01
        ),
        "tun_exh_T_K": float(cfg.thermo.exhaust_temperature_K),
        "tun_cd_Tw_C": float(cd.Tw_K) - 273.15,
        "tun_cd_h": float(cd.h_W_m2K),
        "tun_cd_A": float(cd.wall_area_m2),
        "tun_cd_vol_L": float(cd.volume_m3) * 1.0e3,
        "tun_cd_eff": float(cd.efficiency),
        "tun_cd_tau": float(cd.time_constant_s),
        "tun_cyl_Tw_K": float(ht.cylinder_Tw_K),
        "tun_cyl_h": float(ht.cylinder_h_W_m2K),
        "tun_im_Tw_K": float(ht.intake_manifold_Tw_K),
        "tun_im_h": float(ht.intake_manifold_h_W_m2K),
        "tun_em_Tw_K": float(ht.exhaust_manifold_Tw_K),
        "tun_em_h": float(ht.exhaust_manifold_h_W_m2K),
        "tun_ir_Tw_K": float(ht.intake_runner_Tw_K),
        "tun_ir_h": float(ht.intake_runner_h_W_m2K),
        "tun_er_Tw_K": float(ht.exhaust_runner_Tw_K),
        "tun_er_h": float(ht.exhaust_runner_h_W_m2K),
        "tun_soc": float(comb.start_of_combustion_deg),
        "tun_burn_dur": float(comb.duration_deg),
        "tun_comb_eff": float(comb.combustion_efficiency),
        "tun_wiebe_a": float(comb.wiebe_a),
        "tun_wiebe_m": float(comb.wiebe_m),
        "tun_comb_duration_model": str(
            getattr(comb, "combustion_duration_model", "hydrogen_scaled_wiebe")
        ),
        "tun_flame_csv": str(
            getattr(
                comb,
                "flame_speed_table_csv",
                "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv",
            )
        ),
        "tun_gas_sl": float(
            getattr(comb, "gasoline_reference_laminar_flame_speed_m_per_s", 0.40)
        ),
        "tun_flame_alpha": float(
            getattr(comb, "flame_speed_duration_exponent", 0.70)
        ),
        "tun_use_spark": getattr(comb, "spark_timing_deg_aTDC", None) is not None,
        "tun_spark": float(
            comb.spark_timing_deg_aTDC
            if getattr(comb, "spark_timing_deg_aTDC", None) is not None
            else comb.start_of_combustion_deg
        ),
        "tun_ign_delay": float(getattr(comb, "ignition_delay_degCA", 0.0)),
        "tun_early_burn_frac": float(getattr(comb, "early_burn_fraction", 0.25)),
        "tun_tke_peak": float(getattr(comb, "theta_tke_peak_deg_aTDC", -5.0)),
        "tun_tke_pre": float(getattr(comb, "pre_tdc_growth_scale_deg", 60.0)),
        "tun_tke_post": float(getattr(comb, "post_tdc_decay_scale_deg", 45.5)),
        "tun_tke_min": float(getattr(comb, "minimum_tke_ratio", 0.10)),
        "tun_min_dur": float(getattr(comb, "min_combustion_duration_deg", 3.0)),
        "tun_max_dur": float(getattr(comb, "max_combustion_duration_deg", 120.0)),
        "tun_flame_oob": str(getattr(comb, "flame_speed_out_of_bounds", "clamp")),
        "tun_flame_fallback": bool(
            getattr(comb, "flame_speed_fallback_to_fixed_duration", True)
        ),
        "tun_ai_enabled": bool(getattr(cfg.autoignition, "enabled", False)),
        "tun_ai_model": str(getattr(cfg.autoignition, "model", "lookup_table")),
        "tun_ai_table": str(
            getattr(
                cfg.autoignition,
                "table_path",
                "data/autoignition/h2_o2_ar_h2o_autoignition_delay.npz",
            )
            or "data/autoignition/h2_o2_ar_h2o_autoignition_delay.npz"
        ),
        "tun_ai_start": str(
            getattr(cfg.autoignition, "integral_start", "intake_valve_closure")
        ),
        "tun_ai_oor": str(getattr(cfg.autoignition, "out_of_range", "error")),
        "tun_ivo": float(iv.open_deg),
        "tun_ivc": float(iv.close_deg),
        "tun_evo": float(ev.open_deg),
        "tun_evc": float(ev.close_deg),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _ui_overrides_snapshot() -> dict[str, Any]:
    """Tuning controls → nested dict for apply_ui_overrides on the next run."""
    Tw_cd_K = float(st.session_state.get("tun_cd_Tw_C", 20.0)) + 273.15
    A = float(st.session_state.get("tun_cd_A", 0.4))
    h = float(st.session_state.get("tun_cd_h", 100.0))
    return {
        "geometry": {
            "compression_ratio": float(st.session_state.get("tun_CR", 9.8)),
        },
        "condenser": {
            "Tw_K": Tw_cd_K,
            "h_W_m2K": h,
            "wall_area_m2": A,
            "volume_m3": float(st.session_state.get("tun_cd_vol_L", 15.0)) * 1.0e-3,
            "efficiency": float(st.session_state.get("tun_cd_eff", 1.0)),
            "time_constant_s": float(st.session_state.get("tun_cd_tau", 0.5)),
        },
        "heat_transfer": {
            "cylinder_Tw_K": float(st.session_state.get("tun_cyl_Tw_K", 450.0)),
            "cylinder_h_W_m2K": float(st.session_state.get("tun_cyl_h", 200.0)),
            "intake_manifold_Tw_K": float(st.session_state.get("tun_im_Tw_K", 340.0)),
            "intake_manifold_h_W_m2K": float(st.session_state.get("tun_im_h", 50.0)),
            "exhaust_manifold_Tw_K": float(st.session_state.get("tun_em_Tw_K", 520.0)),
            "exhaust_manifold_h_W_m2K": float(st.session_state.get("tun_em_h", 80.0)),
            "intake_runner_Tw_K": float(st.session_state.get("tun_ir_Tw_K", 335.0)),
            "intake_runner_h_W_m2K": float(st.session_state.get("tun_ir_h", 80.0)),
            "exhaust_runner_Tw_K": float(st.session_state.get("tun_er_Tw_K", 560.0)),
            "exhaust_runner_h_W_m2K": float(st.session_state.get("tun_er_h", 120.0)),
        },
        "combustion_placeholder": {
            "combustion_duration_model": str(
                st.session_state.get("tun_comb_duration_model", "hydrogen_scaled_wiebe")
            ),
            "start_of_combustion_deg": float(st.session_state.get("tun_soc", -10.0)),
            "duration_deg": float(st.session_state.get("tun_burn_dur", 40.0)),
            "combustion_efficiency": float(st.session_state.get("tun_comb_eff", 0.98)),
            "wiebe_a": float(st.session_state.get("tun_wiebe_a", 5.0)),
            "wiebe_m": float(st.session_state.get("tun_wiebe_m", 2.0)),
            "spark_timing_deg_aTDC": (
                float(st.session_state.get("tun_spark", -10.0))
                if bool(st.session_state.get("tun_use_spark", False))
                else None
            ),
            "ignition_delay_degCA": float(st.session_state.get("tun_ign_delay", 0.0)),
            "flame_speed_table_csv": str(
                st.session_state.get(
                    "tun_flame_csv",
                    "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv",
                )
            ),
            # Fixed gasoline reference SL (engineering assumption).
            "gasoline_reference_laminar_flame_speed_m_per_s": 0.40,
            "flame_speed_duration_exponent": float(
                st.session_state.get("tun_flame_alpha", 0.70)
            ),
            "early_burn_fraction": float(
                st.session_state.get("tun_early_burn_frac", 0.25)
            ),
            "theta_tke_peak_deg_aTDC": float(st.session_state.get("tun_tke_peak", -5.0)),
            "pre_tdc_growth_scale_deg": float(st.session_state.get("tun_tke_pre", 60.0)),
            "post_tdc_decay_scale_deg": float(st.session_state.get("tun_tke_post", 45.5)),
            "minimum_tke_ratio": float(st.session_state.get("tun_tke_min", 0.10)),
            "min_combustion_duration_deg": float(st.session_state.get("tun_min_dur", 3.0)),
            "max_combustion_duration_deg": float(st.session_state.get("tun_max_dur", 120.0)),
            "flame_speed_out_of_bounds": str(
                st.session_state.get("tun_flame_oob", "clamp")
            ),
            "flame_speed_fallback_to_fixed_duration": bool(
                st.session_state.get("tun_flame_fallback", True)
            ),
        },
        "autoignition": {
            "enabled": bool(st.session_state.get("tun_ai_enabled", False)),
            "model": str(st.session_state.get("tun_ai_model", "lookup_table")),
            "table_path": str(
                st.session_state.get(
                    "tun_ai_table",
                    "data/autoignition/h2_o2_ar_h2o_autoignition_delay.npz",
                )
            ),
            "integral_start": str(
                st.session_state.get("tun_ai_start", "intake_valve_closure")
            ),
            "out_of_range": str(st.session_state.get("tun_ai_oor", "error")),
            "no_ignition_policy": "infinite_delay",
            "diagnostics": True,
        },
        "valves": {
            "intake": {
                "open_deg": float(st.session_state.get("tun_ivo", 350.0)),
                "close_deg": float(st.session_state.get("tun_ivc", 570.0)),
            },
            "exhaust": {
                "open_deg": float(st.session_state.get("tun_evo", 150.0)),
                "close_deg": float(st.session_state.get("tun_evc", 370.0)),
            },
        },
        "numerics": {
            "convergence_rel_tol": float(st.session_state.get("conv_rel_tol", 5.0e-3)),
        },
        "injection_temperature_K": float(st.session_state.get("tun_inj_T_K", 300.0)),
        "injection_targets": {
            "h2": str(st.session_state.get("tun_h2_target", "intake_manifold")),
            "o2": str(st.session_state.get("tun_o2_target", "intake_manifold")),
        },
        "injection_temperatures": {
            "h2": float(st.session_state.get("tun_h2_T_K", st.session_state.get("tun_inj_T_K", 300.0))),
            "o2": float(st.session_state.get("tun_o2_T_K", st.session_state.get("tun_inj_T_K", 300.0))),
        },
        "injection_pulses": {
            "h2": {
                "pulse_start_deg": float(st.session_state.get("tun_h2_pulse_start", -40.0)),
                "pulse_duration_deg": float(st.session_state.get("tun_h2_pulse_dur", 25.0)),
                "angle_basis": "local",
            },
            "o2": {
                "pulse_start_deg": float(st.session_state.get("tun_o2_pulse_start", -40.0)),
                "pulse_duration_deg": float(st.session_state.get("tun_o2_pulse_dur", 25.0)),
                "angle_basis": "local",
            },
        },
        "water_injection": {
            "enabled": bool(st.session_state.get("tun_water_en", False)),
            "temperature_K": float(st.session_state.get("tun_water_T_K", 300.0)),
            "pulse_mass_kg": float(st.session_state.get("tun_water_pulse_mg", 0.0)) * 1.0e-6,
            "pulse_start_deg": float(st.session_state.get("tun_water_start", -60.0)),
            "pulse_duration_deg": float(st.session_state.get("tun_water_dur", 20.0)),
            "evaporation_time_constant_s": float(st.session_state.get("tun_water_tau", 0.01)),
        },
        "exhaust_temperature_K": float(st.session_state.get("tun_exh_T_K", 500.0)),
    }


def _render_tuning_param_inputs(cfg) -> None:
    """Editable engine / condenser / HT / combustion / valve baseline (Controls)."""
    _init_tuning_param_defaults(cfg)
    st.subheader("Parameters")
    st.caption("Overrides YAML for the next run. Explore still shows the loaded file until you re-run.")

    with st.expander("Engine & injection", expanded=False):
        st.number_input(
            "Compression ratio",
            min_value=4.0,
            max_value=25.0,
            step=0.1,
            key="tun_CR",
        )
        _loc_opts = ["intake_manifold", "intake_runner", "in_cylinder"]
        c_h2, c_o2 = st.columns(2)
        with c_h2:
            st.selectbox(
                "H₂ location",
                options=_loc_opts,
                key="tun_h2_target",
                help="intake_manifold (continuous); intake_runner / in_cylinder = timed local-CA pulse.",
            )
            st.number_input(
                "H₂ gas T [K]",
                min_value=200.0,
                max_value=600.0,
                step=5.0,
                key="tun_h2_T_K",
            )
            if str(st.session_state.get("tun_h2_target", "")) in (
                "intake_runner",
                "in_cylinder",
            ):
                st.number_input(
                    "H₂ pulse start [°CA local]",
                    min_value=-360.0,
                    max_value=720.0,
                    step=5.0,
                    key="tun_h2_pulse_start",
                    help="Local CA (firing TDC = 0). DI default −40°; port default 360°.",
                )
                st.number_input(
                    "H₂ pulse duration [°CA]",
                    min_value=1.0,
                    max_value=360.0,
                    step=1.0,
                    key="tun_h2_pulse_dur",
                )
        with c_o2:
            st.selectbox(
                "O₂ location",
                options=_loc_opts,
                key="tun_o2_target",
                help="Same location choices as H₂; temperatures and timing are independent.",
            )
            st.number_input(
                "O₂ gas T [K]",
                min_value=200.0,
                max_value=600.0,
                step=5.0,
                key="tun_o2_T_K",
            )
            if str(st.session_state.get("tun_o2_target", "")) in (
                "intake_runner",
                "in_cylinder",
            ):
                st.number_input(
                    "O₂ pulse start [°CA local]",
                    min_value=-360.0,
                    max_value=720.0,
                    step=5.0,
                    key="tun_o2_pulse_start",
                )
                st.number_input(
                    "O₂ pulse duration [°CA]",
                    min_value=1.0,
                    max_value=360.0,
                    step=1.0,
                    key="tun_o2_pulse_dur",
                )
        st.number_input(
            "Injector gas T [K] (legacy both)",
            min_value=200.0,
            max_value=600.0,
            step=5.0,
            key="tun_inj_T_K",
            help="Applied first to all injectors; per-species H₂/O₂ T overrides win.",
        )
        st.number_input(
            "Initial exhaust T [K]",
            min_value=250.0,
            max_value=1200.0,
            step=10.0,
            key="tun_exh_T_K",
            help="Initial EM / exhaust-side gas temperature at fill.",
        )
        st.markdown("**Liquid water (per cylinder)**")
        st.checkbox("Enable water injection", key="tun_water_en")
        w1, w2 = st.columns(2)
        with w1:
            st.number_input(
                "Water pulse [mg/cyl]",
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                key="tun_water_pulse_mg",
            )
            st.number_input(
                "Water T [K]",
                min_value=273.0,
                max_value=373.0,
                step=1.0,
                key="tun_water_T_K",
            )
        with w2:
            st.number_input(
                "Pulse start [°CA local]",
                min_value=-360.0,
                max_value=360.0,
                step=5.0,
                key="tun_water_start",
            )
            st.number_input(
                "Pulse duration [°CA]",
                min_value=0.0,
                max_value=180.0,
                step=1.0,
                key="tun_water_dur",
            )
            st.number_input(
                "Evaporation τ [s]",
                min_value=1.0e-4,
                max_value=1.0,
                step=1.0e-3,
                format="%.4f",
                key="tun_water_tau",
                help="Film evaporation time constant; ṁ_evap = (m/τ)·(P_sat−P_v)/P_sat.",
            )

    with st.expander("Condenser", expanded=True):
        st.caption(
            "Edit here (not on Explore → Parameters — that table is read-only YAML). "
            "Re-run to apply."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.number_input(
                "Wall T [°C]",
                min_value=-20.0,
                max_value=120.0,
                step=1.0,
                key="tun_cd_Tw_C",
            )
            st.number_input(
                "h [W/m²K]",
                min_value=0.0,
                max_value=5000.0,
                step=10.0,
                key="tun_cd_h",
            )
            st.number_input(
                "Volume [L]",
                min_value=0.1,
                max_value=100.0,
                step=0.5,
                key="tun_cd_vol_L",
            )
        with c2:
            st.number_input(
                "Wall area [m²]",
                min_value=0.01,
                max_value=10.0,
                step=0.05,
                key="tun_cd_A",
            )
            st.number_input(
                "Efficiency",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="tun_cd_eff",
            )
            st.number_input(
                "Time constant [s]",
                min_value=0.01,
                max_value=10.0,
                step=0.05,
                key="tun_cd_tau",
            )
        UA = float(st.session_state["tun_cd_h"]) * float(st.session_state["tun_cd_A"])
        st.caption(f"UA ≈ **{UA:.1f}** W/K  (h × A)")

    with st.expander("Heat transfer", expanded=False):
        st.markdown("**Cylinder**")
        r1, r2 = st.columns(2)
        with r1:
            st.number_input("Tw [K]", min_value=250.0, max_value=800.0, step=5.0, key="tun_cyl_Tw_K")
        with r2:
            st.number_input("h [W/m²K]", min_value=0.0, max_value=2000.0, step=10.0, key="tun_cyl_h")
        st.markdown("**Intake manifold**")
        r1, r2 = st.columns(2)
        with r1:
            st.number_input("Tw [K]", min_value=250.0, max_value=600.0, step=5.0, key="tun_im_Tw_K")
        with r2:
            st.number_input("h [W/m²K]", min_value=0.0, max_value=1000.0, step=5.0, key="tun_im_h")
        st.markdown("**Exhaust manifold**")
        r1, r2 = st.columns(2)
        with r1:
            st.number_input("Tw [K]", min_value=250.0, max_value=900.0, step=5.0, key="tun_em_Tw_K")
        with r2:
            st.number_input("h [W/m²K]", min_value=0.0, max_value=1000.0, step=5.0, key="tun_em_h")
        with st.expander("Runners", expanded=False):
            st.markdown("Intake runner")
            r1, r2 = st.columns(2)
            with r1:
                st.number_input("Tw [K]", min_value=250.0, max_value=600.0, step=5.0, key="tun_ir_Tw_K")
            with r2:
                st.number_input("h [W/m²K]", min_value=0.0, max_value=1000.0, step=5.0, key="tun_ir_h")
            st.markdown("Exhaust runner")
            r1, r2 = st.columns(2)
            with r1:
                st.number_input("Tw [K]", min_value=250.0, max_value=900.0, step=5.0, key="tun_er_Tw_K")
            with r2:
                st.number_input("h [W/m²K]", min_value=0.0, max_value=1000.0, step=5.0, key="tun_er_h")

    with st.expander("Combustion (Wiebe)", expanded=False):
        model_opts = ["hydrogen_scaled_wiebe", "fixed_wiebe"]
        if st.session_state.get("tun_comb_duration_model") not in model_opts:
            st.session_state["tun_comb_duration_model"] = "hydrogen_scaled_wiebe"
        st.selectbox(
            "Duration model",
            options=model_opts,
            key="tun_comb_duration_model",
            help=(
                "hydrogen_scaled_wiebe (default): H2 flame-speed table + relative TKE. "
                "fixed_wiebe: gasoline calibration (fixed duration)."
            ),
            format_func=lambda m: {
                "fixed_wiebe": "Fixed Wiebe (gasoline reference)",
                "hydrogen_scaled_wiebe": "Hydrogen-scaled Wiebe (flame speed + TKE)",
            }.get(m, m),
        )
        r1, r2 = st.columns(2)
        with r1:
            st.number_input(
                "SOC [deg aTDC]",
                min_value=-40.0,
                max_value=20.0,
                step=0.5,
                key="tun_soc",
                help="Used when spark timing is off. For hydrogen_scaled this is H2 SOC.",
            )
            st.number_input(
                "Reference duration [deg]",
                min_value=5.0,
                max_value=120.0,
                step=1.0,
                key="tun_burn_dur",
                help=(
                    "Gasoline reference burn duration "
                    "(also the fixed duration when model is fixed_wiebe)."
                ),
            )
            st.number_input(
                "Comb. efficiency",
                min_value=0.5,
                max_value=1.0,
                step=0.01,
                key="tun_comb_eff",
            )
        with r2:
            st.number_input("Wiebe a", min_value=0.5, max_value=20.0, step=0.5, key="tun_wiebe_a")
            st.number_input("Wiebe m", min_value=0.5, max_value=10.0, step=0.1, key="tun_wiebe_m")
            st.caption("a and m are not auto-rescaled for hydrogen.")

        st.checkbox(
            "SOC from spark + ignition delay",
            key="tun_use_spark",
            help="If on: SOC = spark_timing + ignition_delay. If off: use SOC above.",
        )
        if st.session_state.get("tun_use_spark"):
            s1, s2 = st.columns(2)
            with s1:
                st.number_input(
                    "Spark [deg aTDC]",
                    min_value=-40.0,
                    max_value=20.0,
                    step=0.5,
                    key="tun_spark",
                )
            with s2:
                st.number_input(
                    "Ignition delay [deg CA]",
                    min_value=0.0,
                    max_value=30.0,
                    step=0.5,
                    key="tun_ign_delay",
                )

        st.caption(
            "H2 + O2 are always stoichiometric (phi = 1; mole H2:O2 = 2:1). "
            "Injection uses mdot_H2 = mdot_O2 / 8 by mass."
        )

        st.markdown("**Autoignition model**")
        st.checkbox(
            "Enable end-gas autoignition (Livengood–Wu)",
            key="tun_ai_enabled",
            help=(
                "Optional knock integral on unburned T_u / P. "
                "Does not change Wiebe combustion."
            ),
        )
        st.selectbox(
            "Autoignition model",
            options=["lookup_table", "douaud_eyzat"],
            key="tun_ai_model",
            format_func=lambda m: {
                "lookup_table": "Lookup table (H2/O2/Ar/H2O chemistry τ)",
                "douaud_eyzat": "Douaud–Eyzat (gasoline, comparison only)",
            }.get(m, m),
            help="Delay τ(T_u, p, …) used by the Livengood–Wu integral.",
        )
        if st.session_state.get("tun_ai_enabled"):
            a1, a2 = st.columns(2)
            with a1:
                st.selectbox(
                    "Integral start",
                    options=["intake_valve_closure", "spark_timing"],
                    key="tun_ai_start",
                )
                if st.session_state.get("tun_ai_model") == "lookup_table":
                    st.text_input("τ table path", key="tun_ai_table")
            with a2:
                st.selectbox(
                    "Out of table range",
                    options=["error", "clamp"],
                    key="tun_ai_oor",
                )

        if st.session_state.get("tun_comb_duration_model") == "hydrogen_scaled_wiebe":
            _DEFAULT_FLAME_CSV = (
                "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv"
            )
            if not str(st.session_state.get("tun_flame_csv", "")).strip():
                st.session_state["tun_flame_csv"] = _DEFAULT_FLAME_CSV
            # Locked engineering reference for gasoline–air SL (not a free knob).
            st.session_state["tun_gas_sl"] = 0.40

            st.markdown("**Hydrogen duration from flame-speed lookup**")
            st.caption(
                "Δθ = Δθ_gas · (0.40 / S_L)^α · √(k_ref / k_H₂).  "
                "S_L is read from the ambient H₂/O₂/Ar/H₂O table below "
                "(298.15 K, 1 atm, φ=1) — a composition scaling property, "
                "not the in-cylinder flame speed."
            )

            table_rel = str(
                st.session_state.get("tun_flame_csv", _DEFAULT_FLAME_CSV)
            ).strip() or _DEFAULT_FLAME_CSV
            table_path = Path(table_rel)
            if not table_path.is_absolute():
                table_path = ROOT / table_path
            st.markdown(f"**Lookup table:** `{table_rel}`")
            if table_path.is_file():
                st.success(f"Table found ({table_path.stat().st_size // 1024} KB)")
            else:
                st.error(
                    f"Table missing at `{table_path}`. "
                    "Generate with `generate_h2_o2_ar_h2o_flame_speed_table.py`."
                )

            heat_candidates = [
                table_path.with_name(f"{table_path.stem}_heatmap.png"),
                ROOT / "data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed_heatmap.png",
            ]
            heat_shown = next((p for p in heat_candidates if p.is_file()), None)
            if heat_shown is not None:
                st.image(
                    str(heat_shown),
                    caption="Offline laminar flame-speed lookup (S_L vs dry O₂ and water)",
                    use_container_width=True,
                )

            st.markdown(
                "**Gasoline reference S_L** = **0.40 m/s** "
                "(fixed engineering assumption for stoichiometric gasoline–air at ambient T, P)."
            )

            with st.expander("Advanced calibration (optional)", expanded=False):
                from noble_loop.combustion import hydrogen_defaults as _hd

                # Streamlit falls back to number_input min_value when a key is
                # missing; those mins previously appeared as bogus defaults.
                _good = {
                    "tun_flame_alpha": _hd.FLAME_SPEED_DURATION_EXPONENT,
                    "tun_early_burn_frac": _hd.EARLY_BURN_FRACTION,
                    "tun_tke_peak": _hd.THETA_TKE_PEAK_DEG_ATDC,
                    "tun_tke_pre": _hd.PRE_TDC_RISE_SCALE_DEG,
                    "tun_tke_post": _hd.POST_TDC_DECAY_SCALE_DEG,
                    "tun_tke_min": _hd.MINIMUM_TKE_RATIO,
                    "tun_min_dur": _hd.MINIMUM_DURATION_DEG_CA,
                    "tun_max_dur": _hd.MAXIMUM_DURATION_DEG_CA,
                }
                for key, good in _good.items():
                    bad = _hd.UI_WIDGET_MIN_POLLUTION.get(key)
                    if key not in st.session_state:
                        st.session_state[key] = good
                    elif bad is not None and float(st.session_state[key]) == float(bad):
                        st.session_state[key] = good

                st.caption(
                    "Engineering calibration knobs (shared defaults with backend). "
                    "Change only when re-calibrating against measured burn rates."
                )
                st.text_input(
                    "Flame-speed table CSV (repo-relative path)",
                    key="tun_flame_csv",
                    help="Long-format CSV from the offline FreeFlame table generator.",
                )
                st.number_input(
                    "Flame-speed duration exponent α",
                    min_value=0.0,
                    max_value=2.0,
                    step=0.05,
                    key="tun_flame_alpha",
                    help=(
                        "Calibration exponent linking the ambient laminar-flame-speed "
                        "ratio to Wiebe burn duration. A value of zero disables the "
                        "flame-speed correction. Initial value: 0.70."
                    ),
                )
                st.number_input(
                    "Early-burn fraction",
                    min_value=0.05,
                    max_value=0.95,
                    step=0.05,
                    key="tun_early_burn_frac",
                    help=(
                        "Fraction of Wiebe duration used to define the representative "
                        "early-burn angle for TKE coupling. Initial value: 0.25."
                    ),
                )
                t1, t2 = st.columns(2)
                with t1:
                    st.number_input(
                        "TKE peak location [deg aTDC]",
                        min_value=-40.0,
                        max_value=20.0,
                        step=0.5,
                        key="tun_tke_peak",
                        help=(
                            "Crank angle of maximum relative unburned-charge TKE, "
                            "measured relative to firing TDC. Initial engineering "
                            "assumption: −5° aTDC."
                        ),
                    )
                    st.number_input(
                        "Pre-TDC rise scale [deg]",
                        min_value=5.0,
                        max_value=200.0,
                        step=1.0,
                        key="tun_tke_pre",
                        help=(
                            "Exponential crank-angle scale governing turbulence growth "
                            "towards the near-TDC TKE peak. Initial engineering "
                            "assumption: 60° CA."
                        ),
                    )
                    st.number_input(
                        "Min duration clamp [deg]",
                        min_value=1.0,
                        max_value=60.0,
                        step=1.0,
                        key="tun_min_dur",
                        help=(
                            "Numerical safety limits, not calibrated combustion limits. "
                            "Any limiting must be reported. Initial min: 3.0°."
                        ),
                    )
                with t2:
                    st.number_input(
                        "Post-TDC decay scale [deg]",
                        min_value=5.0,
                        max_value=200.0,
                        step=1.0,
                        key="tun_tke_post",
                        help=(
                            "Exponential crank-angle scale governing relative TKE decay "
                            "during expansion. A value of 45.5° gives approximately 30% "
                            "of peak TKE at 50° aTDC."
                        ),
                    )
                    st.number_input(
                        "Minimum TKE ratio",
                        min_value=0.01,
                        max_value=1.0,
                        step=0.01,
                        key="tun_tke_min",
                        help=(
                            "Lower numerical and physical bound on relative TKE. "
                            "Limiting generates a warning. Initial value: 0.10."
                        ),
                    )
                    st.number_input(
                        "Max duration clamp [deg]",
                        min_value=20.0,
                        max_value=200.0,
                        step=5.0,
                        key="tun_max_dur",
                        help=(
                            "Numerical safety limits, not calibrated combustion limits. "
                            "Any limiting must be reported. Initial max: 120.0°."
                        ),
                    )
                oob_opts = ["clamp", "raise"]
                if st.session_state.get("tun_flame_oob") not in oob_opts:
                    st.session_state["tun_flame_oob"] = "clamp"
                st.selectbox(
                    "Off-table composition handling",
                    options=oob_opts,
                    key="tun_flame_oob",
                    help=(
                        "clamp: project onto table bounds with a visible warning "
                        "(requested composition, boundary, returned S_L). "
                        "raise: abort lookup."
                    ),
                )
                st.checkbox(
                    "Fallback to fixed gasoline duration if lookup fails",
                    key="tun_flame_fallback",
                    help=(
                        "If enabled, a failed table lookup uses the gasoline reference "
                        "duration and emits a prominent GASOLINE FALLBACK warning "
                        "(never silent)."
                    ),
                )

    with st.expander("Valve timing (baseline)", expanded=False):
        st.caption(
            "Fixed cam angles for the next run. The seeker (above) still shifts "
            "IVC/EVO within its bounds relative to these baselines."
        )
        r1, r2 = st.columns(2)
        with r1:
            st.number_input("IVO [deg]", min_value=0.0, max_value=720.0, step=1.0, key="tun_ivo")
            st.number_input("IVC [deg]", min_value=0.0, max_value=720.0, step=1.0, key="tun_ivc")
        with r2:
            st.number_input("EVO [deg]", min_value=0.0, max_value=720.0, step=1.0, key="tun_evo")
            st.number_input("EVC [deg]", min_value=0.0, max_value=720.0, step=1.0, key="tun_evc")
        ivo = float(st.session_state["tun_ivo"])
        ivc = float(st.session_state["tun_ivc"])
        evo = float(st.session_state["tun_evo"])
        evc = float(st.session_state["tun_evc"])
        if ivc <= ivo:
            st.warning("IVC should be after IVO (same cycle convention).")
        if evc <= evo:
            st.warning("EVC should be after EVO (same cycle convention).")


def _render_sidebar_scope_note() -> None:
    with st.expander("Controls → tabs", expanded=False):
        st.markdown(
            """
            **Shared (all runs)**  
            Mode · loop fill P/T · O₂ injection · max cycles · CA step ·
            convergence tol · continue past convergence · **Parameters**
            (CR, condenser, heat transfer, combustion, baseline valves) ·
            **valve timing seeker**

            **Single point & full-load curve**  
            O₂ injection [g/s] · results folder (single point export)

            **Single point only**  
            Speed [rpm] on the Single point tab

            **Speed–load map only**  
            O₂ [g/s] list and speed grid on that tab (same load definition as Controls)

            **Max cycles** is a *limit*, not a fixed run length — the solver exits
            once the sealed loop is cycle-to-cycle converged. With the seeker on,
            allow ≥ warmup + settle after maps.
            """
        )


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Tool UI — slate engineering, not marketing */
        section.main .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.0rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
            /* Keep column content clear of the sticky Run log dock */
            padding-bottom: 10rem;
            max-width: 1920px;
        }
        /* Three-column shell — hide the native Streamlit sidebar only */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        .nl-panel-tag {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #6b7280;
            margin: 0 0 0.35rem 0;
        }
        .nl-col-panel {
            border: 1px solid #d1d5db;
            background: #f8fafc;
            border-radius: 4px;
            padding: 0.65rem 0.75rem 0.85rem;
            margin-bottom: 0.5rem;
        }
        /*
         * Run log — compact sticky strip (st.bottom). Keep short so the
         * Controls | Workspace | Results columns stay visible on laptops.
         */
        [data-testid="stBottom"] {
            background: #f1f5f9 !important;
            border-top: 2px solid #64748b !important;
            box-shadow: 0 -6px 18px rgba(15, 23, 42, 0.14);
        }
        [data-testid="stBottom"] .nl-panel-tag {
            margin-bottom: 0.15rem;
        }
        /* Streamlit rewrites <pre class="nl-log"> into stMarkdownPre */
        [data-testid="stBottom"] [data-testid="stMarkdownPre"],
        [data-testid="stBottom"] .nl-log {
            display: block;
            height: 96px !important;
            max-height: 96px !important;
            min-height: 72px !important;
            overflow-y: auto !important;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
            font-size: 0.78rem !important;
            line-height: 1.35 !important;
            background: #1e1e1e !important;
            color: #d4d4d4 !important;
            border: 1px solid #374151 !important;
            border-radius: 4px !important;
            padding: 0.5rem 0.75rem !important;
            white-space: pre-wrap !important;
            margin: 0 !important;
        }
        h1 { font-size: 1.55rem !important; letter-spacing: 0.02em; margin-bottom: 0.15rem !important; }
        .nl-sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 1rem; }
        .nl-panel {
            border: 1px solid #d1d5db;
            background: #fafafa;
            padding: 0.85rem 1rem 1rem;
            border-radius: 4px;
        }
        .nl-log {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            line-height: 1.35;
            background: #1e1e1e;
            color: #d4d4d4;
            border: 1px solid #374151;
            border-radius: 4px;
            padding: 0.75rem 0.9rem;
            overflow-y: auto;
            white-space: pre-wrap;
            margin: 0;
        }
        .nl-kind {
            display: inline-block;
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #fff;
            padding: 0.15rem 0.45rem;
            border-radius: 2px;
            margin-bottom: 0.4rem;
        }
        div[data-testid="stHorizontalBlock"] button {
            border-radius: 3px !important;
            font-size: 0.82rem !important;
        }
        /* Chart blocks — prevent legend/title crowding adjacent widgets */
        div[data-testid="stPlotlyChart"] {
            margin-bottom: 1.25rem;
            padding-bottom: 0.25rem;
        }
        div[data-testid="metric-container"] {
            padding-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_csv(path: Path):
    if not path.exists():
        return None
    try:
        import pandas as pd

        return pd.read_csv(path)
    except Exception:
        return None


def _param_rows(params: dict) -> list[dict[str, str]]:
    rows = []
    for k, v in params.items():
        if isinstance(v, dict):
            text = ", ".join(f"{kk}: {vv}" for kk, vv in v.items())
        elif isinstance(v, float):
            text = f"{v:.6g}"
        else:
            text = str(v)
        rows.append({"Parameter": k, "Value": text})
    return rows


def _chart_label_for_file(fname: str, fallback: str = "") -> str:
    cid = CHART_BY_FILENAME.get(fname)
    if cid:
        return chart_caption(cid)
    return fallback or fname


def _schematic(catalog: dict, selected: str) -> None:
    """Canvas-style clickable flow diagram (full-width gas path)."""
    from ui.ht_notes import FLOW_RANKS, SIDE_IDS

    st.markdown("##### Gas path")
    st.caption("Click a node to inspect parameters and data.")

    # Wide rank columns, slim arrow gutters
    weights: list[float] = []
    for ri, rank in enumerate(FLOW_RANKS):
        # Cylinder bank needs extra room for four stacked buttons
        weights.append(1.8 if len(rank) > 1 else 1.35)
        if ri < len(FLOW_RANKS) - 1:
            weights.append(0.22)
    cols = st.columns(weights)

    col_i = 0
    for ri, rank in enumerate(FLOW_RANKS):
        with cols[col_i]:
            for cid in rank:
                if cid not in catalog:
                    continue
                label = catalog[cid].label
                # Shorter labels in the dense bank
                if cid.startswith("cylinder_"):
                    label = f"Cyl {cid.split('_', 1)[1]}"
                is_sel = cid == selected
                if st.button(
                    label,
                    key=f"flow_{cid}",
                    type="primary" if is_sel else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_component"] = cid
                    st.query_params["component"] = cid
                    st.rerun()
        col_i += 1
        if ri < len(FLOW_RANKS) - 1:
            cols[col_i].markdown(
                "<div style='text-align:center;padding-top:1.8rem;color:#9ca3af;font-size:1.25rem'>→</div>",
                unsafe_allow_html=True,
            )
            col_i += 1

    st.markdown("##### Submodels")
    side_cols = st.columns(len(SIDE_IDS))
    for col, cid in zip(side_cols, SIDE_IDS):
        with col:
            if cid not in catalog:
                continue
            if st.button(
                catalog[cid].label,
                key=f"side_{cid}",
                type="primary" if cid == selected else "secondary",
                use_container_width=True,
            ):
                st.session_state["selected_component"] = cid
                st.query_params["component"] = cid
                st.rerun()


def _means_overview_rows(means: dict) -> list[dict[str, Any]]:
    """Flatten component_means dict into table rows for Streamlit."""
    rows: list[dict[str, Any]] = []
    for name, row in means.items():
        ym = row.get("Y_mean") or {}
        # Show major species first
        y_txt = ", ".join(
            f"{sp}={ym[sp]:.4f}"
            for sp in ("AR", "O2", "H2", "H2O", "N2", "CO2", "HO2")
            if sp in ym and ym[sp] > 1e-8
        )
        if not y_txt:
            y_txt = ", ".join(f"{sp}={v:.4f}" for sp, v in list(ym.items())[:6])
        rows.append(
            {
                "component": name,
                "P_bar": round(float(row.get("P_mean_bar", 0.0)), 4),
                "T_K": round(float(row.get("T_mean_K", 0.0)), 2),
                "m_kg": round(float(row.get("m_mean_kg", 0.0)), 6)
                if "m_mean_kg" in row
                else None,
                "Y (mass frac.)": y_txt,
            }
        )
    return rows


def _boundary_means_table_rows(rows: list[dict] | None) -> list[dict[str, Any]]:
    """Flatten boundary_station_means for Streamlit (path stations, cyl-1)."""
    if not rows:
        return []
    species_pref = ("AR", "H2O", "O2", "H2")
    out: list[dict[str, Any]] = []
    for row in rows:
        stn = str(row.get("station", ""))
        if any(stn.endswith(f"_cyl{c}") for c in (2, 3, 4)):
            continue
        ym = row.get("Y_mean") or {}
        p_bar = row.get("P_mean_bar", float("nan"))
        t_k = row.get("T_mean_K", float("nan"))
        line: dict[str, Any] = {
            "station": row.get("label") or stn,
            "P [bar]": round(float(p_bar), 4) if np.isfinite(p_bar) else None,
            "T [K]": round(float(t_k), 1) if np.isfinite(t_k) else None,
            "ṁ mean [kg/s]": round(float(row.get("mdot_mean_kg_s", 0.0)), 6),
            "ṁ flowing [kg/s]": round(float(row.get("mdot_when_flowing_kg_s", 0.0)), 6),
            "flow duty [%]": round(100.0 * float(row.get("flow_duty", 0.0)), 1),
        }
        for sp in species_pref:
            if sp in ym:
                line[f"Y_{sp}"] = round(float(ym[sp]), 4)
        for sp, v in ym.items():
            if sp in species_pref:
                continue
            if float(v) > 1e-4:
                line[f"Y_{sp}"] = round(float(v), 4)
        out.append(line)
    return out


def _component_mean_panel(comp_id: str, out_dir: Path) -> None:
    """Show cycle-mean P/T/Y for the selected gas-path component."""
    summary_path = out_dir / "cycle_summary.json"
    means_csv = out_dir / "component_means.csv"
    means: dict | None = None
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            means = data.get("component_means")
        except Exception:
            means = None
    if not means and means_csv.exists():
        df = _load_csv(means_csv)
        if df is not None and "component" in df.columns:
            st.markdown("**Cycle means** (last recorded cycle)")
            hit = df[df["component"] == comp_id]
            if len(hit):
                st.dataframe(hit, use_container_width=True, hide_index=True)
            return
    if not means or comp_id not in means:
        return
    row = means[comp_id]
    st.markdown("**Cycle means** (last recorded cycle)")
    metrics = {
        "P_mean": f"{row['P_mean_bar']:.4f} bar",
        "T_mean": f"{row['T_mean_K']:.2f} K",
    }
    if "m_mean_kg" in row:
        metrics["m_mean"] = f"{row['m_mean_kg']:.6g} kg"
    st.dataframe(
        [{"quantity": k, "value": v} for k, v in metrics.items()],
        use_container_width=True,
        hide_index=True,
    )
    ym = row.get("Y_mean") or {}
    if ym:
        st.dataframe(
            [
                {"species": sp, "Y_mean": round(float(v), 6)}
                for sp, v in ym.items()
                if float(v) > 1e-12
            ],
            use_container_width=True,
            hide_index=True,
        )


def _inspector(comp, cfg, out_dir: Path) -> None:
    from ui.component_catalog import KIND_COLORS

    color = KIND_COLORS.get(comp.kind, "#555")
    st.markdown(
        f'<div class="nl-panel">'
        f'<span class="nl-kind" style="background:{color}">{comp.kind}</span>'
        f"<h3 style='margin:0.15rem 0 0.35rem 0;font-size:1.25rem'>{comp.label}</h3>"
        f"<p style='color:#4b5563;margin:0'>{comp.blurb}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Parameters", "Data", "Exports"])
    params = comp.params_fn(cfg)

    with tabs[0]:
        _component_mean_panel(comp.id, out_dir)
        if comp.id == "condenser":
            st.info(
                "This table is **read-only** (loaded YAML). "
                "To change Tw / h / area / volume / efficiency, use the left "
                "**Controls → Parameters → Condenser** expander, then re-run."
            )
        else:
            st.caption(
                "Read-only snapshot of the loaded config. "
                "Edit in **Controls → Parameters**, then re-run."
            )
        st.dataframe(_param_rows(params), use_container_width=True, hide_index=True)
        if comp.id == "thermo" and cfg.injections:
            st.markdown("**Injectors**")
            rows = []
            for inj in cfg.injections:
                rows.append(
                    {
                        "id": inj.id,
                        "enabled": inj.enabled,
                        "target": inj.target,
                        "composition": ", ".join(f"{k}:{v}" for k, v in inj.composition.items()),
                        "mdot_kg_s": inj.mdot_kg_s,
                        "pulse_mass_kg": inj.pulse_mass_kg,
                        "pulse_CA": f"{inj.pulse_start_deg}…+{inj.pulse_duration_deg} ({inj.angle_basis})",
                        "T_K": inj.temperature_K,
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.caption(
                "Edit injector T / rates in **Controls → Parameters** (and O₂ [g/s] load), then re-run. "
                "Default mechanism is Wang H₂ (`mechanisms/wang_h2/`); AR is included."
            )

    with tabs[1]:
        df = _load_csv(out_dir / "cycle.csv")
        if df is None:
            st.info("No cycle data yet — run a simulation from Controls.")
        elif not comp.series:
            st.info("This component has no time-series channels. See Parameters / Exports.")
            for fname, caption in comp.extra_images:
                cid = CHART_BY_FILENAME.get(fname)
                if cid and _show_export_chart(cid, out_dir, cfg, df=df, key=f"explore_data_{comp.id}_{cid}"):
                    continue
                p = out_dir / fname
                fb = ROOT / "results" / fname
                target = p if p.exists() else fb
                if target.exists():
                    st.caption(_chart_label_for_file(fname, caption))
                    st.caption("Static PNG export (no live data builder).")
        else:
            available = [s for s in comp.series if s.column in df.columns]
            missing = [s.column for s in comp.series if s.column not in df.columns]
            if missing:
                st.caption(f"Missing columns (run a fresh export): {', '.join(missing)}")
            if available:
                from ui.interactive_charts import fig_component_series, render_chart

                cyl_id = None
                if comp.kind == "cylinder" and comp.id.startswith("cylinder_"):
                    try:
                        cyl_id = int(comp.id.split("_", 1)[1])
                    except ValueError:
                        cyl_id = None
                _, _, _, explore_summary = _load_summary(out_dir)
                fig = fig_component_series(
                    df,
                    available,
                    title=f"{comp.label} — last recorded cycle",
                    cfg=cfg,
                    cylinder_id=cyl_id,
                    summary=explore_summary or None,
                )
                if fig is not None:
                    render_chart(
                        st,
                        fig,
                        "NL-CH-18",
                        subtitle=comp.label,
                        width=WORKSPACE_CHART_WIDTH_PX,
                        key=f"explore_series_{comp.id}",
                    )
            for fname, caption in comp.extra_images:
                cid = CHART_BY_FILENAME.get(fname)
                if cid and _show_export_chart(cid, out_dir, cfg, df=df, key=f"explore_data_{comp.id}_{cid}"):
                    continue
                p = out_dir / fname
                if p.exists():
                    st.caption(_chart_label_for_file(fname, caption))
                    st.caption("Static PNG export (no live data builder).")

    with tabs[2]:
        from ui.interactive_charts import build_export_chart_by_filename, render_chart

        _, balance, perf, summary = _load_summary(out_dir)
        df = _load_csv(out_dir / "cycle.csv")
        related = {
            "pressure_traces.png": "All pressures",
            "manifold_pressure.png": "Cycle-mean manifold pressures",
            "convergence.png": "Convergence vs cycle",
            "mass_temperature.png": "Mass & temperature",
            "valve_mdot.png": "Valve mass flows",
            "pv_diagram.png": "p–V diagram",
            "compositions.png": "Local compositions",
            "composition_stack.png": "Composition stack",
            "condensate_mdot.png": "Condenser H₂O knockout effectiveness",
            "injection_vs_condensate.png": "Injection vs condensate removed",
            "injection_mdot.png": "Injector mass flows",
            "mass_flow_balance.png": "Mass in vs out",
            "engine_kpis.png": "Efficiency & power KPIs",
            "wiebe_mfb.png": "Wiebe HRR as run",
            "flame_speed_burn_duration.png": "S_L and burn duration vs cycle",
            "autoignition_delay.png": "End-gas ignition delay tau",
            "livengood_wu.png": "Livengood-Wu knock integral",
            "cylinder_heat_transfer.png": "Cylinder wall heat transfer",
            "engine_layout.png": "Layout",
            "four_cylinder_event_diagram.png": "Events",
        }
        shown = 0
        for fname, caption in related.items():
            if not (
                comp.kind in {"cylinder", "manifold", "valve", "combustion", "crank"}
                or fname.startswith("engine")
            ):
                continue
            fig = build_export_chart_by_filename(
                fname,
                df=df,
                summary=summary,
                perf=perf,
                balance=balance,
                cfg=cfg,
            )
            if fig is None:
                continue
            with st.expander(_chart_label_for_file(fname, caption), expanded=False):
                render_chart(st, fig, CHART_BY_FILENAME[fname], width=WORKSPACE_CHART_WIDTH_PX, key=f"explore_related_{comp.id}_{fname}")
                shown += 1
        summary_path = out_dir / "cycle_summary.json"
        if summary_path.exists():
            with st.expander("Cycle summary JSON", expanded=False):
                st.json(json.loads(summary_path.read_text(encoding="utf-8")))
        if shown == 0 and not summary_path.exists():
            st.caption("Exports appear here after a run.")


def _append_log(msg: str, log_box=None) -> None:
    from datetime import datetime

    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    log = st.session_state.setdefault("run_log", [])
    log.append(line)
    # Keep last 400 lines
    if len(log) > 400:
        del log[:-400]
    html = (
        f'<pre class="nl-log" id="nl-run-log">{_escape_log(chr(10).join(log))}</pre>'
        '<script>var el=document.getElementById("nl-run-log");'
        "if(el){el.scrollTop=el.scrollHeight;}</script>"
    )
    boxes = log_box if isinstance(log_box, (list, tuple)) else ([log_box] if log_box is not None else [])
    for box in boxes:
        if box is not None:
            box.markdown(html, unsafe_allow_html=True)


def _escape_log(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _load_summary(out_dir: Path) -> tuple[dict, dict, dict, dict]:
    summary_path = out_dir / "cycle_summary.json"
    if not summary_path.exists():
        return {}, {}, {}, {}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        perf = dict(summary.get("engine_performance") or {})
        for key in ("o2_mass_pct", "speed_rpm"):
            if key in summary and key not in perf:
                perf[key] = summary[key]
        return (
            summary.get("component_means") or {},
            summary.get("mass_flow_balance") or {},
            perf,
            summary,
        )
    except Exception:
        return {}, {}, {}, {}


def _show_export_chart(
    chart_id: str,
    out_dir: Path,
    cfg: Any,
    *,
    subtitle: str | None = None,
    key: str | None = None,
    df: Any = None,
    summary: dict | None = None,
    perf: dict | None = None,
    balance: dict | None = None,
    width: int | None = None,
) -> bool:
    from ui.interactive_charts import build_export_chart, render_chart

    if df is None:
        df = _load_csv(out_dir / "cycle.csv")
    if summary is None or perf is None or balance is None:
        _, bal, pf, summ = _load_summary(out_dir)
        summary = summary if summary is not None else summ
        perf = perf if perf is not None else pf
        balance = balance if balance is not None else bal
    fig = build_export_chart(
        chart_id,
        df=df,
        summary=summary,
        perf=perf,
        balance=balance,
        cfg=cfg,
    )
    if fig is None:
        return False
    render_chart(
        st,
        fig,
        chart_id,
        subtitle=subtitle,
        key=key or f"export_{chart_id}",
        width=width if width is not None else WORKSPACE_CHART_WIDTH_PX,
    )
    return True


def _update_live_cycle_charts(
    history: list[dict[str, Any]],
    *,
    cfg: Any,
    mdot_o2_g_s: float,
    tol: float,
    slots: dict[str, Any],
) -> None:
    """Refresh cycle-mean Plotly charts after each completed cycle."""
    from ui.interactive_charts import (
        fig_convergence,
        fig_cylinder_cycle_means,
        fig_injection_vs_condensate,
        fig_manifold_mass,
        fig_manifold_pressure,
        fig_manifold_temperature,
        fig_opt_progress,
        fig_system_mass_total,
        render_chart_into,
    )

    summary = {
        "convergence_history": history,
        "convergence_tol": tol,
        "mdot_o2_g_s": mdot_o2_g_s,
        "load_pct": mdot_o2_g_s,
        "speed_rpm": float(getattr(cfg.engine, "speed_rpm", 0.0) or 0.0),
    }
    w = WORKSPACE_CHART_WIDTH_PX
    if "opt_progress" in slots:
        render_chart_into(
            slots["opt_progress"],
            fig_opt_progress(summary),
            "NL-CH-06",
            subtitle="ηᵢ & valve timing (live)",
            width=w,
            empty_message="Integrating cycle 1…",
        )
    render_chart_into(
        slots["manifold"],
        fig_manifold_pressure(summary),
        "NL-CH-05",
        width=w,
        empty_message="Integrating cycle 1…",
    )
    if "manifold_T" in slots:
        render_chart_into(
            slots["manifold_T"],
            fig_manifold_temperature(summary),
            "NL-CH-05",
            subtitle="cycle-mean temperatures",
            width=w,
            empty_message="Integrating cycle 1…",
        )
    if "manifold_m" in slots:
        render_chart_into(
            slots["manifold_m"],
            fig_manifold_mass(summary),
            "NL-CH-05",
            subtitle="cycle-mean mass",
            width=w,
            empty_message="Integrating cycle 1…",
        )
    if "system_mass" in slots:
        render_chart_into(
            slots["system_mass"],
            fig_system_mass_total(summary),
            "NL-CH-19",
            width=w,
            empty_message="Integrating cycle 1…",
        )
    if "inj_vs_cond" in slots:
        render_chart_into(
            slots["inj_vs_cond"],
            fig_injection_vs_condensate(summary),
            "NL-CH-20",
            width=w,
            empty_message="Integrating cycle 1…",
        )
    render_chart_into(
        slots["convergence"],
        fig_convergence(summary),
        "NL-CH-06",
        subtitle="full convergence stack",
        width=w,
        empty_message="Integrating cycle 1…",
    )
    if "cyl_means" in slots:
        render_chart_into(
            slots["cyl_means"],
            fig_cylinder_cycle_means(summary),
            "NL-CH-06",
            subtitle="Cylinder cycle-mean P",
            width=w,
            empty_message="Integrating cycle 1…",
        )


def _render_live_cycle_chart_slots() -> dict[str, Any]:
    """Placeholder containers for per-cycle chart updates during a run."""
    st.markdown("##### Cycle-mean trends (live)")
    st.caption(
        "Updates after each cycle. Top: **ηᵢ + IVC/EVO**; then manifold **P** / **T** / **m**; "
        "**total system mass**; **injection vs condensate** (incl. H₂/O₂ ṁ); then full convergence."
    )
    slots = {
        "opt_progress": st.empty(),
        "manifold": st.empty(),
        "manifold_T": st.empty(),
        "manifold_m": st.empty(),
        "system_mass": st.empty(),
        "inj_vs_cond": st.empty(),
        "convergence": st.empty(),
        "cyl_means": st.empty(),
    }
    return slots


def _render_controls_column(cfg, config_path: Path) -> tuple[str, Path, float, int, float]:
    """Left column — session / fill / load / solver."""
    st.markdown('<p class="nl-panel-tag">Panel · Controls</p>', unsafe_allow_html=True)
    with st.container(border=True):
        mode = st.selectbox("Mode", ["motored", "fired"], index=1)
        default_out = (
            "results/fired"
            if (ROOT / "results" / "fired" / "cycle.csv").exists()
            else "results/ui_run"
        )
        out_name = st.text_input("Results folder", default_out)
        out_dir = ROOT / out_name
        st.session_state.setdefault("out_dir", str(out_dir))
        st.session_state["out_dir"] = str(out_dir)

        st.divider()
        _render_loop_fill_inputs(cfg)

        st.divider()
        mdot_o2_g_s = _render_load_input(cfg)

        st.divider()
        max_cycles, ca_step_deg = _render_solver_numerics_inputs(cfg)

        st.divider()
        _render_tuning_param_inputs(cfg)

        st.divider()
        _render_valve_timing_opt_inputs(cfg)

        _render_sidebar_scope_note()

        st.divider()
        st.caption("Config")
        st.code(config_path.name, language=None)
        snap = _ui_overrides_snapshot()
        st.caption(
            f"Speed {cfg.engine.speed_rpm:.0f} rpm (YAML default) · "
            f"CR {float(snap['geometry']['compression_ratio']):.1f} (Controls)"
        )
        if st.checkbox("Show raw YAML", value=False):
            st.code(config_path.read_text(encoding="utf-8"), language="yaml")
    return mode, Path(st.session_state["out_dir"]), float(mdot_o2_g_s), int(max_cycles), float(ca_step_deg)


def _render_results_rail(cfg, out_dir: Path, mdot_o2_g_s: float) -> None:
    """Right column — last-run KPIs and exports."""
    from ui.sweep_runner import STANDARD_O2_MDOT_G_S

    st.markdown('<p class="nl-panel-tag">Panel · Results</p>', unsafe_allow_html=True)
    means, balance, perf, summary = _load_summary(out_dir)

    with st.container(border=True):
        st.caption(f"`{out_dir.name}`")
        st.metric("O₂ injection", f"{mdot_o2_g_s:.1f} g/s")
        st.metric("Config speed", f"{cfg.engine.speed_rpm:.0f} rpm")
        cr_ui = st.session_state.get("tun_CR", cfg.geometry.compression_ratio)
        st.metric("CR", f"{float(cr_ui):.1f}")

        cycles_run = summary.get("cycles_run")
        max_lim = summary.get("max_cycles_limit")
        converged = summary.get("converged")
        if cycles_run is not None:
            cyc_label = f"{int(cycles_run)}"
            if max_lim is not None:
                cyc_label = f"{int(cycles_run)} / {int(max_lim)}"
            st.metric(
                "Last run cycles",
                cyc_label,
                delta="converged" if converged else ("not converged" if converged is False else None),
                delta_color="normal" if converged else "off",
            )

        if not perf:
            st.info("Run **Single point** to populate KPIs.")
            return

        h2_g = perf.get("mdot_h2_inj_g_s")
        o2_meas = perf.get("mdot_o2_inj_g_s")
        if h2_g is not None and np.isfinite(float(h2_g)):
            st.metric("H₂ ṁ (cycle)", f"{float(h2_g):.3g} g/s")
        if o2_meas is not None and np.isfinite(float(o2_meas)):
            st.metric("O₂ ṁ (cycle)", f"{float(o2_meas):.3g} g/s")

        st.divider()
        st.metric("Indicated power", f"{perf.get('indicated_power_kW', 0):.2f} kW")
        st.metric("Brake power", f"{perf.get('brake_power_est_kW', 0):.2f} kW")
        t_b = perf.get("brake_torque_Nm")
        st.metric(
            "MBT (brake torque)",
            f"{t_b:.1f} N·m" if t_b is not None and np.isfinite(t_b) else "—",
        )
        eta_i = float(perf.get("eta_indicated_thermal") or 0.0)
        st.metric("η_i thermal", f"{100 * eta_i:.1f} %")
        isfc = perf.get("ISFC_g_per_kWh")
        st.metric(
            "ISFC",
            f"{isfc:.0f} g/kWh" if isfc is not None and np.isfinite(isfc) else "—",
        )
        bsfc = perf.get("BSFC_g_per_kWh")
        st.metric(
            "BSFC",
            f"{bsfc:.0f} g/kWh" if bsfc is not None and np.isfinite(bsfc) else "—",
        )
        m_sys = perf.get("system_total_mass_kg")
        if m_sys is not None and np.isfinite(m_sys):
            m_lbl = f"{m_sys * 1e3:.3f} g" if abs(m_sys) < 1e-3 else f"{m_sys:.4f} kg"
        else:
            m_lbl = "—"
        st.metric("Total system mass", m_lbl)
        st.metric("IMEP", f"{perf.get('IMEP_bar_mean', 0):.2f} bar")
        st.metric("BMEP", f"{perf.get('BMEP_bar_mean', 0):.2f} bar")
        st.metric("PMEP", f"{perf.get('PMEP_bar_mean', 0):.2f} bar")
        st.metric("FMEP", f"{perf.get('FMEP_bar_mean', 0):.2f} bar")

        export_load = summary.get("mdot_o2_g_s", summary.get("load_pct"))
        if export_load is not None and abs(float(export_load) - float(mdot_o2_g_s)) > 0.05:
            st.warning(
                f"Folder export was **{float(export_load):.1f} g/s** O₂; "
                f"controls are **{mdot_o2_g_s:.1f} g/s**."
            )

        st.caption(
            f"@{perf.get('speed_rpm', 0):.0f} rpm"
            + (
                f" · {float(perf.get('mdot_o2_g_s')):.1f} g/s O₂"
                if perf.get("mdot_o2_g_s") is not None
                else (
                    f" · {float(perf.get('o2_mass_pct')):.1f}% O₂"
                    if perf.get("o2_mass_pct") is not None
                    else ""
                )
            )
            + f" · full load = {STANDARD_O2_MDOT_G_S:.0f} g/s"
        )

        with st.expander("More KPIs", expanded=False):
            st.metric("CMEP", f"{perf.get('CMEP_bar_mean', 0):.2f} bar")
            st.metric("Friction power", f"{perf.get('friction_power_kW', 0):.2f} kW")
            st.metric("Pumping power", f"{perf.get('pumping_power_kW', 0):.2f} kW")
            eta_m = perf.get("mechanical_efficiency")
            st.metric(
                "η_mech",
                f"{100 * float(eta_m):.1f} %"
                if eta_m is not None and np.isfinite(float(eta_m))
                else "—",
            )

        boundary_means_csv = out_dir / "boundary_station_means.csv"
        boundary_csv = out_dir / "boundary_stations.csv"
        if boundary_means_csv.exists():
            st.download_button(
                "boundary_station_means.csv",
                data=boundary_means_csv.read_bytes(),
                file_name="boundary_station_means.csv",
                mime="text/csv",
                key="dl_boundary_station_means_rail",
                use_container_width=True,
            )
        if boundary_csv.exists():
            st.download_button(
                "boundary_stations.csv",
                data=boundary_csv.read_bytes(),
                file_name="boundary_stations.csv",
                mime="text/csv",
                key="dl_boundary_stations_rail",
                use_container_width=True,
            )

        if balance.get("rows"):
            with st.expander("Mass balance", expanded=False):
                st.dataframe(
                    [
                        {
                            "stream": r["stream"],
                            "dir": r["direction"],
                            "kg/cyc": round(float(r["mass_kg_cycle"]), 6),
                        }
                        for r in balance["rows"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        if means:
            with st.expander("CV means", expanded=False):
                st.dataframe(
                    _means_overview_rows(means),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_log_dock(*, key: str = "clear_log_btn") -> Any:
    """Sticky bottom run-log strip (st.bottom) — always visible under main area."""
    with st.bottom:
        head_l, head_r = st.columns([5.5, 1.0])
        with head_l:
            st.markdown(
                '<p class="nl-panel-tag nl-log-marker">Panel · Run log</p>',
                unsafe_allow_html=True,
            )
        with head_r:
            clear = st.button("Clear", key=key, use_container_width=True)
        log_box = st.empty()
        if not st.session_state.get("run_log"):
            st.session_state["run_log"] = ["[idle] Ready."]
        log_box.markdown(
            f'<pre class="nl-log" id="nl-run-log">{_escape_log(chr(10).join(st.session_state["run_log"]))}</pre>'
            '<script>var el=document.getElementById("nl-run-log");'
            "if(el){el.scrollTop=el.scrollHeight;}</script>",
            unsafe_allow_html=True,
        )
        if clear:
            st.session_state["run_log"] = ["[idle] Log cleared."]
            st.rerun()
    return log_box


_WORKSPACE_TABS = (
    "Dashboard",
    "Single point",
    "Explore",
    "Full-load curve",
    "Speed–load map",
    "Valve timing",
)


def _select_workspace_tab() -> str:
    """Persistent workspace view (survives reruns after a job finishes)."""
    st.session_state.setdefault("workspace_tab", "Dashboard")
    if st.session_state.get("workspace_tab") not in _WORKSPACE_TABS:
        st.session_state["workspace_tab"] = "Dashboard"
    if st.session_state.get("_pending_full_load"):
        st.session_state["workspace_tab"] = "Full-load curve"
    elif st.session_state.get("_pending_load_map"):
        st.session_state["workspace_tab"] = "Speed–load map"
    elif st.session_state.get("_pending_valve_sweep"):
        st.session_state["workspace_tab"] = "Valve timing"
    elif st.session_state.get("_pending_single"):
        st.session_state["workspace_tab"] = "Single point"
    choice = st.segmented_control(
        "Workspace view",
        options=list(_WORKSPACE_TABS),
        key="workspace_tab",
        label_visibility="collapsed",
    )
    if choice is None or choice not in _WORKSPACE_TABS:
        return str(st.session_state.get("workspace_tab") or "Dashboard")
    return str(choice)


def _render_main_workspace(
    cfg,
    catalog,
    out_dir: Path,
    *,
    mode: str,
    mdot_o2_g_s: float,
    max_cycles: int,
    ca_step_deg: float,
) -> tuple[dict[str, Any] | None, Any]:
    """Panel 2 — workspace views. Progress goes to the bottom Run log only."""
    st.markdown('<p class="nl-panel-tag">Panel · Workspace</p>', unsafe_allow_html=True)
    live_slots: dict[str, Any] | None = None
    with st.container(border=True):
        tab = _select_workspace_tab()
        if tab is None:
            tab = st.session_state.get("workspace_tab", "Dashboard")

        pending_fl = bool(st.session_state.get("_pending_full_load"))
        pending_map = bool(st.session_state.get("_pending_load_map"))
        pending_valve = bool(st.session_state.get("_pending_valve_sweep"))
        pending_single = bool(st.session_state.get("_pending_single"))

        if pending_fl or pending_map or pending_valve:
            if pending_fl:
                kind = "Full-load curve"
            elif pending_map:
                kind = "Speed–load map"
            else:
                kind = "Valve timing"
            st.caption(f"**{kind}** running — progress in the **Run log** below.")
        elif pending_single:
            st.caption(
                "Single-point run in progress — cycle-mean charts update below; "
                "progress in the **Run log**."
            )

        if pending_single and tab == "Single point":
            live_slots = _render_live_cycle_chart_slots()
        elif tab == "Dashboard":
            _tab_dashboard(cfg, out_dir, mdot_o2_g_s)
        elif tab == "Single point":
            _tab_single_point(cfg, out_dir, mode, mdot_o2_g_s, max_cycles, ca_step_deg)
        elif tab == "Explore":
            _tab_explore(catalog, cfg, out_dir)
        elif tab == "Full-load curve":
            _tab_full_load(cfg, mode, mdot_o2_g_s, max_cycles, ca_step_deg)
        elif tab == "Speed–load map":
            _tab_load_map(cfg, mode, mdot_o2_g_s, max_cycles, ca_step_deg)
        elif tab == "Valve timing":
            _tab_valve_timing(cfg, mode, mdot_o2_g_s, max_cycles, ca_step_deg)

    return live_slots, None



def _tab_dashboard(cfg, out_dir: Path, mdot_o2_g_s: float) -> None:
    means, balance, perf, summary = _load_summary(out_dir)
    from ui.sweep_runner import STANDARD_O2_MDOT_G_S

    st.markdown("##### Operating summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Config speed", f"{cfg.engine.speed_rpm:.0f} rpm")
    c2.metric(
        "O₂ injection",
        f"{mdot_o2_g_s:.1f} g/s",
        help="O₂ injector rate (Controls)",
    )
    c3.metric("Results folder", out_dir.name)
    cycles_run = summary.get("cycles_run")
    max_lim = summary.get("max_cycles_limit")
    converged = summary.get("converged")
    conv = summary.get("convergence_history") or []
    o2_total_ivc = None
    if conv:
        o2_total_ivc = conv[-1].get("o2_total_mass_pct_ivc")
    if cycles_run is not None or o2_total_ivc is not None:
        m1, m2 = st.columns(2)
        with m1:
            if cycles_run is not None:
                cyc_label = f"{int(cycles_run)}"
                if max_lim is not None:
                    cyc_label = f"{int(cycles_run)} / {int(max_lim)}"
                st.metric(
                    "Last run cycles",
                    cyc_label,
                    help="Cycles executed vs Controls max. Stops early when converged.",
                    delta="converged" if converged else ("not converged" if converged is False else None),
                    delta_color="normal" if converged else "off",
                )
        with m2:
            if o2_total_ivc is not None and np.isfinite(float(o2_total_ivc)):
                st.metric(
                    "Achieved O₂/total @ IVC",
                    f"{float(o2_total_ivc):.2f} %",
                    help="Last cycle bank-mean O₂ mass fraction of all trapped species at IVC.",
                )
    st.caption(
        f"Controls load applies to new runs. Full load = "
        f"**{STANDARD_O2_MDOT_G_S:.0f} g/s O₂ injection**. "
        "KPIs also appear in the **Results** column."
    )
    with st.expander("Chart reference IDs (cite in chat)", expanded=False):
        for cid, meta in CHARTS.items():
            st.markdown(f"- **{cid}** — {meta['title']}")

    export_load = summary.get("mdot_o2_g_s", summary.get("load_pct"))
    if export_load is not None and abs(float(export_load) - float(mdot_o2_g_s)) > 0.05:
        st.warning(
            f"Dashboard folder was exported at **{float(export_load):.1f} g/s** O₂, "
            f"but Controls is **{mdot_o2_g_s:.1f} g/s**. Re-run Single point to refresh KPIs."
        )

    if not perf:
        st.info(
            "No single-point results yet. Use **Single point** to run one case, "
            "or jump to **Full-load curve** / **Speed–load map** / **Valve timing** for sweeps."
        )
        return

    st.markdown("##### Cycle-mean charts")
    st.caption(
        "**NL-CH-05** — (1) manifold pressures · (2) **breathing VE** @ IVC · "
        "(3) **full gas composition @ IVC** (all species, mass %) · (4) **φ @ IVC**. "
        "Open a chart below (collapsed by default so Controls/Results stay on screen)."
    )
    df = _load_csv(out_dir / "cycle.csv")
    chart_specs = [
        ("NL-CH-05", "Manifold & IVC"),
        ("NL-CH-06", "Convergence · ηᵢ · timing"),
        ("NL-CH-19", "Total system mass"),
        ("NL-CH-20", "Injection vs condensate"),
        ("NL-CH-13", "Injector mass-flow rates"),
        ("NL-CH-12", "Condenser effectiveness"),
        ("NL-CH-14", "Engine KPIs"),
        ("NL-CH-15S", "Mass balance Sankey"),
        ("NL-CH-24", "Energy balance Sankey"),
        ("NL-CH-09", "p–V (last cycle)"),
    ]
    # Expanders keep the three-column shell compact: Streamlit equalizes
    # column heights, so open Plotly charts used to create ~7kpx blank rails.
    for chart_id, label in chart_specs:
        with st.expander(label, expanded=False):
            ok = _show_export_chart(
                chart_id,
                out_dir,
                cfg,
                df=df,
                summary=summary,
                perf=perf,
                balance=balance,
                key=f"dash_{chart_id}",
            )
            if not ok:
                st.caption("Run a simulation to populate this chart.")

    with st.expander("Gas-path stations", expanded=False):
        means_rows = _boundary_means_table_rows(summary.get("boundary_station_means"))
        if not means_rows:
            means_csv = out_dir / "boundary_station_means.csv"
            if means_csv.exists():
                bdf = _load_csv(means_csv)
                if bdf is not None and not bdf.empty:
                    rebuilt: list[dict] = []
                    for _, r in bdf.iterrows():
                        ym = {
                            c[2:]: float(r[c])
                            for c in bdf.columns
                            if c.startswith("Y_") and np.isfinite(r[c])
                        }
                        rebuilt.append(
                            {
                                "station": r.get("station"),
                                "label": r.get("label", r.get("station")),
                                "P_mean_bar": r.get("P_mean_bar"),
                                "T_mean_K": r.get("T_mean_K"),
                                "mdot_mean_kg_s": r.get("mdot_mean_kg_s"),
                                "mdot_when_flowing_kg_s": r.get("mdot_when_flowing_kg_s"),
                                "flow_duty": r.get("flow_duty"),
                                "Y_mean": ym,
                            }
                        )
                    means_rows = _boundary_means_table_rows(rebuilt)
        if means_rows:
            st.markdown("**Cycle-mean station table**")
            st.caption(
                "P/T/Y averaged while flowing (ṁ > 0). "
                "ṁ mean = full-cycle average; ṁ flowing = mean during flow only. "
                "Runners/cylinder shown for cyl 1."
            )
            st.dataframe(means_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("Run a simulation to populate this table.")

    fl = st.session_state.get("full_load_df")
    mp = st.session_state.get("load_map_df")
    vt = st.session_state.get("valve_timing_df")
    if fl is not None or mp is not None or vt is not None:
        st.markdown("##### Cached sweeps (this session)")
        c_a, c_b, c_c = st.columns(3)
        with c_a:
            if fl is not None:
                st.caption("Full-load curve")
                st.dataframe(fl, use_container_width=True, hide_index=True)
        with c_b:
            if mp is not None:
                st.caption("Speed–load map")
                st.dataframe(mp, use_container_width=True, hide_index=True)
        with c_c:
            if vt is not None:
                st.caption("Valve timing")
                st.dataframe(vt, use_container_width=True, hide_index=True)



def _tab_single_point(
    cfg,
    out_dir: Path,
    mode: str,
    mdot_o2_g_s: float,
    max_cycles: int,
    ca_step_deg: float,
) -> None:
    from ui.sweep_runner import (
        STANDARD_O2_MDOT_G_S,
        mdots_from_load,
        o2_mass_fraction_in_intake_flow,
    )

    st.caption(
        f"Load = **{mdot_o2_g_s:.1f} g/s O₂** (Controls). "
        f"H₂ = ṁ_O₂/8 (stoich). Full load = {STANDARD_O2_MDOT_G_S:.0f} g/s."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        speed = st.number_input(
            "Speed [rpm]",
            min_value=500.0,
            max_value=8000.0,
            value=float(cfg.engine.speed_rpm),
            step=100.0,
            key="sp_speed",
        )
    with c2:
        st.metric("O₂ injection", f"{mdot_o2_g_s:.1f} g/s", help="Set in Controls")
    with c3:
        _init_loop_fill_defaults(cfg)
        st.metric(
            "System P",
            f"{float(st.session_state['system_P_bar']):.3f} bar abs",
            help="Loop fill pressure (Controls)",
        )
    with c4:
        st.metric(
            "Fill T",
            f"{float(st.session_state['system_T_C']):.0f} °C",
            help="Loop fill temperature (Controls)",
        )
    mdot_h2, mdot_o2, mdot_loop = mdots_from_load(
        cfg,
        float(mdot_o2_g_s),
        speed_rpm=float(speed),
        pressure_Pa=float(st.session_state.get("system_boundary_Pa", cfg.thermo.intake_pressure_Pa)),
        temperature_K=float(st.session_state.get("system_boundary_T_K", cfg.thermo.intake_temperature_K)),
    )
    achieved = o2_mass_fraction_in_intake_flow(mdot_h2, mdot_o2, mdot_loop)
    st.caption(
        f"ṁ @ {speed:.0f} rpm · O₂ in stream={achieved:.2f}% · "
        f"mdot_loop={mdot_loop:.3e} · mdot_O₂={mdot_o2:.3e} · mdot_H₂={mdot_h2:.3e} kg/s"
    )

    st.caption(f"Solver: max cycles **{max_cycles}**, CA step **{ca_step_deg:.2f}°** (Controls)")

    run_col, _ = st.columns([1, 3])
    with run_col:
        do_run = st.button("Run & export", type="primary", use_container_width=True)

    if do_run:
        _init_loop_fill_defaults(cfg)
        # Do not write workspace_tab here — segmented_control already owns that key.
        st.session_state["_pending_single"] = {
            "mode": mode,
            "out_dir": str(out_dir),
            "speed_rpm": float(speed),
            "m_o2_g_cycle": float(mdot_o2_g_s),
            "system_pressure_Pa": float(st.session_state["system_boundary_Pa"]),
            "intake_temperature_K": float(st.session_state["system_boundary_T_K"]),
            "max_cycles": int(max_cycles),
            "ca_step_deg": float(ca_step_deg),
            "stop_on_convergence": not bool(st.session_state.get("run_to_max_cycles", False)),
            "hot_start_from_snapshot": bool(
                st.session_state.get("hot_start_from_snapshot", True)
            ),
            "save_hot_start_snapshot": bool(
                st.session_state.get("save_hot_start_snapshot", True)
            ),
            "valve_timing_opt": _valve_timing_opt_snapshot(),
            "ui_overrides": _ui_overrides_snapshot(),
        }
        st.session_state["run_log"] = []
        st.rerun()


def _tab_explore(catalog: dict, cfg, out_dir: Path) -> None:
    if "selected_component" not in st.session_state:
        st.session_state["selected_component"] = "intake_manifold"
    qp = st.query_params.get("component")
    if isinstance(qp, list):
        qp = qp[0] if qp else None
    if qp and qp in catalog:
        st.session_state["selected_component"] = qp
    selected = st.session_state["selected_component"]
    if selected not in catalog:
        selected = "intake_manifold"
        st.session_state["selected_component"] = selected

    _schematic(catalog, selected)
    st.divider()
    _inspector(catalog[selected], cfg, out_dir)


def _tab_full_load(
    cfg,
    mode: str,
    mdot_o2_g_s: float,
    max_cycles: int,
    ca_step_deg: float,
) -> None:
    from ui.sweep_runner import (
        linspace_or_list,
        mdots_from_load,
    )

    st.caption(
        f"Fixed O₂ injection **{mdot_o2_g_s:.1f} g/s** (Controls) vs speed. "
        "H₂ = ṁ_O₂/8 (stoichiometric)."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.metric("O₂ injection", f"{mdot_o2_g_s:.1f} g/s", help="Set in Controls")
        speed_mode = st.radio(
            "Speed grid",
            ["range", "list"],
            horizontal=True,
            key="fl_speed_mode",
        )
        mh, mo, mloop = mdots_from_load(
            cfg,
            float(mdot_o2_g_s),
            speed_rpm=float(cfg.engine.speed_rpm),
            pressure_Pa=float(st.session_state.get("system_boundary_Pa", cfg.thermo.intake_pressure_Pa)),
            temperature_K=float(st.session_state.get("system_boundary_T_K", cfg.thermo.intake_temperature_K)),
        )
        st.caption(
            f"@ {cfg.engine.speed_rpm:.0f} rpm: mdot_O₂={mo:.3e}, mdot_H₂={mh:.3e}, "
            f"mdot_loop={mloop:.3e} kg/s"
        )
    with c2:
        if speed_mode == "range":
            n_min = st.number_input("N min [rpm]", value=500.0, step=100.0, key="fl_nmin")
            n_max = st.number_input("N max [rpm]", value=6000.0, step=100.0, key="fl_nmax")
            n_pts = st.number_input("Points", min_value=2, max_value=41, value=20, key="fl_npts")
            list_text = ""
        else:
            n_min, n_max, n_pts = 500.0, 6000.0, 20
            list_text = st.text_input(
                "Speeds [rpm]",
                value="500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000",
                key="fl_list",
            )

    st.caption(
        f"Solver: max cycles **{max_cycles}**, CA step **{ca_step_deg:.2f}°** per point (Controls)"
    )
    if st.button("Run full-load curve", type="primary", key="fl_run"):
        try:
            speeds = linspace_or_list(
                speed_mode,
                list_text=list_text,
                n_min=float(n_min),
                n_max=float(n_max),
                n_points=int(n_pts),
            )
        except Exception as exc:
            st.error(str(exc))
            return
        # Tab stays via pending flag + _select_workspace_tab (before widget).
        st.session_state["_pending_full_load"] = {
            "mode": mode,
            "speeds": speeds,
            "m_o2_g_cycle": float(mdot_o2_g_s),
            "system_pressure_Pa": float(st.session_state["system_boundary_Pa"]),
            "intake_temperature_K": float(st.session_state["system_boundary_T_K"]),
            "max_cycles": int(max_cycles),
            "ca_step_deg": float(ca_step_deg),
            "stop_on_convergence": not bool(st.session_state.get("run_to_max_cycles", False)),
            "valve_timing_opt": _valve_timing_opt_snapshot(),
            "ui_overrides": _ui_overrides_snapshot(),
        }
        st.session_state["run_log"] = [
            f"[idle] Queued full-load curve | {len(speeds)} speeds | O₂={mdot_o2_g_s:.1f} g/s"
        ]
        st.rerun()

    df = st.session_state.get("full_load_df")
    if df is None:
        csv_p = ROOT / "results" / "sweeps" / "full_load_curve.csv"
        if csv_p.exists():
            import pandas as pd

            df = pd.read_csv(csv_p)
            st.session_state["full_load_df"] = df
    if df is not None and len(df):
        from ui.interactive_charts import fig_full_load_curves, render_chart

        fig = fig_full_load_curves(df)
        if fig is not None:
            if "mdot_o2_g_s" in df.columns:
                o2_lab = f"{float(df['mdot_o2_g_s'].iloc[0]):.1f} g/s O2"
            elif "o2_mass_pct" in df.columns:
                o2_lab = f"{float(df['o2_mass_pct'].iloc[0]):.0f}% O2 mass"
            else:
                o2_lab = "13 g/s O2"
            rev = int(st.session_state.get("full_load_chart_rev", 0))
            render_chart(
                st,
                fig,
                "NL-CH-16",
                subtitle=o2_lab,
                width=SWEEP_CHART_WIDTH_PX,
                key=f"tab_full_load_curve_r{rev}",
            )
        rev = int(st.session_state.get("full_load_chart_rev", 0))
        st.dataframe(df, use_container_width=True, hide_index=True, key=f"fl_table_r{rev}")
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="full_load_curve.csv",
            mime="text/csv",
            key=f"fl_dl_r{rev}",
        )


def _seed_map_grid_from_current(
    cfg,
    mdot_o2_g_s: float,
    *,
    force: bool = False,
) -> tuple[float, float]:
    """Set speed–load map grid widgets from the current Controls / single-point state."""
    speed_now = float(st.session_state.get("sp_speed", cfg.engine.speed_rpm))
    o2_now = max(float(mdot_o2_g_s), 0.0)

    def _set(key: str, value: float | int | str) -> None:
        if force or key not in st.session_state:
            st.session_state[key] = value

    n_lo = float(max(500.0, speed_now - 500.0))
    n_hi = float(max(n_lo + 100.0, speed_now + 500.0))
    _set("map_nmin", n_lo)
    _set("map_nmax", n_hi)
    _set("map_npts", 4)
    _set(
        "map_list",
        ", ".join(f"{p:.0f}" for p in sorted({n_lo, speed_now, n_hi})),
    )

    o2_hi = float(o2_now if o2_now > 0.0 else 13.0)
    o2_lo = float(max(0.0, 0.25 * o2_hi))
    if o2_hi <= o2_lo:
        o2_hi = o2_lo + 1.0
    _set("map_o2_min", o2_lo)
    _set("map_o2_max", o2_hi)
    _set("map_o2_npts", 4)
    mid = 0.5 * (o2_lo + o2_hi)
    _set(
        "map_o2_list",
        ", ".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in (o2_lo, mid, o2_hi)),
    )
    return speed_now, o2_now


def _tab_load_map(
    cfg,
    mode: str,
    mdot_o2_g_s: float,
    max_cycles: int,
    ca_step_deg: float,
) -> None:
    from ui.sweep_runner import linspace_or_list

    speed_now, o2_now = _seed_map_grid_from_current(cfg, mdot_o2_g_s, force=False)

    st.caption(
        "Speed × load map. Sweep grid = speed × **O₂ injection [g/s]** (H₂ = O₂/8). "
        "Grid defaults from the current point "
        f"(**{speed_now:.0f} rpm**, **{o2_now:.1f} g/s O₂**)."
    )
    if st.button("Reset grid to current", key="map_reset_grid"):
        _seed_map_grid_from_current(cfg, mdot_o2_g_s, force=True)
        st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        speed_mode = st.radio(
            "Speed grid",
            ["range", "list"],
            horizontal=True,
            key="map_speed_mode",
        )
        if speed_mode == "range":
            # value= is only used if the key is absent; seeding above sets keys first.
            n_min = st.number_input("N min [rpm]", value=1000.0, step=100.0, key="map_nmin")
            n_max = st.number_input("N max [rpm]", value=2500.0, step=100.0, key="map_nmax")
            n_pts = st.number_input(
                "Speed points", min_value=2, max_value=12, value=4, key="map_npts"
            )
            list_text = ""
        else:
            n_min = float(st.session_state.get("map_nmin", 1000.0))
            n_max = float(st.session_state.get("map_nmax", 2500.0))
            n_pts = int(st.session_state.get("map_npts", 4))
            list_text = st.text_input("Speeds [rpm]", value=f"{speed_now:.0f}", key="map_list")
    with c2:
        o2_mode = st.radio(
            "O₂ grid",
            ["range", "list"],
            horizontal=True,
            key="map_o2_mode",
            help="Absolute O₂ injector rates [g/s]; H₂ = O₂/8. Max defaults to Controls O₂.",
        )
        if o2_mode == "range":
            o2_min = st.number_input(
                "O₂ min [g/s]", value=3.0, step=0.5, min_value=0.0, key="map_o2_min"
            )
            o2_max = st.number_input(
                "O₂ max [g/s]", value=13.0, step=0.5, min_value=0.0, key="map_o2_max"
            )
            o2_pts = st.number_input(
                "O₂ points", min_value=2, max_value=12, value=4, key="map_o2_npts"
            )
            o2_list_text = ""
        else:
            o2_min = float(st.session_state.get("map_o2_min", max(0.0, 0.25 * o2_now)))
            o2_max = float(st.session_state.get("map_o2_max", o2_now if o2_now > 0 else 13.0))
            o2_pts = int(st.session_state.get("map_o2_npts", 4))
            o2_list_text = st.text_input(
                "O₂ injection [g/s]",
                value=f"{o2_now:.1f}",
                key="map_o2_list",
                help="Comma-separated absolute O₂ injector rates; H₂ = O₂/8",
            )
        qty = st.selectbox(
            "Map quantity (color)",
            [
                "indicated_power_kW",
                "brake_power_est_kW",
                "brake_torque_Nm",
                "IMEP_bar_mean",
                "CMEP_bar_mean",
                "PMEP_bar_mean",
                "FMEP_bar_mean",
                "BMEP_bar_mean",
                "eta_indicated_thermal",
                "eta_brake_thermal",
                "P_peak_bar",
                "dP_dtheta_max_bar_per_deg",
                "spark_timing_deg_aTDC",
                "soc_deg",
                "combustion_duration_deg",
                "ISFC_g_per_kWh",
                "BSFC_g_per_kWh",
                "system_total_mass_kg",
            ],
            key="map_qty",
        )
        y_axis = st.selectbox(
            "Y-axis",
            [
                "mdot_o2_g_s",
                "load_pct",
                "load_frac",
                "o2_mass_pct",
                "BMEP_bar_mean",
                "IMEP_bar_mean",
                "intake_pressure_bar",
                "intake_pressure_gauge_bar",
                "system_pressure_bar",
                "system_pressure_gauge_bar",
            ],
            key="map_yaxis",
            help="Vertical axis of the contour. Sweep grid is still speed × O₂ g/s; "
            "non-O₂ axes use measured KPIs at each point.",
        )

    st.caption(
        f"Solver: max cycles **{max_cycles}**, CA step **{ca_step_deg:.2f}°** per point (Controls)"
    )

    try:
        o2_rates = linspace_or_list(
            o2_mode,
            list_text=o2_list_text,
            n_min=float(o2_min),
            n_max=float(o2_max),
            n_points=int(o2_pts),
        )
        speeds_preview = linspace_or_list(
            speed_mode,
            list_text=list_text,
            n_min=float(n_min),
            n_max=float(n_max),
            n_points=int(n_pts),
        )
        n_jobs = len(speeds_preview) * max(len(o2_rates), 1)
        st.caption(
            f"Grid: {len(speeds_preview)} speeds x {len(o2_rates)} O2 levels = **{n_jobs}** runs"
        )
    except Exception as exc:
        st.warning(str(exc))
        n_jobs = 0

    do_run = st.button("Run speed-oxygen map", type="primary", key="map_run")
    if do_run and n_jobs > 0:
        try:
            speeds = linspace_or_list(
                speed_mode,
                list_text=list_text,
                n_min=float(n_min),
                n_max=float(n_max),
                n_points=int(n_pts),
            )
            o2_rates = linspace_or_list(
                o2_mode,
                list_text=o2_list_text,
                n_min=float(o2_min),
                n_max=float(o2_max),
                n_points=int(o2_pts),
            )
        except Exception as exc:
            st.error(str(exc))
            return
        st.session_state["_pending_load_map"] = {
            "mode": mode,
            "speeds": speeds,
            "mdot_o2_g_s_list": o2_rates,
            "system_pressure_Pa": float(st.session_state["system_boundary_Pa"]),
            "intake_temperature_K": float(st.session_state["system_boundary_T_K"]),
            "max_cycles": int(max_cycles),
            "ca_step_deg": float(ca_step_deg),
            "stop_on_convergence": not bool(st.session_state.get("run_to_max_cycles", False)),
            "valve_timing_opt": _valve_timing_opt_snapshot(),
            "ui_overrides": _ui_overrides_snapshot(),
        }
        st.session_state["run_log"] = [
            f"[idle] Queued speed–load map | {len(speeds)}×{len(o2_rates)} "
            f"= {len(speeds) * len(o2_rates)} points"
        ]
        st.rerun()

    df = st.session_state.get("load_map_df")
    if df is None:
        csv_p = ROOT / "results" / "sweeps" / "speed_load_map.csv"
        if csv_p.exists():
            import pandas as pd

            df = pd.read_csv(csv_p)
            st.session_state["load_map_df"] = df
    if df is not None and len(df):
        from ui.interactive_charts import fig_load_map, render_chart

        y_plot = y_axis if y_axis in df.columns else None
        if y_plot is None:
            st.caption(
                f"Y-axis **{y_axis}** is not in this map CSV — "
                f"showing default load column. Re-run the map if needed."
            )
        fig = fig_load_map(df, quantity=qty, y_column=y_plot)
        if fig is not None:
            rev = int(st.session_state.get("load_map_chart_rev", 0))
            render_chart(
                st,
                fig,
                "NL-CH-17",
                subtitle=f"{qty} vs {y_plot or 'load'}",
                width=SWEEP_CHART_WIDTH_PX,
                key=f"tab_load_map_r{rev}_{qty}_{y_plot or 'auto'}",
            )
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="speed_oxygen_map.csv",
            mime="text/csv",
            key="map_dl",
        )


def _tab_valve_timing(
    cfg,
    mode: str,
    mdot_o2_g_s: float,
    max_cycles: int,
    ca_step_deg: float,
) -> None:
    from noble_loop.valve import open_duration_deg
    from ui.sweep_runner import linspace_or_list

    speed_now = float(st.session_state.get("sp_speed", cfg.engine.speed_rpm))
    iv = cfg.valves.intake
    ev = cfg.valves.exhaust
    ivo0 = float(st.session_state.get("tun_ivo", iv.open_deg))
    ivc0 = float(st.session_state.get("tun_ivc", iv.close_deg))
    evo0 = float(st.session_state.get("tun_evo", ev.open_deg))
    evc0 = float(st.session_state.get("tun_evc", ev.close_deg))
    dur_in0 = open_duration_deg(ivo0, ivc0)
    dur_ex0 = open_duration_deg(evo0, evc0)

    st.caption(
        f"Valve open/close sweep at fixed **{speed_now:.0f} rpm** and "
        f"**{mdot_o2_g_s:.1f} g/s O₂** (Controls). "
        "Sweeps one event angle while holding that valve's **open duration** fixed "
        "(close = open + duration, with 720° wrap). H₂ = O₂/8."
    )

    axis = st.radio(
        "Sweep axis",
        ["ivo", "ivc", "evo", "evc"],
        horizontal=True,
        format_func=lambda a: {
            "ivo": "IVO (intake open)",
            "ivc": "IVC (intake close)",
            "evo": "EVO (exhaust open)",
            "evc": "EVC (exhaust close)",
        }[a],
        key="vt_axis",
        help="Companion open/close is derived so open duration stays constant.",
    )
    baseline = {"ivo": ivo0, "ivc": ivc0, "evo": evo0, "evc": evc0}[axis]

    d1, d2 = st.columns(2)
    with d1:
        if "vt_dur_in" not in st.session_state:
            st.session_state["vt_dur_in"] = float(dur_in0)
        st.number_input(
            "Intake open duration [deg]",
            min_value=1.0,
            max_value=719.0,
            step=1.0,
            key="vt_dur_in",
            help="Default = current IVC − IVO from Controls / YAML.",
        )
    with d2:
        if "vt_dur_ex" not in st.session_state:
            st.session_state["vt_dur_ex"] = float(dur_ex0)
        st.number_input(
            "Exhaust open duration [deg]",
            min_value=1.0,
            max_value=719.0,
            step=1.0,
            key="vt_dur_ex",
            help="Default = current EVC − EVO from Controls / YAML.",
        )

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Speed", f"{speed_now:.0f} rpm", help="From Single point / config")
        st.metric("O₂ injection", f"{mdot_o2_g_s:.1f} g/s", help="Set in Controls")
        grid_mode = st.radio(
            "Angle grid",
            ["range", "list"],
            horizontal=True,
            key="vt_grid_mode",
        )
    with c2:
        if grid_mode == "range":
            a_min = st.number_input(
                f"{axis.upper()} min [deg]",
                value=float(baseline - 20.0),
                step=1.0,
                key="vt_amin",
            )
            a_max = st.number_input(
                f"{axis.upper()} max [deg]",
                value=float(baseline + 20.0),
                step=1.0,
                key="vt_amax",
            )
            a_pts = st.number_input(
                "Points", min_value=2, max_value=41, value=9, key="vt_apts"
            )
            list_text = ""
        else:
            a_min, a_max, a_pts = baseline - 20.0, baseline + 20.0, 9
            list_text = st.text_input(
                f"{axis.upper()} angles [deg]",
                value=", ".join(
                    f"{v:.0f}" for v in (baseline - 20.0, baseline, baseline + 20.0)
                ),
                key="vt_list",
            )

    st.caption(
        f"Solver: max cycles **{max_cycles}**, CA step **{ca_step_deg:.2f}°** per point (Controls). "
        f"Baseline window IVO→IVC {ivo0:.0f}→{ivc0:.0f}° ({dur_in0:.0f}°), "
        f"EVO→EVC {evo0:.0f}→{evc0:.0f}° ({dur_ex0:.0f}°)."
    )
    if st.button("Run valve timing sweep", type="primary", key="vt_run"):
        try:
            angles = linspace_or_list(
                grid_mode,
                list_text=list_text,
                n_min=float(a_min),
                n_max=float(a_max),
                n_points=int(a_pts),
            )
        except Exception as exc:
            st.error(str(exc))
            return
        st.session_state["_pending_valve_sweep"] = {
            "mode": mode,
            "axis": axis,
            "values_deg": angles,
            "intake_duration_deg": float(st.session_state.get("vt_dur_in", dur_in0)),
            "exhaust_duration_deg": float(st.session_state.get("vt_dur_ex", dur_ex0)),
            "speed_rpm": float(speed_now),
            "m_o2_g_cycle": float(mdot_o2_g_s),
            "system_pressure_Pa": float(st.session_state["system_boundary_Pa"]),
            "intake_temperature_K": float(st.session_state["system_boundary_T_K"]),
            "max_cycles": int(max_cycles),
            "ca_step_deg": float(ca_step_deg),
            "stop_on_convergence": not bool(st.session_state.get("run_to_max_cycles", False)),
            "valve_timing_opt": {**_valve_timing_opt_snapshot(), "enabled": False},
            "ui_overrides": _ui_overrides_snapshot(),
        }
        st.session_state["run_log"] = [
            f"[idle] Queued valve timing sweep | {axis.upper()} × {len(angles)} | "
            f"{speed_now:.0f} rpm | O₂={mdot_o2_g_s:.1f} g/s | "
            f"dur_in={st.session_state.get('vt_dur_in', dur_in0):.0f}° "
            f"dur_ex={st.session_state.get('vt_dur_ex', dur_ex0):.0f}°"
        ]
        st.rerun()

    df = st.session_state.get("valve_timing_df")
    if df is None:
        csv_p = ROOT / "results" / "sweeps" / "valve_timing_sweep.csv"
        if csv_p.exists():
            import pandas as pd

            df = pd.read_csv(csv_p)
            st.session_state["valve_timing_df"] = df
    if df is not None and len(df):
        from ui.interactive_charts import fig_valve_timing_curves, render_chart

        fig = fig_valve_timing_curves(df)
        if fig is not None:
            ax_lab = (
                str(df["valve_axis"].iloc[0]).upper()
                if "valve_axis" in df.columns
                else "valve"
            )
            lab = (
                f"{ax_lab} · {float(df['speed_rpm'].iloc[0]):.0f} rpm · "
                f"{float(df['mdot_o2_g_s'].iloc[0]):.1f} g/s O2"
                if "speed_rpm" in df.columns and "mdot_o2_g_s" in df.columns
                else "valve sweep"
            )
            rev = int(st.session_state.get("valve_timing_chart_rev", 0))
            render_chart(
                st,
                fig,
                "NL-CH-23",
                subtitle=lab,
                width=SWEEP_CHART_WIDTH_PX,
                key=f"tab_valve_timing_r{rev}",
            )
        rev = int(st.session_state.get("valve_timing_chart_rev", 0))
        st.dataframe(df, use_container_width=True, hide_index=True, key=f"vt_table_r{rev}")
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="valve_timing_sweep.csv",
            mime="text/csv",
            key=f"vt_dl_r{rev}",
        )


def main() -> None:
    st.set_page_config(
        page_title="Noble Loop Simulator",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_css()

    # Streamlit re-runs this script but keeps already-imported packages; drop
    # noble_loop so schema additions are picked up without a full process restart.
    # Also drop ui chart helpers (not ui.app) so live-chart edits apply on Rerun.
    for name in list(sys.modules):
        if name == "noble_loop" or name.startswith("noble_loop."):
            del sys.modules[name]
        elif name in {
            "ui.interactive_charts",
            "ui.sweep_runner",
            "ui.component_catalog",
        } or name.startswith("ui.interactive_charts."):
            del sys.modules[name]

    from noble_loop.config import load_config
    from ui.component_catalog import build_catalog

    config_path = ROOT / "config" / "conventional_engine.yaml"
    cfg = load_config(config_path)
    catalog = build_catalog(cfg)

    st.title("Noble Loop")
    st.markdown(
        f'<div class="nl-sub">{cfg.meta.description or cfg.meta.name} · '
        f"closed H₂/O₂–Ar loop · controls · workspace · results</div>",
        unsafe_allow_html=True,
    )

    col_ctrl, col_work, col_res = st.columns([1.0, 2.35, 1.05], gap="medium")

    with col_ctrl:
        mode, out_dir, mdot_o2_g_s, max_cycles, ca_step_deg = _render_controls_column(
            cfg, config_path
        )

    with col_work:
        live_slots, _ = _render_main_workspace(
            cfg,
            catalog,
            out_dir,
            mode=mode,
            mdot_o2_g_s=mdot_o2_g_s,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
        )

    with col_res:
        _render_results_rail(cfg, out_dir, mdot_o2_g_s)

    log_box = _render_log_dock(key="main_clear_log")
    _execute_pending_jobs(cfg, config_path, [log_box], live_slots=live_slots)


def _has_pending_jobs() -> bool:
    return bool(
        st.session_state.get("_pending_single")
        or st.session_state.get("_pending_full_load")
        or st.session_state.get("_pending_load_map")
        or st.session_state.get("_pending_valve_sweep")
    )


def _execute_pending_jobs(
    cfg,
    config_path: Path,
    log_box,
    *,
    live_slots: dict[str, Any] | None = None,
) -> None:
    """Run queued single-point / sweep jobs after the log panel exists."""
    pending_single = st.session_state.pop("_pending_single", None)
    pending_fl = st.session_state.pop("_pending_full_load", None)
    pending_map = st.session_state.pop("_pending_load_map", None)
    pending_valve = st.session_state.pop("_pending_valve_sweep", None)
    if not (pending_single or pending_fl or pending_map or pending_valve):
        return

    def on_progress(msg: str) -> None:
        _append_log(msg, log_box)

    try:
        if pending_single:
            from noble_loop.diagnostics import export_all
            from noble_loop.engine import Engine
            from ui.sweep_runner import (
                apply_operating_point,
                apply_ui_overrides,
                apply_valve_timing_opt,
            )

            p = pending_single
            out_dir = Path(p["out_dir"])
            run_cfg = apply_ui_overrides(cfg, p.get("ui_overrides"))
            run_cfg = apply_valve_timing_opt(run_cfg, p.get("valve_timing_opt"))
            point_cfg = apply_operating_point(
                run_cfg,
                speed_rpm=p["speed_rpm"],
                m_o2_g_cycle=float(p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0.78))),
                system_pressure_Pa=p.get("system_pressure_Pa", p.get("intake_pressure_Pa")),
                intake_temperature_K=p.get("intake_temperature_K"),
                max_cycles=p["max_cycles"],
                ca_step_deg=p["ca_step_deg"],
                stop_on_convergence=p.get("stop_on_convergence"),
            )
            use_hs = bool(p.get("hot_start_from_snapshot", False))
            save_hs = bool(p.get("save_hot_start_snapshot", True))
            hs_path = out_dir / "hot_start_state.json"
            point_cfg.numerics = point_cfg.numerics.model_copy(
                update={
                    "hot_start_path": str(hs_path) if use_hs else None,
                    "save_hot_start": save_hs,
                }
            )
            P_sys = float(
                p.get("system_pressure_Pa", p.get("intake_pressure_Pa", cfg.thermo.intake_pressure_Pa))
            )
            P_bar = P_sys / 1.0e5
            T_C = float(p.get("intake_temperature_K", cfg.thermo.intake_temperature_K)) - 273.15
            vto = point_cfg.valve_timing_opt
            g_cyc = float(p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0.78)))
            _append_log(
                f"Single point {p['mode']} @ {p['speed_rpm']:.0f} rpm | "
                f"O₂={g_cyc:.2f} g/cycle | "
                f"loop {P_bar:.3f} bar abs / {T_C:.0f} °C -> {out_dir}",
                log_box,
            )
            if use_hs:
                _append_log(
                    f"Hot-start {'ON' if hs_path.is_file() else 'requested (no file yet)'} | {hs_path.name}",
                    log_box,
                )
            if vto.enabled:
                _append_log(
                    f"Valve timing seeker ON | IVC [{vto.ivc_min_deg:.0f},{vto.ivc_max_deg:.0f}] "
                    f"EVO [{vto.evo_min_deg:.0f},{vto.evo_max_deg:.0f}] | "
                    f"step {vto.step_deg:.1f}° | warmup {vto.warmup_cycles} | "
                    f"eval {vto.parallel_eval_cycles} cyc",
                    log_box,
                )
            if not point_cfg.numerics.stop_on_convergence:
                _append_log(
                    f"Continue past convergence | will run to max {p['max_cycles']} cycles",
                    log_box,
                )
            tol = float(point_cfg.numerics.convergence_rel_tol)

            def on_cycle(history: list[dict[str, Any]]) -> None:
                if live_slots is None:
                    return
                from ui.sweep_runner import o2_g_s_from_g_cycle

                _update_live_cycle_charts(
                    history,
                    cfg=cfg,
                    mdot_o2_g_s=o2_g_s_from_g_cycle(g_cyc, float(p["speed_rpm"])),
                    tol=tol,
                    slots=live_slots,
                )

            with st.spinner("Integrating cycles…"):
                eng = Engine(point_cfg, mode=p["mode"])
                result = eng.run(
                    max_cycles=p["max_cycles"],
                    ca_step_deg=p["ca_step_deg"],
                    progress=on_progress,
                    on_cycle=on_cycle if live_slots else None,
                    hot_start_path=str(hs_path) if use_hs else None,
                )
                from ui.sweep_runner import o2_g_s_from_g_cycle

                result.summary["m_o2_g_cycle"] = float(g_cyc)
                result.summary["mdot_o2_g_s"] = o2_g_s_from_g_cycle(
                    g_cyc, float(p["speed_rpm"])
                )
                result.summary["load_pct"] = float(g_cyc)
                result.summary["speed_rpm"] = float(p["speed_rpm"])
                export_all(result, out_dir, progress=on_progress)
            st.session_state["last_summary"] = result.summary
            st.session_state["out_dir"] = str(out_dir)
            _append_log(
                f"Done | converged={result.converged} | "
                f"cycles={result.cycles_run}/{result.summary.get('max_cycles_limit', '?')}",
                log_box,
            )
            st.success(
                f"converged={result.converged} | "
                f"cycles={result.cycles_run}/{result.summary.get('max_cycles_limit', '?')}"
            )
            st.rerun()

        if pending_fl:
            from ui.sweep_runner import (
                apply_ui_overrides,
                apply_valve_timing_opt,
                effective_sweep_workers,
                run_full_load_curve,
                save_sweep_csv,
            )

            p = pending_fl
            run_cfg = apply_ui_overrides(cfg, p.get("ui_overrides"))
            run_cfg = apply_valve_timing_opt(run_cfg, p.get("valve_timing_opt"))
            if p.get("stop_on_convergence") is not None:
                run_cfg.numerics = run_cfg.numerics.model_copy(
                    update={"stop_on_convergence": bool(p["stop_on_convergence"])}
                )
            n_workers = effective_sweep_workers(len(p["speeds"]))
            P_sys = float(
                p.get("system_pressure_Pa", p.get("intake_pressure_Pa", cfg.thermo.intake_pressure_Pa))
            )
            P_bar = P_sys / 1.0e5
            T_C = float(p.get("intake_temperature_K", cfg.thermo.intake_temperature_K)) - 273.15
            _append_log(
                f"Full-load curve | {len(p['speeds'])} speeds | {n_workers} workers | "
                f"O₂={float(p.get('m_o2_g_cycle', p.get('mdot_o2_g_s', 0))):.2f} g/cycle | "
                f"loop {P_bar:.3f} bar / {T_C:.0f} °C",
                log_box,
            )
            with st.spinner(
                f"Full-load sweep | {len(p['speeds'])} points | {n_workers} workers..."
            ):
                df = run_full_load_curve(
                    run_cfg,
                    speeds_rpm=p["speeds"],
                    m_o2_g_cycle=float(p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0.78))),
                    mode=p["mode"],
                    max_cycles=p["max_cycles"],
                    ca_step_deg=p["ca_step_deg"],
                    system_pressure_Pa=p.get("system_pressure_Pa", p.get("intake_pressure_Pa")),
                    intake_temperature_K=p.get("intake_temperature_K"),
                    progress=on_progress,
                )
            st.session_state["full_load_df"] = df
            st.session_state["full_load_chart_rev"] = (
                int(st.session_state.get("full_load_chart_rev", 0)) + 1
            )
            out = ROOT / "results" / "sweeps" / "full_load_curve.csv"
            save_sweep_csv(df, out)
            _append_log(f"Saved {out}", log_box)
            st.success(f"Finished {len(df)} full-load points")
            st.rerun()

        if pending_map:
            from ui.sweep_runner import (
                SweepSpec,
                apply_ui_overrides,
                apply_valve_timing_opt,
                effective_sweep_workers,
                run_sweep,
                save_sweep_csv,
            )

            p = pending_map
            run_cfg = apply_ui_overrides(cfg, p.get("ui_overrides"))
            run_cfg = apply_valve_timing_opt(run_cfg, p.get("valve_timing_opt"))
            if p.get("stop_on_convergence") is not None:
                run_cfg.numerics = run_cfg.numerics.model_copy(
                    update={"stop_on_convergence": bool(p["stop_on_convergence"])}
                )
            n_jobs = len(p["speeds"]) * len(p["mdot_o2_g_s_list"])
            n_workers = effective_sweep_workers(n_jobs)
            P_sys = float(
                p.get("system_pressure_Pa", p.get("intake_pressure_Pa", cfg.thermo.intake_pressure_Pa))
            )
            P_bar = P_sys / 1.0e5
            T_C = float(p.get("intake_temperature_K", cfg.thermo.intake_temperature_K)) - 273.15
            _append_log(
                f"Speed-load map | {n_jobs} points | {n_workers} workers | "
                f"O₂ g/s={p['mdot_o2_g_s_list']} | loop {P_bar:.3f} bar / {T_C:.0f} °C",
                log_box,
            )
            with st.spinner(f"Map sweep | {n_jobs} points | {n_workers} workers..."):
                df = run_sweep(
                    run_cfg,
                    SweepSpec(
                        speeds_rpm=p["speeds"],
                        mdot_o2_g_s=p["mdot_o2_g_s_list"],
                        mode=p["mode"],
                        max_cycles=p["max_cycles"],
                        ca_step_deg=p["ca_step_deg"],
                        system_pressure_Pa=p.get("system_pressure_Pa", p.get("intake_pressure_Pa")),
                        intake_temperature_K=p.get("intake_temperature_K"),
                    ),
                    progress=on_progress,
                )
            st.session_state["load_map_df"] = df
            st.session_state["load_map_chart_rev"] = (
                int(st.session_state.get("load_map_chart_rev", 0)) + 1
            )
            out = ROOT / "results" / "sweeps" / "speed_load_map.csv"
            save_sweep_csv(df, out)
            _append_log(f"Saved {out}", log_box)
            st.success(f"Finished {len(df)} map points")
            st.rerun()

        if pending_valve:
            from ui.sweep_runner import (
                apply_ui_overrides,
                apply_valve_timing_opt,
                run_valve_timing_sweep,
                save_sweep_csv,
            )

            p = pending_valve
            run_cfg = apply_ui_overrides(cfg, p.get("ui_overrides"))
            run_cfg = apply_valve_timing_opt(run_cfg, p.get("valve_timing_opt"))
            if p.get("stop_on_convergence") is not None:
                run_cfg.numerics = run_cfg.numerics.model_copy(
                    update={"stop_on_convergence": bool(p["stop_on_convergence"])}
                )
            angles = list(p["values_deg"])
            axis = str(p["axis"])
            P_sys = float(
                p.get("system_pressure_Pa", p.get("intake_pressure_Pa", cfg.thermo.intake_pressure_Pa))
            )
            P_bar = P_sys / 1.0e5
            T_C = float(p.get("intake_temperature_K", cfg.thermo.intake_temperature_K)) - 273.15
            g_cyc = float(p.get("m_o2_g_cycle", p.get("mdot_o2_g_s", 0.78)))
            from ui.sweep_runner import o2_g_s_from_g_cycle

            o2_gs = o2_g_s_from_g_cycle(g_cyc, float(p["speed_rpm"]))
            _append_log(
                f"Valve timing sweep | {axis.upper()} × {len(angles)} | 1 worker | "
                f"{p['speed_rpm']:.0f} rpm | O₂={g_cyc:.2f} g/cycle | "
                f"dur_in={float(p.get('intake_duration_deg', 0)):.0f}° "
                f"dur_ex={float(p.get('exhaust_duration_deg', 0)):.0f}° | "
                f"loop {P_bar:.3f} bar / {T_C:.0f} °C",
                log_box,
            )
            with st.spinner(f"Valve timing sweep | {len(angles)} points..."):
                df = run_valve_timing_sweep(
                    run_cfg,
                    axis=axis,
                    values_deg=angles,
                    intake_duration_deg=p.get("intake_duration_deg"),
                    exhaust_duration_deg=p.get("exhaust_duration_deg"),
                    speed_rpm=float(p["speed_rpm"]),
                    mdot_o2_g_s=float(o2_gs),
                    mode=p["mode"],
                    max_cycles=p["max_cycles"],
                    ca_step_deg=p["ca_step_deg"],
                    system_pressure_Pa=p.get("system_pressure_Pa", p.get("intake_pressure_Pa")),
                    intake_temperature_K=p.get("intake_temperature_K"),
                    n_workers=1,
                    progress=on_progress,
                )
            st.session_state["valve_timing_df"] = df
            st.session_state["valve_timing_chart_rev"] = (
                int(st.session_state.get("valve_timing_chart_rev", 0)) + 1
            )
            out = ROOT / "results" / "sweeps" / "valve_timing_sweep.csv"
            save_sweep_csv(df, out)
            _append_log(f"Saved {out}", log_box)
            st.success(f"Finished {len(df)} valve-timing points")
            st.rerun()

    except Exception as exc:
        _append_log(f"ERROR: {exc}", log_box)
        st.exception(exc)



if __name__ == "__main__":
    main()
