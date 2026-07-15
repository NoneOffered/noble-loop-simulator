"""
Interactive Streamlit UI for the noble-loop gas-exchange simulator.

Tabs: Dashboard · Single point · Explore · Full-load curve · Speed–load map

    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

sns.set_theme(style="whitegrid", context="notebook")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Tool UI — slate engineering, not marketing */
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1600px; }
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
            max-height: 220px;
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


def _plot_series(df, theta_col: str, series_list, title: str, tdc_bdc: bool = True):
    # Split thermodynamic vs composition / injection channels for clearer panels
    y_specs = [s for s in series_list if s.column.startswith("Y_")]
    inj_specs = [s for s in series_list if s.column.startswith("mdot_inj_")]
    other = [
        s
        for s in series_list
        if not s.column.startswith("Y_") and not s.column.startswith("mdot_inj_")
    ]
    n_panels = len(other) + (1 if inj_specs else 0) + (1 if y_specs else 0)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(8.5, 2.2 * max(n_panels, 1)),
        sharex=True,
        constrained_layout=True,
    )
    if n_panels == 1:
        axes = [axes]
    th = df[theta_col].to_numpy(dtype=float)

    def _tdc(ax):
        if not tdc_bdc:
            return
        for ang, lab in ((0, "TDC"), (180, "BDC"), (360, "TDC"), (540, "BDC")):
            ax.axvline(ang, color="0.55", ls="--", lw=0.8, alpha=0.7)
            ax.text(
                ang,
                1.02,
                lab,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
                color="0.4",
                clip_on=False,
            )
        ax.set_xlim(float(th.min()), float(th.max()))

    ax_i = 0
    for spec in other:
        ax = axes[ax_i]
        ax_i += 1
        if spec.column not in df.columns:
            ax.text(0.5, 0.5, f"Missing column: {spec.column}", ha="center", transform=ax.transAxes)
            continue
        y = df[spec.column].to_numpy(dtype=float) * spec.scale
        sns.lineplot(x=th, y=y, ax=ax, color="#1f2937", linewidth=1.4)
        ax.set_ylabel(f"{spec.label}" + (f" [{spec.unit}]" if spec.unit else ""))
        _tdc(ax)
    if inj_specs:
        import pandas as pd

        ax = axes[ax_i]
        ax_i += 1
        long_rows = []
        for spec in inj_specs:
            if spec.column not in df.columns:
                continue
            for t, yv in zip(th, df[spec.column].to_numpy(dtype=float) * spec.scale):
                long_rows.append({"theta": float(t), "mdot": float(yv), "injector": spec.label})
        if long_rows:
            sns.lineplot(data=pd.DataFrame(long_rows), x="theta", y="mdot", hue="injector", ax=ax, linewidth=1.2)
            ax.set_ylabel("Injection ṁ [kg/s]")
            ax.legend(ncol=2, fontsize=7, title=None, loc="upper right")
            _tdc(ax)
        else:
            ax.text(0.5, 0.5, "No injection columns", ha="center", transform=ax.transAxes)
    if y_specs:
        ax = axes[ax_i]
        long_rows = []
        for spec in y_specs:
            if spec.column not in df.columns:
                continue
            for t, yv in zip(th, df[spec.column].to_numpy(dtype=float) * spec.scale):
                long_rows.append({"theta": float(t), "Y": float(yv), "species": spec.label.replace("Y ", "")})
        if long_rows:
            import pandas as pd

            sns.lineplot(data=pd.DataFrame(long_rows), x="theta", y="Y", hue="species", ax=ax, linewidth=1.2)
            ax.set_ylabel("Mass fraction Y [-]")
            ax.legend(ncol=3, fontsize=7, title=None, loc="upper right")
            _tdc(ax)
            ax.set_ylim(bottom=0.0)
        else:
            ax.text(0.5, 0.5, "No composition columns", ha="center", transform=ax.transAxes)
    axes[-1].set_xlabel("Global crank angle [deg]")
    fig.suptitle(title, fontsize=11)
    return fig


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
                "Edit `config/conventional_engine.yaml` → `thermo` / `injections`, then re-run. "
                "Default mechanism is Burke H₂ (`mechanisms/burke_h2/`); AR is included."
            )

    with tabs[1]:
        df = _load_csv(out_dir / "cycle.csv")
        if df is None:
            st.info("No cycle data yet — run a simulation from the sidebar.")
        elif not comp.series:
            st.info("This component has no time-series channels. See Parameters / Exports.")
            for fname, caption in comp.extra_images:
                p = out_dir / fname
                fb = ROOT / "results" / fname
                target = p if p.exists() else fb
                if target.exists():
                    st.caption(caption)
                    st.image(str(target), use_container_width=True)
        else:
            available = [s for s in comp.series if s.column in df.columns]
            missing = [s.column for s in comp.series if s.column not in df.columns]
            if missing:
                st.caption(f"Missing columns (run a fresh export): {', '.join(missing)}")
            if available:
                fig = _plot_series(
                    df,
                    "theta_global_deg",
                    available,
                    f"{comp.label} — last recorded cycle",
                )
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)
            for fname, caption in comp.extra_images:
                p = out_dir / fname
                if p.exists():
                    st.caption(caption)
                    st.image(str(p), use_container_width=True)

    with tabs[2]:
        # Related full plots for context
        related = {
            "pressure_traces.png": "All pressures",
            "manifold_pressure.png": "Cycle-mean manifold pressures",
            "convergence.png": "Convergence vs cycle",
            "mass_temperature.png": "Mass & temperature",
            "valve_mdot.png": "Valve mass flows",
            "pv_diagram.png": "p–V diagram",
            "compositions.png": "Local compositions",
            "composition_stack.png": "Composition stack",
            "condensate_mdot.png": "Condensate knockout",
            "injection_mdot.png": "Injector mass flows",
            "mass_flow_balance.png": "Mass in vs out",
            "engine_kpis.png": "Efficiency & power KPIs",
            "wiebe_mfb.png": "Wiebe HRR",
            "engine_layout.png": "Layout",
            "four_cylinder_event_diagram.png": "Events",
        }
        shown = 0
        for fname, caption in related.items():
            p = out_dir / fname
            if not p.exists():
                p = ROOT / "results" / fname
            if p.exists() and (
                comp.kind in {"cylinder", "manifold", "valve", "combustion", "crank"}
                or fname.startswith("engine")
            ):
                with st.expander(caption, expanded=False):
                    st.image(str(p), use_container_width=True)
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
    if log_box is not None:
        log_box.markdown(
            f'<pre class="nl-log">{_escape_log(chr(10).join(log))}</pre>',
            unsafe_allow_html=True,
        )


def _escape_log(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _load_summary(out_dir: Path) -> tuple[dict, dict, dict]:
    summary_path = out_dir / "cycle_summary.json"
    if not summary_path.exists():
        return {}, {}, {}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return (
            summary.get("component_means") or {},
            summary.get("mass_flow_balance") or {},
            summary.get("engine_performance") or {},
        )
    except Exception:
        return {}, {}, {}


def _render_log_panel(key: str = "clear_log_btn") -> Any:
    log_box = st.empty()
    if not st.session_state.get("run_log"):
        st.session_state["run_log"] = ["[idle] Ready."]
    log_box.markdown(
        f'<div><h5 style="margin:0 0 0.4rem 0">Run log</h5>'
        f'<pre class="nl-log">{_escape_log(chr(10).join(st.session_state["run_log"]))}</pre></div>',
        unsafe_allow_html=True,
    )
    if st.button("Clear log", key=key):
        st.session_state["run_log"] = ["[idle] Log cleared."]
        st.rerun()
    return log_box


def _tab_dashboard(cfg, out_dir: Path) -> None:
    means, balance, perf = _load_summary(out_dir)
    try:
        from ui.sweep_runner import baseline_o2_ar_mass_ratio

        base_r = baseline_o2_ar_mass_ratio(cfg)
    except Exception:
        base_r = 0.0

    st.markdown("##### Operating summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Config speed", f"{cfg.engine.speed_rpm:.0f} rpm")
    c2.metric("CR", f"{cfg.geometry.compression_ratio:.1f}")
    c3.metric("Baseline O2/Ar", f"{base_r:.4e}" if base_r else "-")
    c4.metric("Results", out_dir.name)

    if not perf:
        st.info(
            "No single-point results yet. Use **Single point** to run one case, "
            "or jump to **Full-load curve** / **Speed–load map** for sweeps."
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indicated power", f"{perf.get('indicated_power_kW', 0):.2f} kW")
    m2.metric("Electric (est.)", f"{perf.get('electric_power_est_kW', 0):.2f} kW")
    eta_i = float(perf.get("eta_indicated_thermal") or 0.0)
    m3.metric("η_i thermal", f"{100 * eta_i:.1f} %")
    isfc = perf.get("ISFC_g_per_kWh")
    m4.metric(
        "ISFC",
        f"{isfc:.0f} g/kWh" if isfc is not None and np.isfinite(isfc) else "—",
    )
    st.caption(
        f"Last export @ {perf.get('speed_rpm', 0):.0f} rpm · "
        f"IMEP {perf.get('IMEP_bar_mean', 0):.2f} bar · "
        f"folder `{out_dir}`"
        + (" · η_i flagged anomalous" if perf.get("efficiency_anomalous") else "")
    )

    left, right = st.columns(2)
    with left:
        kpi = out_dir / "engine_kpis.png"
        if kpi.exists():
            st.image(str(kpi), use_container_width=True)
        conv = out_dir / "convergence.png"
        if conv.exists():
            st.caption("Convergence")
            st.image(str(conv), use_container_width=True)
    with right:
        man_p = out_dir / "manifold_pressure.png"
        if man_p.exists():
            st.caption("Cycle-mean manifold pressures")
            st.image(str(man_p), use_container_width=True)
        pv = out_dir / "pv_diagram.png"
        if pv.exists():
            st.caption("p–V")
            st.image(str(pv), use_container_width=True)

    with st.expander("Key metrics", expanded=False):
        st.dataframe(
            [
                {"metric": "IMEP (mean)", "value": f"{perf.get('IMEP_bar_mean', 0):.3f} bar"},
                {
                    "metric": "Indicated work / cycle",
                    "value": f"{perf.get('indicated_work_J_total', 0):.2f} J",
                },
                {
                    "metric": "Fuel mass / cycle (H2)",
                    "value": f"{perf.get('fuel_mass_kg_cycle', 0):.4e} kg",
                },
                {
                    "metric": "VE (mean)",
                    "value": (
                        f"{100 * float(perf.get('volumetric_efficiency_mean') or 0):.1f} %"
                        if np.isfinite(perf.get("volumetric_efficiency_mean", float("nan")))
                        else "—"
                    ),
                },
                {
                    "metric": "Brake power (est.)",
                    "value": f"{perf.get('brake_power_est_kW', 0):.2f} kW",
                },
            ],
            use_container_width=True,
            hide_index=True,
        )

    if balance.get("rows"):
        with st.expander("Mass flow in vs out", expanded=False):
            st.dataframe(
                [
                    {
                        "stream": r["stream"],
                        "direction": r["direction"],
                        "kg/cycle": round(float(r["mass_kg_cycle"]), 8),
                        "ṁ mean kg/s": float(f"{float(r['mdot_mean_kg_s']):.6g}"),
                    }
                    for r in balance["rows"]
                ],
                use_container_width=True,
                hide_index=True,
            )

    if means:
        with st.expander("Cycle means — gas-path CVs", expanded=False):
            st.dataframe(_means_overview_rows(means), use_container_width=True, hide_index=True)

    fl = st.session_state.get("full_load_df")
    mp = st.session_state.get("load_map_df")
    if fl is not None or mp is not None:
        st.markdown("##### Cached sweeps (this session)")
        c_a, c_b = st.columns(2)
        with c_a:
            if fl is not None:
                st.caption("Full-load curve")
                st.dataframe(fl, use_container_width=True, hide_index=True)
        with c_b:
            if mp is not None:
                st.caption("Speed–load map")
                st.dataframe(mp, use_container_width=True, hide_index=True)


def _tab_single_point(cfg, out_dir: Path, mode: str) -> None:
    from ui.sweep_runner import (
        baseline_o2_ar_mass_ratio,
        mdots_from_o2_ar_ratio,
    )

    base_r = baseline_o2_ar_mass_ratio(cfg)
    st.caption(
        "Load is the O2/Ar mass ratio r = mdot_O2 / mdot_Ar,ref. "
        "H2 follows stoichiometry: mdot_H2 = mdot_O2 / 8. "
        "mdot_Ar,ref uses intake P,T over displacement x cycle rate."
    )
    c1, c2, c3 = st.columns(3)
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
        load_pct = st.slider(
            "Load [% of baseline O2/Ar]",
            min_value=5,
            max_value=150,
            value=100,
            step=5,
            key="sp_load",
        )
    with c3:
        o2_ar = float(base_r * load_pct / 100.0)
        mdot_h2, mdot_o2, mdot_ar = mdots_from_o2_ar_ratio(
            cfg, o2_ar, speed_rpm=float(speed)
        )
        st.metric("O2/Ar (mass)", f"{o2_ar:.4e}")
        st.caption(
            f"mdot_O2={mdot_o2:.3e} | mdot_H2={mdot_h2:.3e} | mdot_Ar,ref={mdot_ar:.3e} kg/s"
        )

    n1, n2 = st.columns(2)
    with n1:
        max_cycles = st.number_input(
            "Max cycles",
            min_value=1,
            max_value=60,
            value=int(cfg.numerics.max_cycles),
            key="sp_cycles",
        )
    with n2:
        ca_step = st.number_input(
            "CA step [deg]",
            min_value=0.25,
            max_value=5.0,
            value=float(cfg.numerics.ca_step_deg),
            step=0.25,
            key="sp_ca",
        )

    run_col, _ = st.columns([1, 3])
    with run_col:
        do_run = st.button("Run & export", type="primary", use_container_width=True)

    if do_run:
        st.session_state["_pending_single"] = {
            "mode": mode,
            "out_dir": str(out_dir),
            "speed_rpm": float(speed),
            "o2_ar_mass_ratio": float(o2_ar),
            "max_cycles": int(max_cycles),
            "ca_step_deg": float(ca_step),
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


def _sweep_numerics_inputs(prefix: str, cfg) -> tuple[int, float]:
    c1, c2 = st.columns(2)
    with c1:
        max_cycles = st.number_input(
            "Max cycles / point",
            min_value=1,
            max_value=40,
            value=min(int(cfg.numerics.max_cycles), 10),
            key=f"{prefix}_cycles",
            help="Fewer cycles = faster sweeps (trade accuracy).",
        )
    with c2:
        ca_step = st.number_input(
            "CA step [deg]",
            min_value=0.5,
            max_value=5.0,
            value=max(float(cfg.numerics.ca_step_deg), 2.0),
            step=0.5,
            key=f"{prefix}_ca",
        )
    return int(max_cycles), float(ca_step)


def _tab_full_load(cfg, mode: str) -> None:
    from ui.sweep_runner import (
        baseline_o2_ar_mass_ratio,
        linspace_or_list,
        mdots_from_o2_ar_ratio,
        plot_full_load_curves,
    )

    st.caption(
        "Fixed full-load O2/Ar mass ratio, sweep speed. "
        "mdot_O2 and mdot_H2 scale with rpm via mdot_Ar,ref so mixture richness stays constant."
    )
    base_r = baseline_o2_ar_mass_ratio(cfg)

    c1, c2 = st.columns(2)
    with c1:
        o2_ar_full = st.number_input(
            "Full-load O2/Ar (mass)",
            min_value=0.0,
            value=float(base_r),
            format="%.6e",
            key="fl_o2ar",
            help="r = mdot_O2 / mdot_Ar,ref at each speed",
        )
        speed_mode = st.radio(
            "Speed grid",
            ["range", "list"],
            horizontal=True,
            key="fl_speed_mode",
        )
        mh, mo, ma = mdots_from_o2_ar_ratio(
            cfg, float(o2_ar_full), speed_rpm=float(cfg.engine.speed_rpm)
        )
        st.caption(
            f"At {cfg.engine.speed_rpm:.0f} rpm: mdot_O2={mo:.3e}, mdot_H2={mh:.3e}, "
            f"mdot_Ar,ref={ma:.3e} kg/s"
        )
    with c2:
        if speed_mode == "range":
            n_min = st.number_input("N min [rpm]", value=1000.0, step=100.0, key="fl_nmin")
            n_max = st.number_input("N max [rpm]", value=3000.0, step=100.0, key="fl_nmax")
            n_pts = st.number_input("Points", min_value=2, max_value=21, value=5, key="fl_npts")
            list_text = ""
        else:
            n_min, n_max, n_pts = 1000.0, 3000.0, 5
            list_text = st.text_input(
                "Speeds [rpm]",
                value="1000, 1500, 2000, 2500, 3000",
                key="fl_list",
            )

    max_cycles, ca_step = _sweep_numerics_inputs("fl", cfg)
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
        st.session_state["_pending_full_load"] = {
            "mode": mode,
            "speeds": speeds,
            "o2_ar_mass_ratio": float(o2_ar_full),
            "max_cycles": max_cycles,
            "ca_step_deg": ca_step,
        }
        st.session_state["run_log"] = []
        st.rerun()

    df = st.session_state.get("full_load_df")
    if df is None:
        csv_p = ROOT / "results" / "sweeps" / "full_load_curve.csv"
        if csv_p.exists():
            import pandas as pd

            df = pd.read_csv(csv_p)
            st.session_state["full_load_df"] = df
    if df is not None and len(df):
        fig = plot_full_load_curves(df)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="full_load_curve.csv",
            mime="text/csv",
            key="fl_dl",
        )


def _tab_load_map(cfg, mode: str) -> None:
    from ui.sweep_runner import (
        baseline_o2_ar_mass_ratio,
        linspace_or_list,
        parse_float_list,
        plot_load_map,
    )

    st.caption(
        "Speed x load map. Load fraction scales the full-load O2/Ar mass ratio; "
        "H2 = O2/8 by mass."
    )
    base_r = baseline_o2_ar_mass_ratio(cfg)

    c1, c2 = st.columns(2)
    with c1:
        o2_ar_full = st.number_input(
            "Full-load O2/Ar (mass)",
            min_value=0.0,
            value=float(base_r),
            format="%.6e",
            key="map_o2ar",
        )
        speed_mode = st.radio(
            "Speed grid",
            ["range", "list"],
            horizontal=True,
            key="map_speed_mode",
        )
        if speed_mode == "range":
            n_min = st.number_input("N min [rpm]", value=1000.0, step=100.0, key="map_nmin")
            n_max = st.number_input("N max [rpm]", value=2500.0, step=100.0, key="map_nmax")
            n_pts = st.number_input("Speed points", min_value=2, max_value=12, value=4, key="map_npts")
            list_text = ""
        else:
            n_min, n_max, n_pts = 1000.0, 2500.0, 4
            list_text = st.text_input(
                "Speeds [rpm]",
                value="1200, 1600, 2000, 2400",
                key="map_list",
            )
    with c2:
        load_text = st.text_input(
            "Load fractions",
            value="0.25, 0.5, 0.75, 1.0",
            key="map_loads",
            help="Fractions of full-load O2/Ar mass ratio",
        )
        qty = st.selectbox(
            "Map quantity",
            [
                "indicated_power_kW",
                "IMEP_bar_mean",
                "eta_indicated_thermal",
                "ISFC_g_per_kWh",
            ],
            key="map_qty",
        )

    max_cycles, ca_step = _sweep_numerics_inputs("map", cfg)

    try:
        loads = parse_float_list(load_text)
        speeds_preview = linspace_or_list(
            speed_mode,
            list_text=list_text,
            n_min=float(n_min),
            n_max=float(n_max),
            n_points=int(n_pts),
        )
        n_jobs = len(speeds_preview) * max(len(loads), 1)
        st.caption(f"Grid: {len(speeds_preview)} speeds x {len(loads)} loads = **{n_jobs}** runs")
    except Exception as exc:
        st.warning(str(exc))
        n_jobs = 0

    do_run = st.button("Run speed-load map", type="primary", key="map_run")
    if do_run and n_jobs > 0:
        try:
            speeds = linspace_or_list(
                speed_mode,
                list_text=list_text,
                n_min=float(n_min),
                n_max=float(n_max),
                n_points=int(n_pts),
            )
            loads = parse_float_list(load_text)
        except Exception as exc:
            st.error(str(exc))
            return
        st.session_state["_pending_load_map"] = {
            "mode": mode,
            "speeds": speeds,
            "loads": loads,
            "o2_ar_mass_ratio": float(o2_ar_full),
            "max_cycles": max_cycles,
            "ca_step_deg": ca_step,
        }
        st.session_state["run_log"] = []
        st.rerun()

    df = st.session_state.get("load_map_df")
    if df is None:
        csv_p = ROOT / "results" / "sweeps" / "speed_load_map.csv"
        if csv_p.exists():
            import pandas as pd

            df = pd.read_csv(csv_p)
            st.session_state["load_map_df"] = df
    if df is not None and len(df):
        fig = plot_load_map(df, quantity=qty)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="speed_load_map.csv",
            mime="text/csv",
            key="map_dl",
        )


def main() -> None:
    st.set_page_config(
        page_title="Noble Loop Simulator",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    # Streamlit re-runs this script but keeps already-imported packages; drop
    # noble_loop so schema additions are picked up without a full process restart.
    for name in list(sys.modules):
        if name == "noble_loop" or name.startswith("noble_loop."):
            del sys.modules[name]

    from noble_loop.config import load_config
    from noble_loop.diagnostics import plot_engine_layout, plot_four_cylinder_event_diagram
    from ui.component_catalog import build_catalog

    config_path = ROOT / "config" / "conventional_engine.yaml"
    cfg = load_config(config_path)
    catalog = build_catalog(cfg)

    st.title("Noble Loop")
    st.markdown(
        f'<div class="nl-sub">{cfg.meta.description or cfg.meta.name} · '
        f"closed H₂/O₂–Ar loop · dashboard + sweeps</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Session")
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
        st.caption("Config")
        st.code(config_path.name, language=None)
        st.caption(
            f"YAML speed {cfg.engine.speed_rpm:.0f} rpm · CR {cfg.geometry.compression_ratio}"
        )
        if st.checkbox("Show raw YAML", value=False):
            st.code(config_path.read_text(encoding="utf-8"), language="yaml")

        layout_fb = ROOT / "results" / "engine_layout.png"
        if not layout_fb.exists():
            plot_engine_layout(cfg, layout_fb)
        events_fb = ROOT / "results" / "four_cylinder_event_diagram.png"
        if not events_fb.exists():
            plot_four_cylinder_event_diagram(cfg, events_fb)

    out_dir = Path(st.session_state.get("out_dir", ROOT / "results" / "ui_run"))

    tab_dash, tab_run, tab_explore, tab_curve, tab_map = st.tabs(
        [
            "Dashboard",
            "Single point",
            "Explore",
            "Full-load curve",
            "Speed–load map",
        ]
    )
    with tab_dash:
        _tab_dashboard(cfg, out_dir)
    with tab_run:
        _tab_single_point(cfg, out_dir, mode)
    with tab_explore:
        _tab_explore(catalog, cfg, out_dir)
    with tab_curve:
        _tab_full_load(cfg, mode)
    with tab_map:
        _tab_load_map(cfg, mode)

    st.divider()
    log_box = _render_log_panel(key="main_clear_log")
    _execute_pending_jobs(cfg, config_path, log_box)


def _execute_pending_jobs(cfg, config_path: Path, log_box) -> None:
    """Run queued single-point / sweep jobs after the log panel exists."""
    pending_single = st.session_state.pop("_pending_single", None)
    pending_fl = st.session_state.pop("_pending_full_load", None)
    pending_map = st.session_state.pop("_pending_load_map", None)
    if not (pending_single or pending_fl or pending_map):
        return

    def on_progress(msg: str) -> None:
        _append_log(msg, log_box)

    try:
        if pending_single:
            from noble_loop.diagnostics import export_all
            from noble_loop.engine import Engine
            from ui.sweep_runner import apply_operating_point

            p = pending_single
            out_dir = Path(p["out_dir"])
            point_cfg = apply_operating_point(
                cfg,
                speed_rpm=p["speed_rpm"],
                o2_ar_mass_ratio=p["o2_ar_mass_ratio"],
                max_cycles=p["max_cycles"],
                ca_step_deg=p["ca_step_deg"],
            )
            _append_log(
                f"Single point {p['mode']} @ {p['speed_rpm']:.0f} rpm | "
                f"O2/Ar={p['o2_ar_mass_ratio']:.4e} -> {out_dir}",
                log_box,
            )
            with st.spinner("Integrating cycles..."):
                eng = Engine(point_cfg, mode=p["mode"])
                result = eng.run(progress=on_progress)
                export_all(result, out_dir, progress=on_progress)
            st.session_state["last_summary"] = result.summary
            st.session_state["out_dir"] = str(out_dir)
            _append_log(
                f"Done | converged={result.converged} | cycles={result.cycles_run}",
                log_box,
            )
            st.success(f"converged={result.converged} | cycles={result.cycles_run}")
            st.rerun()

        if pending_fl:
            from ui.sweep_runner import run_full_load_curve, save_sweep_csv

            p = pending_fl
            _append_log(
                f"Full-load curve | {len(p['speeds'])} speeds | O2/Ar={p['o2_ar_mass_ratio']:.4e}",
                log_box,
            )
            with st.spinner(f"Full-load sweep | {len(p['speeds'])} points..."):
                df = run_full_load_curve(
                    cfg,
                    speeds_rpm=p["speeds"],
                    o2_ar_mass_ratio=p["o2_ar_mass_ratio"],
                    mode=p["mode"],
                    max_cycles=p["max_cycles"],
                    ca_step_deg=p["ca_step_deg"],
                    progress=on_progress,
                )
            st.session_state["full_load_df"] = df
            out = ROOT / "results" / "sweeps" / "full_load_curve.csv"
            save_sweep_csv(df, out)
            _append_log(f"Saved {out}", log_box)
            st.success(f"Finished {len(df)} full-load points")
            st.rerun()

        if pending_map:
            from ui.sweep_runner import SweepSpec, run_sweep, save_sweep_csv

            p = pending_map
            n_jobs = len(p["speeds"]) * len(p["loads"])
            _append_log(
                f"Speed-load map | {n_jobs} points | full O2/Ar={p['o2_ar_mass_ratio']:.4e}",
                log_box,
            )
            with st.spinner(f"Map sweep | {n_jobs} points..."):
                df = run_sweep(
                    cfg,
                    SweepSpec(
                        speeds_rpm=p["speeds"],
                        load_fracs=p["loads"],
                        o2_ar_full=p["o2_ar_mass_ratio"],
                        mode=p["mode"],
                        max_cycles=p["max_cycles"],
                        ca_step_deg=p["ca_step_deg"],
                    ),
                    progress=on_progress,
                )
            st.session_state["load_map_df"] = df
            out = ROOT / "results" / "sweeps" / "speed_load_map.csv"
            save_sweep_csv(df, out)
            _append_log(f"Saved {out}", log_box)
            st.success(f"Finished {len(df)} map points")
            st.rerun()
    except Exception as exc:
        _append_log(f"ERROR: {exc}", log_box)
        st.exception(exc)



if __name__ == "__main__":
    main()
