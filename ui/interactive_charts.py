"""Interactive Plotly charts for the Streamlit UI (hover, zoom, pan).

PNG exports still use Seaborn/Matplotlib in ``noble_loop.diagnostics``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from noble_loop.plotting import (
    CHART_BY_FILENAME,
    chart_caption,
    plotly_discrete_contour_kwargs,
    plotly_frame_size,
    system_total_mass_from_convergence_df,
)

_FILENAME_TO_ID: dict[str, str] = dict(CHART_BY_FILENAME)
_COLORS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]
_LEGACY_IVC_COMP_COLS = frozenset({
    "ar_mass_pct_ivc",
    "o2_mass_pct_ivc",
    "o2_total_mass_pct_ivc",
})


def _ivc_species_mass_pct_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c.endswith("_mass_pct_ivc") and c not in _LEGACY_IVC_COMP_COLS
    ]
    if not cols:
        return []
    return sorted(cols, key=lambda c: (-float(df[c].fillna(0).max()), c))


def _species_label_from_ivc_col(col: str) -> str:
    return col.removesuffix("_mass_pct_ivc")


_TIMING_SERIES: tuple[tuple[str, str, str, str], ...] = (
    ("IVC_deg", "IVC", "#1f77b4", "solid"),
    ("EVO_deg", "EVO", "#d62728", "solid"),
    ("IVO_deg", "IVO", "#1f77b4", "dot"),
    ("EVC_deg", "EVC", "#d62728", "dot"),
)


def _delta_from_baseline(series: pd.Series) -> tuple[pd.Series, float]:
    """Return Δ from the first finite value, and that baseline (absolute)."""
    y = pd.to_numeric(series, errors="coerce")
    finite = y.dropna()
    if finite.empty:
        return y * float("nan"), float("nan")
    base = float(finite.iloc[0])
    return y - base, base


def _tight_ylim_from_values(values: list[float], *, pad_frac: float = 0.15, min_pad: float = 1.0) -> tuple[float, float] | None:
    """Y-limits around data span with padding so small moves are visible."""
    finite = [float(v) for v in values if v == v]
    if not finite:
        return None
    lo, hi = min(finite), max(finite)
    span = hi - lo
    pad = max(min_pad, pad_frac * span if span > 0 else min_pad)
    if span < 1e-12:
        return lo - pad, hi + pad
    return lo - pad, hi + pad


def _add_valve_timing_delta_traces(
    fig: go.Figure,
    df: pd.DataFrame,
    *,
    row: int,
    summary: dict[str, Any] | None = None,
    line_width: float = 1.6,
) -> None:
    """Plot ΔCA° from first-cycle timing; tight y-limits; optional map markers."""
    all_delta: list[float] = []
    for col, name, color, dash in _TIMING_SERIES:
        if col not in df.columns:
            continue
        delta, base = _delta_from_baseline(df[col])
        if not delta.notna().any():
            continue
        all_delta.extend(float(v) for v in delta.dropna().tolist())
        abs_y = pd.to_numeric(df[col], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=delta,
                mode="lines+markers",
                name=f"{name} Δ",
                line={"color": color, "width": line_width, "dash": dash},
                customdata=abs_y,
                hovertemplate=(
                    f"{name}: %{{customdata:.1f}}° CA"
                    f" (Δ=%{{y:.2f}}°, base={base:.1f}°)<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

    # Optional: tested map candidates as open markers at map cycle (Δ from same baseline).
    vto = (summary or {}).get("valve_timing_opt") or {}
    maps = vto.get("parallel_maps") or []
    ivc0 = float("nan")
    evo0 = float("nan")
    if "IVC_deg" in df.columns:
        _, ivc0 = _delta_from_baseline(df["IVC_deg"])
    if "EVO_deg" in df.columns:
        _, evo0 = _delta_from_baseline(df["EVO_deg"])
    if maps and ivc0 == ivc0:
        xs: list[float] = []
        ys_ivc: list[float] = []
        ys_evo: list[float] = []
        labels: list[str] = []
        # Place markers near the end of warmup / when maps run (no exact cycle → use last cycle).
        x_mark = float(df["cycle"].iloc[-1]) if len(df) else 0.0
        for mi, report in enumerate(maps):
            for c in report.get("candidates") or []:
                try:
                    ivc_c = float(c["ivc_deg"])
                    evo_c = float(c["evo_deg"])
                except (KeyError, TypeError, ValueError):
                    continue
                xs.append(x_mark + 0.15 * mi)
                ys_ivc.append(ivc_c - ivc0)
                ys_evo.append(evo_c - evo0 if evo0 == evo0 else float("nan"))
                labels.append(str(c.get("label", "?")))
                all_delta.append(ivc_c - ivc0)
                if evo0 == evo0:
                    all_delta.append(evo_c - evo0)
        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys_ivc,
                    mode="markers",
                    name="map IVC cand.",
                    marker={"symbol": "diamond-open", "size": 8, "color": "#1f77b4"},
                    text=labels,
                    hovertemplate="map IVC %{text}: Δ=%{y:.1f}°<extra></extra>",
                ),
                row=row,
                col=1,
            )
            if any(y == y for y in ys_evo):
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys_evo,
                        mode="markers",
                        name="map EVO cand.",
                        marker={"symbol": "diamond-open", "size": 8, "color": "#d62728"},
                        text=labels,
                        hovertemplate="map EVO %{text}: Δ=%{y:.1f}°<extra></extra>",
                    ),
                    row=row,
                    col=1,
                )

    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280", row=row, col=1)
    fig.update_yaxes(title_text="Valve timing Δ from start [deg CA]", row=row, col=1)
    lim = _tight_ylim_from_values(all_delta)
    if lim is not None:
        fig.update_yaxes(range=list(lim), row=row, col=1)


def filename_to_chart_id(fname: str) -> str | None:
    return _FILENAME_TO_ID.get(fname)


def _apply_axis_style(fig: go.Figure) -> None:
    """Ensure axes lines, ticks, grids, and titles are visible in Streamlit."""
    axis_kw: dict[str, Any] = {
        "showline": True,
        "linewidth": 1,
        "linecolor": "#374151",
        "ticks": "outside",
        "ticklen": 4,
        "tickwidth": 1,
        "tickcolor": "#374151",
        "showgrid": True,
        "gridcolor": "rgba(55,65,81,0.18)",
        "zeroline": False,
        "automargin": True,
    }
    fig.update_xaxes(**axis_kw)
    fig.update_yaxes(**axis_kw)


def _subplot_grid_shape(fig: go.Figure) -> tuple[int, int]:
    """Return (nrows, ncols) for a Plotly figure (1, 1) if single axes."""
    grid_ref = getattr(fig, "_grid_ref", None)
    if grid_ref:
        nrows = len(grid_ref)
        ncols = max((len(row) for row in grid_ref if row is not None), default=1)
        return max(int(nrows), 1), max(int(ncols), 1)
    grid = fig.layout.grid
    if grid is not None:
        rows = int(getattr(grid, "rows", None) or 0)
        cols = int(getattr(grid, "columns", None) or 0)
        if rows > 0 and cols > 0:
            return rows, cols
    return 1, 1


def _layout(
    fig: go.Figure,
    chart_id: str,
    *,
    subtitle: str | None = None,
    height: int | None = None,
    width: int | None = None,
) -> go.Figure:
    nrows, ncols = _subplot_grid_shape(fig)
    w, h = plotly_frame_size(
        width=width or 960,
        height=height,
        nrows=nrows,
        ncols=ncols,
    )
    is_subplot = nrows > 1 or ncols > 1
    top_margin = 100 if is_subplot else 72
    opts: dict[str, Any] = {
        "title": {
            "text": chart_caption(chart_id, subtitle=subtitle),
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 14},
            "pad": {"t": 8, "b": 12},
        },
        "template": "plotly_white",
        "width": w,
        "height": h,
        "margin": {"t": top_margin, "l": 64, "r": 32, "b": 72 if is_subplot else 64},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.08 if is_subplot else 1.02,
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 10},
            "bgcolor": "rgba(255,255,255,0.85)",
        },
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
    }
    fig.update_layout(**opts)
    _apply_axis_style(fig)
    return fig


def render_chart(
    st_module: Any,
    fig: go.Figure,
    chart_id: str,
    *,
    subtitle: str | None = None,
    height: int | None = None,
    width: int | None = None,
    key: str | None = None,
) -> None:
    _layout(fig, chart_id, subtitle=subtitle, height=height, width=width)
    widget_key = key or f"plotly_{chart_id}_{subtitle or 'main'}".replace(" ", "_").replace("/", "_")
    # Fixed width/height keeps the 1.5–1.8 panel aspect; stretching would break it.
    st_module.plotly_chart(fig, use_container_width=False, key=widget_key)


def render_chart_into(
    placeholder: Any,
    fig: go.Figure | None,
    chart_id: str,
    *,
    subtitle: str | None = None,
    height: int | None = None,
    width: int | None = None,
    empty_message: str = "Waiting for cycle data…",
) -> None:
    """Render into an ``st.empty()`` placeholder (live updates — no widget key)."""
    if fig is None:
        placeholder.info(empty_message)
        return
    _layout(fig, chart_id, subtitle=subtitle, height=height, width=width)
    placeholder.plotly_chart(fig, use_container_width=False)


def _ordered_crank_xy(
    th: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    *,
    period_deg: float = 720.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Order samples by crank angle so Plotly does not stroke across a cycle wrap.

    Last-cycle CSV exports are often ``1…719, 0`` (or similar), which draws a
    diagonal wrap-around line from the end of the cycle back to TDC.
    """
    th_a = np.asarray(th, dtype=float)
    y_a = np.asarray(y, dtype=float)
    if th_a.size < 2:
        return th_a, y_a
    if np.any(np.diff(th_a) < -0.25 * period_deg):
        order = np.argsort(th_a, kind="mergesort")
        return th_a[order], y_a[order]
    return th_a, y_a


def _cycle_event_angles(
    cfg: Any | None = None,
    *,
    cylinder_id: int | None = None,
    period_deg: float = 720.0,
    autoignition_theta_aTDC: float | None = None,
) -> list[tuple[float, str, str]]:
    """Global-CA event markers: TDC/BDC + valves + Spark/SOC + optional AI.

    Angles are on the same global crank axis as ``cycle.csv`` (cyl-1 firing TDC = 0
    when ``cylinder_id`` is None/1 with typical firing phases).
    """
    period = float(getattr(getattr(cfg, "engine", None), "cycle_degrees", None) or period_deg)
    cid = int(cylinder_id) if cylinder_id is not None else 1
    phase = 0.0
    if cfg is not None:
        phases = getattr(getattr(cfg, "engine", None), "firing_phases_deg", None) or {}
        phase = float(phases.get(cid, phases.get(str(cid), 0.0)))

    def _g(local_deg: float) -> float:
        return float(np.mod(local_deg + phase, period))

    events: list[tuple[float, str, str]] = [
        (_g(0.0), "TDC", "rgba(55,65,81,0.55)"),
        (_g(180.0), "BDC", "rgba(107,114,128,0.45)"),
        (_g(360.0), "TDC", "rgba(55,65,81,0.55)"),
        (_g(540.0), "BDC", "rgba(107,114,128,0.45)"),
    ]
    if cfg is not None and getattr(cfg, "valves", None) is not None:
        iv = cfg.valves.intake
        ev = cfg.valves.exhaust
        events.extend(
            [
                (_g(float(iv.open_deg)), "IVO", "rgba(31,119,180,0.75)"),
                (_g(float(iv.close_deg)), "IVC", "rgba(31,119,180,0.75)"),
                (_g(float(ev.open_deg)), "EVO", "rgba(214,39,40,0.75)"),
                (_g(float(ev.close_deg)), "EVC", "rgba(214,39,40,0.75)"),
            ]
        )
        cp = getattr(cfg, "combustion_placeholder", None)
        if cp is not None:
            spark = getattr(cp, "spark_timing_deg_aTDC", None)
            if spark is not None:
                events.append((_g(float(spark)), "Spark", "rgba(241,194,27,0.9)"))
            try:
                soc = float(cp.resolved_soc_deg_aTDC())
                events.append((_g(soc), "SOC", "rgba(255,131,43,0.9)"))
            except Exception:
                pass
    if autoignition_theta_aTDC is not None and np.isfinite(autoignition_theta_aTDC):
        events.append((_g(float(autoignition_theta_aTDC)), "AI", "rgba(159,24,83,0.95)"))
    # Stable order for legend-like top labels; keep first label if angles coincide
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def _autoignition_theta_aTDC(
    summary: dict[str, Any] | None,
    cylinder_id: int | None,
) -> float | None:
    if not summary:
        return None
    cid = int(cylinder_id) if cylinder_id is not None else 1
    ai = summary.get("autoignition") or {}
    hist = (ai.get("histories") or {}).get(str(cid))
    if isinstance(hist, dict) and hist.get("autoignition_detected"):
        th = hist.get("theta_autoignition_deg")
        if th is not None and np.isfinite(float(th)):
            return float(th)
    for ev in ai.get("events") or []:
        if int(ev.get("cylinder_id", -1)) != cid:
            continue
        if not ev.get("autoignition_detected"):
            continue
        th = ev.get("theta_autoignition_deg")
        if th is not None and np.isfinite(float(th)):
            return float(th)
    return None


def _tdc_vlines(fig: go.Figure, *, row: int | None = None, col: int | None = None) -> None:
    for ang in (0, 180, 360, 540):
        fig.add_vline(x=ang, line_dash="dash", line_color="rgba(120,120,120,0.5)", line_width=1, row=row, col=col)


def _cycle_event_vlines(
    fig: go.Figure,
    events: list[tuple[float, str, str]],
    *,
    row: int | None = None,
    col: int | None = None,
    label: bool = False,
) -> None:
    """Draw cycle event markers; optional labels (use on the top subplot only)."""
    grouped: dict[float, list[tuple[str, str]]] = {}
    for ang, lab, color in events:
        grouped.setdefault(round(float(ang), 4), []).append((lab, color))

    for ang, items in grouped.items():
        labs = list(dict.fromkeys(lab for lab, _ in items))
        color = next((c for lab, c in items if lab not in {"TDC", "BDC"}), items[0][1])
        only_dc = all(lab in {"TDC", "BDC"} for lab in labs)
        has_ai = "AI" in labs
        fig.add_vline(
            x=ang,
            line_dash="dash" if only_dc else ("dashdot" if has_ai else "dot"),
            line_color=color,
            line_width=1.6 if has_ai else 1.1,
            annotation_text="/".join(labs) if label else None,
            annotation_position="top",
            annotation_font={"size": 9, "color": "#4b5563"},
            annotation_textangle=-90,
            row=row,
            col=col,
        )


def _cyl_ids_from_df(df: pd.DataFrame) -> list[int]:
    ids: list[int] = []
    for col in df.columns:
        if col.startswith("P_cyl") and col.endswith("_Pa"):
            try:
                ids.append(int(col[5:-3]))
            except ValueError:
                continue
    return sorted(set(ids))


def _species_from_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(col[len(prefix) :] for col in df.columns if col.startswith(prefix))


def fig_pressure_traces(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty or "theta_global_deg" not in df.columns:
        return None
    th = df["theta_global_deg"].to_numpy(dtype=float)
    fig = go.Figure()
    idx = 0
    for cid in _cyl_ids_from_df(df):
        col = f"P_cyl{cid}_Pa"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=th, y=df[col] / 1e5, mode="lines", name=f"Cyl {cid}", line={"color": _COLORS[idx % 10], "width": 1.4}))
            idx += 1
    for col, label in (("P_im_Pa", "Intake manifold"), ("P_em_Pa", "Exhaust manifold"), ("P_cd_Pa", "Condenser")):
        if col in df.columns:
            fig.add_trace(go.Scatter(x=th, y=df[col] / 1e5, mode="lines", name=label, line={"color": _COLORS[idx % 10], "width": 1.4}))
            idx += 1
    if not fig.data:
        return None
    fig.update_layout(xaxis_title="Global crank angle [deg]", yaxis_title="Pressure [bar]")
    _tdc_vlines(fig)
    return fig


def fig_pv_diagram(df: pd.DataFrame) -> go.Figure | None:
    """P–V in crank-angle order (never sort by volume)."""
    if df is None or df.empty:
        return None
    fig = go.Figure()
    idx = 0
    for cid in _cyl_ids_from_df(df):
        vcol, pcol = f"V_cyl{cid}_m3", f"P_cyl{cid}_Pa"
        if vcol not in df.columns or pcol not in df.columns:
            continue
        V = df[vcol].to_numpy(dtype=float) * 1e6
        P = df[pcol].to_numpy(dtype=float) / 1e5
        if len(V) < 2:
            continue
        fig.add_trace(go.Scatter(x=V, y=P, mode="lines", name=f"Cyl {cid}", line={"color": _COLORS[idx % 10], "width": 1.3}))
        idx += 1
    if not fig.data:
        return None
    fig.update_layout(
        xaxis_title="Volume [cm³]",
        yaxis_title="Pressure [bar]",
    )
    return fig


def fig_manifold_pressure(summary: dict[str, Any]) -> go.Figure | None:
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "P_em_mean_bar" not in df.columns:
        return None
    has_ivc = "P_ivc_mean_bar" in df.columns and df["P_ivc_mean_bar"].notna().any()
    has_ve = "ve_mean" in df.columns and df["ve_mean"].notna().any()
    ivc_species_cols = _ivc_species_mass_pct_columns(df)
    has_ivc_comp = bool(ivc_species_cols) and df[ivc_species_cols].notna().any().any()
    has_phi = has_ivc and "phi_ivc" in df.columns and df["phi_ivc"].notna().any()

    titles = ["Manifold cycle-mean pressures"]
    specs: list[list[dict[str, Any]]] = [[{}]]
    if has_ve:
        titles.append("Breathing — volumetric efficiency @ IVC")
        specs.append([{}])
    if has_ivc_comp:
        titles.append("Gas composition @ IVC (mass %)")
        specs.append([{}])
    if has_phi:
        titles.append("Equivalence ratio φ @ IVC")
        specs.append([{}])

    n_rows = len(titles)
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        specs=specs,
        subplot_titles=titles,
    )
    row = 1
    pres_rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        cyc = int(r["cycle"])
        pres_rows.append({"cycle": cyc, "P_bar": float(r["P_im_mean_bar"]), "series": "Intake mean"})
        pres_rows.append({"cycle": cyc, "P_bar": float(r["P_em_mean_bar"]), "series": "Exhaust mean"})
        if "P_cd_mean_bar" in r and np.isfinite(r["P_cd_mean_bar"]):
            pres_rows.append({"cycle": cyc, "P_bar": float(r["P_cd_mean_bar"]), "series": "Condenser mean"})
        if has_ivc and np.isfinite(r.get("P_ivc_mean_bar", float("nan"))):
            pres_rows.append({"cycle": cyc, "P_bar": float(r["P_ivc_mean_bar"]), "series": "P @ IVC (cyl mean)"})
    long = pd.DataFrame(pres_rows)
    for i, series in enumerate(long["series"].unique()):
        sub = long[long["series"] == series]
        fig.add_trace(
            go.Scatter(
                x=sub["cycle"],
                y=sub["P_bar"],
                mode="lines+markers",
                name=series,
                line={"color": _COLORS[i % 10]},
            ),
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="Cycle-mean pressure [bar]", row=row, col=1)
    row += 1

    if has_ve:
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=100.0 * df["ve_mean"],
                mode="lines+markers",
                name="VE mean (cyl bank)",
                line={"color": "#059669", "width": 2.0},
            ),
            row=row,
            col=1,
        )
        if "ve_min" in df.columns and "ve_max" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=100.0 * df["ve_max"],
                    mode="lines",
                    name="VE max",
                    line={"color": "rgba(5,150,105,0.35)", "width": 1},
                ),
                row=row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=100.0 * df["ve_min"],
                    mode="lines",
                    name="VE min",
                    line={"color": "rgba(5,150,105,0.35)", "width": 1},
                    fill="tonexty",
                    fillcolor="rgba(5,150,105,0.12)",
                ),
                row=row,
                col=1,
            )
        fig.update_yaxes(title_text="Volumetric efficiency [%]", row=row, col=1)
        row += 1

    if has_ivc_comp:
        for i, col in enumerate(ivc_species_cols):
            if float(df[col].fillna(0).max()) < 1e-4:
                continue
            sp = _species_label_from_ivc_col(col)
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=df[col],
                    mode="lines",
                    name=sp,
                    stackgroup="ivc",
                    line={"width": 0.5, "color": _COLORS[i % 10]},
                    fillcolor=_COLORS[i % 10],
                ),
                row=row,
                col=1,
            )
        fig.update_yaxes(title_text="Mass % of trapped charge", row=row, col=1, range=[0, 100])
        row += 1

    if has_phi:
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=df["phi_ivc"],
                mode="lines+markers",
                name="φ @ IVC",
                line={"color": "#be123c"},
            ),
            row=row,
            col=1,
        )
        fig.add_hline(
            y=1.0,
            line_dash="dot",
            line_color="#be123c",
            annotation_text="φ = 1 (stoich)",
            annotation_position="bottom right",
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Equivalence ratio φ [-]", row=row, col=1)
    fig.update_xaxes(title_text="Cycle", row=n_rows, col=1)
    return fig


def fig_manifold_temperature(summary: dict[str, Any]) -> go.Figure | None:
    """Cycle-mean temperatures vs cycle (manifolds + optional cylinders)."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "T_em_mean_K" not in df.columns and "T_im_mean_K" not in df.columns:
        return None

    cyl_cols = sorted(c for c in df.columns if c.startswith("T_cyl") and c.endswith("_mean_K"))
    n_rows = 1 + (1 if cyl_cols else 0)
    titles = ["Manifold cycle-mean temperatures"]
    if cyl_cols:
        titles.append("Cylinder cycle-mean temperatures")
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=titles,
    )

    series: list[tuple[str, str, str]] = []
    if "T_im_mean_K" in df.columns:
        series.append(("T_im_mean_K", "Intake mean", _COLORS[0]))
    if "T_em_mean_K" in df.columns:
        series.append(("T_em_mean_K", "Exhaust mean", _COLORS[1]))
    if "T_cd_mean_K" in df.columns and df["T_cd_mean_K"].notna().any():
        series.append(("T_cd_mean_K", "Condenser mean", _COLORS[2]))
    for i, (col, name, color) in enumerate(series):
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=pd.to_numeric(df[col], errors="coerce"),
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 1.6},
            ),
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text="Cycle-mean temperature [K]", row=1, col=1)

    if cyl_cols:
        for i, col in enumerate(cyl_cols):
            cid = col[5:-7]
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=pd.to_numeric(df[col], errors="coerce"),
                    mode="lines+markers",
                    name=f"Cyl {cid}",
                    line={"color": _COLORS[i % 10], "width": 1.4},
                ),
                row=2,
                col=1,
            )
        fig.update_yaxes(title_text="Cycle-mean temperature [K]", row=2, col=1)

    fig.update_xaxes(title_text="Cycle", row=n_rows, col=1)
    return fig


def fig_system_mass_total(summary: dict[str, Any]) -> go.Figure | None:
    """Total gas-path mass (IM + EM + condenser + cylinders) vs cycle."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "cycle" not in df.columns:
        return None
    total = system_total_mass_from_convergence_df(df)
    if total.empty or not total.notna().any():
        return None

    warmup = (summary.get("valve_timing_opt") or {}).get("warmup_cycles")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=total,
            mode="lines+markers",
            name="Total system mass",
            line={"color": _COLORS[0], "width": 2.0},
            marker={"size": 4},
        )
    )
    if warmup is not None and np.isfinite(warmup):
        fig.add_vline(
            x=float(warmup),
            line_dash="dash",
            line_color="#b91c1c",
            annotation_text="timing opt warmup",
            annotation_position="top right",
        )
    uses_eoc = "m_system_total_kg" in df.columns and df["m_system_total_kg"].notna().any()
    fig.update_layout(
        title=(
            "Total gas-path mass vs cycle"
            + (" (end of cycle)" if uses_eoc else " (sum of cycle means)")
        ),
        xaxis_title="Cycle",
        yaxis_title="Mass [kg]",
        showlegend=False,
    )
    _apply_axis_style(fig)
    return fig


def fig_injection_vs_condensate(summary: dict[str, Any]) -> go.Figure | None:
    """Per-cycle injected mass vs liquid condensate removed, plus net (in − out)."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "cycle" not in df.columns:
        return None

    if "cycle_mass_in_kg" in df.columns:
        m_in = pd.to_numeric(df["cycle_mass_in_kg"], errors="coerce")
    elif "cycle_h2_in_kg" in df.columns and "cycle_o2_in_kg" in df.columns:
        m_in = pd.to_numeric(df["cycle_h2_in_kg"], errors="coerce") + pd.to_numeric(
            df["cycle_o2_in_kg"], errors="coerce"
        )
    else:
        return None

    if "cycle_condensate_kg" in df.columns:
        m_out = pd.to_numeric(df["cycle_condensate_kg"], errors="coerce")
    elif "cycle_mass_out_kg" in df.columns:
        m_out = pd.to_numeric(df["cycle_mass_out_kg"], errors="coerce")
    else:
        return None

    if not m_in.notna().any() and not m_out.notna().any():
        return None

    if "boundary_net_kg" in df.columns:
        m_net = pd.to_numeric(df["boundary_net_kg"], errors="coerce")
    else:
        m_net = m_in - m_out

    # g/cycle is easier to read at typical ~0.5–1 g injectant rates
    scale = 1.0e3
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "Injected H₂+O₂ vs condensate removed",
            "Net = injection − condensate (inventory growth if > 0)",
            "Injection rates H₂ / O₂",
        ),
        row_heights=[0.34, 0.33, 0.33],
    )
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=m_in * scale,
            mode="lines+markers",
            name="Injection in",
            line={"color": _COLORS[0], "width": 1.8},
            marker={"size": 3},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=m_out * scale,
            mode="lines+markers",
            name="Condensate out",
            line={"color": _COLORS[3], "width": 1.8},
            marker={"size": 3},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=m_net * scale,
            mode="lines+markers",
            name="Net (in − out)",
            line={"color": _COLORS[1], "width": 1.8},
            marker={"size": 3},
            fill="tozeroy",
            fillcolor="rgba(221, 132, 82, 0.15)",
        ),
        row=2,
        col=1,
    )

    def _rate_g_s(col_pref: tuple[str, ...], mass_col: str | None) -> pd.Series | None:
        for c in col_pref:
            if c in df.columns:
                s = pd.to_numeric(df[c], errors="coerce") * 1.0e3
                if s.notna().any():
                    return s
        if mass_col and mass_col in df.columns and "cycle_period_s" in df.columns:
            # Fallback if period stored; else leave None (caller may skip)
            return None
        return None

    h2_rate = _rate_g_s(("mdot_h2_inj_kg_s", "mdot_h2_cmd_kg_s"), "cycle_h2_in_kg")
    o2_rate = _rate_g_s(("mdot_o2_inj_kg_s", "mdot_o2_cmd_kg_s"), "cycle_o2_in_kg")
    # Fallback: mass/cycle ÷ (120/rpm) when speed known on summary
    rpm = summary.get("speed_rpm")
    if h2_rate is None and "cycle_h2_in_kg" in df.columns and rpm:
        t_cyc = 120.0 / float(rpm)
        h2_rate = pd.to_numeric(df["cycle_h2_in_kg"], errors="coerce") / t_cyc * 1.0e3
    if o2_rate is None and "cycle_o2_in_kg" in df.columns and rpm:
        t_cyc = 120.0 / float(rpm)
        o2_rate = pd.to_numeric(df["cycle_o2_in_kg"], errors="coerce") / t_cyc * 1.0e3
    if h2_rate is not None and h2_rate.notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=h2_rate,
                mode="lines+markers",
                name="ṁ H₂",
                line={"color": "#7d3c98", "width": 1.8},
                marker={"size": 3},
            ),
            row=3,
            col=1,
        )
    if o2_rate is not None and o2_rate.notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=o2_rate,
                mode="lines+markers",
                name="ṁ O₂",
                line={"color": "#2471a3", "width": 1.8},
                marker={"size": 3},
            ),
            row=3,
            col=1,
        )

    fig.update_yaxes(title_text="Mass [g/cycle]", row=1, col=1)
    fig.update_yaxes(title_text="Net [g/cycle]", row=2, col=1)
    fig.update_yaxes(title_text="ṁ [g/s]", row=3, col=1)
    fig.update_xaxes(title_text="Cycle", row=3, col=1)
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280", row=2, col=1)
    fig.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02})
    _apply_axis_style(fig)
    return fig


def fig_manifold_mass(summary: dict[str, Any]) -> go.Figure | None:
    """Cycle-mean mass vs cycle (manifolds + optional cylinders)."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "m_em_mean_kg" not in df.columns and "m_im_mean_kg" not in df.columns:
        return None

    cyl_cols = sorted(c for c in df.columns if c.startswith("m_cyl") and c.endswith("_mean_kg"))
    n_rows = 1 + (1 if cyl_cols else 0)
    titles = ["Manifold cycle-mean mass"]
    if cyl_cols:
        titles.append("Cylinder cycle-mean mass")
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=titles,
    )

    series: list[tuple[str, str, str]] = []
    if "m_im_mean_kg" in df.columns:
        series.append(("m_im_mean_kg", "Intake mean", _COLORS[0]))
    if "m_em_mean_kg" in df.columns:
        series.append(("m_em_mean_kg", "Exhaust mean", _COLORS[1]))
    if "m_cd_mean_kg" in df.columns and df["m_cd_mean_kg"].notna().any():
        series.append(("m_cd_mean_kg", "Condenser mean", _COLORS[2]))
    for col, name, color in series:
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=pd.to_numeric(df[col], errors="coerce"),
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 1.6},
            ),
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text="Cycle-mean mass [kg]", row=1, col=1)

    if cyl_cols:
        for i, col in enumerate(cyl_cols):
            cid = col[5:-8]
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=pd.to_numeric(df[col], errors="coerce"),
                    mode="lines+markers",
                    name=f"Cyl {cid}",
                    line={"color": _COLORS[i % 10], "width": 1.4},
                ),
                row=2,
                col=1,
            )
        fig.update_yaxes(title_text="Cycle-mean mass [kg]", row=2, col=1)

    fig.update_xaxes(title_text="Cycle", row=n_rows, col=1)
    return fig


def fig_convergence(summary: dict[str, Any]) -> go.Figure | None:
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    tol = float(summary.get("convergence_tol") or 5e-3)
    has_eta = "eta_indicated_cycle" in df.columns
    has_timing = "IVC_deg" in df.columns or "EVO_deg" in df.columns
    has_p = "P_em_mean_bar" in df.columns
    n_panels = 2 + int(has_eta) + int(has_timing) + int(has_p)
    fig = make_subplots(rows=n_panels, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    sd = np.asarray(df["state_diff"], dtype=float)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
    fig.add_trace(go.Scatter(x=df["cycle"], y=sd, mode="lines+markers", name="state diff"), row=1, col=1)
    fig.add_hline(
        y=tol,
        line_dash="dash",
        line_color="#b91c1c",
        annotation_text=f"tol={tol:g}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig.update_yaxes(type="log", title_text="max |Δstate|/|state|", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=df["mass_residual_rel"].clip(lower=1e-16),
            mode="lines+markers",
            name="mass residual",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=df["energy_residual_rel"].clip(lower=1e-16),
            mode="lines+markers",
            name="energy residual",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(type="log", title_text="Relative residual", row=2, col=1)
    row = 3
    if has_eta:
        eta_pct = pd.to_numeric(df["eta_indicated_cycle"], errors="coerce") * 100.0
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=eta_pct,
                mode="lines+markers",
                name="η_i",
                line={"color": "#0f766e", "width": 1.6},
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Indicated efficiency η_i [%]", row=row, col=1)
        row += 1
    if has_timing:
        _add_valve_timing_delta_traces(fig, df, row=row, summary=summary, line_width=1.6)
        row += 1
    if has_p:
        fig.add_trace(
            go.Scatter(x=df["cycle"], y=df["P_im_mean_bar"], mode="lines+markers", name="IM mean"),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["cycle"], y=df["P_em_mean_bar"], mode="lines+markers", name="EM mean"),
            row=row,
            col=1,
        )
        if "P_cd_mean_bar" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=df["P_cd_mean_bar"],
                    mode="lines+markers",
                    name="Condenser mean",
                ),
                row=row,
                col=1,
            )
        fig.update_yaxes(title_text="Cycle-mean P [bar]", row=row, col=1)
    fig.update_xaxes(title_text="Cycle", row=n_panels, col=1)
    return fig


def fig_opt_progress(summary: dict[str, Any]) -> go.Figure | None:
    """Compact η_i + IVC/EVO vs cycle — live evidence that timing opt is moving."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    has_eta = "eta_indicated_cycle" in df.columns
    has_timing = "IVC_deg" in df.columns or "EVO_deg" in df.columns
    if not has_eta and not has_timing:
        return None
    n_panels = int(has_eta) + int(has_timing)
    fig = make_subplots(
        rows=n_panels,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=tuple(
            t
            for t, ok in (
                ("Indicated efficiency", has_eta),
                ("Valve timing Δ from start", has_timing),
            )
            if ok
        ),
    )
    row = 1
    if has_eta:
        eta_pct = pd.to_numeric(df["eta_indicated_cycle"], errors="coerce") * 100.0
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=eta_pct,
                mode="lines+markers",
                name="η_i",
                line={"color": "#0f766e", "width": 2.0},
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="η_i [%]", row=row, col=1)
        row += 1
    if has_timing:
        _add_valve_timing_delta_traces(
            fig, df, row=row, summary=summary, line_width=2.0
        )
    fig.update_xaxes(title_text="Cycle", row=n_panels, col=1)
    return fig


def fig_wiebe_duration_on_flame_speed_map(
    *,
    csv_path: str | Path | None = None,
    hydrogen_SOC_deg_aTDC: float = -10.0,
) -> go.Figure | None:
    """Side-by-side S_L and Wiebe Δθ_b maps on the same mixture axes (NL-CH-23)."""
    from noble_loop.combustion.duration_maps import build_wiebe_duration_map

    root = Path(__file__).resolve().parents[1]
    path = Path(csv_path) if csv_path else (
        root / "data" / "flame_speed" / "h2_o2_ar_h2o_laminar_flame_speed.csv"
    )
    if not path.exists():
        return None
    m = build_wiebe_duration_map(csv_path=path, hydrogen_SOC_deg_aTDC=hydrogen_SOC_deg_aTDC)
    # Plotly Contour expects z[i][j] with y[i], x[j] — our arrays are (n_w, n_o2)
    z_sl = np.array(m.flame_speed_m_per_s, dtype=float, copy=True)
    z_dur = np.array(m.duration_with_turbulence_deg, dtype=float, copy=True)
    z_sl[~m.valid] = np.nan
    z_dur[~m.valid] = np.nan

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Laminar flame speed S_L",
            f"Wiebe burn duration (SOC={m.SOC_deg_aTDC:g}°)",
        ),
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Contour(
            x=m.X_O2_dry,
            y=m.X_H2O_wet,
            z=z_sl,
            hovertemplate="X_O2=%{x:.3f}<br>X_H2O=%{y:.3f}<br>S_L=%{z:.3f} m/s<extra></extra>",
            **plotly_discrete_contour_kwargs(
                z_sl,
                colorbar_title="S_L [m/s]",
                colorbar_x=0.45,
                colorbar_len=0.9,
                orientation="v",
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Contour(
            x=m.X_O2_dry,
            y=m.X_H2O_wet,
            z=z_dur,
            hovertemplate="X_O2=%{x:.3f}<br>X_H2O=%{y:.3f}<br>Δθ_b=%{z:.2f}°<extra></extra>",
            **plotly_discrete_contour_kwargs(
                z_dur,
                colorbar_title="Δθ_b [degCA]",
                colorbar_x=1.0,
                colorbar_len=0.9,
                orientation="v",
            ),
        ),
        row=1,
        col=2,
    )
    # Overlay duration isolines on the S_L panel
    fig.add_trace(
        go.Contour(
            x=m.X_O2_dry,
            y=m.X_H2O_wet,
            z=z_dur,
            showscale=False,
            contours={
                "showlines": True,
                "coloring": "none",
            },
            line={"color": "white", "width": 1.5},
            hoverinfo="skip",
            name="Δθ_b",
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Dry X_O₂", row=1, col=1)
    fig.update_xaxes(title_text="Dry X_O₂", row=1, col=2)
    fig.update_yaxes(title_text="Wet X_H₂O", row=1, col=1)
    fig.update_yaxes(title_text="Wet X_H₂O", row=1, col=2)
    fig.update_layout(
        title_text="Wiebe burn duration on laminar flame-speed map axes",
        height=480,
    )
    return fig


def fig_flame_speed_burn_duration(summary: dict[str, Any]) -> go.Figure | None:
    """Ambient laminar flame speed and burn duration vs cycle."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "burn_duration_deg" not in df.columns and "laminar_flame_speed_m_per_s" not in df.columns:
        return None
    has_sl = "laminar_flame_speed_m_per_s" in df.columns and bool(
        np.isfinite(pd.to_numeric(df["laminar_flame_speed_m_per_s"], errors="coerce")).any()
    )
    n_rows = 1 + int(has_sl)
    titles = (
        ("Ambient laminar flame speed", "Burn duration")
        if has_sl
        else ("Burn duration",)
    )
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=titles,
    )
    row = 1
    if has_sl:
        sl = pd.to_numeric(df["laminar_flame_speed_m_per_s"], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=sl,
                mode="lines+markers",
                name="S_L mean",
                line={"color": "#b45309"},
            ),
            row=row,
            col=1,
        )
        for col in sorted(
            c for c in df.columns if c.startswith("SL_cyl") and c.endswith("_m_per_s")
        ):
            y = pd.to_numeric(df[col], errors="coerce")
            if not y.notna().any():
                continue
            fig.add_trace(
                go.Scatter(
                    x=df["cycle"],
                    y=y,
                    mode="lines",
                    name=col.replace("_m_per_s", ""),
                    line={"dash": "dot", "width": 1},
                    opacity=0.7,
                ),
                row=row,
                col=1,
            )
        fig.add_hline(
            y=0.40,
            line_dash="dash",
            line_color="#6b7280",
            annotation_text="gas ref 0.40 m/s",
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="S_L [m/s]", row=row, col=1)
        row += 1
    dur = pd.to_numeric(df["burn_duration_deg"], errors="coerce")
    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=dur,
            mode="lines+markers",
            name="Δθ mean",
            line={"color": "#0f766e"},
        ),
        row=row,
        col=1,
    )
    for col in sorted(
        c for c in df.columns if c.startswith("burn_duration_cyl") and c.endswith("_deg")
    ):
        y = pd.to_numeric(df[col], errors="coerce")
        if not y.notna().any():
            continue
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=y,
                mode="lines",
                name=col.replace("_deg", ""),
                line={"dash": "dot", "width": 1},
                opacity=0.7,
            ),
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="Δθ [deg CA]", row=row, col=1)
    fig.update_xaxes(title_text="Cycle", row=n_rows, col=1)
    return fig


def _histories_from_summary(summary: dict[str, Any], block: str) -> list[dict[str, Any]]:
    raw = ((summary.get(block) or {}).get("histories")) or {}
    if not isinstance(raw, dict):
        return []
    out: list[dict[str, Any]] = []
    for cid in sorted(raw.keys(), key=lambda x: int(x)):
        hist = dict(raw[cid])
        hist.setdefault("cylinder_id", int(cid))
        out.append(hist)
    return out


def fig_autoignition_delay(summary: dict[str, Any]) -> go.Figure | None:
    """Instantaneous end-gas ignition delay τ vs crank angle (last closed cycle)."""
    histories = _histories_from_summary(summary, "autoignition")
    if not histories:
        return None
    fig = go.Figure()
    any_ai = False
    for hist in histories:
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        tau = np.asarray(hist.get("tau_s") or [], dtype=float)
        if th.size == 0 or tau.size == 0:
            continue
        tau_plot = np.where(np.isfinite(tau) & (tau > 0.0), tau, np.nan)
        cid = hist.get("cylinder_id", "?")
        fig.add_trace(
            go.Scatter(
                x=th,
                y=tau_plot,
                mode="lines",
                name=f"cyl {cid}",
                line={"width": 1.8},
            )
        )
        th_ai = hist.get("theta_autoignition_deg")
        if hist.get("autoignition_detected") and th_ai is not None:
            any_ai = True
            fig.add_vline(x=float(th_ai), line_dash="dot", line_color="#dd8452")
    if not fig.data:
        return None
    model = (summary.get("autoignition") or {}).get("model") or ""
    fig.update_yaxes(type="log", title_text="τ [s]")
    fig.update_xaxes(title_text="Crank angle [deg aTDC]")
    fig.update_layout(
        title=f"End-gas autoignition delay{f' ({model})' if model else ''}"
        + (" · dotted = I=1" if any_ai else ""),
        legend={"orientation": "h"},
        height=380,
    )
    return fig


def fig_livengood_wu(summary: dict[str, Any]) -> go.Figure | None:
    """Livengood–Wu integral I vs crank angle (last closed cycle)."""
    histories = _histories_from_summary(summary, "autoignition")
    if not histories:
        return None
    fig = go.Figure()
    any_ai = False
    for hist in histories:
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        I = np.asarray(hist.get("I") or [], dtype=float)
        if th.size == 0 or I.size == 0:
            continue
        cid = hist.get("cylinder_id", "?")
        fig.add_trace(
            go.Scatter(
                x=th,
                y=I,
                mode="lines",
                name=f"cyl {cid}",
                line={"width": 1.8},
            )
        )
        th_ai = hist.get("theta_autoignition_deg")
        if hist.get("autoignition_detected") and th_ai is not None:
            any_ai = True
            fig.add_vline(x=float(th_ai), line_dash="dot", line_color="#dd8452")
            fig.add_trace(
                go.Scatter(
                    x=[float(th_ai)],
                    y=[1.0],
                    mode="markers",
                    name=f"AI cyl {cid}",
                    marker={"size": 9, "symbol": "circle"},
                    showlegend=False,
                )
            )
    if not fig.data:
        return None
    fig.add_hline(y=1.0, line_dash="dash", line_color="#6b7280", annotation_text="I = 1")
    model = (summary.get("autoignition") or {}).get("model") or ""
    fig.update_yaxes(title_text="Livengood–Wu I [–]", rangemode="tozero")
    fig.update_xaxes(title_text="Crank angle [deg aTDC]")
    fig.update_layout(
        title=f"Livengood–Wu knock integral{f' ({model})' if model else ''}"
        + (" · marker = autoignition" if any_ai else ""),
        legend={"orientation": "h"},
        height=380,
    )
    return fig


def fig_cylinder_heat_transfer(summary: dict[str, Any]) -> go.Figure | None:
    """Cylinder wall heat from gas → wall (rate + cumulative) vs CA."""
    histories = _histories_from_summary(summary, "cylinder_heat_transfer")
    if not histories:
        return None
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Heat from gas → wall",
            "Cumulative heat from gas → wall",
        ),
    )
    any_trace = False
    for hist in histories:
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        qdot = np.asarray(hist.get("Q_dot_wall_W") or [], dtype=float)
        qcum = np.asarray(hist.get("Q_wall_J") or [], dtype=float)
        if th.size == 0 or qdot.size == 0:
            continue
        any_trace = True
        cid = hist.get("cylinder_id", "?")
        fig.add_trace(
            go.Scatter(
                x=th,
                y=-qdot / 1000.0,
                mode="lines",
                name=f"cyl {cid}",
                line={"width": 1.6},
            ),
            row=1,
            col=1,
        )
        if qcum.size == th.size:
            fig.add_trace(
                go.Scatter(
                    x=th,
                    y=-qcum / 1000.0,
                    mode="lines",
                    name=f"cyl {cid}",
                    line={"width": 1.6},
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
    if not any_trace:
        return None
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280", row=1, col=1)
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280", row=2, col=1)
    fig.update_yaxes(title_text="Rate [kW]", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative [kJ]", row=2, col=1)
    fig.update_xaxes(title_text="Crank angle [deg aTDC]", row=2, col=1)
    fig.update_layout(
        title="Cylinder wall heat transfer (closed cycle)",
        legend={"orientation": "h"},
        height=520,
    )
    return fig


def fig_cylinder_cycle_means(summary: dict[str, Any]) -> go.Figure | None:
    """Per-cylinder cycle-mean pressure vs cycle index."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    cyl_cols = sorted(c for c in df.columns if c.startswith("P_cyl") and c.endswith("_mean_bar"))
    if not cyl_cols:
        return None
    fig = go.Figure()
    for i, col in enumerate(cyl_cols):
        cid = col[5:-9]
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=df[col],
                mode="lines+markers",
                name=f"Cyl {cid}",
                line={"color": _COLORS[i % 10], "width": 1.4},
            )
        )
    fig.update_layout(
        xaxis_title="Cycle",
        yaxis_title="Cycle-mean cylinder pressure [bar]",
    )
    return fig


def fig_engine_kpis(perf: dict[str, Any]) -> go.Figure | None:
    if not perf:
        return None
    fig = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            "MEP breakdown",
            "Efficiencies",
            f"Power @ {perf.get('speed_rpm', 0):.0f} rpm",
            "Injection rates",
        ),
    )
    imeps = [p / 1e5 for p in perf.get("IMEP_Pa_per_cyl", [])]
    labels = [f"Cyl {i + 1}" for i in range(len(imeps))]
    fig.add_trace(go.Bar(x=labels, y=imeps, name="IMEP/cyl", marker_color="#3d6b8c"), row=1, col=1)
    for key, val, color in (("IMEP", perf.get("IMEP_bar_mean"), "#111"), ("CMEP", perf.get("CMEP_bar_mean"), "#1d4ed8"),
                            ("PMEP", perf.get("PMEP_bar_mean"), "#0f766e"), ("FMEP", perf.get("FMEP_bar_mean"), "#be123c"),
                            ("BMEP", perf.get("BMEP_bar_mean"), "#64748b")):
        if val is not None:
            fig.add_hline(y=float(val), line_color=color, annotation_text=key, row=1, col=1)
    fig.update_yaxes(title_text="MEP [bar]", row=1, col=1)
    eff_names = ["η_i", "η on Q_rel", "η_c", "VE"]
    eff_vals = [100 * float(perf.get("eta_indicated_thermal") or 0), 100 * float(perf.get("eta_on_heat_released") or 0),
                100 * float(perf.get("combustion_efficiency") or 0),
                100 * float(perf.get("volumetric_efficiency_mean") or 0) if np.isfinite(perf.get("volumetric_efficiency_mean", float("nan"))) else 0]
    fig.add_trace(go.Bar(x=eff_names, y=eff_vals, marker_color="#6a8f71", showlegend=False), row=1, col=2)
    fig.update_yaxes(title_text="[%]", row=1, col=2)
    p_names = ["Indicated", "Brake", "Electric"]
    p_vals = [float(perf.get("indicated_power_kW") or 0), float(perf.get("brake_power_est_kW") or 0), float(perf.get("electric_power_est_kW") or 0)]
    fig.add_trace(go.Bar(x=p_names, y=p_vals, marker_color="#8b6b4a", showlegend=False), row=1, col=3)
    fig.update_yaxes(title_text="Power [kW]", row=1, col=3)
    h2_g = float(perf.get("mdot_h2_inj_g_s") or 0.0)
    o2_g = float(perf.get("mdot_o2_inj_g_s") or 0.0)
    fig.add_trace(
        go.Bar(
            x=["H₂", "O₂"],
            y=[h2_g, o2_g],
            marker_color="#5b8def",
            showlegend=False,
            text=[f"{h2_g:.3g}", f"{o2_g:.3g}"],
            textposition="outside",
        ),
        row=1,
        col=4,
    )
    fig.update_yaxes(title_text="Injection ṁ [g/s]", row=1, col=4)
    return fig


def _long_lines(df: pd.DataFrame, th, specs: list[tuple[str, str, float]], xname: str = "theta") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col, label, scale in specs:
        if col not in df.columns:
            continue
        for t, v in zip(th, df[col].to_numpy(dtype=float) * scale):
            rows.append({xname: float(t), "value": float(v), "series": label})
    return pd.DataFrame(rows)


def fig_mass_temperature(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty or "theta_global_deg" not in df.columns:
        return None
    th = df["theta_global_deg"]
    mass_specs, temp_specs = [], []
    for cid in _cyl_ids_from_df(df):
        label = f"Cyl {cid}"
        if f"m_cyl{cid}_kg" in df.columns:
            mass_specs.append((f"m_cyl{cid}_kg", label, 1.0))
        if f"T_cyl{cid}_K" in df.columns:
            temp_specs.append((f"T_cyl{cid}_K", label, 1.0))
    for col, label in (("T_im_K", "IM"), ("T_em_K", "EM")):
        if col in df.columns:
            temp_specs.append((col, label, 1.0))
    if not mass_specs and not temp_specs:
        return None
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("Mass", "Temperature"))
    mlong = _long_lines(df, th, mass_specs)
    tlong = _long_lines(df, th, temp_specs)
    if len(mlong):
        for i, s in enumerate(mlong["series"].unique()):
            sub = mlong[mlong["series"] == s]
            fig.add_trace(go.Scatter(x=sub["theta"], y=sub["value"], mode="lines", name=s, line={"color": _COLORS[i % 10]}), row=1, col=1)
    if len(tlong):
        for i, s in enumerate(tlong["series"].unique()):
            sub = tlong[tlong["series"] == s]
            fig.add_trace(go.Scatter(x=sub["theta"], y=sub["value"], mode="lines", name=s, showlegend=False, line={"color": _COLORS[i % 10]}), row=2, col=1)
    fig.update_yaxes(title_text="Mass [kg]", row=1, col=1)
    fig.update_yaxes(title_text="Temperature [K]", row=2, col=1)
    fig.update_xaxes(title_text="Global crank angle [deg]", row=2, col=1)
    _tdc_vlines(fig, row=1, col=1)
    _tdc_vlines(fig, row=2, col=1)
    return fig


def fig_valve_mdot(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty:
        return None
    cids = _cyl_ids_from_df(df)
    if not cids:
        return None
    th = df["theta_global_deg"]
    fig = make_subplots(rows=len(cids), cols=1, shared_xaxes=True, vertical_spacing=0.06)
    for i, cid in enumerate(cids, start=1):
        specs = []
        if f"mdot_int{cid}" in df.columns:
            specs += [(f"mdot_int{cid}", "Intake→cyl", 1.0)]
        if f"mdot_exh{cid}" in df.columns:
            specs += [(f"mdot_exh{cid}", "Cyl→exh", 1.0)]
        long = _long_lines(df, th, specs)
        for j, s in enumerate(long["series"].unique()):
            sub = long[long["series"] == s]
            fig.add_trace(go.Scatter(x=sub["theta"], y=sub["value"], mode="lines", name=s, line={"color": _COLORS[j % 10]}), row=i, col=1)
        fig.update_yaxes(title_text=f"Cyl {cid} mdot [kg/s]", row=i, col=1)
        _tdc_vlines(fig, row=i, col=1)
    fig.update_xaxes(title_text="Global crank angle [deg]", row=len(cids), col=1)
    return fig


def fig_compositions(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty:
        return None
    th = df["theta_global_deg"]
    rows: list[dict[str, Any]] = []
    for cid in _cyl_ids_from_df(df):
        for sp in _species_from_prefix(df, f"Y_cyl{cid}_"):
            col = f"Y_cyl{cid}_{sp}"
            for t, y in zip(th, df[col]):
                rows.append({"theta": float(t), "Y": float(y), "species": sp, "location": f"Cyl {cid}"})
    for prefix, loc in (("Y_im_", "IM"), ("Y_em_", "EM"), ("Y_cd_", "Condenser")):
        for sp in _species_from_prefix(df, prefix):
            col = f"{prefix}{sp}"
            for t, y in zip(th, df[col]):
                rows.append({"theta": float(t), "Y": float(y), "species": sp, "location": loc})
    if not rows:
        return None
    long = pd.DataFrame(rows)
    fig = go.Figure()
    for i, sp in enumerate(long["species"].unique()):
        sub = long[long["species"] == sp]
        fig.add_trace(go.Scatter(x=sub["theta"], y=sub["Y"], mode="lines", name=sp, line={"color": _COLORS[i % 10], "width": 1.1}))
    fig.update_layout(xaxis_title="Global crank angle [deg]", yaxis_title="Mass fraction Y [-]")
    _tdc_vlines(fig)
    return fig


def _stack_species_cols(df: pd.DataFrame, cols: list[str], *, min_peak: float = 1e-5) -> tuple[list[np.ndarray], list[str]]:
    ys, labels = [], []
    for col in cols:
        y = df[col].to_numpy(dtype=float)
        if float(np.max(y)) < min_peak:
            continue
        ys.append(y)
        labels.append(col.split("_", 2)[-1])
    return ys, labels


def fig_composition_stack(df: pd.DataFrame, *, cylinder_id: int = 1) -> go.Figure | None:
    if df is None or df.empty or "theta_global_deg" not in df.columns:
        return None
    th = df["theta_global_deg"].to_numpy(dtype=float)
    panels: list[tuple[str, list[str]]] = [
        (f"Cylinder {cylinder_id}", [f"Y_cyl{cylinder_id}_{sp}" for sp in _species_from_prefix(df, f"Y_cyl{cylinder_id}_")]),
        ("Intake manifold", [f"Y_im_{sp}" for sp in _species_from_prefix(df, "Y_im_")]),
        ("Exhaust manifold", [f"Y_em_{sp}" for sp in _species_from_prefix(df, "Y_em_")]),
    ]
    cd_cols = [f"Y_cd_{sp}" for sp in _species_from_prefix(df, "Y_cd_")]
    if cd_cols:
        panels.append(("Condenser", cd_cols))
    panels = [(t, [c for c in cols if c in df.columns]) for t, cols in panels]
    panels = [(t, c) for t, c in panels if c]
    if not panels:
        return None
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=[t for t, _ in panels])
    for i, (_title, cols) in enumerate(panels, start=1):
        ys, labels = _stack_species_cols(df, cols)
        for j, (y, lab) in enumerate(zip(ys, labels)):
            fig.add_trace(go.Scatter(x=th, y=y, mode="lines", name=lab, stackgroup=str(i),
                                     line={"width": 0.5, "color": _COLORS[j % 10]}, fillcolor=_COLORS[j % 10]), row=i, col=1)
        fig.update_yaxes(title_text="Y [-]", range=[0, 1.05], row=i, col=1)
        _tdc_vlines(fig, row=i, col=1)
    fig.update_xaxes(title_text="Global crank angle [deg]", row=len(panels), col=1)
    return fig


def _condenser_y_sat_series(df: pd.DataFrame, Tw_K: float) -> np.ndarray | None:
    """Saturation H₂O mass fraction at condenser wall temperature for each row."""
    if "P_cd_Pa" not in df.columns:
        return None
    from noble_loop.condenser import y_h2o_sat

    y_cols = [c for c in df.columns if c.startswith("Y_cd_")]
    if not y_cols:
        return None
    species = [c.replace("Y_cd_", "") for c in y_cols]
    P = df["P_cd_Pa"].to_numpy(dtype=float)
    out = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        Y = {sp: float(df[c].iloc[i]) for sp, c in zip(species, y_cols)}
        out[i] = y_h2o_sat(Y, Tw_K, P[i], water="H2O")
    return out


def fig_condensate(df: pd.DataFrame, cfg: Any = None) -> go.Figure | None:
    """Condenser H₂O knockout: composition path, saturation margin, η, and ṁ."""
    if df is None or df.empty or "theta_global_deg" not in df.columns:
        return None
    th = df["theta_global_deg"].to_numpy(dtype=float)
    has_h2o = "Y_cd_H2O" in df.columns and "Y_em_H2O" in df.columns
    has_mdot = "mdot_condensate_kg_s" in df.columns
    if not has_h2o and not has_mdot:
        return None

    Tw = 320.0
    eta_model = 1.0
    if cfg is not None and getattr(cfg, "condenser", None) is not None:
        Tw = float(cfg.condenser.Tw_K)
        eta_model = float(cfg.condenser.efficiency)

    y_em = df["Y_em_H2O"].to_numpy(dtype=float) if "Y_em_H2O" in df.columns else None
    y_cd = df["Y_cd_H2O"].to_numpy(dtype=float) if "Y_cd_H2O" in df.columns else None
    y_im = df["Y_im_H2O"].to_numpy(dtype=float) if "Y_im_H2O" in df.columns else None
    y_sat = _condenser_y_sat_series(df, Tw) if y_cd is not None else None
    knockout_eta = None
    supersat = None
    if y_cd is not None and y_em is not None:
        knockout_eta = np.where(y_em > 1e-8, np.clip(1.0 - y_cd / y_em, 0.0, 1.0), np.nan)

    titles = [
        "H₂O mass fraction — exhaust → condenser → intake recycle",
        f"H₂O in condenser vs saturation @ wall (Tw = {Tw:.0f} K)",
        "Instantaneous knockout effectiveness η = 1 − Y_cd / Y_em",
        "Liquid knockout rate",
    ]
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=titles,
    )

    if y_em is not None:
        fig.add_trace(
            go.Scatter(x=th, y=100.0 * y_em, mode="lines", name="EM (in)", line={"color": "#d62728"}),
            row=1,
            col=1,
        )
    if y_cd is not None:
        fig.add_trace(
            go.Scatter(x=th, y=100.0 * y_cd, mode="lines", name="Condenser CV", line={"color": "#1f4e79"}),
            row=1,
            col=1,
        )
    if y_im is not None:
        fig.add_trace(
            go.Scatter(
                x=th, y=100.0 * y_im, mode="lines", name="IM (recycle out)", line={"color": "#1f77b4"}
            ),
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text="H₂O mass %", row=1, col=1)

    if y_cd is not None and y_sat is not None:
        fig.add_trace(
            go.Scatter(x=th, y=100.0 * y_cd, mode="lines", name="Y_H₂O in CV", line={"color": "#1f4e79"}, showlegend=False),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=th,
                y=100.0 * y_sat,
                mode="lines",
                name="y_sat (equilibrium @ Tw)",
                line={"color": "#2ca02c", "dash": "dash"},
            ),
            row=2,
            col=1,
        )
        supersat = np.maximum(y_cd - y_sat, 0.0)
        fig.add_trace(
            go.Scatter(
                x=th,
                y=100.0 * supersat,
                mode="lines",
                name="Supersaturation Y − y_sat",
                line={"color": "#ff7f0e", "width": 1.2},
                fill="tozeroy",
                fillcolor="rgba(255,127,14,0.15)",
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="H₂O mass %", row=2, col=1)

    if knockout_eta is not None:
        fig.add_trace(
            go.Scatter(
                x=th,
                y=100.0 * knockout_eta,
                mode="lines",
                name="η knockout",
                line={"color": "#9467bd", "width": 2.0},
            ),
            row=3,
            col=1,
        )
        eta_mean = float(np.nanmean(knockout_eta))
        fig.add_hline(y=100.0 * eta_mean, line_dash="dot", line_color="rgba(148,103,189,0.6)", row=3, col=1)
        fig.add_annotation(
            x=0.99,
            y=100.0 * eta_mean,
            xref="x3 domain",
            yref="y3",
            text=f"cycle-mean η ≈ {100.0 * eta_mean:.0f} %",
            showarrow=False,
            xanchor="right",
            font={"size": 10, "color": "#9467bd"},
        )
    fig.update_yaxes(title_text="Knockout η [%]", range=[0, 105], row=3, col=1)

    if has_mdot:
        mdot = df["mdot_condensate_kg_s"].to_numpy(dtype=float)
        fig.add_trace(
            go.Scatter(x=th, y=mdot, mode="lines", name="ṁ_cond", line={"color": "#1f4e79"}),
            row=4,
            col=1,
        )
    fig.update_yaxes(title_text="ṁ [kg/s]", row=4, col=1)

    for r in range(1, 5):
        _tdc_vlines(fig, row=r, col=1)
    fig.update_xaxes(title_text="Global crank angle [deg]", row=4, col=1)

    active_frac = float(np.mean(supersat > 1e-9)) if supersat is not None else float("nan")
    note = f"Model η = {100.0 * eta_model:.0f} % · Tw = {Tw:.0f} K"
    if np.isfinite(active_frac):
        note += f" · supersaturated {100.0 * active_frac:.0f} % of cycle"
    fig.add_annotation(
        text=note,
        xref="paper",
        yref="paper",
        x=0,
        y=1.03,
        showarrow=False,
        font={"size": 11},
        xanchor="left",
    )
    return fig


def fig_injection_mdot(df: pd.DataFrame) -> go.Figure | None:
    inj_cols = [c for c in (df.columns if df is not None else []) if c.startswith("mdot_inj_") and c.endswith("_kg_s")]
    if not inj_cols:
        return None
    th = df["theta_global_deg"]
    rows = []
    for col in inj_cols:
        label = col.replace("mdot_inj_", "").replace("_kg_s", "")
        for t, m in zip(th, df[col]):
            rows.append({"theta": float(t), "mdot": float(m), "injector": label})
    long = pd.DataFrame(rows)
    fig = go.Figure()
    for i, inj in enumerate(long["injector"].unique()):
        sub = long[long["injector"] == inj]
        fig.add_trace(go.Scatter(x=sub["theta"], y=sub["mdot"], mode="lines", name=inj, line={"color": _COLORS[i % 10]}))
    fig.update_layout(xaxis_title="Global crank angle [deg]", yaxis_title="Injection ṁ [kg/s]")
    _tdc_vlines(fig)
    return fig


def fig_mass_balance(balance: dict[str, Any]) -> go.Figure | None:
    rows = [r for r in balance.get("rows", []) if r.get("direction") in ("in", "out")]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for direction, color in (("in", "#1f77b4"), ("out", "#d62728")):
        sub = df[df["direction"] == direction]
        fig.add_trace(go.Bar(x=sub["stream"], y=sub["mass_kg_cycle"], name=direction, marker_color=color))
    fig.update_layout(barmode="group", yaxis_title="Mass per cycle [kg]")
    return fig


def _sankey_figure(payload: dict[str, Any]) -> go.Figure | None:
    nodes = payload.get("nodes") or []
    links = [L for L in (payload.get("links") or []) if float(L.get("value") or 0.0) > 0.0]
    if not nodes or not links:
        return None
    scale = float(payload.get("scale") or 1.0)
    unit = str(payload.get("unit_display") or payload.get("unit") or "")
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=16,
                    line=dict(color="#333333", width=0.5),
                    label=[n.get("label", "") for n in nodes],
                    color=[n.get("color", "#85929e") for n in nodes],
                ),
                link=dict(
                    source=[int(L["source"]) for L in links],
                    target=[int(L["target"]) for L in links],
                    value=[float(L["value"]) * scale for L in links],
                    label=[str(L.get("label") or "") for L in links],
                    color=[str(L.get("color") or "rgba(100,100,100,0.35)") for L in links],
                ),
            )
        ]
    )
    fig.update_layout(
        title_text=f"{payload.get('title', 'Balance')} [{unit}]",
        font=dict(size=12),
        margin=dict(l=20, r=20, t=48, b=20),
    )
    return fig


def fig_mass_sankey(
    balance: dict[str, Any] | None = None,
    *,
    sankey: dict[str, Any] | None = None,
    species_summary: dict[str, Any] | None = None,
) -> go.Figure | None:
    if sankey is None and balance:
        from noble_loop.mass_balance import build_mass_sankey

        sankey = build_mass_sankey(mass_flow=balance, species_summary=species_summary or {})
    if not sankey:
        return None
    return _sankey_figure(sankey)


def fig_energy_sankey(
    perf: dict[str, Any] | None = None,
    *,
    sankey: dict[str, Any] | None = None,
    balance: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> go.Figure | None:
    if sankey is None and perf:
        from noble_loop.energy_balance import build_energy_ledger, build_energy_sankey

        ledger = build_energy_ledger(
            performance=perf,
            mass_flow=balance or {},
            summary=summary or {},
        )
        sankey = build_energy_sankey(ledger)
    if not sankey:
        return None
    return _sankey_figure(sankey)


def fig_component_series(
    df: pd.DataFrame,
    series_list: list[Any],
    *,
    title: str,
    theta_col: str = "theta_global_deg",
    cfg: Any | None = None,
    cylinder_id: int | None = None,
    summary: dict[str, Any] | None = None,
) -> go.Figure | None:
    if df is None or df.empty or theta_col not in df.columns:
        return None
    th_raw = df[theta_col].to_numpy(dtype=float)
    period = float(getattr(getattr(cfg, "engine", None), "cycle_degrees", None) or 720.0)

    def _is_pressure(s: Any) -> bool:
        c = s.column
        return c.startswith("P_") or c.endswith("_Pa") or (getattr(s, "unit", "") == "bar")

    def _is_temperature(s: Any) -> bool:
        c = s.column
        if getattr(s, "unit", "") == "K":
            return True
        return c.startswith("T_") or (c.endswith("_K") and not c.startswith("mdot_"))

    def _is_mass(s: Any) -> bool:
        c = s.column
        # Trapped / CV mass — not mass-flow
        return (c.startswith("m_") or "_mass" in c or c.endswith("_kg")) and not c.startswith("mdot_")

    def _is_mdot(s: Any) -> bool:
        return s.column.startswith("mdot_") and not s.column.startswith("mdot_inj_")

    def _is_inj(s: Any) -> bool:
        return s.column.startswith("mdot_inj_")

    def _is_y(s: Any) -> bool:
        return s.column.startswith("Y_")

    pressure = [s for s in series_list if _is_pressure(s)]
    temperature = [s for s in series_list if _is_temperature(s) and s not in pressure]
    mass = [s for s in series_list if _is_mass(s) and s not in pressure and s not in temperature]
    mdot = [s for s in series_list if _is_mdot(s)]
    inj = [s for s in series_list if _is_inj(s)]
    y = [s for s in series_list if _is_y(s)]
    claimed = set(pressure + temperature + mass + mdot + inj + y)
    other = [s for s in series_list if s not in claimed]

    panels: list[tuple[str, str, list[Any]]] = []
    if pressure:
        panels.append(("Pressure", "P [bar]", pressure))
    if temperature:
        panels.append(("Temperature", "T [K]", temperature))
    if mass:
        panels.append(("Mass", "m [kg]", mass))
    if mdot:
        panels.append(("Mass flow", "ṁ [kg/s]", mdot))
    if inj:
        panels.append(("Injection", "Injection ṁ [kg/s]", inj))
    if y:
        panels.append(("Composition", "Y [-]", y))
    if other:
        panels.append(("Other", "Value", other))
    if not panels:
        return None

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.06, 0.12 / max(len(panels), 1)),
        subplot_titles=[p[0] for p in panels],
    )
    events = _cycle_event_angles(
        cfg,
        cylinder_id=cylinder_id,
        period_deg=period,
        autoignition_theta_aTDC=_autoignition_theta_aTDC(summary, cylinder_id),
    )
    color_i = 0
    for i, (_title, ylab, specs) in enumerate(panels, start=1):
        for spec in specs:
            if spec.column not in df.columns:
                continue
            yv = df[spec.column].to_numpy(dtype=float) * spec.scale
            th, y_plot = _ordered_crank_xy(th_raw, yv, period_deg=period)
            fig.add_trace(
                go.Scatter(
                    x=th,
                    y=y_plot,
                    mode="lines",
                    name=spec.label,
                    line={"color": _COLORS[color_i % 10], "width": 1.4},
                ),
                row=i,
                col=1,
            )
            color_i += 1
        fig.update_yaxes(title_text=ylab, row=i, col=1)
        _cycle_event_vlines(fig, events, row=i, col=1, label=(i == 1))
    fig.update_xaxes(title_text="Global crank angle [deg]", row=len(panels), col=1)
    fig.update_xaxes(range=[0.0, period])
    fig.update_layout(title_text=title)
    return fig


def fig_full_load_curves(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty:
        return None
    d = df.sort_values("speed_rpm")
    if "mdot_o2_g_s" in d.columns:
        title_pwr = f"Power–speed @ {float(d['mdot_o2_g_s'].iloc[0]):.1f} g/s O₂"
    elif "o2_mass_pct" in d.columns:
        title_pwr = f"Power–speed @ {float(d['o2_mass_pct'].iloc[0]):.0f}% O2"
    else:
        title_pwr = "Power–speed"
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{}, {"secondary_y": True}]],
        subplot_titles=(title_pwr, "Mean IMEP / BMEP / PMEP", "η_i / η_b", "P_max / max dP/dθ"),
    )
    for name, col in (("Indicated", "indicated_power_kW"), ("Brake", "brake_power_est_kW"), ("Electric", "electric_power_est_kW")):
        if col in d.columns:
            fig.add_trace(go.Scatter(x=d["speed_rpm"], y=d[col], mode="lines+markers", name=name), row=1, col=1)
    for name, col in (("IMEP", "IMEP_bar_mean"), ("BMEP", "BMEP_bar_mean"), ("PMEP", "PMEP_bar_mean")):
        if col in d.columns:
            fig.add_trace(go.Scatter(x=d["speed_rpm"], y=d[col], mode="lines+markers", name=name), row=1, col=2)
    if "eta_indicated_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=d["speed_rpm"], y=100 * d["eta_indicated_thermal"], mode="lines+markers", name="η_i"),
            row=2,
            col=1,
        )
    if "eta_brake_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=d["speed_rpm"], y=100 * d["eta_brake_thermal"], mode="lines+markers", name="η_b"),
            row=2,
            col=1,
        )
    if "P_peak_bar" in d.columns:
        fig.add_trace(
            go.Scatter(x=d["speed_rpm"], y=d["P_peak_bar"], mode="lines+markers", name="P_max"),
            row=2,
            col=2,
            secondary_y=False,
        )
    if "dP_dtheta_max_bar_per_deg" in d.columns:
        fig.add_trace(
            go.Scatter(x=d["speed_rpm"], y=d["dP_dtheta_max_bar_per_deg"], mode="lines+markers", name="max dP/dθ"),
            row=2,
            col=2,
            secondary_y=True,
        )
    fig.update_yaxes(title_text="Power [kW]", row=1, col=1)
    fig.update_yaxes(title_text="MEP [bar]", row=1, col=2)
    fig.update_yaxes(title_text="Efficiency [%]", row=2, col=1)
    fig.update_yaxes(title_text="P_max [bar]", row=2, col=2, secondary_y=False)
    fig.update_yaxes(title_text="max dP/dθ [bar/degCA]", row=2, col=2, secondary_y=True)
    fig.update_xaxes(title_text="Speed [rpm]", row=2, col=1)
    fig.update_xaxes(title_text="Speed [rpm]", row=2, col=2)
    return fig

def fig_spark_timing_curves(df: pd.DataFrame) -> go.Figure | None:
    if df is None or df.empty or "spark_timing_deg_aTDC" not in df.columns:
        return None
    d = df.sort_values("spark_timing_deg_aTDC")
    x = d["spark_timing_deg_aTDC"]
    rpm = float(d["speed_rpm"].iloc[0]) if "speed_rpm" in d.columns else float("nan")
    if "mdot_o2_g_s" in d.columns:
        o2 = float(d["mdot_o2_g_s"].iloc[0])
        title_pwr = f"Power vs spark @ {rpm:.0f} rpm, {o2:.1f} g/s O₂"
    else:
        title_pwr = f"Power vs spark @ {rpm:.0f} rpm"
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{}, {"secondary_y": True}]],
        subplot_titles=(
            title_pwr,
            "IMEP / BMEP / duration",
            "η_i / η_b",
            "P_max / max dP/dθ",
        ),
    )
    for name, col in (
        ("Indicated", "indicated_power_kW"),
        ("Brake", "brake_power_est_kW"),
        ("Electric", "electric_power_est_kW"),
    ):
        if col in d.columns:
            fig.add_trace(
                go.Scatter(x=x, y=d[col], mode="lines+markers", name=name),
                row=1,
                col=1,
            )
    for name, col in (("IMEP", "IMEP_bar_mean"), ("BMEP", "BMEP_bar_mean")):
        if col in d.columns:
            fig.add_trace(
                go.Scatter(x=x, y=d[col], mode="lines+markers", name=name),
                row=1,
                col=2,
            )
    if "combustion_duration_deg" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=d["combustion_duration_deg"],
                mode="lines+markers",
                name="Δθ_b",
            ),
            row=1,
            col=2,
        )
    if "eta_indicated_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=100 * d["eta_indicated_thermal"], mode="lines+markers", name="η_i"),
            row=2,
            col=1,
        )
    if "eta_brake_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=100 * d["eta_brake_thermal"], mode="lines+markers", name="η_b"),
            row=2,
            col=1,
        )
    if "P_peak_bar" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=d["P_peak_bar"], mode="lines+markers", name="P_max"),
            row=2,
            col=2,
            secondary_y=False,
        )
    if "dP_dtheta_max_bar_per_deg" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=d["dP_dtheta_max_bar_per_deg"],
                mode="lines+markers",
                name="max dP/dθ",
            ),
            row=2,
            col=2,
            secondary_y=True,
        )
    fig.update_yaxes(title_text="Power [kW]", row=1, col=1)
    fig.update_yaxes(title_text="MEP [bar] / Δθ [deg]", row=1, col=2)
    fig.update_yaxes(title_text="Efficiency [%]", row=2, col=1)
    fig.update_yaxes(title_text="P_max [bar]", row=2, col=2, secondary_y=False)
    fig.update_yaxes(title_text="max dP/dθ [bar/degCA]", row=2, col=2, secondary_y=True)
    fig.update_xaxes(title_text="Spark timing [deg aTDC]", row=2, col=1)
    fig.update_xaxes(title_text="Spark timing [deg aTDC]", row=2, col=2)
    return fig


def fig_valve_timing_curves(df: pd.DataFrame) -> go.Figure | None:
    """KPI curves vs swept valve angle (fixed open duration)."""
    if df is None or df.empty or "sweep_deg" not in df.columns:
        return None
    d = df.sort_values("sweep_deg")
    x = d["sweep_deg"]
    axis = str(d["valve_axis"].iloc[0]).upper() if "valve_axis" in d.columns else "valve"
    rpm = float(d["speed_rpm"].iloc[0]) if "speed_rpm" in d.columns else float("nan")
    if "mdot_o2_g_s" in d.columns:
        o2 = float(d["mdot_o2_g_s"].iloc[0])
        title_pwr = f"Power vs {axis} @ {rpm:.0f} rpm, {o2:.1f} g/s O₂"
    else:
        title_pwr = f"Power vs {axis} @ {rpm:.0f} rpm"
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{}, {"secondary_y": True}]],
        subplot_titles=(
            title_pwr,
            "IMEP / BMEP / VE",
            "η_i / η_b",
            "P_max / max dP/dθ",
        ),
    )
    for name, col in (
        ("Indicated", "indicated_power_kW"),
        ("Brake", "brake_power_est_kW"),
        ("Electric", "electric_power_est_kW"),
    ):
        if col in d.columns:
            fig.add_trace(
                go.Scatter(x=x, y=d[col], mode="lines+markers", name=name),
                row=1,
                col=1,
            )
    for name, col in (("IMEP", "IMEP_bar_mean"), ("BMEP", "BMEP_bar_mean")):
        if col in d.columns:
            fig.add_trace(
                go.Scatter(x=x, y=d[col], mode="lines+markers", name=name),
                row=1,
                col=2,
            )
    if "volumetric_efficiency_mean" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=100.0 * d["volumetric_efficiency_mean"],
                mode="lines+markers",
                name="VE %",
            ),
            row=1,
            col=2,
        )
    if "eta_indicated_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=100 * d["eta_indicated_thermal"], mode="lines+markers", name="η_i"),
            row=2,
            col=1,
        )
    if "eta_brake_thermal" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=100 * d["eta_brake_thermal"], mode="lines+markers", name="η_b"),
            row=2,
            col=1,
        )
    if "P_peak_bar" in d.columns:
        fig.add_trace(
            go.Scatter(x=x, y=d["P_peak_bar"], mode="lines+markers", name="P_max"),
            row=2,
            col=2,
            secondary_y=False,
        )
    if "dP_dtheta_max_bar_per_deg" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=d["dP_dtheta_max_bar_per_deg"],
                mode="lines+markers",
                name="max dP/dθ",
            ),
            row=2,
            col=2,
            secondary_y=True,
        )
    xlab = f"{axis} [deg CA]"
    fig.update_yaxes(title_text="Power [kW]", row=1, col=1)
    fig.update_yaxes(title_text="MEP [bar] / VE [%]", row=1, col=2)
    fig.update_yaxes(title_text="Efficiency [%]", row=2, col=1)
    fig.update_yaxes(title_text="P_max [bar]", row=2, col=2, secondary_y=False)
    fig.update_yaxes(title_text="max dP/dθ [bar/degCA]", row=2, col=2, secondary_y=True)
    fig.update_xaxes(title_text=xlab, row=2, col=1)
    fig.update_xaxes(title_text=xlab, row=2, col=2)
    return fig


def fig_load_map(
    df: pd.DataFrame,
    quantity: str = "indicated_power_kW",
    *,
    y_column: str | None = None,
) -> go.Figure | None:
    """Speed–load map: contour of *quantity* vs speed (x) and *y_column* (y).

    When *y_column* is the sweep load axis (O₂ g/s etc.) the points form a
    rectangular grid and a dense Contour is used. When *y_column* is a measured
    KPI (BMEP, P_max, …) each point has a distinct y — pivot Contours are ~empty —
    so we interpolate onto a regular mesh and overlay the run points.
    """
    if df is None or df.empty or quantity not in df.columns:
        return None
    if "speed_rpm" not in df.columns:
        return None

    labels = {
        "indicated_power_kW": "Indicated power [kW]",
        "IMEP_bar_mean": "IMEP [bar]",
        "CMEP_bar_mean": "CMEP [bar]",
        "PMEP_bar_mean": "PMEP [bar]",
        "FMEP_bar_mean": "FMEP [bar]",
        "BMEP_bar_mean": "BMEP [bar]",
        "eta_indicated_thermal": "η_i [%]",
        "eta_brake_thermal": "η_b [%]",
        "P_peak_bar": "Max in-cylinder P [bar]",
        "dP_dtheta_max_bar_per_deg": "Max dP/dθ [bar/degCA]",
        "spark_timing_deg_aTDC": "Spark timing [deg aTDC]",
        "soc_deg": "SOC [deg aTDC]",
        "combustion_duration_deg": "Combustion duration [degCA]",
        "ISFC_g_per_kWh": "ISFC [g/kWh]",
        "BSFC_g_per_kWh": "BSFC [g/kWh]",
        "brake_power_est_kW": "Brake power [kW]",
        "mdot_o2_g_s": "O₂ injection [g/s]",
        "load_pct": "O₂ injection [g/s]",
        "load_frac": "Load fraction [-]",
        "o2_mass_pct": "O₂ mass % in intake flow",
        "intake_pressure_bar": "Intake pressure [bar abs]",
        "intake_pressure_gauge_bar": "Intake pressure [bar gauge]",
        "system_pressure_bar": "Loop pressure [bar abs]",
        "system_pressure_gauge_bar": "Loop pressure [bar gauge]",
    }
    zlabel = labels.get(quantity, quantity)
    sweep_y_cols = {"mdot_o2_g_s", "load_pct", "load_frac", "o2_mass_pct"}

    def _default_ycol() -> str:
        for cand in ("mdot_o2_g_s", "o2_mass_pct", "load_pct", "load_frac"):
            if cand in df.columns:
                return cand
        return "load_frac"

    ycol = y_column if y_column and y_column in df.columns else _default_ycol()
    if ycol not in df.columns:
        return None

    d = df.dropna(subset=["speed_rpm", ycol, quantity]).copy()
    if d.empty:
        return None

    y_title = labels.get(ycol, ycol)
    x = d["speed_rpm"].to_numpy(dtype=float)
    y = d[ycol].to_numpy(dtype=float)
    z = d[quantity].to_numpy(dtype=float)
    if ycol in ("eta_indicated_thermal", "eta_brake_thermal"):
        y = 100.0 * y
    if quantity in ("eta_indicated_thermal", "eta_brake_thermal"):
        z = 100.0 * z

    # Rectangular sweep grid? Shared y-levels across speeds with few holes.
    use_grid = ycol in sweep_y_cols
    if not use_grid:
        pivot = d.pivot_table(
            index=ycol, columns="speed_rpm", values=quantity, aggfunc="mean"
        )
        Z_try = pivot.to_numpy(dtype=float)
        if Z_try.size > 0:
            nan_frac = float(np.mean(~np.isfinite(Z_try)))
            n_y_levels = int(pivot.shape[0])
            n_speeds = int(pivot.shape[1])
            # Dense rectangle: most cells filled and y-levels ≪ total points
            use_grid = nan_frac < 0.25 and n_y_levels * n_speeds <= 1.5 * len(d)

    fig = go.Figure()
    if use_grid:
        pivot = (
            d.pivot_table(index=ycol, columns="speed_rpm", values=quantity, aggfunc="mean")
            .sort_index()
            .reindex(sorted(d["speed_rpm"].unique()), axis=1)
        )
        Z = pivot.to_numpy(dtype=float)
        Y = pivot.index.to_numpy(dtype=float)
        if quantity in ("eta_indicated_thermal", "eta_brake_thermal"):
            Z = 100.0 * Z
        if ycol in ("eta_indicated_thermal", "eta_brake_thermal"):
            Y = 100.0 * Y
        fig.add_trace(
            go.Contour(
                x=pivot.columns,
                y=Y,
                z=Z,
                hovertemplate="N=%{x:.0f}<br>" + y_title + "=%{y:.3g}<br>" + zlabel + "=%{z:.3g}<extra></extra>",
                **plotly_discrete_contour_kwargs(Z, colorbar_title=zlabel),
            )
        )
    else:
        # Scattered KPI y-axis: interpolate to a mesh so the map still fills.
        from scipy.interpolate import griddata

        n_x = max(48, int(pd.unique(d["speed_rpm"]).size) * 6)
        n_y = 48
        xi = np.linspace(float(np.min(x)), float(np.max(x)), n_x)
        yi = np.linspace(float(np.min(y)), float(np.max(y)), n_y)
        Xi, Yi = np.meshgrid(xi, yi)
        Zi = griddata((x, y), z, (Xi, Yi), method="linear")
        fig.add_trace(
            go.Contour(
                x=xi,
                y=yi,
                z=Zi,
                hovertemplate="N=%{x:.0f}<br>" + y_title + "=%{y:.3g}<br>" + zlabel + "=%{z:.3g}<extra></extra>",
                **plotly_discrete_contour_kwargs(Zi, colorbar_title=zlabel),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "color": "white",
                "size": 7,
                "line": {"color": "#333", "width": 1},
            },
            name="run points",
            hovertemplate="N=%{x:.0f}<br>" + y_title + "=%{y:.3g}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Speed [rpm]", yaxis_title=y_title, margin={"b": 110}, height=520)
    return fig

def fig_wiebe_mfb(
    cfg: Any,
    perf: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> go.Figure | None:
    cp = getattr(cfg, "combustion_placeholder", None)
    if cp is None and not (summary or {}).get("convergence_history"):
        return None
    from noble_loop.combustion.wiebe import WiebeLaw
    from noble_loop.diagnostics import resolve_run_wiebe_params

    wp = resolve_run_wiebe_params(cfg=cfg, summary=summary or {}, perf=perf or {})
    law = WiebeLaw(
        soc_deg=float(wp["soc_deg"]),
        duration_deg=float(wp["duration_deg"]),
        a=float(wp["wiebe_a"]),
        m=float(wp["wiebe_m"]),
        combustion_efficiency=float(wp["combustion_efficiency"]),
    )
    fuel_mass = float(wp["fuel_mass_kg"])
    LHV = float(wp["LHV_J_per_kg"])
    eta_c = float(wp["combustion_efficiency"])
    th = np.linspace(law.soc_deg - 5.0, law.eoc_deg() + 5.0, 801)
    xb = np.asarray(law.mass_fraction_burned(th), dtype=float)
    rate = np.asarray(law.burn_rate_per_deg(th), dtype=float)
    hrr = eta_c * fuel_mass * LHV * rate
    note = (
        f"{wp['combustion_duration_model']} · {wp['param_source']}"
        + (f" · cycle {wp['last_cycle']}" if wp.get("last_cycle") is not None else "")
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"x_b as run ({note})",
            "dx_b/dθ",
            "dQ/dθ",
        ),
    )
    fig.add_trace(go.Scatter(x=th, y=xb, mode="lines", line={"color": "blue"}, name="x_b"), row=1, col=1)
    fig.add_vline(x=law.soc_deg, line_dash="dash", row=1, col=1)
    fig.add_vline(x=law.eoc_deg(), line_dash="dot", row=1, col=1)
    fig.add_trace(go.Scatter(x=th, y=rate, mode="lines", line={"color": "green"}, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=th, y=hrr, mode="lines", line={"color": "red"}, showlegend=False), row=3, col=1)
    fig.update_xaxes(title_text="Crank angle relative to firing TDC [deg]", row=3, col=1)
    fig.update_layout(
        title=(
            f"Wiebe as run — a={wp['wiebe_a']}, m={wp['wiebe_m']}, "
            f"SOC={wp['soc_deg']:g}°, Δθ={wp['duration_deg']:.2f}°"
        )
    )
    return fig


def fig_event_diagram(cfg: Any) -> go.Figure | None:
    from noble_loop.crankshaft import Crankshaft
    from noble_loop.valve import CylinderValves, Valve
    crank = Crankshaft.from_config(cfg.engine)
    period = cfg.engine.cycle_degrees
    valves = CylinderValves(intake=Valve.from_config("intake", cfg.valves.intake, period_deg=period),
                            exhaust=Valve.from_config("exhaust", cfg.valves.exhaust, period_deg=period))
    theta_g = np.linspace(0.0, period, 721)
    cids = sorted(crank.firing_phases_deg.keys())
    fig = make_subplots(rows=len(cids), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for i, cyl in enumerate(cids, start=1):
        local = crank.local_angle(cyl, theta_g)
        intake_open = np.array([valves.intake.is_open(float(th)) for th in local], dtype=float)
        exhaust_open = np.array([valves.exhaust.is_open(float(th)) for th in local], dtype=float)
        fig.add_trace(go.Scatter(x=theta_g, y=exhaust_open, fill="tozeroy", mode="lines", name="Exhaust open", line={"color": "#d62728"}), row=i, col=1)
        fig.add_trace(go.Scatter(x=theta_g, y=intake_open, fill="tozeroy", mode="lines", name="Intake open", line={"color": "#1f77b4"}), row=i, col=1)
        fig.add_vline(x=crank.firing_phases_deg[cyl], line_dash="dash", line_color="#2ca02c", row=i, col=1)
        fig.update_yaxes(title_text=f"Cyl {cyl}", range=[-0.05, 1.35], row=i, col=1)
    fig.update_xaxes(title_text="Global crank angle [deg]", row=len(cids), col=1)
    return fig


def fig_engine_layout(cfg: Any) -> go.Figure | None:
    pipes = cfg.pipes
    bore_mm = cfg.geometry.bore_m * 1e3
    stroke_mm = cfg.geometry.stroke_m * 1e3
    fig = go.Figure()
    shapes = [
        (5, 10.8, 4.2, 1.6, f"Intake manifold<br>{pipes.intake_manifold_volume_m3*1e3:.1f} L", "#bcd4f0"),
        (17, 10.8, 4.4, 1.6, f"Exhaust manifold<br>{pipes.exhaust_manifold_volume_m3*1e3:.1f} L", "#f0c4bc"),
        (8, 5.4, 10, 2.4, f"I4 NA bank<br>{bore_mm:.0f}×{stroke_mm:.0f} mm", "#e8e8e8"),
    ]
    cd = cfg.condenser
    if cd is not None and getattr(cd, "enabled", False):
        shapes.append((22, 10.8, 3.6, 1.6, f"Condenser<br>Tw={cd.Tw_K:.0f} K", "#cfe8f3"))
    for x, y, w, h, text, fc in shapes:
        fig.add_shape(type="rect", x0=x, y0=y, x1=x + w, y1=y + h, line={"color": "#333"}, fillcolor=fc)
        fig.add_annotation(x=x + w / 2, y=y + h / 2, text=text, showarrow=False, font={"size": 10})
    fig.update_xaxes(visible=False, range=[0, 28])
    fig.update_yaxes(visible=False, range=[0, 14])
    fig.update_layout(showlegend=False)
    return fig


_Builder = Callable[..., go.Figure | None]
_EXPORT_BUILDERS: dict[str, _Builder] = {
    "NL-CH-01": lambda **kw: fig_engine_layout(kw["cfg"]) if kw.get("cfg") is not None else None,
    "NL-CH-02": lambda **kw: fig_event_diagram(kw["cfg"]) if kw.get("cfg") is not None else None,
    "NL-CH-03": lambda **kw: fig_wiebe_mfb(kw["cfg"], kw.get("perf"), kw.get("summary")),
    "NL-CH-04": lambda **kw: fig_pressure_traces(kw.get("df")),
    "NL-CH-05": lambda **kw: fig_manifold_pressure(kw.get("summary") or {}),
    "NL-CH-06": lambda **kw: fig_convergence(kw.get("summary") or {}),
    "NL-CH-07": lambda **kw: fig_mass_temperature(kw.get("df")),
    "NL-CH-08": lambda **kw: fig_valve_mdot(kw.get("df")),
    "NL-CH-09": lambda **kw: fig_pv_diagram(kw.get("df")),
    "NL-CH-10": lambda **kw: fig_compositions(kw.get("df")),
    "NL-CH-11": lambda **kw: fig_composition_stack(kw.get("df")),
    "NL-CH-12": lambda **kw: fig_condensate(kw.get("df"), kw.get("cfg")),
    "NL-CH-13": lambda **kw: fig_injection_mdot(kw.get("df")),
    "NL-CH-14": lambda **kw: fig_engine_kpis(kw.get("perf") or {}),
    "NL-CH-15": lambda **kw: fig_mass_balance(kw.get("balance") or {}),
    "NL-CH-15S": lambda **kw: fig_mass_sankey(
        kw.get("balance") or {},
        sankey=(kw.get("mass_sankey") if isinstance(kw.get("mass_sankey"), dict) else None),
        species_summary=kw.get("mass_summary") or {},
    ),
    "NL-CH-19": lambda **kw: fig_system_mass_total(kw.get("summary") or {}),
    "NL-CH-20": lambda **kw: fig_injection_vs_condensate(kw.get("summary") or {}),
    "NL-CH-21": lambda **kw: fig_flame_speed_burn_duration(kw.get("summary") or {}),
    "NL-CH-23": lambda **kw: fig_wiebe_duration_on_flame_speed_map(
        csv_path=kw.get("flame_speed_csv"),
        hydrogen_SOC_deg_aTDC=float(kw.get("hydrogen_SOC_deg_aTDC", -10.0)),
    ),
    "NL-CH-24": lambda **kw: fig_energy_sankey(
        kw.get("perf") or {},
        sankey=(kw.get("energy_sankey") if isinstance(kw.get("energy_sankey"), dict) else None),
        balance=kw.get("balance") or {},
        summary=kw.get("summary") or {},
    ),
    "NL-CH-25": lambda **kw: fig_autoignition_delay(kw.get("summary") or {}),
    "NL-CH-26": lambda **kw: fig_livengood_wu(kw.get("summary") or {}),
    "NL-CH-27": lambda **kw: fig_cylinder_heat_transfer(kw.get("summary") or {}),
}


def build_export_chart(chart_id: str, *, df: pd.DataFrame | None = None, summary: dict[str, Any] | None = None,
                       perf: dict[str, Any] | None = None, balance: dict[str, Any] | None = None, cfg: Any = None) -> go.Figure | None:
    builder = _EXPORT_BUILDERS.get(chart_id)
    if builder is None:
        return None
    return builder(df=df, summary=summary or {}, perf=perf, balance=balance, cfg=cfg)


def build_export_chart_by_filename(fname: str, *, df: pd.DataFrame | None = None, summary: dict[str, Any] | None = None,
                                   perf: dict[str, Any] | None = None, balance: dict[str, Any] | None = None, cfg: Any = None) -> go.Figure | None:
    cid = filename_to_chart_id(fname)
    if cid is None:
        return None
    return build_export_chart(cid, df=df, summary=summary, perf=perf, balance=balance, cfg=cfg)
