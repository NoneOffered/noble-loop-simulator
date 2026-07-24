"""Matplotlib heatmaps for optimisation speed–load maps."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.desktop.style import EXPORT_DPI, new_figure, style_axes
from noble_loop.plotting import stamp_figure
from noble_loop.optimisation.schema import MapCell, OptimisationStudy, SampleCase

OPT_MAP_QUANTITIES = [
    {"key": "spark_timing_deg_aTDC", "label": "Spark timing [deg aTDC]", "from": "decision"},
    {"key": "ivo_deg", "label": "IVO [degCA]", "from": "decision"},
    {"key": "evo_deg", "label": "EVO [degCA]", "from": "decision"},
    {"key": "eta_brake_thermal", "label": "Brake efficiency [%]", "from": "objectives", "scale": 100.0},
    {"key": "BSFC_g_per_kWh", "label": "BSFC [g/kWh]", "from": "objectives"},
    {"key": "brake_torque_Nm", "label": "Brake torque [N·m]", "from": "objectives"},
    {"key": "P_peak_bar", "label": "Peak pressure [bar]", "from": "objectives"},
    {"key": "I_max", "label": "Livengood–Wu I_max", "from": "objectives"},
    {"key": "confirmation_error", "label": "Confirmation error", "from": "cell"},
]


def _cell_value(cell: MapCell | dict[str, Any], qty: dict[str, Any], *, field: str = "raw") -> float:
    key = qty["key"]
    scale = float(qty.get("scale") or 1.0)
    src = qty["from"]
    if isinstance(cell, MapCell):
        if field == "smoothed":
            decisions = cell.decision_smoothed or cell.decision_raw
        elif field == "confirmed":
            decisions = cell.decision_confirmed or cell.decision_raw
        else:
            decisions = cell.decision_raw
        objectives = cell.objectives
        conf_err = cell.confirmation_error
        unc = cell.surrogate_uncertainty
    else:
        if field == "smoothed":
            decisions = cell.get("decision_smoothed") or cell.get("decision_raw") or cell.get("decision") or {}
        elif field == "confirmed":
            decisions = cell.get("decision_confirmed") or cell.get("decision_raw") or cell.get("decision") or {}
        else:
            decisions = cell.get("decision_raw") or cell.get("decision") or {}
        objectives = cell.get("objectives") or {}
        conf_err = cell.get("confirmation_error")
        unc = cell.get("surrogate_uncertainty")
    if src == "decision":
        v = (decisions or {}).get(key)
    elif src == "objectives":
        v = (objectives or {}).get(key)
    elif key == "confirmation_error":
        v = conf_err
    elif key == "surrogate_uncertainty":
        v = unc
    else:
        v = None
    try:
        x = float(v) * scale  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return x if np.isfinite(x) else float("nan")


def _sample_value(case: SampleCase | dict[str, Any], qty: dict[str, Any]) -> float:
    key = qty["key"]
    scale = float(qty.get("scale") or 1.0)
    if isinstance(case, SampleCase):
        decisions = case.decision
        outputs = case.outputs or {}
        status = case.status.value if hasattr(case.status, "value") else str(case.status)
    else:
        decisions = case.get("decision") or case.get("decisions") or {}
        outputs = case.get("outputs") or {}
        status = str(case.get("status") or "")
    _ = status
    if qty["from"] == "decision":
        v = (decisions or {}).get(key)
    else:
        v = (outputs or {}).get(key)
    try:
        x = float(v) * scale  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return x if np.isfinite(x) else float("nan")


def render_map_heatmap(
    study: OptimisationStudy,
    *,
    quantity_key: str,
    source: str = "cells",  # "cells" | "samples"
    field: str = "raw",
    chart_id: str = "NL-OPT-MAP",
) -> Any:
    """Build a publication-style speed–load heatmap figure."""
    qty = next((q for q in OPT_MAP_QUANTITIES if q["key"] == quantity_key), OPT_MAP_QUANTITIES[0])
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    if source == "samples":
        for case in study.samples:
            if getattr(case, "excluded", False):
                continue
            z = _sample_value(case, qty)
            if not np.isfinite(z):
                continue
            xs.append(float(case.speed_rpm))
            ys.append(float(case.load_value))
            zs.append(z)
    else:
        for cell in study.map_cells:
            z = _cell_value(cell, qty, field=field)
            if not np.isfinite(z):
                continue
            xs.append(float(cell.speed_rpm))
            ys.append(float(cell.load_value))
            zs.append(z)

    fig, ax = new_figure(width=10.0, aspect=1.35)
    load_metric = study.map_axes.load_metric if study.map_axes else "m_o2_g_cycle"
    ylabel = f"Load [{load_metric}]"
    if not xs:
        ax.text(0.5, 0.5, "No map data", ha="center", va="center", transform=ax.transAxes)
        style_axes(ax, xlabel="Engine speed [rpm]", ylabel=ylabel)
        ax.set_title(qty["label"])
        stamp_figure(fig, chart_id)
        return fig

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    z = np.asarray(zs, dtype=float)
    ux = np.unique(np.round(x, 6))
    uy = np.unique(np.round(y, 6))
    if ux.size >= 2 and uy.size >= 2 and x.size >= ux.size * uy.size * 0.5:
        # Grid for pcolormesh
        X, Y = np.meshgrid(ux, uy)
        Z = np.full(X.shape, np.nan, dtype=float)
        for xi, yi, zi in zip(x, y, z):
            ix = int(np.argmin(np.abs(ux - xi)))
            iy = int(np.argmin(np.abs(uy - yi)))
            Z[iy, ix] = zi
        mesh = ax.pcolormesh(X, Y, Z, shading="auto", cmap="viridis")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    else:
        sc = ax.scatter(x, y, c=z, cmap="viridis", s=48, edgecolors="k", linewidths=0.3)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    style_axes(ax, xlabel="Engine speed [rpm]", ylabel=ylabel)
    ax.set_title(qty["label"])
    stamp_figure(fig, chart_id)
    _ = EXPORT_DPI
    return fig
