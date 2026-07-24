"""Chart catalogue builders for the desktop UI (cycle.csv + summary JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from noble_loop.cycle_plots import ordered_crank_xy
from noble_loop.desktop.decimate import prepare_series
from noble_loop.desktop.style import new_figure, series_color, style_axes
from noble_loop.plotting import CHARTS, stamp_figure


@dataclass(frozen=True)
class SeriesSpec:
    label: str
    x: np.ndarray
    y: np.ndarray
    color: str | None = None
    ylabel: str | None = None


@dataclass
class ChartSpec:
    chart_id: str
    title: str
    kind: str  # "lines" | "pv" | "image"
    xlabel: str = ""
    ylabel: str = ""
    series: list[SeriesSpec] = field(default_factory=list)
    image_path: Path | None = None
    period_deg: float = 720.0


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _period_from_summary(summary: dict[str, Any] | None) -> float:
    if not summary:
        return 720.0
    for key in ("cycle_degrees", "period_deg"):
        if key in summary and summary[key] is not None:
            return float(summary[key])
    return 720.0


def _xy(df: pd.DataFrame, col: str, *, period: float, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray] | None:
    if "theta_global_deg" not in df.columns or col not in df.columns:
        return None
    x, y = ordered_crank_xy(df["theta_global_deg"], df[col] * scale, period_deg=period)
    if x.size == 0:
        return None
    return x, y


def discover_result_charts(out_dir: Path) -> list[ChartSpec]:
    """Build interactive + exported-image chart specs from a results folder."""
    out_dir = Path(out_dir)
    df = _safe_read_csv(out_dir / "cycle.csv")
    summary = _safe_read_json(out_dir / "cycle_summary.json") or {}
    period = _period_from_summary(summary)
    charts: list[ChartSpec] = []

    if df is not None and not df.empty:
        charts.extend(_cycle_line_charts(df, period=period))
        charts.extend(_pv_charts(df, period=period))

    # Exported PNGs from diagnostics.export_all (publication raster fallback).
    for cid, meta in CHARTS.items():
        fname = meta.get("file") or ""
        if not fname:
            continue
        path = out_dir / fname
        if path.is_file():
            charts.append(
                ChartSpec(
                    chart_id=cid,
                    title=meta["title"],
                    kind="image",
                    image_path=path,
                    period_deg=period,
                )
            )
    return charts


def _cycle_line_charts(df: pd.DataFrame, *, period: float) -> list[ChartSpec]:
    out: list[ChartSpec] = []

    def add_group(
        chart_id: str,
        title: str,
        cols: list[tuple[str, str, float]],
        *,
        ylabel: str,
        xlabel: str = "Crank angle [deg]",
    ) -> None:
        series: list[SeriesSpec] = []
        for i, (col, label, scale) in enumerate(cols):
            xy = _xy(df, col, period=period, scale=scale)
            if xy is None:
                continue
            series.append(
                SeriesSpec(label=label, x=xy[0], y=xy[1], color=series_color(i), ylabel=ylabel)
            )
        if series:
            out.append(
                ChartSpec(
                    chart_id=chart_id,
                    title=title,
                    kind="lines",
                    xlabel=xlabel,
                    ylabel=ylabel,
                    series=series,
                    period_deg=period,
                )
            )

    press_cols: list[tuple[str, str, float]] = []
    for i in range(1, 5):
        press_cols.append((f"P_cyl{i}_Pa", f"Cyl {i}", 1e-5))
    for col, lab in (("P_im_Pa", "IM"), ("P_em_Pa", "EM"), ("P_cd_Pa", "CD")):
        press_cols.append((col, lab, 1e-5))
    add_group("NL-DESK-P", "Pressure traces", press_cols, ylabel="Pressure [bar]")

    temp_cols: list[tuple[str, str, float]] = []
    for i in range(1, 5):
        temp_cols.append((f"T_cyl{i}_K", f"Cyl {i}", 1.0))
    for col, lab in (("T_im_K", "IM"), ("T_em_K", "EM"), ("T_cd_K", "CD")):
        temp_cols.append((col, lab, 1.0))
    add_group("NL-DESK-T", "Temperatures", temp_cols, ylabel="Temperature [K]")

    mdot_cols: list[tuple[str, str, float]] = []
    for i in range(1, 5):
        mdot_cols.append((f"mdot_int{i}", f"Intake {i}", 1.0))
        mdot_cols.append((f"mdot_exh{i}", f"Exhaust {i}", 1.0))
    add_group("NL-DESK-MDOT", "Valve mass-flow rates", mdot_cols, ylabel=r"$\dot{m}$ [kg/s]")

    mass_cols = [(f"m_cyl{i}_kg", f"Cyl {i}", 1e3) for i in range(1, 5)]
    for col, lab in (("m_im_kg", "IM"), ("m_em_kg", "EM"), ("m_cd_kg", "CD")):
        mass_cols.append((col, lab, 1e3))
    add_group("NL-DESK-M", "Control-volume mass", mass_cols, ylabel="Mass [g]")

    # Composition for cylinder 1 (representative).
    y_cols = [
        (c, c.replace("Y_cyl1_", ""), 1.0)
        for c in df.columns
        if c.startswith("Y_cyl1_")
    ]
    add_group("NL-DESK-Y1", "Cylinder 1 composition", y_cols, ylabel="Mass fraction [-]")
    return out


def _pv_charts(df: pd.DataFrame, *, period: float) -> list[ChartSpec]:
    out: list[ChartSpec] = []
    series: list[SeriesSpec] = []
    for i in range(1, 5):
        vcol, pcol = f"V_cyl{i}_m3", f"P_cyl{i}_Pa"
        if vcol not in df.columns or pcol not in df.columns:
            continue
        # Order by crank so the loop stroke is coherent, then plot V vs P.
        th = df["theta_global_deg"].to_numpy(dtype=float) if "theta_global_deg" in df.columns else None
        v = df[vcol].to_numpy(dtype=float) * 1e6  # m³ → cm³
        p = df[pcol].to_numpy(dtype=float) * 1e-5  # Pa → bar
        if th is not None and th.size == v.size:
            order = np.argsort(th, kind="mergesort")
            v, p = v[order], p[order]
        series.append(SeriesSpec(label=f"Cyl {i}", x=v, y=p, color=series_color(i - 1)))
    if series:
        out.append(
            ChartSpec(
                chart_id="NL-DESK-PV",
                title="Cylinder p–V diagram",
                kind="pv",
                xlabel="Volume [cm³]",
                ylabel="Pressure [bar]",
                series=series,
                period_deg=period,
            )
        )
    return out


def prepare_series_plot_onto(
    fig: Any,
    ax: Any,
    spec: ChartSpec,
    *,
    xlim: tuple[float, float] | None = None,
    budget: int = 4000,
    full_resolution: bool = False,
) -> str:
    """Draw *spec* onto an existing Axes. Returns a short status string."""
    if spec.kind == "image":
        assert spec.image_path is not None
        img = plt_imread(spec.image_path)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(spec.title)
        stamp_figure(fig, spec.chart_id)
        return f"image · {spec.image_path.name}"

    n_full = 0
    n_drawn = 0
    decimated = False
    for i, s in enumerate(spec.series):
        n_full = max(n_full, int(s.x.size))
        if full_resolution:
            xd, yd = s.x, s.y
            meta = {"n_drawn": int(xd.size), "decimated": False}
        else:
            xd, yd, meta = prepare_series(s.x, s.y, xlim=xlim, budget=budget)
        n_drawn = max(n_drawn, int(meta["n_drawn"]))
        decimated = decimated or bool(meta["decimated"])
        color = s.color or series_color(i)
        ax.plot(xd, yd, color=color, label=s.label, solid_capstyle="round")
    style_axes(ax, xlabel=spec.xlabel, ylabel=spec.ylabel)
    ax.set_title(spec.title)
    if len(spec.series) > 1:
        ax.legend(loc="best", ncol=2 if len(spec.series) > 6 else 1)
    if xlim is not None and spec.kind == "lines":
        ax.set_xlim(*xlim)
    stamp_figure(fig, spec.chart_id)
    if decimated:
        return f"{n_full:,} pts → {n_drawn:,} drawn (viewport min–max)"
    return f"{n_full:,} pts"


def render_chart(
    spec: ChartSpec,
    *,
    xlim: tuple[float, float] | None = None,
    budget: int = 4000,
    full_resolution: bool = False,
) -> Any:
    """Build a Matplotlib figure for *spec*.

    Interactive callers pass *xlim* / *budget*; exporters set
    ``full_resolution=True`` to draw every sample.
    """
    aspect = 1.55 if spec.kind == "image" else 1.65
    fig, ax = new_figure(width=10.0, aspect=aspect)
    prepare_series_plot_onto(
        fig,
        ax,
        spec,
        xlim=xlim,
        budget=budget,
        full_resolution=full_resolution,
    )
    return fig


def plt_imread(path: Path) -> np.ndarray:
    import matplotlib.image as mpimg

    return mpimg.imread(str(path))


ChartBuilder = Callable[[Path], list[ChartSpec]]
