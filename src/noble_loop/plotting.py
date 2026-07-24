"""Shared Seaborn plotting helpers (UI + diagnostics + exports)."""

from __future__ import annotations

from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Stable chart IDs for user ↔ assistant references (also keyed by export filename).
CHARTS: dict[str, dict[str, str]] = {
    "NL-CH-01": {"title": "Engine layout schematic", "file": "engine_layout.png"},
    "NL-CH-02": {"title": "Four-cylinder valve / firing event diagram", "file": "four_cylinder_event_diagram.png"},
    "NL-CH-03": {"title": "Wiebe MFB / heat-release as run", "file": "wiebe_mfb.png"},
    "NL-CH-04": {"title": "Pressure traces (cylinders + manifolds)", "file": "pressure_traces.png"},
    "NL-CH-05": {"title": "Manifold pressures, breathing VE, IVC gas composition", "file": "manifold_pressure.png"},
    "NL-CH-06": {"title": "Convergence, η_i & valve timing vs cycle", "file": "convergence.png"},
    "NL-CH-07": {"title": "Control-volume mass and temperature", "file": "mass_temperature.png"},
    "NL-CH-07b": {"title": "Unburned / burned zone temperatures", "file": ""},
    "NL-CH-08": {"title": "Valve mass-flow rates", "file": "valve_mdot.png"},
    "NL-CH-09": {"title": "Cylinder p–V diagram", "file": "pv_diagram.png"},
    "NL-CH-10": {"title": "Species mass-fraction histories", "file": "compositions.png"},
    "NL-CH-11": {"title": "Composition stack (cyl / IM / EM)", "file": "composition_stack.png"},
    "NL-CH-12": {"title": "Condenser H₂O knockout effectiveness", "file": "condensate_mdot.png"},
    "NL-CH-13": {"title": "Injector mass-flow rates", "file": "injection_mdot.png"},
    "NL-CH-14": {"title": "Engine KPI summary", "file": "engine_kpis.png"},
    "NL-CH-15": {"title": "System mass-flow balance", "file": "mass_flow_balance.png"},
    "NL-CH-15S": {"title": "Mass balance Sankey", "file": ""},
    "NL-CH-16": {"title": "Full-load curve sweep", "file": ""},
    "NL-CH-17": {"title": "Speed–load map", "file": ""},
    "NL-CH-18": {"title": "Component cycle traces", "file": ""},
    "NL-CH-19": {"title": "Total system mass vs cycle", "file": "system_mass_total.png"},
    "NL-CH-20": {
        "title": "Injection vs condensate removed (per cycle)",
        "file": "injection_vs_condensate.png",
    },
    "NL-CH-21": {
        "title": "Laminar flame speed and burn duration vs cycle",
        "file": "flame_speed_burn_duration.png",
    },
    "NL-CH-22": {"title": "Spark timing sweep", "file": ""},
    "NL-CH-23": {
        "title": "Wiebe burn duration on laminar flame-speed map",
        "file": "h2_o2_ar_h2o_wiebe_burn_duration_vs_flame_speed.png",
    },
    "NL-CH-24": {"title": "Energy balance Sankey", "file": ""},
    "NL-CH-25": {
        "title": "End-gas autoignition delay vs crank angle",
        "file": "autoignition_delay.png",
    },
    "NL-CH-26": {
        "title": "Livengood–Wu knock integral vs crank angle",
        "file": "livengood_wu.png",
    },
    "NL-CH-27": {
        "title": "Cylinder wall heat transfer vs crank angle",
        "file": "cylinder_heat_transfer.png",
    },
}

CHART_BY_FILENAME: dict[str, str] = {
    meta["file"]: cid for cid, meta in CHARTS.items() if meta.get("file")
}

# Panel aspect: width / height ∈ [1.5, 1.8] (wider than tall).
# Multi-panel figures size so *each* subplot panel keeps this ratio.
FIGURE_ASPECT_MIN = 1.5
FIGURE_ASPECT_MAX = 1.8
FIGURE_ASPECT = 1.65
DEFAULT_FIG_WIDTH_IN = 10.0
DEFAULT_PLOTLY_WIDTH_PX = 960


def clamp_figure_aspect(aspect: float) -> float:
    return float(min(FIGURE_ASPECT_MAX, max(FIGURE_ASPECT_MIN, aspect)))


def system_total_mass_from_convergence_df(df: pd.DataFrame) -> pd.Series:
    """End-of-cycle total gas-path mass, or sum of cycle-mean CV masses if unavailable."""
    if "m_system_total_kg" in df.columns and df["m_system_total_kg"].notna().any():
        return pd.to_numeric(df["m_system_total_kg"], errors="coerce")
    cols = ["m_im_mean_kg", "m_em_mean_kg", "m_cd_mean_kg"] + sorted(
        c for c in df.columns if c.startswith("m_cyl") and c.endswith("_mean_kg")
    )
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(dtype=float)
    return df[present].apply(pd.to_numeric, errors="coerce").sum(axis=1)


def last_system_total_mass_kg(summary: Mapping[str, Any] | None) -> float:
    """Total gas-path inventory [kg] at end of the last recorded cycle."""
    if not summary:
        return float("nan")
    hist = summary.get("convergence_history") or []
    if not hist:
        return float("nan")
    last = hist[-1]
    m = last.get("m_system_total_kg")
    if m is not None:
        v = float(m)
        if np.isfinite(v):
            return v
    df = pd.DataFrame(hist)
    total = system_total_mass_from_convergence_df(df)
    if total.empty:
        return float("nan")
    v = float(total.iloc[-1])
    return v if np.isfinite(v) else float("nan")


def figure_size(
    *,
    width: float = DEFAULT_FIG_WIDTH_IN,
    aspect: float = FIGURE_ASPECT,
    nrows: int = 1,
    ncols: int = 1,
) -> tuple[float, float]:
    """Matplotlib ``figsize`` so each subplot panel is 1.5–1.8 wider than tall.

    Overall height scales with ``nrows / ncols`` so a 4×1 stack is four panel-
    heights tall, and a 1×3 row is one panel-height tall.
    """
    a = clamp_figure_aspect(aspect)
    w = float(width)
    nr = max(int(nrows), 1)
    nc = max(int(ncols), 1)
    return (w, w * (nr / nc) / a)


def plotly_frame_size(
    *,
    width: int = DEFAULT_PLOTLY_WIDTH_PX,
    aspect: float = FIGURE_ASPECT,
    height: int | None = None,
    nrows: int = 1,
    ncols: int = 1,
) -> tuple[int, int]:
    """Plotly ``(width, height)`` px so each subplot panel is 1.5–1.8 wider than tall."""
    w = int(width)
    nr = max(int(nrows), 1)
    nc = max(int(ncols), 1)
    target_h = int(round(w * (nr / nc) / clamp_figure_aspect(aspect)))
    if height is not None:
        # Honour explicit height only if each panel already sits in-range.
        panel_a = (w / nc) / max(int(height) / nr, 1)
        if FIGURE_ASPECT_MIN <= panel_a <= FIGURE_ASPECT_MAX:
            return w, int(height)
    return w, target_h


def chart_caption(chart_id: str, *, subtitle: str | None = None) -> str:
    """Human-readable label, e.g. ``[NL-CH-04] Pressure traces …``."""
    if chart_id not in CHARTS:
        base = f"[{chart_id}]"
    else:
        base = f"[{chart_id}] {CHARTS[chart_id]['title']}"
    if subtitle:
        return f"{base} — {subtitle}"
    return base


def stamp_figure(fig: Any, chart_id: str, *, subtitle: str | None = None) -> None:
    """Draw a reference label on the figure (top-left, figure coordinates)."""
    fig.text(
        0.012,
        0.988,
        chart_caption(chart_id, subtitle=subtitle),
        transform=fig.transFigure,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.93},
    )


def save_figure(fig: Any, path: str | Any, chart_id: str, *, subtitle: str | None = None, dpi: int = 150) -> None:
    """Stamp chart ID and write PNG."""
    from pathlib import Path

    stamp_figure(fig, chart_id, subtitle=subtitle)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def apply_theme() -> None:
    """Seaborn white-grid notebook styling for all figures."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)


def color_palette(name: str = "deep", *, n_colors: int = 10) -> list[Any]:
    return sns.color_palette(name, n_colors)


# ---------------------------------------------------------------------------
# Discrete (stepped) rainbow contour maps — journal-style filled contours
# ---------------------------------------------------------------------------

# Dark blue → cyan → green → yellow → orange → dark red (jet-like).
RAINBOW_JET_COLORS = [
    "#000083",
    "#0000ff",
    "#0080ff",
    "#00ffff",
    "#00ff80",
    "#80ff00",
    "#ffff00",
    "#ff8000",
    "#ff0000",
    "#800000",
]


def nice_contour_levels(
    z: np.ndarray | float,
    *,
    target_bands: int = 10,
    zmin: float | None = None,
    zmax: float | None = None,
) -> np.ndarray:
    """Nice round contour boundaries covering the finite range of *z*."""
    arr = np.asarray(z, dtype=float)
    finite = arr[np.isfinite(arr)]
    if zmin is not None and zmax is not None:
        lo, hi = float(zmin), float(zmax)
    elif finite.size == 0:
        return np.asarray([0.0, 1.0], dtype=float)
    else:
        lo = float(np.min(finite)) if zmin is None else float(zmin)
        hi = float(np.max(finite)) if zmax is None else float(zmax)
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        eps = abs(lo) * 0.05 if lo != 0 else 0.1
        lo -= eps
        hi += eps
    span = hi - lo
    rough = span / max(int(target_bands), 2)
    exp = int(np.floor(np.log10(rough))) if rough > 0 else 0
    mag = 10.0**exp
    norm = rough / mag
    if norm <= 1:
        step = 1 * mag
    elif norm <= 2:
        step = 2 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5:
        step = 5 * mag
    else:
        step = 10 * mag
    start = np.floor(lo / step) * step
    end = np.ceil(hi / step) * step
    levels = np.arange(start, end + 0.5 * step, step, dtype=float)
    if levels.size < 2:
        levels = np.asarray([start, start + step], dtype=float)
    return levels


def discrete_jet_cmap(n_bands: int):
    """ListedColormap with *n_bands* uniform jet-style colours (no within-band blend)."""
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    n = max(int(n_bands), 2)
    base = LinearSegmentedColormap.from_list("rainbow_jet", RAINBOW_JET_COLORS, N=256)
    colors = base(np.linspace(0.0, 1.0, n))
    return ListedColormap(colors, name="rainbow_jet_discrete")


def discrete_contourf(
    ax: Any,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    cbar_label: str,
    fig: Any | None = None,
    target_bands: int = 10,
    extend: str = "both",
    linewidths: float = 0.6,
    label_fontsize: float = 8,
    levels: np.ndarray | None = None,
) -> tuple[Any, Any, Any]:
    """Filled discrete rainbow contour + black isolines + labels + horizontal colour bar.

    Returns ``(filled, lines, colorbar)``.
    """
    from matplotlib.colors import BoundaryNorm
    from matplotlib import ticker

    z = np.ma.masked_invalid(np.asarray(Z, dtype=float))
    if levels is None:
        levels = nice_contour_levels(np.ma.filled(z, np.nan), target_bands=target_bands)
    levels = np.asarray(levels, dtype=float)
    n_bands = max(int(levels.size) - 1, 2)
    cmap = discrete_jet_cmap(n_bands)
    # BoundaryNorm + extend: under/over map to end colours when data falls outside.
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)
    ext = extend if extend in ("neither", "both", "min", "max") else "both"

    filled = ax.contourf(
        X,
        Y,
        z,
        levels=levels,
        cmap=cmap,
        norm=norm,
        extend=ext,
    )
    lines = ax.contour(
        X,
        Y,
        z,
        levels=levels,
        colors="black",
        linewidths=linewidths,
    )
    # Label a subset of levels when there are many bands.
    label_levels = levels
    if levels.size > 12:
        label_levels = levels[::2]
    step = float(levels[1] - levels[0]) if levels.size >= 2 else 1.0
    if step >= 10:
        fmt = "%.0f"
    elif step >= 1:
        fmt = "%.1f"
    elif step >= 0.1:
        fmt = "%.2f"
    else:
        fmt = ticker.ScalarFormatter(useMathText=False)
    ax.clabel(lines, levels=label_levels, inline=True, fontsize=label_fontsize, fmt=fmt)

    fig = fig if fig is not None else ax.figure
    cbar = fig.colorbar(
        filled,
        ax=ax,
        orientation="horizontal",
        ticks=levels,
        spacing="uniform",
        pad=0.12,
        extend=ext,
        fraction=0.046,
    )
    cbar.set_label(cbar_label)
    cbar.ax.tick_params(labelsize=9)
    return filled, lines, cbar


def plotly_discrete_contour_kwargs(
    z: np.ndarray,
    *,
    colorbar_title: str,
    target_bands: int = 10,
    showlabels: bool = True,
    colorbar_x: float | None = None,
    colorbar_len: float = 0.78,
    orientation: str = "h",
) -> dict[str, Any]:
    """Keyword args for ``go.Contour`` matching the discrete jet map style."""
    levels = nice_contour_levels(z, target_bands=target_bands)
    n_bands = max(int(levels.size) - 1, 2)
    # Flat plateaus in the colours scale (Plotly [t, color] stops).
    colorscale: list[list[Any]] = []
    idxs = np.linspace(0, len(RAINBOW_JET_COLORS) - 1, n_bands)
    for i in range(n_bands):
        t0 = i / n_bands
        t1 = (i + 1) / n_bands
        color = RAINBOW_JET_COLORS[int(round(float(idxs[i])))]
        colorscale.append([t0, color])
        colorscale.append([min(1.0, t1), color])
    colorscale[0][0] = 0.0
    colorscale[-1][0] = 1.0

    start = float(levels[0])
    end = float(levels[-1])
    size = float(levels[1] - levels[0]) if levels.size >= 2 else 1.0
    step = size
    if step >= 10:
        labelformat = ".0f"
    elif step >= 1:
        labelformat = ".1f"
    elif step >= 0.1:
        labelformat = ".2f"
    else:
        labelformat = ".3g"

    if orientation == "v":
        colorbar: dict[str, Any] = {
            "title": {"text": colorbar_title, "side": "right"},
            "orientation": "v",
            "len": colorbar_len,
            "thickness": 14,
            "tickmode": "array",
            "tickvals": levels.tolist(),
        }
        if colorbar_x is not None:
            colorbar["x"] = colorbar_x
    else:
        colorbar = {
            "title": {"text": colorbar_title, "side": "bottom"},
            "orientation": "h",
            "x": 0.5 if colorbar_x is None else colorbar_x,
            "xanchor": "center",
            "y": -0.18,
            "yanchor": "top",
            "len": colorbar_len,
            "thickness": 16,
            "tickmode": "array",
            "tickvals": levels.tolist(),
        }
    return {
        "colorscale": colorscale,
        "zmin": start,
        "zmax": end,
        "autocontour": False,
        "contours": {
            "coloring": "fill",
            "showlines": True,
            "showlabels": showlabels,
            "labelfont": {"size": 8, "color": "#111111"},
            "labelformat": labelformat,
            "start": start,
            "end": end,
            "size": size,
        },
        "line": {"width": 0.6, "color": "#111111"},
        "colorbar": colorbar,
    }


def lineplot(
    *,
    data: pd.DataFrame | None = None,
    x: str | np.ndarray | None = None,
    y: str | np.ndarray | None = None,
    hue: str | None = None,
    ax: Any,
    color: str | None = None,
    linewidth: float = 1.4,
    marker: str | None = None,
    legend: str | bool = True,
) -> None:
    """Hue-grouped line plot on ``ax`` (Seaborn)."""
    kwargs: dict[str, Any] = {"ax": ax, "linewidth": linewidth, "legend": legend}
    if marker is not None:
        kwargs["marker"] = marker
    if color is not None:
        kwargs["color"] = color
    if data is not None:
        if x is None or y is None:
            raise ValueError("lineplot with data requires x and y column names")
        sns.lineplot(data=data, x=x, y=y, hue=hue, **kwargs)
        return
    if x is None or y is None:
        raise ValueError("lineplot requires x and y arrays when data is omitted")
    sns.lineplot(x=x, y=y, **kwargs)


def barplot(
    *,
    x: list[str] | np.ndarray,
    y: list[float] | np.ndarray,
    ax: Any,
    color: str = "#4C72B0",
) -> None:
    sns.barplot(x=list(x), y=list(y), ax=ax, color=color, edgecolor="0.2")


def barplot_hue(
    *,
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    ax: Any,
    palette: Mapping[str, str] | None = None,
) -> None:
    """Grouped bars by ``hue`` at each ``x`` category."""
    sns.barplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        ax=ax,
        palette=dict(palette) if palette else "deep",
        edgecolor="0.2",
    )


def facet_lineplot(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    hue: str,
    col: str,
    col_wrap: int = 3,
    linewidth: float = 1.3,
    sharey: bool = False,
) -> tuple[Any, list[Any]]:
    """Small-multiples line plots (Seaborn ``relplot`` facet grid)."""
    # Seaborn ``aspect`` is facet width/height; keep each panel in 1.5–1.8.
    g = sns.relplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        col=col,
        col_wrap=col_wrap,
        kind="line",
        linewidth=linewidth,
        height=DEFAULT_FIG_WIDTH_IN / (col_wrap * FIGURE_ASPECT),
        aspect=FIGURE_ASPECT,
        facet_kws={"sharey": sharey},
        legend="auto",
    )
    g.set_axis_labels(x.replace("_", " "), y.replace("_", " "))
    axes = np.atleast_1d(g.axes).ravel().tolist()
    return g.figure, axes
