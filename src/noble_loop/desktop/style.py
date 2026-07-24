"""Publication-quality Matplotlib style for the desktop UI.

Matches the journal look used by the React Plotly charts (serif type,
mirrored axes, restrained palette) and the existing ``noble_loop.plotting``
figure aspect conventions.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

from noble_loop.plotting import FIGURE_ASPECT, clamp_figure_aspect, figure_size

PUB_FONT = "Times New Roman"
PUB_COLORS = {
    "axis": "#111111",
    "grid": "#d0d0d0",
    "paper": "#ffffff",
    "plot": "#ffffff",
    "annotation": "#333333",
}
SERIES_COLORS = [
    "#000000",
    "#c0392b",
    "#2471a3",
    "#1e8449",
    "#7d3c98",
    "#d68910",
    "#117a65",
    "#922b21",
]

EXPORT_DPI = 300
PREVIEW_DPI = 120


def apply_publication_style() -> None:
    """Install rcParams for SAE / Elsevier-like line figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PUB_COLORS["paper"],
            "axes.facecolor": PUB_COLORS["plot"],
            "savefig.facecolor": PUB_COLORS["paper"],
            "savefig.dpi": EXPORT_DPI,
            "figure.dpi": PREVIEW_DPI,
            "font.family": "serif",
            "font.serif": [PUB_FONT, "Times", "Liberation Serif", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "axes.labelcolor": PUB_COLORS["axis"],
            "axes.edgecolor": PUB_COLORS["axis"],
            "axes.linewidth": 1.2,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": PUB_COLORS["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "xtick.color": PUB_COLORS["axis"],
            "ytick.color": PUB_COLORS["axis"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
        }
    )


def style_axes(ax: Any, *, xlabel: str | None = None, ylabel: str | None = None) -> None:
    """Apply mirrored box axes + journal ticks to one Axes."""
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for spine in ax.spines.values():
        spine.set_color(PUB_COLORS["axis"])
        spine.set_linewidth(1.2)
    ax.tick_params(which="both", direction="out", colors=PUB_COLORS["axis"])
    ax.grid(True, which="major", color=PUB_COLORS["grid"], linewidth=0.6)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def new_figure(
    *,
    width: float = 10.0,
    aspect: float = FIGURE_ASPECT,
    nrows: int = 1,
    ncols: int = 1,
    **subplot_kw: Any,
) -> tuple[plt.Figure, Any]:
    """Create a figure sized so each panel keeps the publication aspect."""
    apply_publication_style()
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figure_size(width=width, aspect=clamp_figure_aspect(aspect), nrows=nrows, ncols=ncols),
        constrained_layout=True,
        **subplot_kw,
    )
    return fig, axes


def series_color(i: int) -> str:
    return SERIES_COLORS[int(i) % len(SERIES_COLORS)]
