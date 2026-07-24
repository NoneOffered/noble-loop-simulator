"""Wiebe burn-duration maps on the laminar flame-speed table axes.

Maps hydrogen-scaled Wiebe duration onto the same ``(X_O2_dry, X_H2O_wet)``
grid used for ambient laminar flame speed — no online flame solves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noble_loop.combustion.flame_speed_lookup import (
    DEFAULT_ALPHA,
    DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S,
    DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    FlameSpeedTable,
    load_flame_speed_table,
)
from noble_loop.combustion.hydrogen_defaults import (
    REFERENCE_DURATION_DEG_CA,
    REFERENCE_SOC_DEG_ATDC,
)
from noble_loop.combustion.hydrogen_duration import scale_hydrogen_duration
from noble_loop.plotting import (
    apply_theme,
    discrete_contourf,
    discrete_jet_cmap,
    figure_size,
    nice_contour_levels,
    stamp_figure,
)


@dataclass(frozen=True)
class WiebeDurationMap:
    """Rectangular maps aligned with ``FlameSpeedTable`` axes."""

    X_O2_dry: np.ndarray
    X_H2O_wet: np.ndarray
    flame_speed_m_per_s: np.ndarray
    duration_fs_only_deg: np.ndarray
    duration_with_turbulence_deg: np.ndarray
    valid: np.ndarray
    SOC_deg_aTDC: float
    alpha: float
    reference_duration_deg: float
    reference_SL_m_per_s: float
    source_csv: Path | None = None


def build_wiebe_duration_map(
    table: FlameSpeedTable | None = None,
    *,
    csv_path: str | Path | None = None,
    hydrogen_SOC_deg_aTDC: float = REFERENCE_SOC_DEG_ATDC,
    reference_gasoline_laminar_flame_speed_m_per_s: float = (
        DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
    ),
    reference_duration_degCA: float = REFERENCE_DURATION_DEG_CA,
    flame_speed_duration_exponent: float = DEFAULT_ALPHA,
    min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
) -> WiebeDurationMap:
    """Evaluate Wiebe Δθ_b at every converged flame-speed table node."""
    if table is None:
        if csv_path is None:
            raise ValueError("Provide table= or csv_path=")
        table = load_flame_speed_table(csv_path)

    n_w, n_o2 = table.speed.shape
    dur_fs = np.full((n_w, n_o2), np.nan, dtype=float)
    dur_turb = np.full((n_w, n_o2), np.nan, dtype=float)
    valid = np.zeros((n_w, n_o2), dtype=bool)

    for i in range(n_w):
        for j in range(n_o2):
            if not table.converged[i, j]:
                continue
            sl = float(table.speed[i, j])
            if not np.isfinite(sl) or sl <= 0.0:
                continue
            try:
                diag = scale_hydrogen_duration(
                    SL_hydrogen_ambient_m_per_s=sl,
                    hydrogen_SOC_deg_aTDC=float(hydrogen_SOC_deg_aTDC),
                    reference_gasoline_laminar_flame_speed_m_per_s=(
                        reference_gasoline_laminar_flame_speed_m_per_s
                    ),
                    reference_duration_degCA=reference_duration_degCA,
                    flame_speed_duration_exponent=flame_speed_duration_exponent,
                    min_duration_degCA=min_duration_degCA,
                    max_duration_degCA=max_duration_degCA,
                )
            except (ValueError, RuntimeError):
                continue
            dur_fs[i, j] = float(diag.duration_without_turbulence_degCA)
            dur_turb[i, j] = float(diag.limited_final_duration_degCA)
            valid[i, j] = True

    return WiebeDurationMap(
        X_O2_dry=np.asarray(table.X_O2_dry, dtype=float),
        X_H2O_wet=np.asarray(table.X_H2O_wet, dtype=float),
        flame_speed_m_per_s=np.asarray(table.speed, dtype=float),
        duration_fs_only_deg=dur_fs,
        duration_with_turbulence_deg=dur_turb,
        valid=valid,
        SOC_deg_aTDC=float(hydrogen_SOC_deg_aTDC),
        alpha=float(flame_speed_duration_exponent),
        reference_duration_deg=float(reference_duration_degCA),
        reference_SL_m_per_s=float(reference_gasoline_laminar_flame_speed_m_per_s),
        source_csv=table.source_csv,
    )


def duration_map_to_dataframe(m: WiebeDurationMap) -> pd.DataFrame:
    """Long-form CSV rows matching the flame-speed table layout."""
    rows: list[dict[str, Any]] = []
    for i, w in enumerate(m.X_H2O_wet):
        for j, o2 in enumerate(m.X_O2_dry):
            rows.append(
                {
                    "X_O2_dry": float(o2),
                    "X_H2O_wet": float(w),
                    "flame_speed_m_per_s": float(m.flame_speed_m_per_s[i, j]),
                    "burn_duration_fs_only_deg": float(m.duration_fs_only_deg[i, j]),
                    "burn_duration_deg": float(m.duration_with_turbulence_deg[i, j]),
                    "valid": bool(m.valid[i, j]),
                    "SOC_deg_aTDC": m.SOC_deg_aTDC,
                    "flame_speed_duration_exponent": m.alpha,
                }
            )
    return pd.DataFrame(rows)


def _masked(z: np.ndarray, valid: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.array(z, mask=~valid | ~np.isfinite(z))


def plot_wiebe_duration_maps(
    m: WiebeDurationMap,
    *,
    out_dir: str | Path,
    prefix: str = "h2_o2_ar_h2o_wiebe_burn_duration",
) -> dict[str, Path]:
    """Write duration contour + heatmap (same axes as S_L maps)."""
    apply_theme()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contour_path = out_dir / f"{prefix}_contour.png"
    heatmap_path = out_dir / f"{prefix}_heatmap.png"
    compare_path = out_dir / f"{prefix}_vs_flame_speed.png"
    overlay_path = out_dir / f"{prefix}_overlay_on_SL.png"

    O2, W = np.meshgrid(m.X_O2_dry, m.X_H2O_wet)
    dur = _masked(m.duration_with_turbulence_deg, m.valid)
    fail = ~m.valid

    # --- Duration contour (mirrors flame-speed contour style) ---
    fig, ax = plt.subplots(figsize=figure_size(width=8.0))
    if np.isfinite(m.duration_with_turbulence_deg[m.valid]).any():
        discrete_contourf(
            ax,
            O2,
            W,
            dur,
            cbar_label="Wiebe burn duration [degCA]",
            fig=fig,
            target_bands=10,
            extend="both",
        )
    if fail.any():
        ax.scatter(
            O2[fail],
            W[fail],
            marker="x",
            c="red",
            s=50,
            linewidths=1.4,
            label="no S_L / invalid",
            zorder=5,
        )
        ax.legend(loc="best", fontsize=8)
    ax.set_xlabel("Dry X_O2")
    ax.set_ylabel("Wet X_H2O")
    ax.set_title(
        f"H2 Wiebe burn duration (SOC={m.SOC_deg_aTDC:g} deg aTDC, alpha={m.alpha:g})"
    )
    stamp_figure(fig, "NL-CH-23", subtitle="duration map")
    fig.tight_layout()
    fig.savefig(contour_path, dpi=150)
    plt.close(fig)

    # --- Duration heatmap (discrete jet bands on imshow) ---
    fig, ax = plt.subplots(figsize=figure_size(width=8.5))
    from matplotlib.colors import BoundaryNorm

    levels = nice_contour_levels(np.ma.filled(dur, np.nan), target_bands=10)
    cmap = discrete_jet_cmap(max(len(levels) - 1, 2))
    cmap.set_bad(color="#d0d0d0")
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)
    im = ax.imshow(
        dur,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        norm=norm,
        extent=[m.X_O2_dry[0], m.X_O2_dry[-1], m.X_H2O_wet[0], m.X_H2O_wet[-1]],
    )
    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        ticks=levels,
        spacing="uniform",
        pad=0.12,
        extend="both",
        fraction=0.046,
    )
    cbar.set_label("Wiebe burn duration [degCA]")
    if fail.any():
        ax.scatter(O2[fail], W[fail], marker="x", c="red", s=45, linewidths=1.3)
    ax.set_xlabel("Dry X_O2")
    ax.set_ylabel("Wet X_H2O")
    ax.set_title("Wiebe burn-duration heatmap (grey / x = invalid)")
    stamp_figure(fig, "NL-CH-23", subtitle="duration heatmap")
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    # --- Side-by-side: S_L | Δθ_b (same axes) ---
    sl = _masked(m.flame_speed_m_per_s, m.valid)
    fig, axes = plt.subplots(1, 2, figsize=figure_size(width=11.0, ncols=2))
    discrete_contourf(
        axes[0], O2, W, sl, cbar_label="S_L [m/s]", fig=fig, target_bands=10, extend="both"
    )
    axes[0].set_xlabel("Dry X_O2")
    axes[0].set_ylabel("Wet X_H2O")
    axes[0].set_title("Laminar flame speed")
    discrete_contourf(
        axes[1],
        O2,
        W,
        dur,
        cbar_label="dtheta_b [degCA]",
        fig=fig,
        target_bands=10,
        extend="both",
    )
    axes[1].set_xlabel("Dry X_O2")
    axes[1].set_ylabel("Wet X_H2O")
    axes[1].set_title("Wiebe burn duration")
    for ax in axes:
        if fail.any():
            ax.scatter(O2[fail], W[fail], marker="x", c="red", s=35, linewidths=1.2)
    stamp_figure(fig, "NL-CH-23", subtitle="S_L vs Δθ_b")
    fig.tight_layout()
    fig.savefig(compare_path, dpi=150)
    plt.close(fig)

    # --- Overlay: S_L fill + Δθ_b contour lines ---
    fig, ax = plt.subplots(figsize=figure_size(width=8.5))
    discrete_contourf(
        ax, O2, W, sl, cbar_label="S_L [m/s]", fig=fig, target_bands=10, extend="both"
    )
    if np.isfinite(m.duration_with_turbulence_deg[m.valid]).any():
        dur_levels = nice_contour_levels(np.ma.filled(dur, np.nan), target_bands=8)
        cc = ax.contour(
            O2,
            W,
            dur,
            levels=dur_levels,
            colors="white",
            linewidths=1.1,
        )
        ax.clabel(cc, inline=True, fontsize=8, fmt="%.0f°")
        # Dark outline for readability on light regions
        ax.contour(O2, W, dur, levels=cc.levels, colors="k", linewidths=0.35, alpha=0.5)
    if fail.any():
        ax.scatter(O2[fail], W[fail], marker="x", c="red", s=45, linewidths=1.3)
    ax.set_xlabel("Dry X_O2")
    ax.set_ylabel("Wet X_H2O")
    ax.set_title("S_L map with Wiebe burn-duration contours [degCA]")
    stamp_figure(fig, "NL-CH-23", subtitle="S_L + Δθ_b overlay")
    fig.tight_layout()
    fig.savefig(overlay_path, dpi=150)
    plt.close(fig)

    return {
        "contour": contour_path,
        "heatmap": heatmap_path,
        "compare": compare_path,
        "overlay": overlay_path,
    }


def export_wiebe_duration_maps(
    *,
    flame_speed_csv: str | Path,
    out_dir: str | Path | None = None,
    hydrogen_SOC_deg_aTDC: float = REFERENCE_SOC_DEG_ATDC,
) -> dict[str, Path]:
    """Build maps from an existing flame-speed CSV and write PNG + CSV."""
    csv_path = Path(flame_speed_csv)
    out = Path(out_dir) if out_dir is not None else csv_path.parent
    table = load_flame_speed_table(csv_path)
    m = build_wiebe_duration_map(
        table,
        hydrogen_SOC_deg_aTDC=hydrogen_SOC_deg_aTDC,
    )
    paths = plot_wiebe_duration_maps(m, out_dir=out)
    df = duration_map_to_dataframe(m)
    long_csv = out / "h2_o2_ar_h2o_wiebe_burn_duration.csv"
    df.to_csv(long_csv, index=False)
    paths["csv"] = long_csv
    return paths
