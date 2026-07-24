"""Parameter-sweep setup + CSV viewing (parity with web ParameterSweepTab)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from noble_loop.desktop.charts import ChartSpec, SeriesSpec
from noble_loop.desktop.style import series_color


@dataclass(frozen=True)
class SweepAxisDef:
    id: str
    label: str
    unit: str
    column: str
    default_min: float
    default_max: float
    default_points: int
    step: float


SWEEP_AXIS_DEFS: tuple[SweepAxisDef, ...] = (
    SweepAxisDef("speed_rpm", "Engine speed", "rpm", "speed_rpm", 1000, 4000, 7, 100),
    SweepAxisDef("m_o2_g_cycle", "O₂ dose", "g/cycle", "m_o2_g_cycle", 0.39, 0.78, 4, 0.05),
    SweepAxisDef(
        "spark_timing_deg_aTDC", "Spark timing", "deg aTDC", "spark_timing_deg_aTDC", -20, 5, 6, 1
    ),
    SweepAxisDef("compression_ratio", "Compression ratio", "–", "compression_ratio", 8, 14, 7, 0.5),
    SweepAxisDef(
        "system_pressure_bar", "Loop fill pressure", "bar abs", "system_pressure_bar", 0.5, 2.0, 5, 0.05
    ),
    SweepAxisDef("valve", "Valve event angle", "deg CA", "sweep_deg", 100, 180, 5, 5),
)


@dataclass(frozen=True)
class SweepKpiDef:
    key: str
    label: str
    y_title: str
    scale: float = 1.0


# Match frontend/src/charts/plotCatalog.ts SWEEP_KPI_DEFS (primary set).
SWEEP_KPI_DEFS: tuple[SweepKpiDef, ...] = (
    SweepKpiDef("indicated_power_kW", "Indicated power", "Indicated power, Pᵢ [kW]"),
    SweepKpiDef("brake_power_est_kW", "Brake power", "Brake power, P_b [kW]"),
    SweepKpiDef("brake_torque_Nm", "MBT (brake torque)", "Brake torque, T_b [N·m]"),
    SweepKpiDef("electric_power_est_kW", "Electric power", "Electric power, P_e [kW]"),
    SweepKpiDef("IMEP_bar_mean", "IMEP", "IMEP [bar]"),
    SweepKpiDef("BMEP_bar_mean", "BMEP", "BMEP [bar]"),
    SweepKpiDef("PMEP_bar_mean", "PMEP", "PMEP [bar]"),
    SweepKpiDef(
        "volumetric_efficiency_mean",
        "Volumetric efficiency",
        "Volumetric efficiency, η_v [%]",
        scale=100.0,
    ),
    SweepKpiDef("combustion_duration_deg", "Burn duration Δθ_b", "Burn duration, Δθ_b [degCA]"),
    SweepKpiDef("tau_mean_ms", "Mean autoignition τ", "Mean end-gas autoignition delay, τ̄ [ms]"),
    SweepKpiDef("tau_min_ms", "Min autoignition τ", "Minimum end-gas autoignition delay, τ_min [ms]"),
    SweepKpiDef("I_max", "Livengood–Wu I_max", "Livengood–Wu integral peak, I_max [–]"),
    SweepKpiDef(
        "eta_indicated_thermal", "ηᵢ", "Indicated thermal efficiency, ηᵢ [%]", scale=100.0
    ),
    SweepKpiDef("eta_brake_thermal", "η_b", "Brake thermal efficiency, η_b [%]", scale=100.0),
    SweepKpiDef("P_peak_bar", "P_max", "Peak cylinder pressure, P_max [bar]"),
    SweepKpiDef("dP_dtheta_max_bar_per_deg", "max dP/dθ", "max |dP/dθ| [bar/deg]"),
    SweepKpiDef("ISFC_g_per_kWh", "ISFC", "ISFC [g/kWh]"),
    SweepKpiDef("BSFC_g_per_kWh", "BSFC", "BSFC [g/kWh]"),
    SweepKpiDef("system_total_mass_kg", "Total system mass", "Total system mass [kg]"),
)

DEFAULT_SWEEP_KPIS: tuple[str, ...] = (
    "indicated_power_kW",
    "brake_power_est_kW",
    "brake_torque_Nm",
    "IMEP_bar_mean",
    "eta_indicated_thermal",
    "P_peak_bar",
    "tau_mean_ms",
)


def axis_def(axis_id: str) -> SweepAxisDef:
    for d in SWEEP_AXIS_DEFS:
        if d.id == axis_id:
            return d
    return SWEEP_AXIS_DEFS[0]


def linspace_range(min_v: float, max_v: float, n: int) -> list[float]:
    n = max(1, int(n))
    if n == 1:
        return [float(min_v)]
    return [float(v) for v in np.linspace(float(min_v), float(max_v), n)]


def load_sweep_csv(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def infer_x_axis(df: pd.DataFrame) -> tuple[str, str]:
    if "x_axis" in df.columns and "x_value" in df.columns and df["x_value"].notna().any():
        name = str(df["x_axis"].dropna().iloc[0]) if df["x_axis"].notna().any() else "x_value"
        return "x_value", name.replace("_", " ")
    for d in SWEEP_AXIS_DEFS:
        if d.column in df.columns and df[d.column].nunique(dropna=True) > 1:
            return d.column, f"{d.label} [{d.unit}]"
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            return col, col
    return df.columns[0], str(df.columns[0])


def available_sweep_kpis(df: pd.DataFrame) -> list[SweepKpiDef]:
    return [d for d in SWEEP_KPI_DEFS if d.key in df.columns]


def build_sweep_charts(
    df: pd.DataFrame,
    selected_keys: list[str],
) -> list[ChartSpec]:
    xcol, xlabel = infer_x_axis(df)
    x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(dtype=float)
    series_col = None
    for cand in ("series_value", "series_axis"):
        if cand == "series_value" and cand in df.columns and df[cand].nunique(dropna=True) > 1:
            series_col = cand
            break
    by_key = {d.key: d for d in SWEEP_KPI_DEFS}
    charts: list[ChartSpec] = []
    for i, key in enumerate(selected_keys):
        d = by_key.get(key)
        if d is None or key not in df.columns:
            continue
        y_all = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=float) * float(d.scale)
        series: list[SeriesSpec] = []
        if series_col is not None:
            series_vals = df[series_col]
            for j, sv in enumerate(sorted(series_vals.dropna().unique(), key=lambda v: float(v))):
                mask = (series_vals == sv).to_numpy() & np.isfinite(x) & np.isfinite(y_all)
                if not np.any(mask):
                    continue
                order = np.argsort(x[mask], kind="mergesort")
                series.append(
                    SeriesSpec(
                        label=f"{sv:g}",
                        x=x[mask][order],
                        y=y_all[mask][order],
                        color=series_color(j),
                    )
                )
        else:
            mask = np.isfinite(x) & np.isfinite(y_all)
            if not np.any(mask):
                continue
            order = np.argsort(x[mask], kind="mergesort")
            series.append(
                SeriesSpec(
                    label=d.label,
                    x=x[mask][order],
                    y=y_all[mask][order],
                    color=series_color(i),
                )
            )
        if series:
            charts.append(
                ChartSpec(
                    chart_id=f"NL-SWEEP-{key}",
                    title=d.label,
                    kind="lines",
                    xlabel=xlabel,
                    ylabel=d.y_title,
                    series=series,
                )
            )
    return charts


def sweep_summary(df: pd.DataFrame) -> str:
    n = len(df)
    if n == 0:
        return "No points"
    conv = 0
    if "converged" in df.columns:
        c = df["converged"]
        conv = int(((c == True) | (c == 1) | (c.astype(str).str.lower() == "true")).sum())  # noqa: E712
    return f"{n} points · {conv} converged · {n - conv} not converged"
