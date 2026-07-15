"""Operating-point mutations and parameter-sweep helpers for the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noble_loop.config import SimulatorConfig
from noble_loop.diagnostics import engine_performance
from noble_loop.engine import Engine, SimulationResult


ProgressFn = Callable[[str], None] | None


def baseline_h2_mdot(cfg: SimulatorConfig) -> float:
    """Continuous H₂ injection rate [kg/s] from config (first H₂ injector)."""
    for inj in cfg.injections:
        if not inj.enabled:
            continue
        if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower():
            return float(inj.mdot_kg_s)
    return 0.0


def apply_operating_point(
    cfg: SimulatorConfig,
    *,
    speed_rpm: float,
    mdot_h2_kg_s: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
) -> SimulatorConfig:
    """Deep-copy config with speed / H₂ fueling / optional numerics overrides."""
    out = cfg.model_copy(deep=True)
    out.engine = out.engine.model_copy(update={"speed_rpm": float(speed_rpm)})
    if mdot_h2_kg_s is not None:
        mdot = float(max(mdot_h2_kg_s, 0.0))
        new_injs = []
        for inj in out.injections:
            if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower():
                new_injs.append(inj.model_copy(update={"mdot_kg_s": mdot}))
            else:
                new_injs.append(inj)
        out.injections = new_injs
    num_upd: dict[str, Any] = {}
    if max_cycles is not None:
        num_upd["max_cycles"] = int(max_cycles)
    if ca_step_deg is not None:
        num_upd["ca_step_deg"] = float(ca_step_deg)
    if num_upd:
        out.numerics = out.numerics.model_copy(update=num_upd)
    return out


def _kpi_row(
    result: SimulationResult,
    *,
    speed_rpm: float,
    mdot_h2_kg_s: float,
    load_frac: float,
) -> dict[str, Any]:
    perf = engine_performance(result)
    return {
        "speed_rpm": float(speed_rpm),
        "mdot_h2_kg_s": float(mdot_h2_kg_s),
        "load_frac": float(load_frac),
        "converged": bool(result.converged),
        "cycles_run": int(result.cycles_run),
        "indicated_power_kW": float(perf.get("indicated_power_kW") or 0.0),
        "brake_power_est_kW": float(perf.get("brake_power_est_kW") or 0.0),
        "electric_power_est_kW": float(perf.get("electric_power_est_kW") or 0.0),
        "IMEP_bar_mean": float(perf.get("IMEP_bar_mean") or 0.0),
        "eta_indicated_thermal": float(perf.get("eta_indicated_thermal") or 0.0),
        "ISFC_g_per_kWh": float(perf.get("ISFC_g_per_kWh") or float("nan")),
        "volumetric_efficiency_mean": float(
            perf.get("volumetric_efficiency_mean") or float("nan")
        ),
        "fuel_mass_kg_cycle": float(perf.get("fuel_mass_kg_cycle") or 0.0),
        "P_peak_bar": float(np.mean(perf.get("P_peak_Pa_per_cyl") or [0.0]) / 1e5),
    }


def run_operating_point(
    cfg: SimulatorConfig,
    *,
    mode: str,
    speed_rpm: float,
    mdot_h2_kg_s: float,
    load_frac: float = 1.0,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    progress: ProgressFn = None,
) -> tuple[dict[str, Any], SimulationResult]:
    """Run one (N, fuel) point and return KPI row + SimulationResult."""
    point_cfg = apply_operating_point(
        cfg,
        speed_rpm=speed_rpm,
        mdot_h2_kg_s=mdot_h2_kg_s,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
    )
    eng = Engine(point_cfg, mode=mode)
    result = eng.run(progress=progress)
    row = _kpi_row(
        result,
        speed_rpm=speed_rpm,
        mdot_h2_kg_s=mdot_h2_kg_s,
        load_frac=load_frac,
    )
    return row, result


@dataclass
class SweepSpec:
    speeds_rpm: Sequence[float]
    load_fracs: Sequence[float]
    mdot_h2_full_kg_s: float
    mode: str = "fired"
    max_cycles: int = 8
    ca_step_deg: float = 2.0


def run_sweep(
    cfg: SimulatorConfig,
    spec: SweepSpec,
    *,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Cartesian speed × load sweep → DataFrame of KPIs."""
    rows: list[dict[str, Any]] = []
    pts = [(n, lf) for n in spec.speeds_rpm for lf in spec.load_fracs]
    total = len(pts)
    for i, (rpm, lf) in enumerate(pts, start=1):
        mdot = float(spec.mdot_h2_full_kg_s) * float(lf)
        if progress:
            progress(
                f"Sweep {i}/{total}: {rpm:.0f} rpm | load {100*lf:.0f}% | "
                f"mdot_H2={mdot:.4e} kg/s"
            )
        row, _ = run_operating_point(
            cfg,
            mode=spec.mode,
            speed_rpm=float(rpm),
            mdot_h2_kg_s=mdot,
            load_frac=float(lf),
            max_cycles=spec.max_cycles,
            ca_step_deg=spec.ca_step_deg,
            progress=progress,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_full_load_curve(
    cfg: SimulatorConfig,
    *,
    speeds_rpm: Sequence[float],
    mdot_h2_kg_s: float,
    mode: str = "fired",
    max_cycles: int = 8,
    ca_step_deg: float = 2.0,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed fueling (full load) vs speed."""
    return run_sweep(
        cfg,
        SweepSpec(
            speeds_rpm=speeds_rpm,
            load_fracs=[1.0],
            mdot_h2_full_kg_s=mdot_h2_kg_s,
            mode=mode,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
        ),
        progress=progress,
    )


def parse_float_list(text: str) -> list[float]:
    """Parse comma/space-separated floats (e.g. '1000, 1500, 2000')."""
    raw = text.replace(";", ",").replace("|", ",")
    parts = [p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()]
    if len(parts) == 1 and " " in parts[0]:
        parts = [p for p in parts[0].split() if p]
    return [float(p) for p in parts]


def linspace_or_list(
    mode: str,
    *,
    list_text: str,
    n_min: float,
    n_max: float,
    n_points: int,
) -> list[float]:
    if mode == "list":
        vals = parse_float_list(list_text)
        if not vals:
            raise ValueError("Speed list is empty")
        return vals
    if n_points < 2:
        return [float(n_min)]
    return list(np.linspace(float(n_min), float(n_max), int(n_points)))


def plot_full_load_curves(df: pd.DataFrame) -> plt.Figure:
    """Power / IMEP / η / ISFC vs speed at full load."""
    d = df.sort_values("speed_rpm")
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), constrained_layout=True)
    x = d["speed_rpm"]

    axes[0, 0].plot(x, d["indicated_power_kW"], "o-", color="#1d4ed8", label="Indicated")
    axes[0, 0].plot(x, d["brake_power_est_kW"], "s--", color="#64748b", label="Brake (est.)")
    axes[0, 0].plot(x, d["electric_power_est_kW"], "^:", color="#0f766e", label="Electric (est.)")
    axes[0, 0].set_ylabel("Power [kW]")
    axes[0, 0].set_title("Full-load power–speed")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(x, d["IMEP_bar_mean"], "o-", color="#b45309")
    axes[0, 1].set_ylabel("IMEP [bar]")
    axes[0, 1].set_title("Mean IMEP")

    axes[1, 0].plot(x, 100.0 * d["eta_indicated_thermal"], "o-", color="#7c3aed")
    axes[1, 0].set_ylabel("η_i [%]")
    axes[1, 0].set_xlabel("Speed [rpm]")
    axes[1, 0].set_title("Indicated thermal efficiency")

    axes[1, 1].plot(x, d["ISFC_g_per_kWh"], "o-", color="#be123c")
    axes[1, 1].set_ylabel("ISFC [g/kWh]")
    axes[1, 1].set_xlabel("Speed [rpm]")
    axes[1, 1].set_title("ISFC")

    for ax in axes.ravel():
        ax.grid(True, alpha=0.35)
    return fig


def plot_load_map(df: pd.DataFrame, quantity: str = "indicated_power_kW") -> plt.Figure:
    """Contour / heatmap of a KPI over speed × load."""
    labels = {
        "indicated_power_kW": ("Indicated power [kW]", "Indicated power map"),
        "IMEP_bar_mean": ("IMEP [bar]", "IMEP map"),
        "eta_indicated_thermal": ("η_i [-]", "Efficiency map"),
        "ISFC_g_per_kWh": ("ISFC [g/kWh]", "ISFC map"),
    }
    ylab, title = labels.get(quantity, (quantity, quantity))
    pivot = df.pivot_table(
        index="load_frac", columns="speed_rpm", values=quantity, aggfunc="mean"
    )
    pivot = pivot.sort_index(ascending=True)
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    Z = pivot.to_numpy(dtype=float)
    if quantity == "eta_indicated_thermal":
        Z = 100.0 * Z
        ylab = "η_i [%]"
    X = np.asarray(pivot.columns, dtype=float)
    Y = 100.0 * np.asarray(pivot.index, dtype=float)
    if X.size >= 2 and Y.size >= 2:
        pc = ax.contourf(X, Y, Z, levels=12, cmap="viridis")
        fig.colorbar(pc, ax=ax, label=ylab)
    else:
        im = ax.imshow(
            Z,
            origin="lower",
            aspect="auto",
            extent=[X.min(), X.max(), Y.min(), Y.max()],
            cmap="viridis",
        )
        fig.colorbar(im, ax=ax, label=ylab)
    ax.scatter(df["speed_rpm"], 100.0 * df["load_frac"], c="w", s=18, alpha=0.7, zorder=3)
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel("Load [% of full-fuel ṁ_H₂]")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    return fig


def save_sweep_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
