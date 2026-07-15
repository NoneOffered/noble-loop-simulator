"""Operating-point mutations and parameter-sweep helpers for the Streamlit UI.

Load is defined by the **O₂/Ar mass ratio**

    r = ṁ_O₂ / ṁ_Ar,ref

where ṁ_Ar,ref is the argon mass throughput of one engine cycle of
displacement volume filled at intake P,T with pure Ar:

    ṁ_Ar,ref = ρ_Ar(P_in, T_in) · V_d,total · (rpm / 120)

Stoichiometric H₂ then follows from O₂ (mass):

    ṁ_H₂ = ṁ_O₂ / 8
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noble_loop.config import SimulatorConfig
from noble_loop.diagnostics import engine_performance
from noble_loop.engine import Engine, SimulationResult


ProgressFn = Callable[[str], None] | None

# H2 + 1/2 O2 → H2O : m_O2 / m_H2 = 32/4 = 8
STOICH_O2_PER_H2_MASS = 8.0
_R_UNIV = 8314.462618  # J/(kmol·K)
_MW = {"AR": 39.948, "O2": 31.9988, "H2": 2.01588}


def total_displacement_m3(cfg: SimulatorConfig) -> float:
    g = cfg.geometry
    v_one = 0.25 * pi * float(g.bore_m) ** 2 * float(g.stroke_m)
    return v_one * int(cfg.engine.n_cylinders)


def argon_reference_mdot(
    cfg: SimulatorConfig, *, speed_rpm: float | None = None
) -> float:
    """Reference Ar mass throughput [kg/s] at intake P,T over V_d · cycle rate."""
    rpm = float(cfg.engine.speed_rpm if speed_rpm is None else speed_rpm)
    P = float(cfg.thermo.intake_pressure_Pa)
    T = float(cfg.thermo.intake_temperature_K)
    R_ar = _R_UNIV / _MW["AR"]
    rho_ar = P / (R_ar * T)
    return float(rho_ar * total_displacement_m3(cfg) * (rpm / 120.0))


def baseline_h2_mdot(cfg: SimulatorConfig) -> float:
    """Continuous H₂ injection rate [kg/s] from config (first H₂ injector)."""
    for inj in cfg.injections:
        if not inj.enabled:
            continue
        if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower():
            return float(inj.mdot_kg_s)
    return 0.0


def baseline_o2_ar_mass_ratio(cfg: SimulatorConfig) -> float:
    """O₂/Ar mass ratio implied by YAML H₂ ṁ (with stoich O₂) at config speed."""
    mdot_ar = argon_reference_mdot(cfg)
    if mdot_ar <= 0.0:
        return 0.0
    mdot_o2 = STOICH_O2_PER_H2_MASS * baseline_h2_mdot(cfg)
    return float(mdot_o2 / mdot_ar)


def mdots_from_o2_ar_ratio(
    cfg: SimulatorConfig,
    o2_ar_mass_ratio: float,
    *,
    speed_rpm: float | None = None,
) -> tuple[float, float, float]:
    """Return (ṁ_H₂, ṁ_O₂, ṁ_Ar,ref) [kg/s] for a target O₂/Ar mass ratio."""
    r = float(max(o2_ar_mass_ratio, 0.0))
    mdot_ar = argon_reference_mdot(cfg, speed_rpm=speed_rpm)
    mdot_o2 = r * mdot_ar
    mdot_h2 = mdot_o2 / STOICH_O2_PER_H2_MASS
    return mdot_h2, mdot_o2, mdot_ar


def composition_from_o2_ar_ratio(o2_ar_mass_ratio: float) -> dict[str, float]:
    """Mole fractions for stoich H₂/O₂/Ar with mass ratio m_O2/m_Ar = r."""
    r = float(max(o2_ar_mass_ratio, 0.0))
    # Mass basis: Ar = 1, O2 = r, H2 = r/8
    masses = {
        "AR": 1.0,
        "O2": r,
        "H2": r / STOICH_O2_PER_H2_MASS,
    }
    moles = {sp: masses[sp] / _MW[sp] for sp in masses}
    ntot = sum(moles.values())
    if ntot <= 0.0:
        return {"AR": 1.0}
    return {sp: moles[sp] / ntot for sp in moles}


def apply_operating_point(
    cfg: SimulatorConfig,
    *,
    speed_rpm: float,
    o2_ar_mass_ratio: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    sync_initial_composition: bool = True,
) -> SimulatorConfig:
    """Deep-copy config with speed / O₂–Ar load / optional numerics overrides."""
    out = cfg.model_copy(deep=True)
    out.engine = out.engine.model_copy(update={"speed_rpm": float(speed_rpm)})

    if o2_ar_mass_ratio is not None:
        mdot_h2, mdot_o2, _mdot_ar = mdots_from_o2_ar_ratio(
            out, o2_ar_mass_ratio, speed_rpm=float(speed_rpm)
        )
        new_injs = []
        for inj in out.injections:
            if inj.composition.get("H2", 0.0) >= 0.5 or "h2" in inj.id.lower():
                new_injs.append(inj.model_copy(update={"mdot_kg_s": mdot_h2}))
            elif inj.composition.get("O2", 0.0) >= 0.5 or "o2" in inj.id.lower():
                new_injs.append(inj.model_copy(update={"mdot_kg_s": mdot_o2}))
            else:
                new_injs.append(inj)
        out.injections = new_injs
        if sync_initial_composition:
            x = composition_from_o2_ar_ratio(o2_ar_mass_ratio)
            out.thermo = out.thermo.model_copy(
                update={
                    "intake_composition": dict(x),
                    "exhaust_composition": dict(x),
                }
            )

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
    o2_ar_mass_ratio: float,
    load_frac: float,
    mdot_h2_kg_s: float,
    mdot_o2_kg_s: float,
) -> dict[str, Any]:
    perf = engine_performance(result)
    return {
        "speed_rpm": float(speed_rpm),
        "o2_ar_mass_ratio": float(o2_ar_mass_ratio),
        "load_frac": float(load_frac),
        "mdot_h2_kg_s": float(mdot_h2_kg_s),
        "mdot_o2_kg_s": float(mdot_o2_kg_s),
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
    o2_ar_mass_ratio: float,
    load_frac: float = 1.0,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    progress: ProgressFn = None,
) -> tuple[dict[str, Any], SimulationResult]:
    """Run one (N, O₂/Ar) point and return KPI row + SimulationResult."""
    mdot_h2, mdot_o2, _ = mdots_from_o2_ar_ratio(
        cfg, o2_ar_mass_ratio, speed_rpm=speed_rpm
    )
    point_cfg = apply_operating_point(
        cfg,
        speed_rpm=speed_rpm,
        o2_ar_mass_ratio=o2_ar_mass_ratio,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
    )
    eng = Engine(point_cfg, mode=mode)
    result = eng.run(progress=progress)
    row = _kpi_row(
        result,
        speed_rpm=speed_rpm,
        o2_ar_mass_ratio=o2_ar_mass_ratio,
        load_frac=load_frac,
        mdot_h2_kg_s=mdot_h2,
        mdot_o2_kg_s=mdot_o2,
    )
    return row, result


@dataclass
class SweepSpec:
    speeds_rpm: Sequence[float]
    load_fracs: Sequence[float]
    o2_ar_full: float
    mode: str = "fired"
    max_cycles: int = 8
    ca_step_deg: float = 2.0


def run_sweep(
    cfg: SimulatorConfig,
    spec: SweepSpec,
    *,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Cartesian speed × load sweep → DataFrame of KPIs.

    ``load_frac`` scales the full-load O₂/Ar mass ratio.
    """
    rows: list[dict[str, Any]] = []
    pts = [(n, lf) for n in spec.speeds_rpm for lf in spec.load_fracs]
    total = len(pts)
    for i, (rpm, lf) in enumerate(pts, start=1):
        r = float(spec.o2_ar_full) * float(lf)
        mdot_h2, mdot_o2, mdot_ar = mdots_from_o2_ar_ratio(cfg, r, speed_rpm=float(rpm))
        if progress:
            progress(
                f"Sweep {i}/{total}: {rpm:.0f} rpm | load {100 * lf:.0f}% | "
                f"O2/Ar={r:.4e} | mdot_O2={mdot_o2:.4e} | mdot_H2={mdot_h2:.4e} "
                f"| mdot_Ar,ref={mdot_ar:.4e}"
            )
        row, _ = run_operating_point(
            cfg,
            mode=spec.mode,
            speed_rpm=float(rpm),
            o2_ar_mass_ratio=r,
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
    o2_ar_mass_ratio: float,
    mode: str = "fired",
    max_cycles: int = 8,
    ca_step_deg: float = 2.0,
    progress: ProgressFn = None,
) -> pd.DataFrame:
    """Fixed O₂/Ar mass ratio (full load) vs speed."""
    return run_sweep(
        cfg,
        SweepSpec(
            speeds_rpm=speeds_rpm,
            load_fracs=[1.0],
            o2_ar_full=o2_ar_mass_ratio,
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
    """Contour / heatmap of a KPI over speed × load (O₂/Ar fraction)."""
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
    ax.set_ylabel("Load [% of full O₂/Ar mass ratio]")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    return fig


def save_sweep_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
