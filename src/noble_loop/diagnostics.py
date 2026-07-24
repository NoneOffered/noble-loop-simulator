"""Diagnostic plots and machine-readable exports for simulation results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from noble_loop.plotting import (
    apply_theme,
    barplot,
    barplot_hue,
    color_palette,
    facet_lineplot,
    figure_size,
    lineplot,
    save_figure,
    stamp_figure,
    last_system_total_mass_kg,
    system_total_mass_from_convergence_df,
)

apply_theme()

from noble_loop.config import SimulatorConfig, load_config
from noble_loop.crankshaft import Crankshaft
from noble_loop.engine import Engine, SimulationResult
from noble_loop.valve import CylinderValves, Valve


def _mark_tdc_bdc(ax: Any, period_deg: float = 720.0) -> None:
    """Vertical TDC/BDC markers on a crank-angle axis (cylinder-1 geometry)."""
    for ang, lab in (
        (0.0, "TDC"),
        (180.0, "BDC"),
        (360.0, "TDC"),
        (540.0, "BDC"),
    ):
        if ang > period_deg + 1e-9:
            continue
        ax.axvline(ang, color="0.45", linestyle="--", linewidth=0.9, alpha=0.75, zorder=0)
        ax.text(
            ang,
            1.02,
            lab,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color="0.35",
            clip_on=False,
        )


def plot_engine_layout(
    cfg: SimulatorConfig,
    output_path: str | Path = "results/engine_layout.png",
    *,
    dpi: int = 150,
) -> Path:
    """Schematic of the modelled NA I4 gas-exchange layout."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    order = list(cfg.engine.firing_order)
    phases = cfg.engine.firing_phases_deg
    pipes = cfg.pipes
    bore_mm = cfg.geometry.bore_m * 1e3
    stroke_mm = cfg.geometry.stroke_m * 1e3

    fig, ax = plt.subplots(figsize=figure_size(width=12.0), constrained_layout=True)
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 14)
    ax.set_aspect("equal")
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, *, fc: str, ec: str = "#333333") -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.15",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.2,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color="#111111")

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#444444") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.4,
                color=color,
            )
        )

    # Closed loop: IM <- recycle <- condenser <- EM (no ambient ports)
    box(5.0, 10.8, 4.2, 1.6, f"Intake manifold\n0-D CV  {pipes.intake_manifold_volume_m3*1e3:.1f} L\n+ stoich H2/O2", fc="#bcd4f0")
    box(17.0, 10.8, 4.4, 1.6, f"Exhaust manifold\n0-D CV  {pipes.exhaust_manifold_volume_m3*1e3:.1f} L", fc="#f0c4bc")
    cd = cfg.condenser
    if cd is not None and getattr(cd, "enabled", False):
        box(
            22.0,
            10.8,
            3.6,
            1.6,
            f"Condenser\nTw={cd.Tw_K:.0f} K\nH2O out",
            fc="#cfe8f3",
        )
        arrow(21.4, 11.6, 22.0, 11.6, "#d62728")
        ax.text(21.7, 11.95, "orifice", ha="center", fontsize=6.5, color="#d62728")
        # Recycle to intake
        arrow(22.0, 11.0, 9.2, 11.0, "#0ea5e9")
        ax.text(15.5, 11.55, "recycle orifice", ha="center", fontsize=7, color="#0284c7")
    else:
        ax.text(22.0, 11.6, "(no condenser)", fontsize=8, color="#991b1b")

    # Cylinders along bank: physical order 1-2-3-4 left to right
    cyl_ids = sorted(phases.keys())
    n = len(cyl_ids)
    x0, spacing, cw, ch = 4.2, 3.5, 2.6, 2.4
    y_cyl = 5.4
    for i, cid in enumerate(cyl_ids):
        x = x0 + i * spacing
        phase = phases[cid]
        box(
            x,
            y_cyl,
            cw,
            ch,
            f"Cylinder {cid}\nφ={phase:.0f}°\nB×S {bore_mm:.0f}×{stroke_mm:.0f} mm\nCR {cfg.geometry.compression_ratio:.1f}",
            fc="#e8e8e8",
        )
        # Intake runner down from IM
        im_x = 5.0 + 4.2 * (i + 0.5) / n
        arrow(im_x, 10.8, x + cw / 2, y_cyl + ch, "#1f77b4")
        ax.text(
            (im_x + x + cw / 2) / 2,
            y_cyl + ch + 0.55 + 0.35 * (i % 2),
            f"int runner {cid}\nL={pipes.runner_length_m:.2f} m",
            ha="center",
            fontsize=6.5,
            color="#1f77b4",
        )
        # Exhaust runner up/right to EM
        em_x = 17.0 + 4.4 * (i + 0.5) / n
        arrow(x + cw / 2, y_cyl, em_x, 10.8, "#d62728")
        ax.text(
            (x + cw / 2 + em_x) / 2 + 0.2,
            9.2 - 0.35 * (i % 2),
            f"exh runner {cid}",
            ha="center",
            fontsize=6.5,
            color="#d62728",
        )
        # Valve labels
        ax.text(x + 0.15, y_cyl + ch - 0.35, "IV", fontsize=7, color="#1f77b4", fontweight="bold")
        ax.text(x + cw - 0.55, y_cyl + 0.2, "EV", fontsize=7, color="#d62728", fontweight="bold")

    # Closed-cycle callout
    box(
        0.4,
        2.2,
        3.8,
        2.8,
        "Per cylinder\nIVC→EVO:\nclosed-cycle\n(Wiebe / motored)\napplied at EVO",
        fc="#dff0d8",
    )
    arrow(4.2, 3.6, x0 + 0.1, y_cyl, "#2ca02c")

    # Firing-order strip
    ax.add_patch(Rectangle((4.2, 0.6), 12.0, 1.2, facecolor="#f5f5f5", edgecolor="#555555", lw=1.0))
    ax.text(
        10.2,
        1.2,
        "Firing order  "
        + " → ".join(str(c) for c in order)
        + "   |   phases  "
        + ", ".join(f"{c}@{phases[c]:.0f}°" for c in order),
        ha="center",
        va="center",
        fontsize=9,
    )

    fig.suptitle(
        f"Engine layout — {cfg.meta.name}  ·  NA I4 gas-exchange model",
        fontsize=13,
    )
    ax.text(
        13.0,
        13.5,
        "0-D volumes · lumped runners · condenser H2O knockout · shared manifolds",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    stamp_figure(fig, "NL-CH-01")
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_four_cylinder_event_diagram(
    cfg: SimulatorConfig,
    output_path: str | Path,
    *,
    dpi: int = 150,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    crank = Crankshaft.from_config(cfg.engine)
    crank.validate_firing_order()
    period = cfg.engine.cycle_degrees
    valves = CylinderValves(
        intake=Valve.from_config("intake", cfg.valves.intake, period_deg=period),
        exhaust=Valve.from_config("exhaust", cfg.valves.exhaust, period_deg=period),
    )
    theta_g = np.linspace(0.0, period, 2881)
    fig, axes = plt.subplots(4, 1, figsize=figure_size(width=11.0, nrows=4, ncols=1), sharex=True, constrained_layout=True)
    colors = {"intake": "#1f77b4", "exhaust": "#d62728", "fire": "#2ca02c"}

    for ax, cyl in zip(axes, sorted(crank.firing_phases_deg.keys())):
        local = crank.local_angle(cyl, theta_g)
        intake_open = np.array([valves.intake.is_open(float(th)) for th in local], dtype=float)
        exhaust_open = np.array([valves.exhaust.is_open(float(th)) for th in local], dtype=float)
        ax.fill_between(theta_g, 0.0, exhaust_open, step="mid", alpha=0.45, color=colors["exhaust"], label="Exhaust open")
        ax.fill_between(theta_g, 0.0, intake_open, step="mid", alpha=0.45, color=colors["intake"], label="Intake open")
        fire_g = crank.firing_phases_deg[cyl]
        ax.axvline(fire_g, color=colors["fire"], linestyle="--", linewidth=1.5, label="Firing TDC")
        for label, local_evt, color in (
            ("IVO", valves.intake.open_deg, colors["intake"]),
            ("IVC", valves.intake.close_deg, colors["intake"]),
            ("EVO", valves.exhaust.open_deg, colors["exhaust"]),
            ("EVC", valves.exhaust.close_deg, colors["exhaust"]),
        ):
            g = (local_evt + crank.firing_phases_deg[cyl]) % period
            ax.plot(g, 1.05, "v", color=color, markersize=6)
            ax.text(g, 1.12, label, ha="center", va="bottom", fontsize=7, color=color)
        ax.set_ylim(-0.05, 1.35)
        ax.set_ylabel(f"Cyl {cyl}")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["closed", "open"])
        ax.grid(True, axis="x", alpha=0.3)
        if cyl == min(crank.firing_phases_deg.keys()):
            ax.legend(loc="upper right", fontsize=8, ncol=3)

    axes[-1].set_xlabel("Global crank angle [deg] (cyl 1 firing TDC = 0)")
    axes[-1].set_xlim(0.0, period)
    fig.suptitle(
        f"Four-cylinder valve/firing events — order "
        f"{'-'.join(str(c) for c in crank.firing_order)}",
        fontsize=12,
    )
    stamp_figure(fig, "NL-CH-02")
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def resolve_run_wiebe_params(
    *,
    cfg: Any | None = None,
    summary: dict[str, Any] | None = None,
    perf: dict[str, Any] | None = None,
    result: SimulationResult | None = None,
) -> dict[str, Any]:
    """Wiebe parameters that match the last fired cycle when available.

    Prefers last-cycle mean ``soc_deg`` / ``burn_duration_deg`` from
    ``convergence_history`` (what the closed-cycle model actually integrated).
    Falls back to YAML combustion_placeholder when history is missing.
    """
    if result is not None:
        cfg = cfg or result.cfg
        summary = summary if summary is not None else dict(result.summary or {})
    summary = summary or {}
    perf = perf or {}
    hist = list(
        (result.convergence_history if result is not None else None)
        or summary.get("convergence_history")
        or []
    )
    cp = getattr(cfg, "combustion_placeholder", None) if cfg is not None else None

    if cp is not None:
        soc = float(cp.resolved_soc_deg_aTDC())
        duration = float(cp.duration_deg)
        wiebe_a = float(cp.wiebe_a)
        wiebe_m = float(cp.wiebe_m)
        eta_c = float(cp.combustion_efficiency)
        LHV = float(cp.LHV_J_per_kg)
        model = str(getattr(cp, "combustion_duration_model", "hydrogen_scaled_wiebe"))
        ref_duration = float(cp.duration_deg)
    else:
        soc = -10.0
        duration = 40.0
        wiebe_a = 5.0
        wiebe_m = 2.0
        eta_c = 0.98
        LHV = 50.0e6
        model = "hydrogen_scaled_wiebe"
        ref_duration = 40.0

    source = "config"
    last_cycle: int | None = None
    if hist:
        last = hist[-1]
        last_cycle = int(last.get("cycle") or len(hist))
        dur_v = last.get("burn_duration_deg")
        if dur_v is not None and np.isfinite(float(dur_v)):
            duration = float(dur_v)
            source = "last_cycle_mean"
        soc_v = last.get("soc_deg")
        if soc_v is not None and np.isfinite(float(soc_v)):
            soc = float(soc_v)
            source = "last_cycle_mean"

    # HRR scale: fuel burned per combustion event on the last cycle when known
    n_cyl = int(getattr(getattr(cfg, "engine", None), "n_cylinders", 4) or 4)
    n_events = n_cyl
    if hist:
        n_ev = hist[-1].get("combustion_events")
        if n_ev is not None and int(n_ev) > 0:
            n_events = int(n_ev)
    m_fuel_cycle = perf.get("fuel_mass_burned_kg_cycle")
    if m_fuel_cycle is None:
        m_fuel_cycle = perf.get("fuel_mass_kg_cycle")
    if m_fuel_cycle is None and hist:
        m_fuel_cycle = hist[-1].get("fuel_consumed_kg")
    if m_fuel_cycle is not None and np.isfinite(float(m_fuel_cycle)) and n_events > 0:
        m_fuel = float(m_fuel_cycle) / float(n_events)
        fuel_source = "last_cycle_burned_per_event"
    else:
        trapped = summary.get("trapped_mass_kg") or [5e-4]
        m_trap = float(np.mean(trapped))
        phi = float(getattr(cp, "equivalence_ratio", 1.0)) if cp is not None else 1.0
        afr = float(getattr(cp, "stoichiometric_AFR", 34.3)) if cp is not None else 34.3
        m_fuel = m_trap * phi / (phi + afr)
        fuel_source = "trapped_mass_estimate"

    return {
        "wiebe_a": wiebe_a,
        "wiebe_m": wiebe_m,
        "soc_deg": soc,
        "duration_deg": duration,
        "combustion_efficiency": eta_c,
        "LHV_J_per_kg": LHV,
        "fuel_mass_kg": m_fuel,
        "combustion_duration_model": model,
        "gasoline_reference_duration_deg": ref_duration,
        "param_source": source,
        "fuel_source": fuel_source,
        "last_cycle": last_cycle,
    }


def plot_wiebe_mfb(
    wiebe_a: float = 5.0,
    wiebe_m: float = 2.0,
    soc_deg: float = -10.0,
    duration_deg: float = 40.0,
    output_path: str | Path = "results/wiebe_mfb.png",
    *,
    combustion_efficiency: float = 0.98,
    fuel_mass_kg: float = 3.0e-5,
    LHV_J_per_kg: float = 50.0e6,
    title_note: str = "",
    param_source: str = "",
    combustion_duration_model: str = "",
) -> Path:
    """Plot prescribed Wiebe ``x_b``, burn rate, and bookkeeping HRR ``dQ/dθ``.

    The closed-cycle solver is two-zone by default; this figure shows the
    prescribed MFB law that drives zone mass transfer (not a one-zone thermo
    assumption).
    """
    from noble_loop.combustion.wiebe import WiebeLaw

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    law = WiebeLaw(
        soc_deg=soc_deg,
        duration_deg=duration_deg,
        a=wiebe_a,
        m=wiebe_m,
        combustion_efficiency=combustion_efficiency,
    )
    th = np.linspace(soc_deg - 5.0, soc_deg + duration_deg + 5.0, 801)
    xb = np.asarray(law.mass_fraction_burned(th), dtype=float)
    rate = np.asarray(law.burn_rate_per_deg(th), dtype=float)
    hrr = combustion_efficiency * fuel_mass_kg * LHV_J_per_kg * rate  # J/deg

    fig, axes = plt.subplots(3, 1, figsize=figure_size(width=8.0, nrows=3, ncols=1), sharex=True, constrained_layout=True)
    axes[0].plot(th, xb, "b-")
    axes[0].axvline(soc_deg, color="k", ls="--", lw=0.8, label="SOC")
    axes[0].axvline(law.eoc_deg(), color="k", ls=":", lw=0.8, label="EOC")
    axes[0].set_ylabel(r"$x_b$")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Prescribed Wiebe MFB (drives two-zone mass transfer)")

    axes[1].plot(th, rate, "g-")
    axes[1].set_ylabel(r"$dx_b/d\theta$ [1/deg]")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(th, hrr, "r-")
    axes[2].set_xlabel(r"Crank angle relative to firing TDC [deg]")
    axes[2].set_ylabel(r"$dQ/d\theta$ [J/deg]")
    axes[2].grid(True, alpha=0.3)

    # Non-instantaneous checks
    Q_tot = combustion_efficiency * fuel_mass_kg * LHV_J_per_kg * float(law.xb_at_eoc())
    dth = float(th[1] - th[0])
    Q_per_bin = hrr * dth
    max_bin_frac = float(np.max(Q_per_bin) / max(Q_tot, 1e-30))
    # 10–90 % burn duration
    xb_end = float(law.xb_at_eoc())
    th_10 = float(th[np.searchsorted(xb, 0.1 * xb_end)])
    th_90 = float(th[np.searchsorted(xb, 0.9 * xb_end)])
    burn_10_90 = th_90 - th_10
    instant = bool(max_bin_frac > 0.25 or burn_10_90 < 0.1 * duration_deg)
    note = title_note.strip()
    if not note and param_source:
        note = f"params: {param_source}"
    if combustion_duration_model:
        note = (
            f"{combustion_duration_model}"
            + (f" · {note}" if note else "")
        )
    fig.suptitle(
        rf"Wiebe HRR as run — $a={wiebe_a}$, $m={wiebe_m}$, "
        rf"SOC$={soc_deg:g}^\circ$, $\Delta\theta_b={duration_deg:.2f}^\circ$"
        + (f"\n{note}" if note else "")
        + (
            r" — WARNING: near-instantaneous"
            if instant
            else r" — distributed (not a delta)"
        )
    )
    save_figure(fig, output_path, "NL-CH-03")

    check = {
        "model": "prescribed_wiebe_mfb",
        "closed_cycle_zones": 2,
        "two_zone": True,
        "as_run": True,
        "param_source": param_source or "caller",
        "combustion_duration_model": combustion_duration_model,
        "soc_deg": soc_deg,
        "Q_total_J": Q_tot,
        "max_heat_fraction_per_sample": max_bin_frac,
        "sample_deg": dth,
        "CA10_deg": th_10,
        "CA90_deg": th_90,
        "CA10_90_duration_deg": burn_10_90,
        "prescribed_duration_deg": duration_deg,
        "instantaneous_flag": instant,
        "acceptance": {
            "max_bin_frac_lt": 0.25,
            "CA10_90_gt_fraction_of_duration": 0.1,
        },
    }
    output_path.with_suffix(".json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    return output_path


def _species_names(result: SimulationResult) -> list[str]:
    """Species columns available from cylinder / manifold composition history."""
    names: list[str] = []
    seen: set[str] = set()
    for c in result.cylinders:
        for sp in c.species_history:
            if sp not in seen:
                seen.add(sp)
                names.append(sp)
    hists = [result.intake_manifold_history, result.exhaust_manifold_history]
    if result.condenser_history:
        hists.append(result.condenser_history)
    for hist in hists:
        y = hist.get("Y")
        if isinstance(y, dict):
            for sp in y:
                if sp not in seen:
                    seen.add(sp)
                    names.append(sp)
    return names


def _y_at(series: dict[str, list[float]] | None, sp: str, i: int) -> float:
    if not series or sp not in series:
        return 0.0
    vals = series[sp]
    if i >= len(vals):
        return 0.0
    return float(vals[i])


# Gas-path station order (runner/cyl ports use cyl-1 as the path representative in plots).
BOUNDARY_STATION_LABELS: dict[str, str] = {
    "im_in": "into IM",
    "im_out": "out of IM",
    "int_run_out": "out of intake runner",
    "cyl_out": "out of cylinder",
    "exh_run_out": "out of exhaust runner",
    "em_out": "out of EM",
    "cd_out": "out of condenser",
}


def _boundary_port_order(ports: list[str], *, cyl_id: int = 1) -> list[str]:
    """Stable gas-path order; per-cylinder ports for ``cyl_id`` then remaining cylinders."""
    shared = [p for p in ("im_in", "im_out", "em_out", "cd_out") if p in ports]
    primary = [
        f"int_run_out_cyl{cyl_id}",
        f"cyl_out_cyl{cyl_id}",
        f"exh_run_out_cyl{cyl_id}",
    ]
    primary = [p for p in primary if p in ports]
    # Path order: IM in → IM out → intake runner → cyl → exh runner → EM → CD
    ordered = ["im_in", "im_out"]
    ordered += primary
    ordered += ["em_out", "cd_out"]
    ordered = [p for p in ordered if p in ports]
    rest = [p for p in ports if p not in ordered]
    return ordered + rest


def write_boundary_stations_csv(result: SimulationResult, path: Path) -> None:
    """Export P, T, ṁ and mass fractions at gas-path boundary stations.

    Stations (gas-path order):
      im_in → im_out → int_run_out_cylN → cyl_out_cylN → exh_run_out_cylN → em_out → cd_out
    """
    bh = result.boundary_history
    if not bh or not bh.get("theta"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ports = list(bh.get("ports") or [])
    if not ports:
        ports = [k for k in bh.keys() if k not in ("theta", "ports") and isinstance(bh[k], dict)]
    ports = _boundary_port_order(ports)
    species = _species_names(result)
    # Prefer species keys present on any port
    if ports and isinstance(bh[ports[0]].get("Y"), dict):
        for sp in bh[ports[0]]["Y"]:
            if sp not in species:
                species.append(sp)

    n = len(bh["theta"])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["theta_global_deg"]
        for pid in ports:
            header += [f"P_{pid}_Pa", f"T_{pid}_K", f"mdot_{pid}_kg_s"]
            for sp in species:
                header.append(f"Y_{pid}_{sp}")
        w.writerow(header)
        for i in range(n):
            row: list[Any] = [bh["theta"][i]]
            for pid in ports:
                port = bh[pid]
                row += [
                    port["P"][i] if i < len(port["P"]) else float("nan"),
                    port["T"][i] if i < len(port["T"]) else float("nan"),
                    port["mdot"][i] if i < len(port["mdot"]) else 0.0,
                ]
                Y = port.get("Y") or {}
                for sp in species:
                    ys = Y.get(sp, [])
                    row.append(ys[i] if i < len(ys) else 0.0)
            w.writerow(row)


def boundary_station_means(
    result: SimulationResult,
    *,
    cyl_id: int = 1,
    mdot_eps: float = 1e-9,
) -> list[dict[str, Any]]:
    """Cycle-mean P/T/ṁ/Y at each gas-path station (flowing samples for P/T/Y).

    Returns one row per station in path order for ``cyl_id`` runners/cylinder,
    then any remaining ports.
    """
    bh = result.boundary_history
    if not bh or not bh.get("theta"):
        return []
    ports = list(bh.get("ports") or [])
    if not ports:
        ports = [k for k in bh.keys() if k not in ("theta", "ports") and isinstance(bh[k], dict)]
    ports = _boundary_port_order(ports, cyl_id=cyl_id)
    species = _species_names(result)
    for pid in ports:
        Y = (bh[pid].get("Y") or {}) if pid in bh else {}
        for sp in Y:
            if sp not in species:
                species.append(sp)

    rows: list[dict[str, Any]] = []
    n = len(bh["theta"])
    if n == 0:
        return rows
    for pid in ports:
        port = bh[pid]
        mdot = np.asarray(port.get("mdot", []), dtype=float)
        P = np.asarray(port.get("P", []), dtype=float)
        T = np.asarray(port.get("T", []), dtype=float)
        if len(mdot) != n:
            mdot = np.resize(mdot, n)
        flowing = mdot > mdot_eps
        duty = float(np.mean(flowing)) if n else 0.0
        P_flow = P[flowing] if flowing.any() else P
        T_flow = T[flowing] if flowing.any() else T
        P_mean = float(np.nanmean(P_flow)) if len(P_flow) else float("nan")
        T_mean = float(np.nanmean(T_flow)) if len(T_flow) else float("nan")
        Y_mean: dict[str, float] = {}
        Y_dict = port.get("Y") or {}
        for sp in species:
            ys = np.asarray(Y_dict.get(sp, []), dtype=float)
            if len(ys) != n:
                continue
            if flowing.any():
                Y_mean[sp] = float(np.mean(ys[flowing]))
            else:
                Y_mean[sp] = float(np.mean(ys)) if len(ys) else 0.0
        rows.append(
            {
                "station": pid,
                "label": _boundary_station_label(pid),
                "P_mean_Pa": P_mean,
                "P_mean_bar": P_mean / 1e5 if np.isfinite(P_mean) else float("nan"),
                "T_mean_K": T_mean,
                "mdot_mean_kg_s": float(np.mean(mdot)) if len(mdot) else 0.0,
                "mdot_when_flowing_kg_s": float(np.mean(mdot[flowing])) if flowing.any() else 0.0,
                "flow_duty": duty,
                "Y_mean": Y_mean,
            }
        )
    return rows


def write_boundary_station_means_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """One row per boundary station with cycle-mean P/T/ṁ and Y_<sp>."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    species: list[str] = []
    for row in rows:
        for sp in (row.get("Y_mean") or {}):
            if sp not in species:
                species.append(sp)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = [
            "station",
            "label",
            "P_mean_Pa",
            "P_mean_bar",
            "T_mean_K",
            "mdot_mean_kg_s",
            "mdot_when_flowing_kg_s",
            "flow_duty",
        ] + [f"Y_{sp}" for sp in species]
        w.writerow(header)
        for row in rows:
            line = [
                row.get("station", ""),
                row.get("label", ""),
                row.get("P_mean_Pa", ""),
                row.get("P_mean_bar", ""),
                row.get("T_mean_K", ""),
                row.get("mdot_mean_kg_s", ""),
                row.get("mdot_when_flowing_kg_s", ""),
                row.get("flow_duty", ""),
            ]
            ym = row.get("Y_mean") or {}
            for sp in species:
                line.append(ym.get(sp, ""))
            w.writerow(line)


def write_cycle_csv(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Align on cyl 1 global angle
    c1 = next(c for c in result.cylinders if c.cylinder_id == 1)
    n = len(c1.history["theta_global"])
    species = _species_names(result)
    im_Y = result.intake_manifold_history.get("Y")
    em_Y = result.exhaust_manifold_history.get("Y")
    cd = result.condenser_history
    cd_Y = cd.get("Y") if cd else None
    if not isinstance(im_Y, dict):
        im_Y = {}
    if not isinstance(em_Y, dict):
        em_Y = {}
    if not isinstance(cd_Y, dict):
        cd_Y = {}
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["theta_global_deg"]
        for c in result.cylinders:
            cid = c.cylinder_id
            header += [
                f"P_cyl{cid}_Pa",
                f"T_cyl{cid}_K",
                f"T_u_cyl{cid}_K",
                f"T_b_cyl{cid}_K",
                f"V_cyl{cid}_m3",
                f"m_cyl{cid}_kg",
                f"mdot_int{cid}",
                f"mdot_exh{cid}",
            ]
            for sp in species:
                header.append(f"Y_cyl{cid}_{sp}")
        header += ["P_im_Pa", "T_im_K", "P_em_Pa", "T_em_K"]
        if cd is not None:
            header += ["P_cd_Pa", "T_cd_K", "mdot_condensate_kg_s"]
        inj = result.injection_history
        inj_ids: list[str] = []
        if inj:
            inj_ids = [k for k in inj.keys() if k != "theta"]
            for iid in inj_ids:
                header.append(f"mdot_inj_{iid}_kg_s")
        for sp in species:
            header += [f"Y_im_{sp}", f"Y_em_{sp}"]
            if cd is not None:
                header.append(f"Y_cd_{sp}")
        w.writerow(header)
        for i in range(n):
            row: list[Any] = [c1.history["theta_global"][i]]
            for c in result.cylinders:
                hist_T = c.history["T"]
                t_u_list = c.history.get("T_u")
                t_b_list = c.history.get("T_b")
                t_u = t_u_list if t_u_list and len(t_u_list) > i else hist_T
                t_b = t_b_list if t_b_list and len(t_b_list) > i else hist_T
                row += [
                    c.history["P"][i],
                    hist_T[i],
                    t_u[i],
                    t_b[i],
                    c.history["V"][i],
                    c.history["mass"][i],
                    c.history["mdot_int"][i],
                    c.history["mdot_exh"][i],
                ]
                for sp in species:
                    row.append(_y_at(c.species_history, sp, i))
            row += [
                result.intake_manifold_history["P"][i],
                result.intake_manifold_history["T"][i],
                result.exhaust_manifold_history["P"][i],
                result.exhaust_manifold_history["T"][i],
            ]
            if cd is not None:
                row += [
                    cd["P"][i],
                    cd["T"][i],
                    cd.get("mdot_condensate", [0.0] * n)[i],
                ]
            for iid in inj_ids:
                series = inj.get(iid, []) if inj else []
                row.append(float(series[i]) if i < len(series) else 0.0)
            for sp in species:
                row += [_y_at(im_Y, sp, i), _y_at(em_Y, sp, i)]
                if cd is not None:
                    row.append(_y_at(cd_Y, sp, i))
            w.writerow(row)


def plot_pressure_traces(result: SimulationResult, path: Path) -> None:
    period = float(result.cfg.engine.cycle_degrees)
    rows: list[dict[str, Any]] = []
    for c in result.cylinders:
        for th, p in zip(c.history["theta_global"], c.history["P"]):
            rows.append({"theta": th, "P_bar": float(p) / 1e5, "series": f"Cyl {c.cylinder_id}"})
    for th, p in zip(result.intake_manifold_history["theta"], result.intake_manifold_history["P"]):
        rows.append({"theta": th, "P_bar": float(p) / 1e5, "series": "Intake manifold"})
    for th, p in zip(result.exhaust_manifold_history["theta"], result.exhaust_manifold_history["P"]):
        rows.append({"theta": th, "P_bar": float(p) / 1e5, "series": "Exhaust manifold"})
    if result.condenser_history:
        for th, p in zip(result.condenser_history["theta"], result.condenser_history["P"]):
            rows.append({"theta": th, "P_bar": float(p) / 1e5, "series": "Condenser"})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=figure_size(width=10.0), constrained_layout=True)
    lineplot(data=df, x="theta", y="P_bar", hue="series", ax=ax, linewidth=1.4)
    _mark_tdc_bdc(ax, period)
    ax.set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    ax.set_ylabel("Pressure [bar]")
    ax.set_xlim(0.0, period)
    ax.legend(ncol=3, fontsize=8, title=None)
    save_figure(fig, path, "NL-CH-04")


def build_manifold_pressure_figure(summary: dict[str, Any]) -> plt.Figure | None:
    """Cycle-mean manifold pressures, breathing VE, IVC charge vs cycle index."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    if "P_em_mean_bar" not in df.columns:
        return None
    has_ivc = "P_ivc_mean_bar" in df.columns and df["P_ivc_mean_bar"].notna().any()
    has_ve = "ve_mean" in df.columns and df["ve_mean"].notna().any()
    legacy_ivc_cols = {"ar_mass_pct_ivc", "o2_mass_pct_ivc", "o2_total_mass_pct_ivc"}
    ivc_species_cols = sorted(
        (
            c
            for c in df.columns
            if c.endswith("_mass_pct_ivc") and c not in legacy_ivc_cols
        ),
        key=lambda c: (-float(df[c].fillna(0).max()), c),
    )
    has_ivc_comp = bool(ivc_species_cols) and df[ivc_species_cols].notna().any().any()
    has_phi = has_ivc and "phi_ivc" in df.columns and df["phi_ivc"].notna().any()
    n_rows = 1 + int(has_ve) + int(has_ivc_comp) + int(has_phi)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=figure_size(width=10.0, nrows=n_rows, ncols=1),
        sharex=True,
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = [axes]
    ax_i = 0
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        cyc = int(r["cycle"])
        rows.append({"cycle": cyc, "P_bar": float(r["P_im_mean_bar"]), "series": "Intake mean"})
        rows.append({"cycle": cyc, "P_bar": float(r["P_em_mean_bar"]), "series": "Exhaust mean"})
        if "P_cd_mean_bar" in r and np.isfinite(r["P_cd_mean_bar"]):
            rows.append({"cycle": cyc, "P_bar": float(r["P_cd_mean_bar"]), "series": "Condenser mean"})
        if has_ivc and np.isfinite(r.get("P_ivc_mean_bar", float("nan"))):
            rows.append({"cycle": cyc, "P_bar": float(r["P_ivc_mean_bar"]), "series": "P @ IVC (cyl mean)"})
    lineplot(
        data=pd.DataFrame(rows),
        x="cycle",
        y="P_bar",
        hue="series",
        ax=axes[ax_i],
        marker="o",
        linewidth=1.5,
    )
    axes[ax_i].set_ylabel("Cycle-mean pressure [bar]")
    axes[ax_i].set_title("Manifold cycle-mean pressures")
    axes[ax_i].legend(title=None, fontsize=8)
    ax_i += 1

    if has_ve:
        ax = axes[ax_i]
        ve_pct = 100.0 * df["ve_mean"]
        sns.lineplot(x=df["cycle"], y=ve_pct, ax=ax, marker="o", color="#059669", label="VE mean")
        ax.set_ylabel("VE [%]")
        ax.set_title("Breathing — volumetric efficiency @ IVC")
        ax_i += 1

    if has_ivc_comp:
        ax = axes[ax_i]
        stack_cols = [c for c in ivc_species_cols if float(df[c].fillna(0).max()) >= 1e-4]
        if stack_cols:
            labels = [c.removesuffix("_mass_pct_ivc") for c in stack_cols]
            ax.stackplot(
                df["cycle"],
                [df[c].fillna(0).values for c in stack_cols],
                labels=labels,
                alpha=0.85,
            )
            ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.set_ylabel("Mass % of trapped charge")
        ax.set_title("Gas composition @ IVC (mass %)")
        ax.set_ylim(0, 100)
        ax_i += 1

    if has_phi:
        ax = axes[ax_i]
        sns.lineplot(data=df, x="cycle", y="phi_ivc", ax=ax, marker="o", color="#be123c", label="φ @ IVC")
        ax.axhline(1.0, color="#be123c", linestyle=":", linewidth=1.0)
        ax.set_ylabel("φ [-]")
        ax.set_title("Equivalence ratio φ @ IVC")
        ax_i += 1

    axes[-1].set_xlabel("Cycle")
    return fig


def plot_manifold_pressure(result: SimulationResult, path: Path) -> None:
    """Cycle-mean manifold pressures vs cycle index (convergence diagnostic)."""
    fig = build_manifold_pressure_figure(result.summary)
    if fig is None:
        return
    save_figure(fig, path, "NL-CH-05")


def plot_convergence(result: SimulationResult, path: Path) -> None:
    """Cycle-to-cycle convergence: state, residuals, η_i, valve timing, mean P."""
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    tol = float(
        result.summary.get("convergence_tol")
        or getattr(result.cfg.numerics, "convergence_rel_tol", 5e-3)
    )
    has_eta = "eta_indicated_cycle" in df.columns
    has_timing = "IVC_deg" in df.columns or "EVO_deg" in df.columns
    has_p = "P_em_mean_bar" in df.columns
    n_panels = 2 + int(has_eta) + int(has_timing) + int(has_p)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=figure_size(width=9.5, nrows=n_panels, ncols=1),
        sharex=True,
        constrained_layout=True,
    )
    if n_panels == 1:
        axes = [axes]

    ax = axes[0]
    sd = np.asarray(df["state_diff"], dtype=float)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
    ax.semilogy(df["cycle"], sd, "o-", color="#3d6b8c", linewidth=1.4, label="state diff")
    ax.axhline(tol, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"tol = {tol:g}")
    ax.set_ylabel("max |Δstate|/|state|")
    ax.set_title("Cycle-to-cycle convergence")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.35)

    ax = axes[1]
    ax.semilogy(df["cycle"], df["mass_residual_rel"].clip(lower=1e-16), "s-", color="#1f4e79", label="mass residual", linewidth=1.3)
    ax.semilogy(df["cycle"], df["energy_residual_rel"].clip(lower=1e-16), "^-", color="#8b4513", label="energy residual", linewidth=1.3)
    ax.set_ylabel("Relative residual")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.35)

    ax_i = 2
    if has_eta:
        ax = axes[ax_i]
        eta_pct = pd.to_numeric(df["eta_indicated_cycle"], errors="coerce") * 100.0
        ax.plot(df["cycle"], eta_pct, "o-", color="#0f766e", linewidth=1.4, label="η_i")
        ax.set_ylabel("Indicated efficiency η_i [%]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)
        ax_i += 1

    if has_timing:
        ax = axes[ax_i]
        all_delta: list[float] = []
        for col, label, color, style in (
            ("IVC_deg", "IVC Δ", "#1f77b4", "-"),
            ("EVO_deg", "EVO Δ", "#d62728", "-"),
            ("IVO_deg", "IVO Δ", "#1f77b4", ":"),
            ("EVC_deg", "EVC Δ", "#d62728", ":"),
        ):
            if col not in df.columns:
                continue
            y = pd.to_numeric(df[col], errors="coerce")
            finite = y.dropna()
            if finite.empty:
                continue
            base = float(finite.iloc[0])
            delta = y - base
            all_delta.extend(float(v) for v in delta.dropna().tolist())
            ax.plot(
                df["cycle"],
                delta,
                style,
                color=color,
                linewidth=1.4,
                marker="o" if style == "-" else None,
                markersize=3,
                label=f"{label} (0={base:.0f}°)",
            )
        ax.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
        ax.set_ylabel("Valve timing Δ from start [deg CA]")
        if all_delta:
            lo, hi = min(all_delta), max(all_delta)
            span = hi - lo
            pad = max(1.0, 0.15 * span if span > 0 else 1.0)
            ax.set_ylim(lo - pad, hi + pad)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)
        ax_i += 1

    if has_p:
        ax = axes[ax_i]
        ax.plot(df["cycle"], df["P_im_mean_bar"], "o-", label="IM mean", linewidth=1.4)
        ax.plot(df["cycle"], df["P_em_mean_bar"], "s-", label="EM mean", linewidth=1.4)
        if "P_cd_mean_bar" in df.columns:
            ax.plot(df["cycle"], df["P_cd_mean_bar"], "^-", label="Condenser mean", linewidth=1.4)
        ax.set_ylabel("Cycle-mean P [bar]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)

    axes[-1].set_xlabel("Cycle")

    save_figure(fig, path, "NL-CH-06")


def plot_mass_temperature(result: SimulationResult, path: Path) -> None:
    period = float(result.cfg.engine.cycle_degrees)
    mass_rows: list[dict[str, Any]] = []
    temp_rows: list[dict[str, Any]] = []
    for c in result.cylinders:
        label = f"Cyl {c.cylinder_id}"
        for th, m, t in zip(c.history["theta_global"], c.history["mass"], c.history["T"]):
            mass_rows.append({"theta": th, "mass": float(m), "series": label})
            temp_rows.append({"theta": th, "T": float(t), "series": label})
    for th, m, t in zip(
        result.intake_manifold_history["theta"],
        result.intake_manifold_history["mass"],
        result.intake_manifold_history["T"],
    ):
        mass_rows.append({"theta": th, "mass": float(m), "series": "IM"})
        temp_rows.append({"theta": th, "T": float(t), "series": "IM"})
    for th, m, t in zip(
        result.exhaust_manifold_history["theta"],
        result.exhaust_manifold_history["mass"],
        result.exhaust_manifold_history["T"],
    ):
        mass_rows.append({"theta": th, "mass": float(m), "series": "EM"})
        temp_rows.append({"theta": th, "T": float(t), "series": "EM"})
    if result.condenser_history:
        for th, m, t in zip(
            result.condenser_history["theta"],
            result.condenser_history["mass"],
            result.condenser_history["T"],
        ):
            mass_rows.append({"theta": th, "mass": float(m), "series": "Condenser"})
            temp_rows.append({"theta": th, "T": float(t), "series": "Condenser"})
    fig, axes = plt.subplots(2, 1, figsize=figure_size(width=10.0, nrows=2, ncols=1), sharex=True, constrained_layout=True)
    lineplot(data=pd.DataFrame(mass_rows), x="theta", y="mass", hue="series", ax=axes[0], linewidth=1.3)
    lineplot(data=pd.DataFrame(temp_rows), x="theta", y="T", hue="series", ax=axes[1], linewidth=1.3)
    for ax in axes:
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
        ax.legend(ncol=4, fontsize=8, title=None)
    axes[0].set_ylabel("Mass [kg]")
    axes[1].set_ylabel("Temperature [K]")
    axes[1].set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    save_figure(fig, path, "NL-CH-07")


def plot_valve_mdot(result: SimulationResult, path: Path) -> None:
    period = float(result.cfg.engine.cycle_degrees)
    n_cyl = len(result.cylinders)
    fig, axes = plt.subplots(n_cyl, 1, figsize=figure_size(width=10.0, nrows=n_cyl, ncols=1), sharex=True, constrained_layout=True)
    if n_cyl == 1:
        axes = [axes]
    for ax, c in zip(axes, result.cylinders):
        rows = []
        for th, mi, me in zip(c.history["theta_global"], c.history["mdot_int"], c.history["mdot_exh"]):
            rows.append({"theta": th, "mdot": float(mi), "flow": "Intake→cyl"})
            rows.append({"theta": th, "mdot": float(me), "flow": "Cyl→exh"})
        lineplot(data=pd.DataFrame(rows), x="theta", y="mdot", hue="flow", ax=ax, linewidth=1.2)
        _mark_tdc_bdc(ax, period)
        ax.set_ylabel(f"Cyl {c.cylinder_id}\nmdot [kg/s]")
        ax.set_xlim(0.0, period)
        ax.legend(fontsize=8, title=None)
    axes[-1].set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    save_figure(fig, path, "NL-CH-08")


def plot_pv_diagram(result: SimulationResult, path: Path) -> None:
    """P–V loops in crank-angle order (plain ``ax.plot`` — not grouped by volume).

    A cycle revisits each volume twice (compression + expansion); hue-grouped
    line plots would criss-cross through the loop interior.
    """
    fig, ax = plt.subplots(figsize=figure_size(width=8.0), constrained_layout=True)
    colors = color_palette(n_colors=max(len(result.cylinders), 1))
    for c, color in zip(result.cylinders, colors):
        V = np.asarray(c.history["V"], dtype=float) * 1e6
        P = np.asarray(c.history["P"], dtype=float) / 1e5
        if len(V) < 2:
            continue
        ax.plot(V, P, color=color, linewidth=1.15, label=f"Cyl {c.cylinder_id}")
    ax.set_xlabel("Volume [cm³]")
    ax.set_ylabel("Pressure [bar]")
    ax.set_title("Cylinder P–V (last cycle, time order)")
    ax.legend(title=None, fontsize=8)
    ax.grid(True, alpha=0.35)
    save_figure(fig, path, "NL-CH-09")


def plot_compositions(result: SimulationResult, path: Path) -> None:
    """Mass-fraction histories for cylinders and manifolds."""
    period = float(result.cfg.engine.cycle_degrees)
    species = _species_names(result)
    if not species:
        return
    rows: list[dict[str, Any]] = []
    for c in result.cylinders:
        loc = f"Cyl {c.cylinder_id}"
        ths = c.history["theta_global"]
        for sp in species:
            ys = c.species_history.get(sp, [])
            for i, th in enumerate(ths):
                if i >= len(ys):
                    break
                rows.append({"theta": float(th), "Y": float(ys[i]), "species": sp, "location": loc})
    im_Y = result.intake_manifold_history.get("Y")
    em_Y = result.exhaust_manifold_history.get("Y")
    if isinstance(im_Y, dict):
        ths = result.intake_manifold_history["theta"]
        for sp in species:
            ys = im_Y.get(sp, [])
            for i, th in enumerate(ths):
                if i >= len(ys):
                    break
                rows.append({"theta": float(th), "Y": float(ys[i]), "species": sp, "location": "Intake manifold"})
    if isinstance(em_Y, dict):
        ths = result.exhaust_manifold_history["theta"]
        for sp in species:
            ys = em_Y.get(sp, [])
            for i, th in enumerate(ths):
                if i >= len(ys):
                    break
                rows.append({"theta": float(th), "Y": float(ys[i]), "species": sp, "location": "Exhaust manifold"})
    cd = result.condenser_history
    if cd is not None:
        cd_Y = cd.get("Y")
        if isinstance(cd_Y, dict):
            ths = cd["theta"]
            for sp in species:
                ys = cd_Y.get(sp, [])
                for i, th in enumerate(ths):
                    if i >= len(ys):
                        break
                    rows.append({"theta": float(th), "Y": float(ys[i]), "species": sp, "location": "Condenser"})
    if not rows:
        return
    df = pd.DataFrame(rows)
    locations = list(dict.fromkeys(df["location"]))
    fig, axes = facet_lineplot(
        df,
        x="theta",
        y="Y",
        hue="species",
        col="location",
        col_wrap=min(3, len(locations)),
        linewidth=1.3,
        sharey=False,
    )
    for ax in axes:
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
        ax.set_ylim(bottom=0.0)
    fig.supxlabel("Global crank angle [deg]")
    fig.supylabel("Mass fraction Y [-]")
    save_figure(fig, path, "NL-CH-10")


def plot_composition_stack(result: SimulationResult, path: Path, *, cylinder_id: int = 1) -> None:
    """Stacked area of major species for one cylinder + manifolds (overview)."""
    period = float(result.cfg.engine.cycle_degrees)
    species = _species_names(result)
    if not species:
        return
    cyl = next((c for c in result.cylinders if c.cylinder_id == cylinder_id), result.cylinders[0])
    panels: list[tuple[str, list[float], dict[str, list[float]]]] = [
        (f"Cylinder {cyl.cylinder_id}", cyl.history["theta_global"], cyl.species_history),
    ]
    im_Y = result.intake_manifold_history.get("Y")
    em_Y = result.exhaust_manifold_history.get("Y")
    if isinstance(im_Y, dict):
        panels.append(("Intake manifold", result.intake_manifold_history["theta"], im_Y))
    if isinstance(em_Y, dict):
        panels.append(("Exhaust manifold", result.exhaust_manifold_history["theta"], em_Y))
    cd = result.condenser_history
    if cd is not None and isinstance(cd.get("Y"), dict):
        panels.append(("Condenser", cd["theta"], cd["Y"]))

    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=figure_size(width=10.0, nrows=len(panels), ncols=1),
        sharex=True,
        constrained_layout=True,
    )
    if len(panels) == 1:
        axes = [axes]
    palette = color_palette("tab10", n_colors=len(species))
    for ax, (title, ths, yhist) in zip(axes, panels):
        th = np.asarray(ths, dtype=float)
        ys = []
        labels = []
        for sp in species:
            series = yhist.get(sp, [])
            if not series:
                continue
            n = min(len(th), len(series))
            ys.append(np.asarray(series[:n], dtype=float))
            labels.append(sp)
        if not ys:
            ax.set_title(title)
            continue
        n = min(len(th), *(len(y) for y in ys))
        ax.stackplot(th[:n], *[y[:n] for y in ys], labels=labels, colors=palette[: len(labels)], alpha=0.9)
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Y [-]")
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=min(4, len(labels)), fontsize=7)
    axes[-1].set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    save_figure(fig, path, "NL-CH-11")


def plot_condensate(result: SimulationResult, path: Path) -> None:
    """Condenser H₂O knockout effectiveness (composition, saturation, η, ṁ)."""
    cd = result.condenser_history
    em = result.exhaust_manifold_history
    im = result.intake_manifold_history
    if not cd or "mdot_condensate" not in cd:
        return
    period = float(result.cfg.engine.cycle_degrees)
    th = np.asarray(cd["theta"], dtype=float)
    y_cd = np.asarray(cd.get("Y", {}).get("H2O", []), dtype=float)
    y_em = np.asarray(em.get("Y", {}).get("H2O", []), dtype=float) if em else np.array([])
    y_im = np.asarray(im.get("Y", {}).get("H2O", []), dtype=float) if im else np.array([])
    mdot = np.asarray(cd.get("mdot_condensate", []), dtype=float)
    if len(th) == 0:
        return

    knockout_eta = np.where(y_em > 1e-8, np.clip(1.0 - y_cd / y_em, 0.0, 1.0), np.nan)

    fig, axes = plt.subplots(4, 1, figsize=figure_size(width=10.0, nrows=4, ncols=1), sharex=True, constrained_layout=True)
    ax0, ax1, ax2, ax3 = axes

    if len(y_em) == len(th):
        ax0.plot(th, 100.0 * y_em, color="#d62728", linewidth=1.4, label="EM (in)")
    ax0.plot(th, 100.0 * y_cd, color="#1f4e79", linewidth=1.4, label="Condenser CV")
    if len(y_im) == len(th):
        ax0.plot(th, 100.0 * y_im, color="#1f77b4", linewidth=1.4, label="IM (recycle out)")
    ax0.set_ylabel("H2O mass %")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.set_title("H2O along exhaust -> condenser -> recycle path")

    ax1.plot(th, 100.0 * y_cd, color="#1f4e79", linewidth=1.4, label="Y_H2O in CV")
    ax1.axhline(0.0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Perfect-dryer target")
    ax1.set_ylabel("H2O mass %")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title("Condenser dryness (perfect stripper)")

    ax2.plot(th, 100.0 * knockout_eta, color="#9467bd", linewidth=1.6, label="η knockout")
    eta_mean = float(np.nanmean(knockout_eta))
    ax2.axhline(100.0 * eta_mean, color="#9467bd", linestyle=":", alpha=0.6)
    ax2.text(
        0.99,
        100.0 * eta_mean,
        f"mean η ≈ {100.0 * eta_mean:.0f} %",
        transform=ax2.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8,
        color="#9467bd",
    )
    ax2.set_ylabel("Knockout η [%]")
    ax2.set_ylim(0.0, 105.0)

    if len(mdot) == len(th):
        lineplot(x=th, y=mdot, ax=ax3, color="#1f4e79", linewidth=1.4)
    ax3.set_ylabel("ṁ [kg/s]")
    ax3.set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")

    for ax in axes:
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
    save_figure(fig, path, "NL-CH-12")


def _boundary_station_label(port_id: str) -> str:
    if port_id in BOUNDARY_STATION_LABELS:
        return BOUNDARY_STATION_LABELS[port_id]
    for prefix, label in (
        ("int_run_out_cyl", "out of intake runner"),
        ("cyl_out_cyl", "out of cylinder"),
        ("exh_run_out_cyl", "out of exhaust runner"),
    ):
        if port_id.startswith(prefix):
            cid = port_id[len(prefix) :]
            return f"{label} (cyl {cid})"
    return port_id


def plot_injection_mdot(result: SimulationResult, path: Path) -> None:
    """Injector mass-flow rates vs crank angle (enabled injectors only)."""
    inj = result.injection_history
    if not inj or not inj.get("theta"):
        return
    ids = [k for k in inj.keys() if k != "theta" and inj.get(k)]
    if not ids:
        return
    period = float(result.cfg.engine.cycle_degrees)
    rows: list[dict[str, Any]] = []
    ths = inj["theta"]
    for iid in ids:
        for th, m in zip(ths, inj[iid]):
            rows.append({"theta": float(th), "mdot": float(m), "injector": iid})
    fig, ax = plt.subplots(figsize=figure_size(width=10.0), constrained_layout=True)
    lineplot(data=pd.DataFrame(rows), x="theta", y="mdot", hue="injector", ax=ax, linewidth=1.4)
    _mark_tdc_bdc(ax, period)
    ax.set_xlim(0.0, period)
    ax.set_xlabel("Global crank angle [deg]")
    ax.set_ylabel("Injection ṁ [kg/s]")
    ax.set_title("Injector mass flow")
    ax.legend(title=None, fontsize=8)
    save_figure(fig, path, "NL-CH-13")


def _cycle_period_s(cfg: SimulatorConfig) -> float:
    """Wall-clock duration of one 720° engine cycle [s]."""
    rpm = float(cfg.engine.speed_rpm)
    period_deg = float(cfg.engine.cycle_degrees)
    # ω [deg/s] = rpm * 360/60 = rpm * 6
    return period_deg / max(rpm * 6.0, 1e-12)


def _integrate_positive_mdot(theta_deg: list | np.ndarray, mdot: list | np.ndarray, rpm: float) -> float:
    """Integrate max(ṁ,0) over crank angle → mass [kg] for one cycle trace."""
    th = np.asarray(theta_deg, dtype=float)
    m = np.asarray(mdot, dtype=float)
    if len(th) < 2:
        return 0.0
    # Sort by angle in case of wrap artifacts
    order = np.argsort(th)
    th = th[order]
    m = np.maximum(m[order], 0.0)
    # dθ [deg] → dt = dθ / (6*rpm)
    omega = max(rpm * 6.0, 1e-12)
    return float(np.trapezoid(m, th) / omega)


def mass_flow_balance(result: SimulationResult) -> dict[str, Any]:
    """Mass in vs out for the last recorded cycle (closed-loop system ports + valves)."""
    cfg = result.cfg
    rpm = float(cfg.engine.speed_rpm)
    t_cyc = _cycle_period_s(cfg)
    rows: list[dict[str, Any]] = []

    # Injectors (system mass in)
    inj = result.injection_history
    m_inj_total = 0.0
    if inj and inj.get("theta"):
        for iid, series in inj.items():
            if iid == "theta" or not series:
                continue
            m = _integrate_positive_mdot(inj["theta"], series, rpm)
            m_inj_total += m
            rows.append(
                {
                    "stream": f"inject:{iid}",
                    "direction": "in",
                    "mass_kg_cycle": m,
                    "mdot_mean_kg_s": m / t_cyc,
                    "notes": "system boundary",
                }
            )
    else:
        # Fallback: enabled config mdot × cycle time
        for inj_cfg in cfg.injections:
            if not inj_cfg.enabled:
                continue
            m = float(inj_cfg.mdot_kg_s) * t_cyc
            m_inj_total += m
            rows.append(
                {
                    "stream": f"inject:{inj_cfg.id}",
                    "direction": "in",
                    "mass_kg_cycle": m,
                    "mdot_mean_kg_s": float(inj_cfg.mdot_kg_s),
                    "notes": "from config (no inj history)",
                }
            )

    # Condensate (system mass out)
    m_cond = float(result.summary.get("condensate_kg_last_cycle") or 0.0)
    if result.condenser_history and result.condenser_history.get("mdot_condensate"):
        m_cond = _integrate_positive_mdot(
            result.condenser_history["theta"],
            result.condenser_history["mdot_condensate"],
            rpm,
        )
    rows.append(
        {
            "stream": "condensate:H2O(l)",
            "direction": "out",
            "mass_kg_cycle": m_cond,
            "mdot_mean_kg_s": m_cond / t_cyc,
            "notes": "system boundary (liquid drain)",
        }
    )

    # Valve exchange (internal to gas path — should nearly balance per cylinder)
    m_int_sum = 0.0
    m_exh_sum = 0.0
    for c in result.cylinders:
        th = c.history.get("theta_global") or c.history.get("theta_local") or []
        m_i = _integrate_positive_mdot(th, c.history.get("mdot_int", []), rpm)
        m_e = _integrate_positive_mdot(th, c.history.get("mdot_exh", []), rpm)
        m_int_sum += m_i
        m_exh_sum += m_e
        rows.append(
            {
                "stream": f"valve:cyl{c.cylinder_id}_intake",
                "direction": "into_cylinder",
                "mass_kg_cycle": m_i,
                "mdot_mean_kg_s": m_i / t_cyc,
                "notes": "internal (IM → cyl)",
            }
        )
        rows.append(
            {
                "stream": f"valve:cyl{c.cylinder_id}_exhaust",
                "direction": "out_of_cylinder",
                "mass_kg_cycle": m_e,
                "mdot_mean_kg_s": m_e / t_cyc,
                "notes": "internal (cyl → EM)",
            }
        )

    net_system = m_inj_total - m_cond
    summary = {
        "cycle_period_s": t_cyc,
        "speed_rpm": rpm,
        "system_mass_in_kg": m_inj_total,
        "system_mass_out_kg": m_cond,
        "system_net_kg": net_system,
        "system_balance_rel": float(net_system / max(m_inj_total + m_cond, 1e-12)),
        "valve_intake_sum_kg": m_int_sum,
        "valve_exhaust_sum_kg": m_exh_sum,
        "rows": rows,
    }
    return summary


def shaft_torque_Nm(power_W: float, speed_rpm: float) -> float:
    """Shaft torque [N·m] from mechanical power [W] and crank speed [rpm]."""
    if abs(speed_rpm) < 1e-9:
        return float("nan")
    return float(power_W * 60.0 / (2.0 * np.pi * speed_rpm))


def engine_performance(result: SimulationResult) -> dict[str, Any]:
    """Indicated work/power, IMEP, thermal efficiency, ISFC — and generation estimate."""
    cfg = result.cfg
    cp = cfg.combustion_placeholder
    rpm = float(cfg.engine.speed_rpm)
    t_cyc = _cycle_period_s(cfg)
    # 4-stroke: one cycle every two revolutions → cycle rate [1/s] = rpm/120
    cycle_rate_Hz = rpm / 120.0

    V_d = float(result.cylinders[0].geometry.displacement_m3)
    n_cyl = len(result.cylinders)
    V_d_total = V_d * n_cyl

    works: list[float] = []
    works_closed: list[float] = []
    imeps: list[float] = []
    cmeps: list[float] = []
    pmeps: list[float] = []
    p_peak: list[float] = []
    t_peak: list[float] = []
    dP_dtheta_max: list[float] = []
    for c in result.cylinders:
        P = np.asarray(c.history["P"], dtype=float)
        V = np.asarray(c.history["V"], dtype=float)
        # Indicated work on piston: ∮ P dV over the recorded cycle
        W = float(np.trapezoid(P, V))
        works.append(W)
        imeps.append(W / V_d)
        p_peak.append(float(np.max(P)))
        t_peak.append(float(np.max(c.history["T"])))
        th = np.asarray(c.history["theta_local"], dtype=float)
        if len(P) >= 2 and len(th) == len(P):
            # Maximum pressure-rise rate vs crank angle [Pa/degCA]
            dP_dth = np.gradient(P, th)
            dP_dtheta_max.append(float(np.max(dP_dth)))
        else:
            dP_dtheta_max.append(0.0)

    W_total = float(sum(works))
    # Fired engines should produce positive ∮PdV; if sign is inverted, flip for reporting
    sign = 1.0 if W_total >= 0.0 else -1.0
    works_p = [sign * w for w in works]
    W_total_p = sign * W_total
    imeps_p = [w / V_d for w in works_p]

    for i, c in enumerate(result.cylinders):
        w_cl = sign * float(c.indicated_work_closed_J)
        works_closed.append(w_cl)
        w_pump = works_p[i] - w_cl
        cmeps.append(w_cl / V_d)
        pmeps.append(w_pump / V_d)

    W_closed_total = float(sum(works_closed))
    cmep_mean = float(np.mean(cmeps)) if cmeps else 0.0
    pmep_mean = float(np.mean(pmeps)) if pmeps else 0.0
    cmep_bar = cmep_mean / 1e5
    pmep_bar = pmep_mean / 1e5
    # Positive magnitude when gas-exchange work opposes net output (signed PMEP < 0)
    pmep_loss_bar = max(-pmep_bar, 0.0)

    P_indicated_W = W_total_p * cycle_rate_Hz
    P_pumping_W = pmep_mean * V_d_total * cycle_rate_Hz
    P_closed_W = cmep_mean * V_d_total * cycle_rate_Hz
    imep_mean = float(np.mean(imeps_p)) if imeps_p else 0.0

    # Fuel energy: prefer closed-cycle burned mass / Q_comb; else H2 injected
    balance = mass_flow_balance(result)
    m_fuel_injected = 0.0
    for row in balance["rows"]:
        stream = str(row["stream"]).lower()
        if row["direction"] == "in" and "h2" in stream:
            m_fuel_injected += float(row["mass_kg_cycle"])

    m_fuel_burned = float(result.summary.get("fuel_consumed_kg_total") or 0.0)
    Q_released = float(result.summary.get("Q_comb_J_total") or 0.0)
    # Indicated thermal efficiency: work over chemical energy of fuel actually burned.
    m_fuel = m_fuel_burned if m_fuel_burned > 1e-15 else m_fuel_injected
    if m_fuel <= 0.0:
        trapped = result.summary.get("trapped_mass_kg") or []
        if trapped:
            phi = cp.equivalence_ratio
            afr = cp.stoichiometric_AFR
            m_fuel = float(np.mean(trapped)) * phi / (phi + afr) * n_cyl

    LHV = float(cp.LHV_J_per_kg)
    eta_c = float(cp.combustion_efficiency)
    Q_fuel = m_fuel * LHV  # m_burned × LHV (no η_c here — η_c is already in Q_released)
    if Q_released <= 1e-12:
        Q_released = eta_c * Q_fuel
    # η_i uses Q_released (= η_c · m_burned · LHV) so 100% would require W = heat deposited
    eta_indicated = float(W_total_p / Q_released) if Q_released > 1e-12 else 0.0
    eta_on_LHV = float(W_total_p / Q_fuel) if Q_fuel > 1e-12 else 0.0
    eta_on_released = eta_indicated
    eta_vs_injected = (
        float(W_total_p / (m_fuel_injected * LHV * eta_c))
        if m_fuel_injected * LHV * eta_c > 1e-12
        else float("nan")
    )
    anomalous = bool(eta_indicated > 1.0 + 1e-6)

    # Indicated specific fuel consumption [g/kWh]
    if W_total_p > 1e-9 and m_fuel > 0.0:
        # g/cycle / (kWh/cycle) = (m*1e3) / (W/3.6e6) = m * 3.6e9 / W
        isfc_g_per_kWh = m_fuel * 3.6e9 / W_total_p
    else:
        isfc_g_per_kWh = float("nan")

    ve = result.summary.get("volumetric_efficiency") or []
    ve_mean = float(np.mean(ve)) if ve else float("nan")

    imep_bar = imep_mean / 1e5
    from noble_loop.friction import friction_estimate

    fric = friction_estimate(
        cfg.friction,
        stroke_m=float(cfg.geometry.stroke_m),
        speed_rpm=rpm,
        displacement_m3_per_cyl=V_d,
        cycle_rate_Hz=cycle_rate_Hz,
        imep_bar=imep_bar,
    )
    fmep_pa = fric.fmep_Pa
    fmep_bar = fric.fmep_bar
    P_friction_W = fric.friction_power_W * n_cyl
    P_brake_W = P_indicated_W - P_friction_W
    bmep_pa = imep_mean - fmep_pa
    bmep_bar = bmep_pa / 1e5
    eta_mech = float(P_brake_W / P_indicated_W) if abs(P_indicated_W) > 1e-9 else float("nan")
    # Brake thermal efficiency: brake work / heat released (same Q basis as η_i).
    W_brake_J = float(P_brake_W / cycle_rate_Hz) if cycle_rate_Hz > 1e-12 else 0.0
    eta_brake = float(W_brake_J / Q_released) if Q_released > 1e-12 else 0.0
    # Brake specific fuel consumption [g/kWh] on delivered shaft work
    if W_brake_J > 1e-9 and m_fuel > 0.0:
        bsfc_g_per_kWh = m_fuel * 3.6e9 / W_brake_J
    else:
        bsfc_g_per_kWh = float("nan")
    eta_gen = float(cfg.friction.eta_generator)
    P_electric_W = eta_gen * P_brake_W if P_brake_W > 0.0 else eta_gen * P_brake_W

    # Delivered injector rates from last-cycle mass ledger (H₂ / O₂ in).
    mdot_h2_inj = float(m_fuel_injected) * cycle_rate_Hz if m_fuel_injected > 0.0 else 0.0
    m_o2_inj_cycle = 0.0
    for row in balance["rows"]:
        stream = str(row["stream"]).lower()
        if row["direction"] == "in" and "o2" in stream:
            m_o2_inj_cycle += float(row["mass_kg_cycle"])
    mdot_o2_inj = float(m_o2_inj_cycle) * cycle_rate_Hz if m_o2_inj_cycle > 0.0 else 0.0
    # Prefer commanded continuous rates when available on the last history sample.
    hist = result.summary.get("convergence_history") or []
    if hist:
        last = hist[-1]
        if last.get("mdot_h2_inj_kg_s") is not None:
            mdot_h2_inj = float(last["mdot_h2_inj_kg_s"])
        elif last.get("mdot_h2_cmd_kg_s") is not None:
            mdot_h2_inj = float(last["mdot_h2_cmd_kg_s"])
        if last.get("mdot_o2_inj_kg_s") is not None:
            mdot_o2_inj = float(last["mdot_o2_inj_kg_s"])
        elif last.get("mdot_o2_cmd_kg_s") is not None:
            mdot_o2_inj = float(last["mdot_o2_cmd_kg_s"])

    return {
        "speed_rpm": rpm,
        "cycle_period_s": t_cyc,
        "cycle_rate_Hz": cycle_rate_Hz,
        "mdot_h2_inj_kg_s": float(mdot_h2_inj),
        "mdot_o2_inj_kg_s": float(mdot_o2_inj),
        "mdot_h2_inj_g_s": float(mdot_h2_inj) * 1.0e3,
        "mdot_o2_inj_g_s": float(mdot_o2_inj) * 1.0e3,
        "displacement_m3_per_cyl": V_d,
        "displacement_m3_total": V_d_total,
        "indicated_work_J_per_cyl": works_p,
        "indicated_work_J_total": W_total_p,
        "closed_cycle_work_J_per_cyl": works_closed,
        "closed_cycle_work_J_total": W_closed_total,
        "pumping_work_J_per_cyl": [works_p[i] - works_closed[i] for i in range(len(works_p))],
        "pumping_work_J_total": W_total_p - W_closed_total,
        "IMEP_Pa_per_cyl": imeps_p,
        "IMEP_Pa_mean": imep_mean,
        "IMEP_bar_mean": imep_mean / 1e5,
        "CMEP_Pa_per_cyl": cmeps,
        "CMEP_Pa_mean": cmep_mean,
        "CMEP_bar_mean": cmep_bar,
        "PMEP_Pa_per_cyl": pmeps,
        "PMEP_Pa_mean": pmep_mean,
        "PMEP_bar_mean": pmep_bar,
        "PMEP_loss_bar_mean": pmep_loss_bar,
        "pumping_power_W": P_pumping_W,
        "pumping_power_kW": P_pumping_W / 1000.0,
        "closed_cycle_power_kW": P_closed_W / 1000.0,
        "P_peak_Pa_per_cyl": p_peak,
        "dP_dtheta_max_Pa_per_deg_per_cyl": dP_dtheta_max,
        "dP_dtheta_max_Pa_per_deg": float(np.mean(dP_dtheta_max)) if dP_dtheta_max else 0.0,
        "dP_dtheta_max_bar_per_deg": float(np.mean(dP_dtheta_max) / 1e5) if dP_dtheta_max else 0.0,
        "T_peak_K_per_cyl": t_peak,
        "fuel_mass_kg_cycle": m_fuel,
        "fuel_mass_injected_kg_cycle": m_fuel_injected,
        "fuel_mass_burned_kg_cycle": m_fuel_burned,
        "fuel_LHV_J_per_kg": LHV,
        "combustion_efficiency": eta_c,
        "Q_fuel_J_cycle": Q_fuel,
        "Q_released_J_cycle": Q_released,
        "eta_indicated_thermal": eta_indicated,
        "eta_brake_thermal": eta_brake,
        "eta_on_LHV_no_eta_c": eta_on_LHV,
        "eta_on_heat_released": eta_on_released,
        "eta_vs_injected_fuel": eta_vs_injected,
        "efficiency_anomalous": anomalous,
        "ISFC_g_per_kWh": isfc_g_per_kWh,
        "BSFC_g_per_kWh": bsfc_g_per_kWh,
        "volumetric_efficiency_mean": ve_mean,
        "mean_piston_speed_m_s": fric.mean_piston_speed_m_s,
        "FMEP_Pa_mean": fmep_pa,
        "FMEP_bar_mean": fmep_bar,
        "BMEP_Pa_mean": bmep_pa,
        "BMEP_bar_mean": bmep_bar,
        "friction_power_W": P_friction_W,
        "friction_power_kW": P_friction_W / 1000.0,
        "friction_model": cfg.friction.model,
        "indicated_power_W": P_indicated_W,
        "indicated_power_kW": P_indicated_W / 1000.0,
        "mechanical_efficiency": eta_mech,
        "assumed_eta_mechanical": eta_mech,
        "assumed_eta_generator": eta_gen,
        "brake_power_W": P_brake_W,
        "brake_power_est_kW": P_brake_W / 1000.0,
        "indicated_torque_Nm": shaft_torque_Nm(P_indicated_W, rpm),
        "brake_torque_Nm": shaft_torque_Nm(P_brake_W, rpm),
        "system_total_mass_kg": last_system_total_mass_kg(result.summary),
        "electric_power_est_kW": P_electric_W / 1000.0,
        "notes": (
            "eta_i = oint(P dV) / Q_comb; Q_comb = eta_c*m_H2_burned*LHV (bookkeeping). "
            "eta_b = (W_ind − FMEP·V_d) / Q_comb (brake thermal). "
            "Burn chemistry updates Cantera composition without adding LHV again to U. "
            "Indicated power = W*(rpm/120). "
            "IMEP = CMEP + PMEP (signed) from full-cycle vs IVC→EVO closed work. "
            f"FMEP from Chen–Flynn / configured friction model '{cfg.friction.model}'. "
            "BMEP = IMEP − FMEP; brake power = indicated − friction; "
            "electric = eta_generator * brake. PMEP < 0 is gas-exchange pumping loss."
        ),
    }


def write_mass_balance_csv(balance: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["stream", "direction", "mass_kg_cycle", "mdot_mean_kg_s", "notes"])
        for row in balance.get("rows", []):
            w.writerow(
                [
                    row["stream"],
                    row["direction"],
                    row["mass_kg_cycle"],
                    row["mdot_mean_kg_s"],
                    row.get("notes", ""),
                ]
            )
        w.writerow([])
        w.writerow(["summary", "system_mass_in_kg", balance.get("system_mass_in_kg", "")])
        w.writerow(["summary", "system_mass_out_kg", balance.get("system_mass_out_kg", "")])
        w.writerow(["summary", "system_net_kg", balance.get("system_net_kg", "")])


def plot_engine_kpis(perf: dict[str, Any], path: Path) -> None:
    """Bar/KPI figure: IMEP, efficiency, power, and injection rates."""
    fig, axes = plt.subplots(1, 4, figsize=figure_size(width=14.0, nrows=1, ncols=4), constrained_layout=True)

    # 1) IMEP per cylinder
    ax = axes[0]
    imeps = [p / 1e5 for p in perf.get("IMEP_Pa_per_cyl", [])]
    labels = [f"Cyl {i+1}" for i in range(len(imeps))]
    barplot(x=labels, y=imeps, ax=ax, color="#3d6b8c")
    ax.axhline(perf.get("IMEP_bar_mean", 0.0), color="#111", linestyle="--", linewidth=1.0, label="IMEP")
    cmep_b = perf.get("CMEP_bar_mean")
    pmep_b = perf.get("PMEP_bar_mean")
    fmep_b = perf.get("FMEP_bar_mean")
    bmep_b = perf.get("BMEP_bar_mean")
    if cmep_b is not None:
        ax.axhline(float(cmep_b), color="#1d4ed8", linestyle="-", linewidth=1.0, label="CMEP")
    if pmep_b is not None:
        ax.axhline(float(pmep_b), color="#0f766e", linestyle="-", linewidth=1.0, label="PMEP (signed)")
    if fmep_b is not None:
        ax.axhline(float(fmep_b), color="#be123c", linestyle=":", linewidth=1.0, label="FMEP")
    if bmep_b is not None:
        ax.axhline(float(bmep_b), color="#64748b", linestyle="-.", linewidth=1.0, label="BMEP")
    if any(
        perf.get(k) is not None
        for k in ("CMEP_bar_mean", "PMEP_bar_mean", "FMEP_bar_mean", "BMEP_bar_mean")
    ):
        ax.legend(fontsize=7, loc="best")
    ax.set_ylabel("MEP [bar]")
    ax.set_title("MEP breakdown (IMEP = CMEP + PMEP; BMEP = IMEP − FMEP)")
    ax.set_xlabel("")

    # 2) Efficiencies [%]
    ax = axes[1]
    eff_names = ["η_i", "η_b", "η_c", "VE"]
    eff_vals = [
        100.0 * float(perf.get("eta_indicated_thermal") or 0.0),
        100.0 * float(perf.get("eta_brake_thermal") or 0.0),
        100.0 * float(perf.get("combustion_efficiency") or 0.0),
        100.0 * float(perf.get("volumetric_efficiency_mean") or 0.0)
        if np.isfinite(perf.get("volumetric_efficiency_mean", float("nan")))
        else 0.0,
    ]
    barplot(x=eff_names, y=eff_vals, ax=ax, color="#6a8f71")
    ax.set_ylabel("[%]")
    ax.set_title("Efficiencies")
    ax.tick_params(axis="x", rotation=20)

    # 3) Power cascade
    ax = axes[2]
    p_names = ["Indicated", "Brake", "Electric"]
    p_vals = [
        float(perf.get("indicated_power_kW") or 0.0),
        float(perf.get("brake_power_est_kW") or 0.0),
        float(perf.get("electric_power_est_kW") or 0.0),
    ]
    barplot(x=p_names, y=p_vals, ax=ax, color="#8b6b4a")
    ax.set_ylabel("Power [kW]")
    ax.set_title(f"Power @ {perf.get('speed_rpm', 0):.0f} rpm")
    ax.tick_params(axis="x", rotation=15)

    # 4) Injection rates
    ax = axes[3]
    h2_g = float(perf.get("mdot_h2_inj_g_s") or 0.0)
    o2_g = float(perf.get("mdot_o2_inj_g_s") or 0.0)
    barplot(x=["H2", "O2"], y=[h2_g, o2_g], ax=ax, color="#5b8def")
    ax.set_ylabel("Injection mdot [g/s]")
    ax.set_title("Injector rates (cycle mean)")
    for i, v in enumerate((h2_g, o2_g)):
        ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        f"Engine KPIs — Wi={perf.get('indicated_power_kW', 0):.2f} kW, "
        f"eta_i={100*float(perf.get('eta_indicated_thermal') or 0):.1f}%, "
        f"eta_b={100*float(perf.get('eta_brake_thermal') or 0):.1f}%, "
        f"mdot_O2={o2_g:.3g} g/s, mdot_H2={h2_g:.3g} g/s",
        fontsize=11,
    )
    save_figure(fig, path, "NL-CH-14")


def plot_system_mass_total(summary: dict[str, Any], path: Path) -> None:
    """Total gas-path inventory vs cycle (IM + EM + condenser + cylinders)."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    if "cycle" not in df.columns:
        return
    total = system_total_mass_from_convergence_df(df)
    if total.empty or not total.notna().any():
        return
    fig, ax = plt.subplots(figsize=figure_size(width=9.0), constrained_layout=True)
    ax.plot(df["cycle"], total, "o-", color="#2563eb", linewidth=1.6, markersize=3)
    warmup = (summary.get("valve_timing_opt") or {}).get("warmup_cycles")
    if warmup is not None and np.isfinite(warmup):
        ax.axvline(
            float(warmup),
            color="#b91c1c",
            linestyle="--",
            linewidth=1.0,
            label="timing opt warmup",
        )
        ax.legend(fontsize=8)
    uses_eoc = "m_system_total_kg" in df.columns and df["m_system_total_kg"].notna().any()
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Total mass [kg]")
    ax.set_title(
        "Total gas-path mass vs cycle"
        + (" (end of cycle)" if uses_eoc else " (sum of cycle means)")
    )
    ax.grid(True, alpha=0.35)
    save_figure(fig, path, "NL-CH-19")


def plot_injection_vs_condensate(summary: dict[str, Any], path: Path) -> None:
    """Per-cycle injection in vs condensate out, plus net inventory growth."""
    hist = summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    if "cycle" not in df.columns:
        return
    if "cycle_mass_in_kg" in df.columns:
        m_in = pd.to_numeric(df["cycle_mass_in_kg"], errors="coerce")
    elif "cycle_h2_in_kg" in df.columns and "cycle_o2_in_kg" in df.columns:
        m_in = pd.to_numeric(df["cycle_h2_in_kg"], errors="coerce") + pd.to_numeric(
            df["cycle_o2_in_kg"], errors="coerce"
        )
    else:
        return
    if "cycle_condensate_kg" in df.columns:
        m_out = pd.to_numeric(df["cycle_condensate_kg"], errors="coerce")
    elif "cycle_mass_out_kg" in df.columns:
        m_out = pd.to_numeric(df["cycle_mass_out_kg"], errors="coerce")
    else:
        return
    if "boundary_net_kg" in df.columns:
        m_net = pd.to_numeric(df["boundary_net_kg"], errors="coerce")
    else:
        m_net = m_in - m_out

    scale = 1.0e3  # g/cycle
    fig, axes = plt.subplots(
        3, 1, figsize=figure_size(width=9.0, nrows=3), sharex=True, constrained_layout=True
    )
    ax = axes[0]
    ax.plot(df["cycle"], m_in * scale, "o-", color="#4C72B0", linewidth=1.5, markersize=3, label="Injection in")
    ax.plot(df["cycle"], m_out * scale, "s-", color="#C44E52", linewidth=1.5, markersize=3, label="Condensate out")
    ax.set_ylabel("Mass [g/cycle]")
    ax.set_title("Injected H2+O2 vs condensate removed")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.35)

    ax = axes[1]
    ax.plot(df["cycle"], m_net * scale, "o-", color="#DD8452", linewidth=1.5, markersize=3)
    ax.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax.fill_between(df["cycle"], m_net * scale, 0.0, alpha=0.15, color="#DD8452")
    ax.set_ylabel("Net [g/cycle]")
    ax.set_title("Net = injection - condensate (inventory growth if > 0)")
    ax.grid(True, alpha=0.35)

    ax = axes[2]
    rpm = summary.get("speed_rpm")
    t_cyc = 120.0 / float(rpm) if rpm else None
    plotted = False
    for col, label, color in (
        ("mdot_h2_inj_kg_s", "mdot H2", "#7d3c98"),
        ("mdot_h2_cmd_kg_s", "mdot H2 (cmd)", "#7d3c98"),
        ("mdot_o2_inj_kg_s", "mdot O2", "#2471a3"),
        ("mdot_o2_cmd_kg_s", "mdot O2 (cmd)", "#2471a3"),
    ):
        if col not in df.columns:
            continue
        # Prefer measured *_inj_* over cmd when both present
        if col.endswith("_cmd_kg_s"):
            pref = col.replace("_cmd_kg_s", "_inj_kg_s")
            if pref in df.columns:
                continue
        s = pd.to_numeric(df[col], errors="coerce") * 1.0e3
        if s.notna().any():
            ax.plot(df["cycle"], s, "o-", color=color, linewidth=1.5, markersize=3, label=label)
            plotted = True
    if not plotted and t_cyc is not None:
        if "cycle_h2_in_kg" in df.columns:
            ax.plot(
                df["cycle"],
                pd.to_numeric(df["cycle_h2_in_kg"], errors="coerce") / t_cyc * 1.0e3,
                "o-",
                color="#7d3c98",
                linewidth=1.5,
                markersize=3,
                label="mdot H2",
            )
            plotted = True
        if "cycle_o2_in_kg" in df.columns:
            ax.plot(
                df["cycle"],
                pd.to_numeric(df["cycle_o2_in_kg"], errors="coerce") / t_cyc * 1.0e3,
                "s-",
                color="#2471a3",
                linewidth=1.5,
                markersize=3,
                label="mdot O2",
            )
            plotted = True
    ax.set_xlabel("Cycle")
    ax.set_ylabel("ṁ [g/s]")
    ax.set_title("Injection rates H2 / O2")
    if plotted:
        ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.35)
    save_figure(fig, path, "NL-CH-20")


def plot_flame_speed_burn_duration(result: SimulationResult, path: Path) -> None:
    """Ambient laminar flame speed and Wiebe burn duration vs cycle index."""
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    if "burn_duration_deg" not in df.columns and "laminar_flame_speed_m_per_s" not in df.columns:
        return
    has_sl = "laminar_flame_speed_m_per_s" in df.columns and bool(
        np.isfinite(pd.to_numeric(df["laminar_flame_speed_m_per_s"], errors="coerce")).any()
    )
    n_panels = 1 + int(has_sl)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=figure_size(width=9.5, nrows=n_panels, ncols=1),
        sharex=True,
        constrained_layout=True,
    )
    if n_panels == 1:
        axes = [axes]
    ax_i = 0
    if has_sl:
        ax = axes[ax_i]
        sl = pd.to_numeric(df["laminar_flame_speed_m_per_s"], errors="coerce")
        ax.plot(df["cycle"], sl, "o-", color="#b45309", linewidth=1.4, label="cycle mean")
        for col in sorted(
            c for c in df.columns if c.startswith("SL_cyl") and c.endswith("_m_per_s")
        ):
            y = pd.to_numeric(df[col], errors="coerce")
            if not y.notna().any():
                continue
            ax.plot(
                df["cycle"],
                y,
                ":",
                linewidth=1.0,
                alpha=0.7,
                label=col.replace("_m_per_s", ""),
            )
        ax.axhline(
            0.40,
            color="#6b7280",
            linestyle="--",
            linewidth=1.0,
            label="gasoline ref 0.40 m/s",
        )
        ax.set_ylabel(r"Ambient $S_L$ [m/s]")
        ax.set_title("Laminar flame speed and burn duration vs cycle")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.35)
        ax_i += 1
    ax = axes[ax_i]
    dur = pd.to_numeric(df["burn_duration_deg"], errors="coerce")
    ax.plot(df["cycle"], dur, "o-", color="#0f766e", linewidth=1.4, label="cycle mean")
    for col in sorted(
        c for c in df.columns if c.startswith("burn_duration_cyl") and c.endswith("_deg")
    ):
        y = pd.to_numeric(df[col], errors="coerce")
        if not y.notna().any():
            continue
        ax.plot(
            df["cycle"],
            y,
            ":",
            linewidth=1.0,
            alpha=0.7,
            label=col.replace("_deg", ""),
        )
    ax.set_xlabel("Cycle")
    ax.set_ylabel(r"Burn duration $\Delta\theta$ [deg CA]")
    if not has_sl:
        ax.set_title("Burn duration vs cycle")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.35)
    save_figure(fig, path, "NL-CH-21")


def _autoignition_histories(result: SimulationResult) -> list[dict[str, Any]]:
    """Return last-event autoignition histories (one dict per cylinder)."""
    block = result.summary.get("autoignition") or {}
    raw = block.get("histories") or {}
    out: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for cid in sorted(raw.keys(), key=lambda x: int(x)):
            hist = dict(raw[cid])
            hist.setdefault("cylinder_id", int(cid))
            out.append(hist)
    if out:
        return out
    # Fallback: cylinder.last_autoignition objects still in memory
    for cyl in result.cylinders:
        ai = getattr(cyl, "last_autoignition", None)
        if ai is None:
            continue
        if hasattr(ai, "as_dict"):
            hist = ai.as_dict()
        else:
            continue
        hist["cylinder_id"] = int(cyl.cylinder_id)
        out.append(hist)
    return out


def plot_autoignition_delay(result: SimulationResult, path: Path) -> None:
    """Instantaneous end-gas ignition delay τ vs crank angle (last closed cycle)."""
    histories = _autoignition_histories(result)
    if not histories:
        return
    fig, ax = plt.subplots(figsize=figure_size(width=9.5, nrows=1, ncols=1), constrained_layout=True)
    colours = color_palette(n_colors=max(len(histories), 4))
    any_ai = False
    for i, hist in enumerate(histories):
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        tau = np.asarray(hist.get("tau_s") or [], dtype=float)
        if th.size == 0 or tau.size == 0:
            continue
        tau_plot = np.where(np.isfinite(tau) & (tau > 0.0), tau, np.nan)
        cid = hist.get("cylinder_id", i + 1)
        ax.semilogy(
            th,
            tau_plot,
            color=colours[i % len(colours)],
            linewidth=1.5,
            label=f"cyl {cid}",
        )
        th_ai = hist.get("theta_autoignition_deg")
        if hist.get("autoignition_detected") and th_ai is not None:
            any_ai = True
            ax.axvline(
                float(th_ai),
                color=colours[i % len(colours)],
                linestyle=":",
                linewidth=1.2,
                alpha=0.9,
            )
    model = (result.summary.get("autoignition") or {}).get("model") or ""
    ax.set_xlabel("Crank angle [deg aTDC]")
    ax.set_ylabel(r"Ignition delay $\tau$ [s]")
    ax.set_title(f"End-gas autoignition delay" + (f" ({model})" if model else ""))
    if any_ai:
        ax.plot([], [], "k:", linewidth=1.2, label="autoignition (I=1)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, which="both", alpha=0.35)
    save_figure(fig, path, "NL-CH-25")


def plot_livengood_wu(result: SimulationResult, path: Path) -> None:
    """Cumulative Livengood–Wu integral I vs crank angle (last closed cycle)."""
    histories = _autoignition_histories(result)
    if not histories:
        return
    fig, ax = plt.subplots(figsize=figure_size(width=9.5, nrows=1, ncols=1), constrained_layout=True)
    colours = color_palette(n_colors=max(len(histories), 4))
    any_ai = False
    window_drawn = False
    i_peak = 0.0
    for i, hist in enumerate(histories):
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        I = np.asarray(hist.get("I") or [], dtype=float)
        if th.size == 0 or I.size == 0:
            continue
        cid = hist.get("cylinder_id", i + 1)
        if np.any(np.isfinite(I)):
            i_peak = max(i_peak, float(np.nanmax(I)))
        ax.plot(
            th,
            I,
            color=colours[i % len(colours)],
            linewidth=1.5,
            label=f"cyl {cid}",
        )
        soc = hist.get("wiebe_soc_deg")
        eoc = hist.get("wiebe_eoc_deg")
        if soc is not None and eoc is not None and not window_drawn:
            ax.axvspan(
                float(soc),
                float(eoc),
                color="#94a3b8",
                alpha=0.18,
                zorder=0,
                label="Wiebe burn",
            )
            window_drawn = True
        th_ai = hist.get("theta_autoignition_deg")
        if hist.get("autoignition_detected") and th_ai is not None:
            any_ai = True
            ax.axvline(
                float(th_ai),
                color=colours[i % len(colours)],
                linestyle=":",
                linewidth=1.2,
                alpha=0.9,
            )
            ax.plot(
                float(th_ai),
                1.0,
                marker="o",
                color=colours[i % len(colours)],
                markersize=6,
            )
    ax.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.1, label="I = 1")
    model = (result.summary.get("autoignition") or {}).get("model") or ""
    ax.set_xlabel("Crank angle [deg aTDC]")
    ax.set_ylabel(r"Livengood–Wu integral $I$ [-]")
    ax.set_title("Livengood–Wu knock integral" + (f" ({model})" if model else ""))
    if any_ai:
        ax.plot([], [], "k:", linewidth=1.2, label="autoignition")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.35)
    ax.set_ylim(bottom=0.0, top=max(1.15, i_peak * 1.08 if i_peak > 0.0 else 1.15))
    save_figure(fig, path, "NL-CH-26")


def _cylinder_heat_histories(result: SimulationResult) -> list[dict[str, Any]]:
    block = result.summary.get("cylinder_heat_transfer") or {}
    raw = block.get("histories") or {}
    out: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for cid in sorted(raw.keys(), key=lambda x: int(x)):
            hist = dict(raw[cid])
            hist.setdefault("cylinder_id", int(cid))
            out.append(hist)
    return out


def plot_cylinder_heat_transfer(result: SimulationResult, path: Path) -> None:
    """Cylinder wall heat rate and cumulative heat over the last IVC→EVO event.

    Model convention: ``Q_dot_wall`` is heat rate **into the gas**
    (``h A (T_w − T)``). The upper panel also shows heat **from** the charge
    to the walls as ``−Q_dot`` (positive = loss from cylinder gas).
    """
    histories = _cylinder_heat_histories(result)
    if not histories:
        return
    fig, axes = plt.subplots(
        2,
        1,
        figsize=figure_size(width=9.5, nrows=2, ncols=1),
        sharex=True,
        constrained_layout=True,
    )
    colours = color_palette(n_colors=max(len(histories), 4))
    for i, hist in enumerate(histories):
        th = np.asarray(hist.get("theta_deg") or [], dtype=float)
        qdot = np.asarray(hist.get("Q_dot_wall_W") or [], dtype=float)
        qcum = np.asarray(hist.get("Q_wall_J") or [], dtype=float)
        if th.size == 0 or qdot.size == 0:
            continue
        cid = hist.get("cylinder_id", i + 1)
        c = colours[i % len(colours)]
        # Heat from gas → wall (positive = charge loses heat)
        axes[0].plot(
            th,
            -qdot / 1000.0,
            color=c,
            linewidth=1.5,
            label=f"cyl {cid}",
        )
        if qcum.size == th.size:
            axes[1].plot(
                th,
                -qcum / 1000.0,
                color=c,
                linewidth=1.5,
                label=f"cyl {cid}",
            )
    axes[0].axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel(r"Heat from gas $\to$ wall [kW]")
    axes[0].set_title("Cylinder wall heat transfer (closed cycle, last event)")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(True, alpha=0.35)
    axes[1].axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    axes[1].set_xlabel("Crank angle [deg aTDC]")
    axes[1].set_ylabel(r"Cumulative heat from gas $\to$ wall [kJ]")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(True, alpha=0.35)
    save_figure(fig, path, "NL-CH-27")


def write_combustion_vs_cycle_csv(result: SimulationResult, path: Path) -> Path | None:
    """Write cycle-mean (and per-cylinder) SL / burn duration history."""
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return None
    df = pd.DataFrame(hist)
    cols = [
        "cycle",
        "combustion_events",
        "soc_deg",
        "laminar_flame_speed_m_per_s",
        "burn_duration_deg",
    ]
    cols += sorted(
        c
        for c in df.columns
        if c.startswith("SL_cyl")
        or c.startswith("burn_duration_cyl")
        or c.startswith("soc_cyl")
    )
    keep = [c for c in cols if c in df.columns]
    if "burn_duration_deg" not in keep and "laminar_flame_speed_m_per_s" not in keep:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[:, keep].to_csv(path, index=False)
    return path


def plot_mass_balance(balance: dict[str, Any], path: Path) -> None:
    """Grouped bar: system mass in vs out per cycle."""
    rows = [r for r in balance.get("rows", []) if r["direction"] in ("in", "out")]
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=figure_size(width=9.0), constrained_layout=True)
    barplot_hue(
        data=df,
        x="stream",
        y="mass_kg_cycle",
        hue="direction",
        ax=ax,
        palette={"in": "#1f77b4", "out": "#d62728"},
    )
    ax.set_ylabel("Mass per cycle [kg]")
    ax.set_xlabel("")
    ax.set_title(
        f"System mass ports — net={balance.get('system_net_kg', 0):.3e} kg/cycle "
        f"(rel {balance.get('system_balance_rel', 0):.2e})"
    )
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, path, "NL-CH-15")


def component_cycle_means(result: SimulationResult) -> dict[str, dict[str, Any]]:
    """Cycle-mean P, T, and mass fractions for each gas-path CV (last recorded cycle)."""

    def _from_hist(hist: dict[str, Any] | None, *, y_key: str = "Y") -> dict[str, Any] | None:
        if not hist or not hist.get("P") or not hist.get("T"):
            return None
        P = np.asarray(hist["P"], dtype=float)
        T = np.asarray(hist["T"], dtype=float)
        out: dict[str, Any] = {
            "P_mean_Pa": float(np.mean(P)),
            "P_mean_bar": float(np.mean(P) / 1e5),
            "T_mean_K": float(np.mean(T)),
        }
        if "mass" in hist and hist["mass"]:
            out["m_mean_kg"] = float(np.mean(np.asarray(hist["mass"], dtype=float)))
        Y = hist.get(y_key)
        if isinstance(Y, dict):
            y_mean: dict[str, float] = {}
            for sp, series in Y.items():
                if series:
                    y_mean[sp] = float(np.mean(np.asarray(series, dtype=float)))
            if y_mean:
                out["Y_mean"] = y_mean
        return out

    means: dict[str, dict[str, Any]] = {}
    im = _from_hist(result.intake_manifold_history)
    if im:
        means["intake_manifold"] = im
    em = _from_hist(result.exhaust_manifold_history)
    if em:
        means["exhaust_manifold"] = em
    if result.condenser_history:
        cd = _from_hist(result.condenser_history)
        if cd:
            means["condenser"] = cd
    for c in result.cylinders:
        key = f"cylinder_{c.cylinder_id}"
        # Build a synthetic hist-like dict from cylinder traces
        syn: dict[str, Any] = {
            "P": c.history.get("P", []),
            "T": c.history.get("T", []),
            "mass": c.history.get("mass", []),
            "Y": c.species_history,
        }
        row = _from_hist(syn)
        if row:
            means[key] = row
    return means


def write_component_means_csv(means: dict[str, dict[str, Any]], path: Path) -> None:
    """Flat CSV: one row per component with P/T means and Y_<sp> columns."""
    species: list[str] = []
    for row in means.values():
        for sp in (row.get("Y_mean") or {}):
            if sp not in species:
                species.append(sp)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["component", "P_mean_Pa", "P_mean_bar", "T_mean_K", "m_mean_kg"] + [
            f"Y_{sp}" for sp in species
        ]
        w.writerow(header)
        for name, row in means.items():
            line = [
                name,
                row.get("P_mean_Pa", ""),
                row.get("P_mean_bar", ""),
                row.get("T_mean_K", ""),
                row.get("m_mean_kg", ""),
            ]
            ym = row.get("Y_mean") or {}
            for sp in species:
                line.append(ym.get(sp, ""))
            w.writerow(line)


def diagnostic_report(result: SimulationResult) -> dict[str, Any]:
    report: dict[str, Any] = {"flags": [], "extrema": {}}
    for c in result.cylinders:
        P = np.asarray(c.history["P"], dtype=float)
        T = np.asarray(c.history["T"], dtype=float)
        m = np.asarray(c.history["mass"], dtype=float)
        key = f"cyl{c.cylinder_id}"
        report["extrema"][key] = {
            "P_min_Pa": float(np.min(P)),
            "P_max_Pa": float(np.max(P)),
            "T_min_K": float(np.min(T)),
            "T_max_K": float(np.max(T)),
            "m_min_kg": float(np.min(m)),
            "m_max_kg": float(np.max(m)),
        }
        if np.any(m <= 0):
            report["flags"].append(f"{key}: non-positive mass")
        if np.any(T < 150) or np.any(T > 4000):
            report["flags"].append(f"{key}: unphysical temperature")
        if np.any(~np.isfinite(P)) or np.any(~np.isfinite(T)):
            report["flags"].append(f"{key}: non-finite state")
    for name, hist in (
        ("intake_manifold", result.intake_manifold_history),
        ("exhaust_manifold", result.exhaust_manifold_history),
    ):
        P = np.asarray(hist["P"], dtype=float)
        report["extrema"][name] = {
            "P_min_Pa": float(np.min(P)),
            "P_max_Pa": float(np.max(P)),
            "T_min_K": float(np.min(hist["T"])),
            "T_max_K": float(np.max(hist["T"])),
        }
    if result.condenser_history:
        hist = result.condenser_history
        P = np.asarray(hist["P"], dtype=float)
        report["extrema"]["condenser"] = {
            "P_min_Pa": float(np.min(P)),
            "P_max_Pa": float(np.max(P)),
            "T_min_K": float(np.min(hist["T"])),
            "T_max_K": float(np.max(hist["T"])),
        }
        if hist.get("Y") and "H2O" in hist["Y"] and hist["Y"]["H2O"]:
            y = np.asarray(hist["Y"]["H2O"], dtype=float)
            report["extrema"]["condenser"]["Y_H2O_min"] = float(np.min(y))
            report["extrema"]["condenser"]["Y_H2O_max"] = float(np.max(y))
        report["condensate_kg_last_cycle"] = result.summary.get("condensate_kg_last_cycle")
    if not result.converged:
        report["flags"].append(result.summary.get("warning") or "not converged")
    return report


def export_sweep_point_ca(
    result: SimulationResult,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Lightweight CA archive for one sweep point (no PNG plots).

    Writes ``cycle.csv`` + ``cycle_summary.json`` so the UI can open crank-angle
    plots without re-running the point.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["csv"] = out_dir / "cycle.csv"
    write_cycle_csv(result, paths["csv"])
    summary = dict(result.summary)
    # Keep closed-cycle trajectories (tau / I_knock / zone T) for plot markers.
    if "cylinders" not in summary and result.cylinders:
        cyl_traj = []
        for cyl in result.cylinders:
            entry: dict[str, Any] = {"cylinder_id": int(cyl.cylinder_id)}
            if cyl.closed_trajectory:
                entry["closed_trajectory"] = cyl.closed_trajectory
            cyl_traj.append(entry)
        if cyl_traj:
            summary["cylinders"] = cyl_traj
    paths["summary"] = out_dir / "cycle_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    try:
        perf = engine_performance(result)
        paths["performance"] = out_dir / "engine_performance.json"
        paths["performance"].write_text(json.dumps(perf, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass
    return paths


def export_all(
    result: SimulationResult,
    out_dir: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    def _log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Exporting results -> {out_dir}")
    paths: dict[str, Path] = {}
    paths["csv"] = out_dir / "cycle.csv"
    write_cycle_csv(result, paths["csv"])
    _log("  wrote cycle.csv")
    if result.boundary_history:
        paths["boundary_stations"] = out_dir / "boundary_stations.csv"
        write_boundary_stations_csv(result, paths["boundary_stations"])
        _log("  wrote boundary_stations.csv")
        station_means = boundary_station_means(result)
        paths["boundary_station_means"] = out_dir / "boundary_station_means.csv"
        write_boundary_station_means_csv(station_means, paths["boundary_station_means"])
        _log("  wrote boundary_station_means.csv")
    else:
        station_means = []
    paths["pressure"] = out_dir / "pressure_traces.png"
    plot_pressure_traces(result, paths["pressure"])
    paths["manifold_pressure"] = out_dir / "manifold_pressure.png"
    plot_manifold_pressure(result, paths["manifold_pressure"])
    paths["convergence"] = out_dir / "convergence.png"
    plot_convergence(result, paths["convergence"])
    paths["system_mass_total"] = out_dir / "system_mass_total.png"
    plot_system_mass_total(result.summary, paths["system_mass_total"])
    paths["injection_vs_condensate"] = out_dir / "injection_vs_condensate.png"
    plot_injection_vs_condensate(result.summary, paths["injection_vs_condensate"])
    if any(
        ("burn_duration_deg" in e) or ("laminar_flame_speed_m_per_s" in e)
        for e in (result.convergence_history or [])
    ):
        paths["flame_speed_burn_duration"] = out_dir / "flame_speed_burn_duration.png"
        plot_flame_speed_burn_duration(result, paths["flame_speed_burn_duration"])
        csv_path = write_combustion_vs_cycle_csv(
            result, out_dir / "combustion_vs_cycle.csv"
        )
        if csv_path is not None:
            paths["combustion_vs_cycle"] = csv_path
    if (result.summary.get("autoignition") or {}).get("enabled") and _autoignition_histories(
        result
    ):
        paths["autoignition_delay"] = out_dir / "autoignition_delay.png"
        plot_autoignition_delay(result, paths["autoignition_delay"])
        paths["livengood_wu"] = out_dir / "livengood_wu.png"
        plot_livengood_wu(result, paths["livengood_wu"])
        _log("  wrote autoignition delay / Livengood–Wu plots")
    if _cylinder_heat_histories(result):
        paths["cylinder_heat_transfer"] = out_dir / "cylinder_heat_transfer.png"
        plot_cylinder_heat_transfer(result, paths["cylinder_heat_transfer"])
        _log("  wrote cylinder wall heat-transfer plot")
    _log("  wrote pressure / manifold / convergence / mass-balance plots")
    paths["mass_temp"] = out_dir / "mass_temperature.png"
    plot_mass_temperature(result, paths["mass_temp"])
    paths["mdot"] = out_dir / "valve_mdot.png"
    plot_valve_mdot(result, paths["mdot"])
    paths["pv"] = out_dir / "pv_diagram.png"
    plot_pv_diagram(result, paths["pv"])
    _log("  wrote mass-T / mdot / PV plots")
    paths["compositions"] = out_dir / "compositions.png"
    plot_compositions(result, paths["compositions"])
    paths["composition_stack"] = out_dir / "composition_stack.png"
    plot_composition_stack(result, paths["composition_stack"])
    if result.condenser_history:
        paths["condensate"] = out_dir / "condensate_mdot.png"
        plot_condensate(result, paths["condensate"])
    if result.injection_history and any(
        k != "theta" for k in result.injection_history
    ):
        paths["injection"] = out_dir / "injection_mdot.png"
        plot_injection_mdot(result, paths["injection"])
    paths["events"] = out_dir / "four_cylinder_event_diagram.png"
    plot_four_cylinder_event_diagram(result.cfg, paths["events"])
    paths["layout"] = out_dir / "engine_layout.png"
    plot_engine_layout(result.cfg, paths["layout"])
    if result.summary.get("mode") == "fired" or getattr(result.cfg, "combustion_placeholder", None):
        wp = resolve_run_wiebe_params(result=result)
        paths["wiebe"] = out_dir / "wiebe_mfb.png"
        plot_wiebe_mfb(
            wiebe_a=wp["wiebe_a"],
            wiebe_m=wp["wiebe_m"],
            soc_deg=wp["soc_deg"],
            duration_deg=wp["duration_deg"],
            output_path=paths["wiebe"],
            combustion_efficiency=wp["combustion_efficiency"],
            fuel_mass_kg=wp["fuel_mass_kg"],
            LHV_J_per_kg=wp["LHV_J_per_kg"],
            param_source=wp["param_source"],
            combustion_duration_model=wp["combustion_duration_model"],
            title_note=(
                f"cycle {wp['last_cycle']}"
                if wp.get("last_cycle") is not None
                else ""
            ),
        )

    # Work metrics
    V_d = result.cylinders[0].geometry.displacement_m3
    works = []
    for c in result.cylinders:
        P = np.asarray(c.history["P"])
        V = np.asarray(c.history["V"])
        # Closed-loop ∮ P dV for last cycle trace
        W = float(np.trapezoid(P, V))
        works.append(W)
    imep = [W / V_d for W in works]
    diag = diagnostic_report(result)
    means = component_cycle_means(result)
    balance = mass_flow_balance(result)
    perf = engine_performance(result)
    summary = dict(result.summary)
    summary.update(
        {
            "indicated_work_J": perf["indicated_work_J_per_cyl"],
            "IMEP_Pa": perf["IMEP_Pa_per_cyl"],
            "diagnostics": diag,
            "component_means": means,
            "boundary_station_means": station_means,
            "mass_flow_balance": balance,
            "engine_performance": perf,
            "converged": result.converged,
            "cycles_run": result.cycles_run,
            "max_rel_state_diff": result.max_rel_state_diff,
            "indicated_power_kW": perf["indicated_power_kW"],
            "brake_power_est_kW": perf["brake_power_est_kW"],
            "electric_power_est_kW": perf["electric_power_est_kW"],
            "IMEP_bar_mean": perf["IMEP_bar_mean"],
            "CMEP_bar_mean": perf["CMEP_bar_mean"],
            "PMEP_bar_mean": perf["PMEP_bar_mean"],
            "FMEP_bar_mean": perf["FMEP_bar_mean"],
            "BMEP_bar_mean": perf["BMEP_bar_mean"],
            "brake_torque_Nm": perf["brake_torque_Nm"],
            "system_total_mass_kg": perf["system_total_mass_kg"],
            "mechanical_efficiency": perf["mechanical_efficiency"],
            "eta_indicated_thermal": perf["eta_indicated_thermal"],
            "eta_brake_thermal": perf["eta_brake_thermal"],
        }
    )
    if "o2_mass_pct" in result.summary:
        summary["o2_mass_pct"] = result.summary["o2_mass_pct"]
        perf = dict(summary["engine_performance"])
        perf["o2_mass_pct"] = result.summary["o2_mass_pct"]
        summary["engine_performance"] = perf

    # Persist converged CV state for the next run (not embedded in cycle_summary).
    snap = summary.pop("hot_start_snapshot", None)
    if snap is None:
        snap = result.summary.get("hot_start_snapshot")
    save_hs = bool(getattr(result.cfg.numerics, "save_hot_start", True))
    if save_hs and isinstance(snap, dict):
        from noble_loop.hot_start import DEFAULT_SNAPSHOT_NAME, save_snapshot

        paths["hot_start"] = save_snapshot(out_dir / DEFAULT_SNAPSHOT_NAME, snap)
        _log(f"  wrote {DEFAULT_SNAPSHOT_NAME}")

    paths["summary"] = out_dir / "cycle_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["diagnostic_report"] = out_dir / "diagnostic_report.json"
    paths["diagnostic_report"].write_text(json.dumps(diag, indent=2), encoding="utf-8")
    if means:
        paths["component_means"] = out_dir / "component_means.csv"
        write_component_means_csv(means, paths["component_means"])
    paths["mass_balance"] = out_dir / "mass_flow_balance.csv"
    write_mass_balance_csv(balance, paths["mass_balance"])
    paths["mass_balance_plot"] = out_dir / "mass_flow_balance.png"
    plot_mass_balance(balance, paths["mass_balance_plot"])
    from noble_loop.mass_balance import export_mass_balance

    paths.update(export_mass_balance(result, out_dir))
    from noble_loop.mass_balance import export_mass_balance_sankey
    from noble_loop.energy_balance import export_energy_balance

    paths.update(export_mass_balance_sankey(result, out_dir, mass_flow=balance))
    paths.update(export_energy_balance(result, out_dir, performance=perf, mass_flow=balance))
    paths["engine_kpis"] = out_dir / "engine_kpis.png"
    plot_engine_kpis(perf, paths["engine_kpis"])
    paths["performance"] = out_dir / "engine_performance.json"
    paths["performance"].write_text(json.dumps(perf, indent=2), encoding="utf-8")
    _log(
        f"Export complete | indicated power {perf.get('indicated_power_kW', 0):.2f} kW | "
        f"{len(paths)} artifacts"
    )
    return paths


def run_and_export(
    config_path: Path,
    out_dir: Path,
    *,
    mode: str = "motored",
    progress: Callable[[str], None] | None = None,
) -> SimulationResult:
    def _log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    _log(f"Loading config {config_path}")
    eng = Engine(load_config(config_path), mode=mode)
    _log(f"Engine built | mode={mode}")
    result = eng.run(progress=progress)
    export_all(result, out_dir, progress=progress)
    return result


def cli_event_plot(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate event diagram / run simulation")
    parser.add_argument("--config", type=Path, default=Path("config/conventional_engine.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/four_cylinder_event_diagram.png"))
    parser.add_argument("--run", choices=["none", "motored", "fired"], default="none")
    parser.add_argument("--out-dir", type=Path, default=Path("results/latest"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    plot_four_cylinder_event_diagram(cfg, args.output)
    print(f"Wrote event diagram: {args.output.resolve()}")
    if args.run != "none":
        result = run_and_export(args.config, args.out_dir, mode=args.run)
        print(json.dumps({k: result.summary[k] for k in (
            "converged", "cycles_run", "mass_residual_rel", "energy_residual_rel", "warning"
        ) if k in result.summary}, indent=2))


if __name__ == "__main__":
    cli_event_plot()
