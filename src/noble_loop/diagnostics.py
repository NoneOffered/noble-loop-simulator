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

sns.set_theme(style="whitegrid", context="notebook")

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

    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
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
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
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
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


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
) -> Path:
    """Plot x_b, burn rate, and heat-release rate dQ/dθ (one-zone Wiebe).

    Also writes a small JSON next to the PNG confirming HRR is *not* a delta
    impulse (spread over ``duration_deg``).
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

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    axes[0].plot(th, xb, "b-")
    axes[0].axvline(soc_deg, color="k", ls="--", lw=0.8, label="SOC")
    axes[0].axvline(law.eoc_deg(), color="k", ls=":", lw=0.8, label="EOC")
    axes[0].set_ylabel(r"$x_b$")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("One-zone Wiebe MFB (not two-zone)")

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
    fig.suptitle(
        rf"Wiebe HRR — $a={wiebe_a}$, $m={wiebe_m}$, $\Delta\theta_b={duration_deg}^\circ$"
        + (r" — WARNING: near-instantaneous" if instant else r" — distributed (not a delta)")
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    check = {
        "model": "one_zone_wiebe_mfb",
        "two_zone": False,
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
            header += [f"P_cyl{cid}_Pa", f"T_cyl{cid}_K", f"m_cyl{cid}_kg", f"mdot_int{cid}", f"mdot_exh{cid}"]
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
                row += [
                    c.history["P"][i],
                    c.history["T"][i],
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
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    sns.lineplot(data=df, x="theta", y="P_bar", hue="series", ax=ax, linewidth=1.4, legend="full")
    _mark_tdc_bdc(ax, period)
    ax.set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    ax.set_ylabel("Pressure [bar]")
    ax.set_xlim(0.0, period)
    ax.legend(ncol=3, fontsize=8, title=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_manifold_pressure(result: SimulationResult, path: Path) -> None:
    """Cycle-mean manifold pressures vs cycle index (convergence diagnostic)."""
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    if "P_em_mean_bar" not in df.columns:
        return
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        cyc = int(r["cycle"])
        rows.append({"cycle": cyc, "P_bar": float(r["P_im_mean_bar"]), "series": "Intake mean"})
        rows.append({"cycle": cyc, "P_bar": float(r["P_em_mean_bar"]), "series": "Exhaust mean"})
        if "P_cd_mean_bar" in r and np.isfinite(r["P_cd_mean_bar"]):
            rows.append({"cycle": cyc, "P_bar": float(r["P_cd_mean_bar"]), "series": "Condenser mean"})
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    sns.lineplot(
        data=pd.DataFrame(rows),
        x="cycle",
        y="P_bar",
        hue="series",
        marker="o",
        ax=ax,
        linewidth=1.5,
        legend="full",
    )
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Cycle-mean pressure [bar]")
    ax.set_title("Manifold cycle-mean pressures (convergence)")
    ax.legend(title=None, fontsize=8)
    ax.grid(True, alpha=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(result: SimulationResult, path: Path) -> None:
    """Cycle-to-cycle convergence: state diff, residuals, and mean pressures."""
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return
    df = pd.DataFrame(hist)
    tol = float(
        result.summary.get("convergence_tol")
        or getattr(result.cfg.numerics, "convergence_rel_tol", 5e-3)
    )
    n_panels = 3 if "P_em_mean_bar" in df.columns else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(9.5, 3.0 * n_panels), sharex=True, constrained_layout=True)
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

    if n_panels >= 3:
        ax = axes[2]
        ax.plot(df["cycle"], df["P_im_mean_bar"], "o-", label="IM mean", linewidth=1.4)
        ax.plot(df["cycle"], df["P_em_mean_bar"], "s-", label="EM mean", linewidth=1.4)
        if "P_cd_mean_bar" in df.columns:
            ax.plot(df["cycle"], df["P_cd_mean_bar"], "^-", label="Condenser mean", linewidth=1.4)
        ax.set_ylabel("Cycle-mean P [bar]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)

    axes[-1].set_xlabel("Cycle")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    sns.lineplot(data=pd.DataFrame(mass_rows), x="theta", y="mass", hue="series", ax=axes[0], linewidth=1.3)
    sns.lineplot(data=pd.DataFrame(temp_rows), x="theta", y="T", hue="series", ax=axes[1], linewidth=1.3)
    for ax in axes:
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
        ax.legend(ncol=4, fontsize=8, title=None)
    axes[0].set_ylabel("Mass [kg]")
    axes[1].set_ylabel("Temperature [K]")
    axes[1].set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_valve_mdot(result: SimulationResult, path: Path) -> None:
    period = float(result.cfg.engine.cycle_degrees)
    n_cyl = len(result.cylinders)
    fig, axes = plt.subplots(n_cyl, 1, figsize=(10, 2.2 * n_cyl), sharex=True, constrained_layout=True)
    if n_cyl == 1:
        axes = [axes]
    for ax, c in zip(axes, result.cylinders):
        rows = []
        for th, mi, me in zip(c.history["theta_global"], c.history["mdot_int"], c.history["mdot_exh"]):
            rows.append({"theta": th, "mdot": float(mi), "flow": "Intake→cyl"})
            rows.append({"theta": th, "mdot": float(me), "flow": "Cyl→exh"})
        sns.lineplot(data=pd.DataFrame(rows), x="theta", y="mdot", hue="flow", ax=ax, linewidth=1.2)
        _mark_tdc_bdc(ax, period)
        ax.set_ylabel(f"Cyl {c.cylinder_id}\nmdot [kg/s]")
        ax.set_xlim(0.0, period)
        ax.legend(fontsize=8, title=None)
    axes[-1].set_xlabel("Global crank angle [deg] (cyl-1 TDC @ 0° / 360°)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pv_diagram(result: SimulationResult, path: Path) -> None:
    """P–V loops in crank-angle order (do not use seaborn lineplot on V).

    Seaborn lineplot groups/aggregates by x; a cycle revisits each V twice
    (compression + expansion), which produces fake CI bands and criss-cross
    chords through the loop interior.
    """
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    colors = sns.color_palette("deep", n_colors=max(len(result.cylinders), 1))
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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compositions(result: SimulationResult, path: Path) -> None:
    """Mass-fraction histories for cylinders and manifolds (Seaborn)."""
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
    # Prefer locations that actually vary or carry meaningful mass fractions
    locations = list(dict.fromkeys(df["location"]))
    g = sns.relplot(
        data=df,
        x="theta",
        y="Y",
        hue="species",
        col="location",
        col_wrap=min(3, len(locations)),
        kind="line",
        height=3.2,
        aspect=1.35,
        linewidth=1.3,
        facet_kws={"sharey": False},
    )
    g.set_axis_labels("Global crank angle [deg]", "Mass fraction Y [-]")
    g.set_titles("{col_name}")
    if getattr(g, "legend", None) is not None:
        g.legend.set_title("Species")
    elif g._legend is not None:
        g._legend.set_title("Species")
    for ax in g.axes.flat:
        if ax is None:
            continue
        _mark_tdc_bdc(ax, period)
        ax.set_xlim(0.0, period)
        ax.set_ylim(bottom=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    g.savefig(path, dpi=150)
    plt.close(g.fig)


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

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.0 * len(panels)), sharex=True, constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]
    palette = sns.color_palette("tab10", n_colors=len(species))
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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_condensate(result: SimulationResult, path: Path) -> None:
    """Liquid water knockout rate from the condenser."""
    cd = result.condenser_history
    if not cd or "mdot_condensate" not in cd:
        return
    period = float(result.cfg.engine.cycle_degrees)
    rows = [
        {"theta": float(th), "mdot": float(m)}
        for th, m in zip(cd["theta"], cd["mdot_condensate"])
    ]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    sns.lineplot(data=pd.DataFrame(rows), x="theta", y="mdot", ax=ax, color="#1f4e79", linewidth=1.4)
    _mark_tdc_bdc(ax, period)
    ax.set_xlim(0.0, period)
    ax.set_xlabel("Global crank angle [deg]")
    ax.set_ylabel("Condensate ṁ [kg/s]")
    ax.set_title("Exhaust condenser — liquid H2O knockout")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    sns.lineplot(data=pd.DataFrame(rows), x="theta", y="mdot", hue="injector", ax=ax, linewidth=1.4)
    _mark_tdc_bdc(ax, period)
    ax.set_xlim(0.0, period)
    ax.set_xlabel("Global crank angle [deg]")
    ax.set_ylabel("Injection ṁ [kg/s]")
    ax.set_title("Injector mass flow")
    ax.legend(title=None, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    imeps: list[float] = []
    p_peak: list[float] = []
    t_peak: list[float] = []
    for c in result.cylinders:
        P = np.asarray(c.history["P"], dtype=float)
        V = np.asarray(c.history["V"], dtype=float)
        # Indicated work on piston: ∮ P dV over the recorded cycle
        W = float(np.trapezoid(P, V))
        works.append(W)
        imeps.append(W / V_d)
        p_peak.append(float(np.max(P)))
        t_peak.append(float(np.max(c.history["T"])))

    W_total = float(sum(works))
    # Fired engines should produce positive ∮PdV; if sign is inverted, flip for reporting
    sign = 1.0 if W_total >= 0.0 else -1.0
    works_p = [sign * w for w in works]
    W_total_p = sign * W_total
    imeps_p = [w / V_d for w in works_p]

    P_indicated_W = W_total_p * cycle_rate_Hz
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

    # Generation estimate (not modeled physics — assumed drivetrain/generator)
    eta_mech = 0.88  # friction / auxiliaries
    eta_gen = 0.94  # generator / inverter
    P_brake_W = eta_mech * P_indicated_W
    P_electric_W = eta_gen * P_brake_W

    return {
        "speed_rpm": rpm,
        "cycle_period_s": t_cyc,
        "cycle_rate_Hz": cycle_rate_Hz,
        "displacement_m3_per_cyl": V_d,
        "displacement_m3_total": V_d_total,
        "indicated_work_J_per_cyl": works_p,
        "indicated_work_J_total": W_total_p,
        "IMEP_Pa_per_cyl": imeps_p,
        "IMEP_Pa_mean": imep_mean,
        "IMEP_bar_mean": imep_mean / 1e5,
        "P_peak_Pa_per_cyl": p_peak,
        "T_peak_K_per_cyl": t_peak,
        "fuel_mass_kg_cycle": m_fuel,
        "fuel_mass_injected_kg_cycle": m_fuel_injected,
        "fuel_mass_burned_kg_cycle": m_fuel_burned,
        "fuel_LHV_J_per_kg": LHV,
        "combustion_efficiency": eta_c,
        "Q_fuel_J_cycle": Q_fuel,
        "Q_released_J_cycle": Q_released,
        "eta_indicated_thermal": eta_indicated,
        "eta_on_LHV_no_eta_c": eta_on_LHV,
        "eta_on_heat_released": eta_on_released,
        "eta_vs_injected_fuel": eta_vs_injected,
        "efficiency_anomalous": anomalous,
        "ISFC_g_per_kWh": isfc_g_per_kWh,
        "volumetric_efficiency_mean": ve_mean,
        "indicated_power_W": P_indicated_W,
        "indicated_power_kW": P_indicated_W / 1000.0,
        "assumed_eta_mechanical": eta_mech,
        "assumed_eta_generator": eta_gen,
        "brake_power_est_kW": P_brake_W / 1000.0,
        "electric_power_est_kW": P_electric_W / 1000.0,
        "notes": (
            "eta_i = oint(P dV) / Q_comb; Q_comb = eta_c*m_H2_burned*LHV (bookkeeping). "
            "Burn chemistry updates Cantera composition without adding LHV again to U. "
            "Indicated power = W*(rpm/120). Brake/electric use assumed eta_mech*eta_gen."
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
    """Bar/KPI figure: IMEP, efficiency, power (indicated + generation estimate)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)

    # 1) IMEP per cylinder
    ax = axes[0]
    imeps = [p / 1e5 for p in perf.get("IMEP_Pa_per_cyl", [])]
    labels = [f"Cyl {i+1}" for i in range(len(imeps))]
    sns.barplot(x=labels, y=imeps, ax=ax, color="#3d6b8c")
    ax.axhline(perf.get("IMEP_bar_mean", 0.0), color="#111", linestyle="--", linewidth=1.0)
    ax.set_ylabel("IMEP [bar]")
    ax.set_title("Indicated mean effective pressure")
    ax.set_xlabel("")

    # 2) Efficiencies [%]
    ax = axes[1]
    eff_names = ["η_i", "η on Q_rel", "η_c", "VE"]
    eff_vals = [
        100.0 * float(perf.get("eta_indicated_thermal") or 0.0),
        100.0 * float(perf.get("eta_on_heat_released") or 0.0),
        100.0 * float(perf.get("combustion_efficiency") or 0.0),
        100.0 * float(perf.get("volumetric_efficiency_mean") or 0.0)
        if np.isfinite(perf.get("volumetric_efficiency_mean", float("nan")))
        else 0.0,
    ]
    sns.barplot(x=eff_names, y=eff_vals, ax=ax, color="#6a8f71")
    ax.set_ylabel("[%]")
    ax.set_title("Efficiencies")
    ax.tick_params(axis="x", rotation=20)

    # 3) Power cascade
    ax = axes[2]
    p_names = ["Indicated", "Brake (est.)", "Electric (est.)"]
    p_vals = [
        float(perf.get("indicated_power_kW") or 0.0),
        float(perf.get("brake_power_est_kW") or 0.0),
        float(perf.get("electric_power_est_kW") or 0.0),
    ]
    sns.barplot(x=p_names, y=p_vals, ax=ax, color="#8b6b4a")
    ax.set_ylabel("Power [kW]")
    ax.set_title(f"Power @ {perf.get('speed_rpm', 0):.0f} rpm")
    ax.tick_params(axis="x", rotation=15)

    fig.suptitle(
        f"Engine KPIs — Ẇ_i={perf.get('indicated_power_kW', 0):.2f} kW, "
        f"η_i={100*float(perf.get('eta_indicated_thermal') or 0):.1f}%, "
        f"ISFC={perf.get('ISFC_g_per_kWh', float('nan')):.0f} g/kWh",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mass_balance(balance: dict[str, Any], path: Path) -> None:
    """Grouped bar: system mass in vs out per cycle."""
    rows = [r for r in balance.get("rows", []) if r["direction"] in ("in", "out")]
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    sns.barplot(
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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    paths["pressure"] = out_dir / "pressure_traces.png"
    plot_pressure_traces(result, paths["pressure"])
    paths["manifold_pressure"] = out_dir / "manifold_pressure.png"
    plot_manifold_pressure(result, paths["manifold_pressure"])
    paths["convergence"] = out_dir / "convergence.png"
    plot_convergence(result, paths["convergence"])
    _log("  wrote pressure / manifold / convergence plots")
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
        cp = result.cfg.combustion_placeholder
        # Representative trapped fuel for HRR scale (φ / (φ+AFR) · mean trapped mass)
        trapped = result.summary.get("trapped_mass_kg") or [5e-4]
        m_trap = float(np.mean(trapped))
        phi = cp.equivalence_ratio
        afr = cp.stoichiometric_AFR
        m_fuel = m_trap * phi / (phi + afr)
        paths["wiebe"] = out_dir / "wiebe_mfb.png"
        plot_wiebe_mfb(
            wiebe_a=cp.wiebe_a,
            wiebe_m=cp.wiebe_m,
            soc_deg=cp.start_of_combustion_deg,
            duration_deg=cp.duration_deg,
            output_path=paths["wiebe"],
            combustion_efficiency=cp.combustion_efficiency,
            fuel_mass_kg=m_fuel,
            LHV_J_per_kg=cp.LHV_J_per_kg,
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
            "mass_flow_balance": balance,
            "engine_performance": perf,
            "converged": result.converged,
            "cycles_run": result.cycles_run,
            "max_rel_state_diff": result.max_rel_state_diff,
            "indicated_power_kW": perf["indicated_power_kW"],
            "electric_power_est_kW": perf["electric_power_est_kW"],
            "eta_indicated_thermal": perf["eta_indicated_thermal"],
        }
    )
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
