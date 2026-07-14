"""Diagnostic plots and machine-readable exports for simulation results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from noble_loop.config import SimulatorConfig, load_config
from noble_loop.crankshaft import Crankshaft
from noble_loop.engine import Engine, SimulationResult
from noble_loop.valve import CylinderValves, Valve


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


def write_cycle_csv(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Align on cyl 1 global angle
    c1 = next(c for c in result.cylinders if c.cylinder_id == 1)
    n = len(c1.history["theta_global"])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["theta_global_deg"]
        for c in result.cylinders:
            cid = c.cylinder_id
            header += [f"P_cyl{cid}_Pa", f"T_cyl{cid}_K", f"m_cyl{cid}_kg", f"mdot_int{cid}", f"mdot_exh{cid}"]
        header += ["P_im_Pa", "P_em_Pa"]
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
            row += [
                result.intake_manifold_history["P"][i],
                result.exhaust_manifold_history["P"][i],
            ]
            w.writerow(row)


def plot_pressure_traces(result: SimulationResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for c in result.cylinders:
        ax.plot(c.history["theta_global"], np.asarray(c.history["P"]) / 1e5, label=f"Cyl {c.cylinder_id}")
    ax.plot(
        result.intake_manifold_history["theta"],
        np.asarray(result.intake_manifold_history["P"]) / 1e5,
        "k--",
        label="Intake manifold",
    )
    ax.plot(
        result.exhaust_manifold_history["theta"],
        np.asarray(result.exhaust_manifold_history["P"]) / 1e5,
        "k:",
        label="Exhaust manifold",
    )
    ax.set_xlabel("Global crank angle [deg]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mass_temperature(result: SimulationResult, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for c in result.cylinders:
        axes[0].plot(c.history["theta_global"], c.history["mass"], label=f"Cyl {c.cylinder_id}")
        axes[1].plot(c.history["theta_global"], c.history["T"], label=f"Cyl {c.cylinder_id}")
    axes[0].set_ylabel("Mass [kg]")
    axes[1].set_ylabel("Temperature [K]")
    axes[1].set_xlabel("Global crank angle [deg]")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_valve_mdot(result: SimulationResult, path: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    for ax, c in zip(axes, result.cylinders):
        ax.plot(c.history["theta_global"], c.history["mdot_int"], label="Intake→cyl")
        ax.plot(c.history["theta_global"], c.history["mdot_exh"], label="Cyl→exh")
        ax.set_ylabel(f"Cyl {c.cylinder_id}\nmdot [kg/s]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Global crank angle [deg]")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pv_diagram(result: SimulationResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for c in result.cylinders:
        ax.plot(np.asarray(c.history["V"]) * 1e6, np.asarray(c.history["P"]) / 1e5, label=f"Cyl {c.cylinder_id}")
    ax.set_xlabel("Volume [cm³]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    if not result.converged:
        report["flags"].append(result.summary.get("warning") or "not converged")
    return report


def export_all(result: SimulationResult, out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["csv"] = out_dir / "cycle.csv"
    write_cycle_csv(result, paths["csv"])
    paths["pressure"] = out_dir / "pressure_traces.png"
    plot_pressure_traces(result, paths["pressure"])
    paths["mass_temp"] = out_dir / "mass_temperature.png"
    plot_mass_temperature(result, paths["mass_temp"])
    paths["mdot"] = out_dir / "valve_mdot.png"
    plot_valve_mdot(result, paths["mdot"])
    paths["pv"] = out_dir / "pv_diagram.png"
    plot_pv_diagram(result, paths["pv"])
    paths["events"] = out_dir / "four_cylinder_event_diagram.png"
    plot_four_cylinder_event_diagram(result.cfg, paths["events"])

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
    summary = dict(result.summary)
    summary.update(
        {
            "indicated_work_J": works,
            "IMEP_Pa": imep,
            "diagnostics": diag,
            "converged": result.converged,
            "cycles_run": result.cycles_run,
            "max_rel_state_diff": result.max_rel_state_diff,
        }
    )
    paths["summary"] = out_dir / "cycle_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["diagnostic_report"] = out_dir / "diagnostic_report.json"
    paths["diagnostic_report"].write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return paths


def run_and_export(
    config_path: Path,
    out_dir: Path,
    *,
    mode: str = "motored",
) -> SimulationResult:
    eng = Engine(load_config(config_path), mode=mode)
    result = eng.run()
    export_all(result, out_dir)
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
