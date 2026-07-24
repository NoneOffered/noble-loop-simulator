"""Results and chart data endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

router = APIRouter()


def _resolve_dir(request: Request, out_dir: str | None) -> Path:
    root: Path = request.app.state.repo_root
    if out_dir:
        p = Path(out_dir)
    else:
        from noble_loop.api.routes.project import _get_project

        proj = _get_project()
        if not proj.last_results_dir:
            p = root / "results" / "ui_run"
        else:
            p = Path(proj.last_results_dir)
    if not p.is_absolute():
        p = root / p
    return p


@router.get("/summary")
def get_summary(request: Request, out_dir: str | None = None) -> dict[str, Any]:
    d = _resolve_dir(request, out_dir)
    summary_path = d / "cycle_summary.json"
    perf_path = d / "engine_performance.json"
    diag_path = d / "diagnostic_report.json"
    out: dict[str, Any] = {"out_dir": str(d), "exists": d.exists()}
    if summary_path.exists():
        out["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    if perf_path.exists():
        out["performance"] = json.loads(perf_path.read_text(encoding="utf-8"))
    if diag_path.exists():
        out["diagnostic"] = json.loads(diag_path.read_text(encoding="utf-8"))
    # Attach mass/energy Sankey payloads when available (or rebuildable)
    balances = _load_balances(d)
    if balances is not None:
        out["balances"] = balances
    return out


def _load_balances(d: Path) -> dict[str, Any] | None:
    """Load or rebuild mass/energy Sankey payloads from an export directory."""
    out: dict[str, Any] = {}
    mass_path = d / "mass_balance_sankey.json"
    energy_path = d / "energy_balance.json"
    summary_path = d / "cycle_summary.json"
    mb_summary_path = d / "mass_balance_summary.json"
    perf_path = d / "engine_performance.json"

    if mass_path.exists():
        out["mass"] = json.loads(mass_path.read_text(encoding="utf-8"))
    elif summary_path.exists():
        from noble_loop.mass_balance import build_mass_sankey

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        flow = summary.get("mass_flow_balance") or {}
        species: dict[str, Any] = {}
        if mb_summary_path.exists():
            species = json.loads(mb_summary_path.read_text(encoding="utf-8"))
        elif flow:
            species = {"last_cycle": {}}
        if flow:
            out["mass"] = {
                "summary": species,
                "mass_flow": {
                    "system_mass_in_kg": flow.get("system_mass_in_kg"),
                    "system_mass_out_kg": flow.get("system_mass_out_kg"),
                    "system_net_kg": flow.get("system_net_kg"),
                    "system_balance_rel": flow.get("system_balance_rel"),
                    "valve_intake_sum_kg": flow.get("valve_intake_sum_kg"),
                    "valve_exhaust_sum_kg": flow.get("valve_exhaust_sum_kg"),
                    "rows": flow.get("rows"),
                },
                "sankey": build_mass_sankey(mass_flow=flow, species_summary=species),
            }

    if energy_path.exists():
        payload = json.loads(energy_path.read_text(encoding="utf-8"))
        # Re-stamp Sankey from ledger so conservation fixes apply to older exports
        ledger = payload.get("ledger")
        if isinstance(ledger, dict):
            from noble_loop.energy_balance import build_energy_sankey

            payload = dict(payload)
            payload["sankey"] = build_energy_sankey(ledger)
        out["energy"] = payload
    else:
        perf: dict[str, Any] | None = None
        if perf_path.exists():
            perf = json.loads(perf_path.read_text(encoding="utf-8"))
        elif summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            perf = summary.get("engine_performance") or None
        if perf:
            from noble_loop.energy_balance import build_energy_ledger, build_energy_sankey

            summary = {}
            flow = {}
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                flow = summary.get("mass_flow_balance") or {}
            ledger = build_energy_ledger(performance=perf, mass_flow=flow, summary=summary)
            out["energy"] = {"ledger": ledger, "sankey": build_energy_sankey(ledger)}

    return out or None


@router.get("/balances")
def get_balances(request: Request, out_dir: str | None = None) -> dict[str, Any]:
    """Mass and energy balance ledgers + Plotly Sankey payloads for the last run."""
    d = _resolve_dir(request, out_dir)
    out: dict[str, Any] = {"out_dir": str(d), "exists": d.exists()}
    balances = _load_balances(d)
    if balances is None:
        raise HTTPException(
            404,
            f"No balance artifacts in {d}. Run a single-case simulation first "
            "(export writes energy_balance.json / mass_balance_sankey.json).",
        )
    out.update(balances)
    return out


@router.get("/cycle.csv")
def get_cycle_csv(
    request: Request,
    out_dir: str | None = None,
    columns: str | None = Query(
        default=None,
        description="Comma-separated column subset",
    ),
) -> dict[str, Any]:
    d = _resolve_dir(request, out_dir)
    path = d / "cycle.csv"
    if not path.exists():
        raise HTTPException(404, f"No cycle.csv in {d}")
    df = pd.read_csv(path)
    if columns:
        cols = [c.strip() for c in columns.split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise HTTPException(400, f"Missing columns: {missing}")
        df = df[cols]
    if len(df) > 20000:
        df = df.iloc[-20000:]
    return {
        "columns": list(df.columns),
        "n_rows": len(df),
        "data": df.where(df.notna(), None).to_dict(orient="list"),
    }


@router.get("/cycle-plot")
def get_cycle_plot(
    request: Request,
    out_dir: str | None = None,
    cylinder_id: int = Query(1, ge=1, le=16),
) -> dict[str, Any]:
    """Ordered last-cycle traces + TDC/BDC/spark/valve markers for plotting."""
    from noble_loop.api.routes.project import _get_project
    from noble_loop.cycle_plots import build_cycle_plot_payload

    d = _resolve_dir(request, out_dir)
    path = d / "cycle.csv"
    if not path.exists():
        raise HTTPException(404, f"No cycle.csv in {d}")
    df = pd.read_csv(path)
    cfg = _get_project().config
    summary = None
    summary_path = d / "cycle_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    try:
        return build_cycle_plot_payload(
            df, cfg, cylinder_id=cylinder_id, summary=summary
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/sweep")
def get_sweep_csv(
    request: Request,
    kind: str = Query(
        ...,
        description=(
            "full_load | speed_load_map | spark_timing | valve_timing | "
            "compression_ratio | parameter | injection_location"
        ),
    ),
) -> dict[str, Any]:
    root: Path = request.app.state.repo_root
    mapping = {
        "full_load": root / "results" / "sweeps" / "full_load_curve.csv",
        "speed_load_map": root / "results" / "sweeps" / "speed_load_map.csv",
        "spark_timing": root / "results" / "sweeps" / "spark_timing_sweep.csv",
        "valve_timing": root / "results" / "sweeps" / "valve_timing_sweep.csv",
        "compression_ratio": root / "results" / "sweeps" / "compression_ratio_sweep.csv",
        "parameter": root / "results" / "sweeps" / "parameter_sweep.csv",
        "injection_location": root / "results" / "sweeps" / "injection_location_full_load.csv",
    }
    path = mapping.get(kind)
    if path is None:
        raise HTTPException(400, f"Unknown sweep kind: {kind}")
    if not path.exists():
        raise HTTPException(404, f"No sweep CSV at {path}")
    df = pd.read_csv(path)
    return {
        "path": str(path),
        "columns": list(df.columns),
        "n_rows": len(df),
        "rows": df.where(df.notna(), None).to_dict(orient="records"),
    }


@router.get("/duration-map")
def get_duration_map(
    request: Request,
    soc_deg: float = Query(-10.0, description="Hydrogen SOC [deg aTDC]"),
) -> dict[str, Any]:
    """Wiebe burn-duration grid on laminar flame-speed table axes."""
    from noble_loop.combustion.duration_maps import (
        build_wiebe_duration_map,
        duration_map_to_dataframe,
    )

    root: Path = request.app.state.repo_root
    csv_path = root / "data" / "flame_speed" / "h2_o2_ar_h2o_laminar_flame_speed.csv"
    if not csv_path.exists():
        raise HTTPException(404, f"Flame-speed CSV not found: {csv_path}")
    m = build_wiebe_duration_map(csv_path=csv_path, hydrogen_SOC_deg_aTDC=soc_deg)
    df = duration_map_to_dataframe(m)

    def _grid(arr: np.ndarray) -> list[list[float | None]]:
        out: list[list[float | None]] = []
        for row in arr:
            out.append([None if not np.isfinite(v) else float(v) for v in row])
        return out

    z_sl = np.where(m.valid, m.flame_speed_m_per_s, np.nan)
    z_dur = np.where(m.valid, m.duration_with_turbulence_deg, np.nan)
    z_fs = np.where(m.valid, m.duration_fs_only_deg, np.nan)
    return {
        "X_O2_dry": [float(x) for x in m.X_O2_dry],
        "X_H2O_wet": [float(x) for x in m.X_H2O_wet],
        "flame_speed_m_per_s": _grid(z_sl),
        "burn_duration_deg": _grid(z_dur),
        "burn_duration_fs_only_deg": _grid(z_fs),
        "valid": m.valid.tolist(),
        "SOC_deg_aTDC": m.SOC_deg_aTDC,
        "alpha": m.alpha,
        "rows": df.where(df.notna(), None).to_dict(orient="records"),
    }
