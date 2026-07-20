"""Cycle-resolved mass balance for the closed noble-loop gas path."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noble_loop.engine import SimulationResult

_H2O_PER_H2_MASS = 2.0 * 18.01528 / 2.016  # 2 H2 → 2 H2O
_O2_PER_H2_MASS = 8.0

_BALANCE_COLUMNS = [
    "cycle",
    "m_system_start_kg",
    "m_system_total_kg",
    "inventory_delta_kg",
    "cycle_h2_in_kg",
    "cycle_o2_in_kg",
    "cycle_mass_in_kg",
    "cycle_condensate_kg",
    "cycle_mass_out_kg",
    "boundary_net_kg",
    "fuel_consumed_kg",
    "h2o_from_combustion_kg",
    "o2_from_combustion_kg",
    "mass_residual_kg",
    "closure_gap_kg",
    "condensate_vs_combustion_kg",
    "h2_balance_kg",
    "o2_balance_kg",
    "h2o_balance_kg",
    "missing_total_kg",
]


def _hist_to_df(hist: list[dict[str, Any]]) -> pd.DataFrame:
    if not hist:
        return pd.DataFrame()
    df = pd.DataFrame(hist)
    # Merge AR / Ar species columns if both present
    for base in ("m", "dm"):
        a, b = f"{base}_AR_kg", f"{base}_Ar_kg"
        if a in df.columns and b in df.columns:
            df[f"{base}_argon_kg"] = df[a].fillna(0.0) + df[b].fillna(0.0)
        elif a in df.columns:
            df[f"{base}_argon_kg"] = df[a]
        elif b in df.columns:
            df[f"{base}_argon_kg"] = df[b]
    return df


def enrich_balance_row(row: dict[str, Any]) -> dict[str, Any]:
    """Add species-level closure rows from one convergence-history entry."""
    out = dict(row)
    h2_in = float(row.get("cycle_h2_in_kg") or 0.0)
    o2_in = float(row.get("cycle_o2_in_kg") or 0.0)
    fuel = float(row.get("fuel_consumed_kg") or 0.0)
    o2_rxn = float(row.get("o2_from_combustion_kg") or fuel * _O2_PER_H2_MASS)
    h2o_rxn = float(row.get("h2o_from_combustion_kg") or fuel * _H2O_PER_H2_MASS)
    cond = float(row.get("cycle_condensate_kg") or row.get("cycle_mass_out_kg") or 0.0)
    dm_h2 = float(row.get("dm_H2_kg") or 0.0)
    dm_o2 = float(row.get("dm_O2_kg") or 0.0)
    dm_h2o = float(row.get("dm_H2O_kg") or 0.0)
    # Species bookkeeping: in + inventory change - consumed/out ≈ 0
    out["h2_balance_kg"] = h2_in + dm_h2 - fuel
    out["o2_balance_kg"] = o2_in + dm_o2 - o2_rxn
    out["h2o_balance_kg"] = h2o_rxn + dm_h2o - cond
    inv_delta = float(row.get("inventory_delta_kg") or 0.0)
    boundary = float(row.get("boundary_net_kg") or 0.0)
    residual = float(row.get("mass_residual_kg") or row.get("closure_gap_kg") or 0.0)
    out["missing_total_kg"] = inv_delta - boundary - residual
    return out


def build_mass_balance_table(result: SimulationResult) -> pd.DataFrame:
    hist = result.convergence_history or result.summary.get("convergence_history") or []
    if not hist:
        return pd.DataFrame(columns=_BALANCE_COLUMNS)
    rows = [enrich_balance_row(h) for h in hist]
    df = pd.DataFrame(rows)
    cols = [c for c in _BALANCE_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in cols and c.startswith(("dm_", "m_H2", "m_O2", "m_H2O", "m_argon"))]
    return df[cols + extra]


def summarize_mass_balance(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"error": "no convergence history"}
    first = df.iloc[0]
    last = df.iloc[-1]
    total_inv_drop = float(last.get("m_system_total_kg", np.nan) - first.get("m_system_start_kg", np.nan))
    sum_boundary = float(df["boundary_net_kg"].sum()) if "boundary_net_kg" in df else np.nan
    sum_residual = float(df["mass_residual_kg"].sum()) if "mass_residual_kg" in df else np.nan
    sum_missing = float(df["missing_total_kg"].sum()) if "missing_total_kg" in df else np.nan
    return {
        "cycles": int(len(df)),
        "m_system_start_cycle1_kg": float(first.get("m_system_start_kg", np.nan)),
        "m_system_end_last_kg": float(last.get("m_system_total_kg", np.nan)),
        "inventory_drop_kg": total_inv_drop,
        "cumulative_boundary_net_kg": sum_boundary,
        "cumulative_mass_residual_kg": sum_residual,
        "cumulative_missing_kg": sum_missing,
        "last_cycle": {
            "cycle": int(last.get("cycle", len(df))),
            "mass_in_kg": float(last.get("cycle_mass_in_kg", np.nan)),
            "h2_in_kg": float(last.get("cycle_h2_in_kg", np.nan)),
            "o2_in_kg": float(last.get("cycle_o2_in_kg", np.nan)),
            "condensate_out_kg": float(last.get("cycle_condensate_kg", np.nan)),
            "fuel_burned_kg": float(last.get("fuel_consumed_kg", np.nan)),
            "h2o_from_combustion_kg": float(last.get("h2o_from_combustion_kg", np.nan)),
            "inventory_delta_kg": float(last.get("inventory_delta_kg", np.nan)),
            "boundary_net_kg": float(last.get("boundary_net_kg", np.nan)),
            "mass_residual_kg": float(last.get("mass_residual_kg", np.nan)),
            "h2_balance_kg": float(last.get("h2_balance_kg", np.nan)),
            "o2_balance_kg": float(last.get("o2_balance_kg", np.nan)),
            "h2o_balance_kg": float(last.get("h2o_balance_kg", np.nan)),
            "condensate_vs_combustion_kg": float(last.get("condensate_vs_combustion_kg", np.nan)),
        },
        "interpretation": {
            "inventory_vs_boundary": (
                "inventory_drop should ≈ −cumulative_boundary_net + cumulative_mass_residual"
            ),
            "h2_balance": "h2_in + Δm_H2 − fuel_burned ≈ 0",
            "o2_balance": "o2_in + Δm_O2 − o2_consumed ≈ 0",
            "h2o_balance": "h2o_from_combustion + Δm_H2O − condensate ≈ 0",
        },
    }


def write_mass_balance_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_mass_balance_json(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _pos(x: float) -> float:
    return float(x) if float(x) > 0.0 else 0.0


def build_mass_sankey(
    *,
    mass_flow: dict[str, Any],
    species_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Plotly-ready Sankey for last-cycle system + internal valve mass flows."""
    species_summary = species_summary or {}
    last = species_summary.get("last_cycle") or {}

    rows = mass_flow.get("rows") or []
    m_h2 = 0.0
    m_o2 = 0.0
    m_other_in = 0.0
    for row in rows:
        if row.get("direction") != "in":
            continue
        stream = str(row.get("stream", "")).lower()
        m = _pos(float(row.get("mass_kg_cycle") or 0.0))
        if "h2" in stream and "h2o" not in stream:
            m_h2 += m
        elif "o2" in stream:
            m_o2 += m
        else:
            m_other_in += m

    m_in = _pos(float(mass_flow.get("system_mass_in_kg") or (m_h2 + m_o2 + m_other_in)))
    m_out = _pos(float(mass_flow.get("system_mass_out_kg") or last.get("condensate_out_kg") or 0.0))
    if m_h2 <= 0.0 and last.get("h2_in_kg") is not None:
        m_h2 = _pos(float(last["h2_in_kg"]))
    if m_o2 <= 0.0 and last.get("o2_in_kg") is not None:
        m_o2 = _pos(float(last["o2_in_kg"]))
    if m_out <= 0.0 and last.get("condensate_out_kg") is not None:
        m_out = _pos(float(last["condensate_out_kg"]))

    m_int = _pos(float(mass_flow.get("valve_intake_sum_kg") or 0.0))
    m_exh = _pos(float(mass_flow.get("valve_exhaust_sum_kg") or 0.0))
    # Recycle estimate: intake valves carry injectants + recycled dry gas
    m_recycle = _pos(m_int - m_in) if m_int > m_in else _pos(m_exh - m_out)
    m_net = float(mass_flow.get("system_net_kg") or (m_in - m_out))
    m_accum = _pos(m_net)  # inventory gain
    m_deplete = _pos(-m_net)  # inventory drop feeding out

    labels = [
        "H₂ inject",
        "O₂ inject",
        "Other inject",
        "Intake manifold",
        "Cylinders",
        "Exhaust manifold",
        "Condenser",
        "Condensate H₂O(l)",
        "Recycle gas",
        "Inventory Δ",
    ]
    colors = [
        "#7d3c98",
        "#2471a3",
        "#95a5a6",
        "#5dade2",
        "#85929e",
        "#e74c3c",
        "#1abc9c",
        "#2980b9",
        "#48c9b0",
        "#f39c12",
    ]

    def link(src: int, tgt: int, value: float, label: str, color: str) -> dict[str, Any] | None:
        if value <= 1e-12:
            return None
        return {
            "source": src,
            "target": tgt,
            "value": float(value),
            "label": label,
            "color": color,
        }

    links: list[dict[str, Any]] = []
    for L in (
        link(0, 3, m_h2, "H₂ in", "rgba(125,60,152,0.45)"),
        link(1, 3, m_o2, "O₂ in", "rgba(36,113,163,0.45)"),
        link(2, 3, m_other_in, "other in", "rgba(149,163,166,0.40)"),
        link(3, 4, m_int if m_int > 0 else m_in, "intake valves", "rgba(93,173,226,0.45)"),
        link(4, 5, m_exh if m_exh > 0 else m_out, "exhaust valves", "rgba(231,76,60,0.40)"),
        link(5, 6, m_exh if m_exh > 0 else (m_out + m_recycle), "EM → CD", "rgba(231,76,60,0.35)"),
        link(6, 7, m_out, "liquid drain", "rgba(41,128,185,0.50)"),
        link(6, 8, m_recycle, "dry recycle", "rgba(26,188,156,0.45)"),
        link(8, 3, m_recycle, "CD → IM", "rgba(72,201,176,0.40)"),
        link(3, 9, m_accum, "inventory gain", "rgba(243,156,18,0.40)"),
        link(9, 7, m_deplete, "inventory → out", "rgba(243,156,18,0.35)"),
    ):
        if L is not None:
            links.append(L)

    return {
        "chart_id": "NL-CH-15S",
        "title": "Mass balance (last cycle)",
        "unit": "kg/cycle",
        "unit_display": "g/cycle",
        "scale": 1e3,
        "nodes": [{"label": lab, "color": col} for lab, col in zip(labels, colors)],
        "links": links,
        "totals": {
            "system_mass_in_kg": m_in,
            "system_mass_out_kg": m_out,
            "system_net_kg": m_net,
            "valve_intake_sum_kg": m_int,
            "valve_exhaust_sum_kg": m_exh,
            "recycle_est_kg": m_recycle,
            "system_balance_rel": float(mass_flow.get("system_balance_rel") or 0.0),
            "fuel_burned_kg": float(last.get("fuel_burned_kg") or 0.0)
            if last.get("fuel_burned_kg") is not None
            else None,
            "h2o_from_combustion_kg": float(last.get("h2o_from_combustion_kg") or 0.0)
            if last.get("h2o_from_combustion_kg") is not None
            else None,
        },
        "notes": {
            "boundary": "H₂/O₂ inject in; liquid H₂O condensate out",
            "recycle": "estimated as max(ṁ_intake − m_inject, ṁ_exhaust − m_condensate)",
            "species": "H₂/O₂/H₂O closure residuals are in mass_balance_summary.last_cycle",
        },
    }


def build_mass_balance_payload(
    result: SimulationResult,
    *,
    mass_flow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Species table summary + flow Sankey for API / UI."""
    from noble_loop.diagnostics import mass_flow_balance

    df = build_mass_balance_table(result)
    summary = summarize_mass_balance(df)
    flow = mass_flow if mass_flow is not None else mass_flow_balance(result)
    sankey = build_mass_sankey(mass_flow=flow, species_summary=summary)
    return {
        "summary": summary,
        "mass_flow": {
            "system_mass_in_kg": flow.get("system_mass_in_kg"),
            "system_mass_out_kg": flow.get("system_mass_out_kg"),
            "system_net_kg": flow.get("system_net_kg"),
            "system_balance_rel": flow.get("system_balance_rel"),
            "valve_intake_sum_kg": flow.get("valve_intake_sum_kg"),
            "valve_exhaust_sum_kg": flow.get("valve_exhaust_sum_kg"),
            "rows": flow.get("rows"),
        },
        "sankey": sankey,
        "converged": bool(result.converged),
        "cycles_run": int(result.cycles_run),
    }


def export_mass_balance(result: SimulationResult, out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    df = build_mass_balance_table(result)
    summary = summarize_mass_balance(df)
    paths = {
        "mass_balance_cycles": out_dir / "mass_balance_cycles.csv",
        "mass_balance_summary": out_dir / "mass_balance_summary.json",
    }
    write_mass_balance_csv(df, paths["mass_balance_cycles"])
    write_mass_balance_json(summary, paths["mass_balance_summary"])
    return paths


def export_mass_balance_sankey(
    result: SimulationResult,
    out_dir: str | Path,
    *,
    mass_flow: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write combined mass-balance payload (summary + Sankey) for the UI."""
    out_dir = Path(out_dir)
    payload = build_mass_balance_payload(result, mass_flow=mass_flow)
    path = out_dir / "mass_balance_sankey.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"mass_balance_sankey": path}
