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
