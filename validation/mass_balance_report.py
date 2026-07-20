"""Print mass-balance highlights from ``mass_balance_cycles.csv``."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "fired" / "mass_balance_cycles.csv"
SUMMARY = ROOT / "results" / "fired" / "mass_balance_summary.json"


def main() -> None:
    df = pd.read_csv(CSV)
    for cyc in (1, 25, 63, 100, 101, 160):
        r = df.loc[df["cycle"] == cyc].iloc[0]
        print(f"--- cycle {cyc} ---")
        print(
            f"  inventory {r['m_system_start_kg']:.6f} -> {r['m_system_total_kg']:.6f}  "
            f"d={r['inventory_delta_kg']:.3e}"
        )
        print(
            f"  in H2/O2/tot {r['cycle_h2_in_kg']:.3e} / {r['cycle_o2_in_kg']:.3e} / "
            f"{r['cycle_mass_in_kg']:.3e}"
        )
        print(
            f"  fuel burned {r['fuel_consumed_kg']:.3e}  condensate {r['cycle_condensate_kg']:.3e}"
        )
        print(
            f"  boundary net {r['boundary_net_kg']:.3e}  residual {r['mass_residual_kg']:.3e}"
        )
        print(
            f"  H2 bal {r['h2_balance_kg']:.3e}  O2 bal {r['o2_balance_kg']:.3e}  "
            f"H2O bal {r['h2o_balance_kg']:.3e}"
        )

    print("=== CUMULATIVE over 160 cycles ===")
    for col, label in (
        ("cycle_h2_in_kg", "H2 injected"),
        ("cycle_o2_in_kg", "O2 injected"),
        ("cycle_mass_in_kg", "total injected"),
        ("fuel_consumed_kg", "H2 burned"),
        ("o2_from_combustion_kg", "O2 consumed (stoich)"),
        ("cycle_condensate_kg", "H2O liquid out"),
        ("h2o_from_combustion_kg", "H2O from combustion"),
        ("inventory_delta_kg", "inventory delta"),
        ("boundary_net_kg", "boundary net"),
        ("mass_residual_kg", "mass residual"),
    ):
        if col in df.columns:
            print(f"  sum {label}: {df[col].sum():.6e}")

    for col in ("dm_H2_kg", "dm_O2_kg", "dm_H2O_kg", "dm_AR_kg", "dm_Ar_kg"):
        if col in df.columns:
            print(f"  sum {col}: {df[col].sum():.6e}")

    print("\n=== SUMMARY JSON ===")
    print(SUMMARY.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
