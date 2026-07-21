"""Tier A benchmark: pointwise τ validation (lookup vs Cantera at grid nodes).

Usage
-----
  python validation/autoignition_tier_a_benchmark.py
  python validation/autoignition_tier_a_benchmark.py --table data/autoignition/h2_o2_ar_h2o_autoignition_delay_smoke.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from noble_loop.combustion.autoignition_delay_table import (  # noqa: E402
    load_autoignition_table,
    lookup_autoignition_delay,
)
from validation.autoignition_reference import (  # noqa: E402
    DEFAULT_MECHANISM,
    iter_valid_table_nodes,
    solve_autoignition_delay_cantera,
    table_is_chemistry_generated,
)

DEFAULT_TABLE = REPO / "data" / "autoignition" / "h2_o2_ar_h2o_autoignition_delay_smoke.npz"
NODE_REL_TOL = 0.10  # Tier A acceptance at grid nodes


def run_tier_a(
    table_path: Path,
    *,
    node_rel_tol: float = NODE_REL_TOL,
    mechanism_path: Path | None = None,
) -> int:
    if not table_path.is_file():
        print(f"Table not found: {table_path}", file=sys.stderr)
        return 2

    table = load_autoignition_table(table_path)
    if not table_is_chemistry_generated(table):
        print(
            f"SKIP: {table_path.name} is synthetic — generate with "
            "generate_autoignition_delay_table.py first.",
            file=sys.stderr,
        )
        return 1

    mech = mechanism_path or DEFAULT_MECHANISM
    if not mech.is_file():
        print(f"Mechanism not found: {mech}", file=sys.stderr)
        return 2

    nodes = iter_valid_table_nodes(table)
    print(f"Tier A — {table_path.name} — {len(nodes)} valid grid nodes")
    print(
        f"{'T[K]':>8} {'p[bar]':>8} {'phi':>5} {'X_H2O':>6} {'X_Ar':>6} "
        f"{'tau_tbl':>12} {'tau_lut':>12} {'tau_ct':>12} {'rel_lut':>9} {'rel_ct':>9} {'status':>8}"
    )

    failures = 0
    ignited = 0
    no_ignition = 0
    rel_ct_errors: list[float] = []

    for node in nodes:
        T = node["T_K"]
        p = node["p_Pa"]
        phi = node["phi"]
        w = node["X_H2O"]
        a = node["X_Ar"]
        tau_stored = node["tau_stored_s"]

        res = lookup_autoignition_delay(
            table,
            T_u_K=T,
            p_Pa=p,
            phi=phi,
            X_H2O=w,
            X_Ar=a,
        )
        tau_lut = res.tau_s
        stored_finite = np.isfinite(tau_stored) and tau_stored > 0.0
        lut_finite = tau_lut is not None and np.isfinite(tau_lut) and tau_lut > 0.0

        def _fmt(x: float | None) -> str:
            if x is None or not np.isfinite(x):
                return f"{'nan':>12}"
            return f"{float(x):12.4e}"

        if not stored_finite:
            no_ignition += 1
            status = "no_ign" if not lut_finite else "FAIL"
            if lut_finite:
                failures += 1
            print(
                f"{T:8.1f} {p/1e5:8.1f} {phi:5.2f} {w:6.2f} {a:6.2f} "
                f"{'nan':>12} {_fmt(tau_lut)} {'—':>12} {'—':>9} {'—':>9} {status:>8}"
            )
            continue

        ref = solve_autoignition_delay_cantera(T, p, phi, w, a, mechanism_path=mech)
        tau_ct = ref.tau_dTdt_max_s if ref.ignited else float("nan")
        ct_finite = ref.ignited and np.isfinite(tau_ct) and tau_ct > 0.0

        rel_lut = abs(float(tau_lut) - tau_stored) / tau_stored if lut_finite else float("inf")
        rel_ct = abs(tau_ct - tau_stored) / tau_stored if ct_finite else float("inf")

        ok = lut_finite and rel_lut < 1e-9
        if ct_finite:
            rel_ct_errors.append(rel_ct)
            ok = ok and rel_ct <= node_rel_tol
            ignited += 1
        elif stored_finite:
            ok = False

        if not ok:
            failures += 1
        status = "PASS" if ok else "FAIL"
        rel_lut_s = f"{rel_lut:9.2%}" if np.isfinite(rel_lut) else f"{'—':>9}"
        rel_ct_s = f"{rel_ct:9.2%}" if np.isfinite(rel_ct) else f"{'—':>9}"
        print(
            f"{T:8.1f} {p/1e5:8.1f} {phi:5.2f} {w:6.2f} {a:6.2f} "
            f"{_fmt(tau_stored)} {_fmt(tau_lut)} {_fmt(tau_ct)} "
            f"{rel_lut_s} {rel_ct_s} {status:>8}"
        )

    print()
    print(f"Ignited nodes: {ignited}  No-ignition nodes: {no_ignition}")
    if rel_ct_errors:
        arr = np.asarray(rel_ct_errors)
        print(
            f"Cantera vs stored — max rel: {arr.max():.2%}, "
            f"mean rel: {arr.mean():.2%}, p95: {np.percentile(arr, 95):.2%}"
        )
    print(f"Failures: {failures} / {len(nodes)}")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--mechanism", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--tol", type=float, default=NODE_REL_TOL, help="Max rel error vs Cantera")
    args = parser.parse_args(argv)
    return run_tier_a(args.table, node_rel_tol=args.tol, mechanism_path=args.mechanism)


if __name__ == "__main__":
    raise SystemExit(main())
