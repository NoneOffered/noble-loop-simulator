"""Tier A: pointwise τ validation — lookup table vs Cantera at grid nodes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cantera")

from noble_loop.combustion.autoignition_delay_table import (
    load_autoignition_table,
    lookup_autoignition_delay,
)

REPO = Path(__file__).resolve().parents[2]
MECH = REPO / "mechanisms" / "wang_h2" / "wang_h2.yaml"
SMOKE_TABLE = REPO / "data" / "autoignition" / "h2_o2_ar_h2o_autoignition_delay_smoke.npz"
DEV_TABLE = REPO / "data" / "autoignition" / "h2_o2_ar_h2o_autoignition_delay_dev.npz"

# Adaptive reactor sampling → allow moderate spread vs fresh Cantera integration
NODE_REL_TOL = 0.10


def _require_chemistry_table(path: Path):
    if not path.is_file():
        pytest.skip(f"table not found: {path}")
    table = load_autoignition_table(path)
    from validation.autoignition_reference import table_is_chemistry_generated

    if not table_is_chemistry_generated(table):
        pytest.skip(f"{path.name} is synthetic — run generate_autoignition_delay_table.py")
    return table


@pytest.fixture(scope="module")
def smoke_table():
    return _require_chemistry_table(SMOKE_TABLE)


@pytest.fixture(scope="module")
def smoke_nodes(smoke_table):
    from validation.autoignition_reference import iter_valid_table_nodes

    return iter_valid_table_nodes(smoke_table)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.benchmark
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_cantera_ignition_delay_positive_and_trends() -> None:
    """Direct reactor: hotter / higher-P mixtures ignite faster (spot check)."""
    from validation.autoignition_reference import solve_autoignition_delay_cantera

    tau_lo = solve_autoignition_delay_cantera(1100.0, 10e5, 1.0, 0.0, 0.4).tau_s
    tau_hi = solve_autoignition_delay_cantera(1300.0, 10e5, 1.0, 0.0, 0.4).tau_s
    assert np.isfinite(tau_lo) and np.isfinite(tau_hi)
    assert tau_hi < tau_lo
    tau_p = solve_autoignition_delay_cantera(1200.0, 50e5, 1.0, 0.0, 0.4).tau_s
    assert np.isfinite(tau_p)
    assert tau_p < tau_lo


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.benchmark
def test_lookup_exact_at_all_smoke_grid_nodes(smoke_table, smoke_nodes) -> None:
    """A1: lookup recovers stored τ exactly at every smoke-table grid node."""
    for node in smoke_nodes:
        tau_stored = node["tau_stored_s"]
        if not (np.isfinite(tau_stored) and tau_stored > 0.0):
            continue
        res = lookup_autoignition_delay(
            smoke_table,
            T_u_K=node["T_K"],
            p_Pa=node["p_Pa"],
            phi=node["phi"],
            X_H2O=node["X_H2O"],
            X_Ar=node["X_Ar"],
        )
        assert res.interpolation_successful
        assert res.tau_s == pytest.approx(tau_stored, rel=1e-9)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.benchmark
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_all_smoke_nodes_match_cantera(smoke_table, smoke_nodes) -> None:
    """A2: stored table τ matches fresh Cantera max-dT/dt at all smoke nodes."""
    from validation.autoignition_reference import solve_autoignition_delay_cantera

    for node in smoke_nodes:
        tau_stored = node["tau_stored_s"]
        if not (np.isfinite(tau_stored) and tau_stored > 0.0):
            continue
        ref = solve_autoignition_delay_cantera(
            node["T_K"],
            node["p_Pa"],
            node["phi"],
            node["X_H2O"],
            node["X_Ar"],
            mechanism_path=MECH,
        )
        assert ref.ignited, ref.error_message
        assert ref.tau_s == pytest.approx(tau_stored, rel=NODE_REL_TOL)

        res = lookup_autoignition_delay(
            smoke_table,
            T_u_K=node["T_K"],
            p_Pa=node["p_Pa"],
            phi=node["phi"],
            X_H2O=node["X_H2O"],
            X_Ar=node["X_Ar"],
        )
        assert res.tau_s == pytest.approx(ref.tau_s, rel=NODE_REL_TOL)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.benchmark
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_smoke_secondary_ignition_criteria_reported(smoke_nodes) -> None:
    """A6: secondary delay criteria are finite and same order as max-dT/dt."""
    from validation.autoignition_reference import solve_autoignition_delay_cantera

    for node in smoke_nodes:
        if not (np.isfinite(node["tau_stored_s"]) and node["tau_stored_s"] > 0.0):
            continue
        ref = solve_autoignition_delay_cantera(
            node["T_K"],
            node["p_Pa"],
            node["phi"],
            node["X_H2O"],
            node["X_Ar"],
            mechanism_path=MECH,
        )
        assert ref.ignited
        assert np.isfinite(ref.tau_dT_s) and ref.tau_dT_s > 0.0
        ratio_dt = ref.tau_dT_s / ref.tau_dTdt_max_s
        assert 0.1 < ratio_dt < 10.0
        # OH-based criteria are recorded; may coincide with t=0 when [OH] peaks late
        assert np.isfinite(ref.tau_OH_max_s)
        assert np.isfinite(ref.tau_dOH_dt_max_s)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.benchmark
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_development_table_nodes_match_cantera_if_present() -> None:
    """A2 (development grid): all nodes in chemistry-generated dev table."""
    table = _require_chemistry_table(DEV_TABLE)
    from validation.autoignition_reference import (
        iter_valid_table_nodes,
        solve_autoignition_delay_cantera,
    )

    nodes = iter_valid_table_nodes(table)
    assert nodes, "development table has no valid nodes"
    failures: list[str] = []
    for node in nodes:
        tau_stored = node["tau_stored_s"]
        if not (np.isfinite(tau_stored) and tau_stored > 0.0):
            ref = solve_autoignition_delay_cantera(
                node["T_K"],
                node["p_Pa"],
                node["phi"],
                node["X_H2O"],
                node["X_Ar"],
                mechanism_path=MECH,
            )
            if ref.ignited:
                failures.append(
                    f"stored NaN but Cantera ignited at T={node['T_K']} p={node['p_Pa']}"
                )
            continue

        res = lookup_autoignition_delay(
            table,
            T_u_K=node["T_K"],
            p_Pa=node["p_Pa"],
            phi=node["phi"],
            X_H2O=node["X_H2O"],
            X_Ar=node["X_Ar"],
        )
        if res.tau_s != pytest.approx(tau_stored, rel=1e-9):
            failures.append(f"lookup mismatch at T={node['T_K']} p={node['p_Pa']}")

        ref = solve_autoignition_delay_cantera(
            node["T_K"],
            node["p_Pa"],
            node["phi"],
            node["X_H2O"],
            node["X_Ar"],
            mechanism_path=MECH,
        )
        if not ref.ignited:
            failures.append(f"Cantera no-ignition at T={node['T_K']} p={node['p_Pa']}")
            continue
        rel = abs(ref.tau_s - tau_stored) / tau_stored
        if rel > NODE_REL_TOL:
            failures.append(
                f"T={node['T_K']} p={node['p_Pa']/1e5:.0f}bar rel={rel:.1%}"
            )

    assert not failures, ";\n".join(failures[:20])


@pytest.mark.unit
def test_no_ignition_nan_cells_not_interpolated() -> None:
    """A5: NaN table nodes are not silently interpolated to finite τ."""
    from noble_loop.combustion.autoignition_delay_table import make_synthetic_table

    table = make_synthetic_table(T_K=[800.0, 1000.0], p_Pa=[1e5, 10e5])
    table.tau_s[0, 0, 0, 0, 0] = np.nan
    res = lookup_autoignition_delay(
        table, T_u_K=850.0, p_Pa=2e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    )
    assert res.no_ignition
    assert not res.interpolation_successful
    assert res.tau_s is None
