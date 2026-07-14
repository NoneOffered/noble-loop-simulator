"""Regression metrics for the reference motored case."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine


ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "tests" / "regression" / "motored_reference.json"


@pytest.mark.regression
@pytest.mark.gate4
@pytest.mark.slow
def test_motored_regression_metrics() -> None:
    """Locked metrics for the conventional motored I4 reference.

    Tolerances justified by 2° CA stepping and explicit Euler (relative 5% on
    trapped mass / VE; absolute floor on residuals). Update reference only with
    a physics-change explanation.
    """
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 8
    cfg.numerics.ca_step_deg = 2.0
    cfg.numerics.convergence_rel_tol = 2e-2
    result = Engine(cfg, mode="motored").run(max_cycles=8, ca_step_deg=2.0)
    metrics = {
        "trapped_mass_mean_kg": float(sum(result.summary["trapped_mass_kg"]) / 4),
        "ve_mean": float(sum(result.summary["volumetric_efficiency"]) / 4),
        "mass_residual_rel": float(result.summary["mass_residual_rel"]),
        "energy_residual_rel": float(result.summary["energy_residual_rel"]),
    }
    if not REF.exists():
        REF.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        pytest.skip("created regression reference; re-run to enforce")
    ref = json.loads(REF.read_text(encoding="utf-8"))
    assert metrics["trapped_mass_mean_kg"] == pytest.approx(ref["trapped_mass_mean_kg"], rel=0.05)
    assert metrics["ve_mean"] == pytest.approx(ref["ve_mean"], rel=0.05)
    assert metrics["mass_residual_rel"] < max(1e-3, 10 * ref.get("mass_residual_rel", 1e-3))
