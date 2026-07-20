"""Tests for parallel IVC/EVO scenario mapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.valve_timing_map import (
    resolve_objective,
    run_parallel_timing_map,
    select_map_winner,
    timing_candidate_star,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_timing_candidate_star_unique() -> None:
    c = timing_candidate_star(
        570.0,
        150.0,
        step_deg=2.0,
        ivc_min=540.0,
        ivc_max=600.0,
        evo_min=120.0,
        evo_max=180.0,
    )
    assert len(c) == 5
    labels = [x[0] for x in c]
    assert "baseline" in labels
    assert "IVC+" in labels


@pytest.mark.unit
def test_timing_candidate_star_multiples() -> None:
    c = timing_candidate_star(
        570.0,
        150.0,
        step_deg=10.0,
        ivc_min=525.0,
        ivc_max=615.0,
        evo_min=105.0,
        evo_max=195.0,
        multiples=(1.0, 2.0),
    )
    # baseline + 4 at ±10 + 4 at ±20 = 9
    assert len(c) == 9
    ivcs = {round(ivc, 1) for _, ivc, _ in c}
    assert 570.0 in ivcs
    assert 580.0 in ivcs
    assert 590.0 in ivcs
    assert 550.0 in ivcs


@pytest.mark.unit
def test_resolve_objective_defaults_to_indicated() -> None:
    assert resolve_objective(None) == "indicated_efficiency"
    assert resolve_objective("indicated_efficiency") == "indicated_efficiency"
    assert resolve_objective("brake_efficiency") == "brake_efficiency"
    assert resolve_objective("unknown") == "indicated_efficiency"


@pytest.mark.unit
def test_select_map_winner_noise_band() -> None:
    rows = [
        {"label": "baseline", "eta_mean": 0.300, "eta_std": 0.008},
        {"label": "IVC+", "eta_mean": 0.302, "eta_std": 0.008},  # inside band
        {"label": "IVC-", "eta_mean": 0.320, "eta_std": 0.005},  # clear win
    ]
    # Tiny gain only → keep baseline
    keep = select_map_winner(rows[:2], accept_tol=1e-4, scatter_k=1.0)
    assert keep["label"] == "baseline"
    assert keep.get("accepted") is False

    win = select_map_winner(rows, accept_tol=1e-4, scatter_k=1.0)
    assert win["label"] == "IVC-"
    assert win.get("accepted") is True


@pytest.mark.unit
def test_select_map_winner_rejects_unsettled() -> None:
    rows = [
        {"label": "baseline", "eta_mean": 0.300, "eta_std": 0.002},
        {"label": "IVC+", "eta_mean": 0.350, "eta_std": 0.050},  # high scatter
    ]
    best = select_map_winner(rows, accept_tol=1e-4, scatter_k=1.0, max_eta_scatter=0.02)
    assert best["label"] == "baseline"


@pytest.mark.unit
@pytest.mark.slow
def test_parallel_timing_map_smoke() -> None:
    cfg = load_config(CONFIG)
    cfg.valve_timing_opt.enabled = False
    cfg.numerics.ca_step_deg = 4.0
    hot = {
        "intake_pressure_Pa": float(cfg.thermo.intake_pressure_Pa),
        "intake_temperature_K": float(cfg.thermo.intake_temperature_K),
        "intake_composition": dict(cfg.thermo.intake_composition),
        "exhaust_pressure_Pa": float(cfg.thermo.exhaust_pressure_Pa),
        "exhaust_temperature_K": float(cfg.thermo.exhaust_temperature_K),
        "exhaust_composition": dict(cfg.thermo.exhaust_composition),
    }
    report = run_parallel_timing_map(
        cfg,
        mode="fired",
        ivc_deg=570.0,
        evo_deg=150.0,
        hot_start=hot,
        step_deg=2.0,
        ivc_min=540.0,
        ivc_max=600.0,
        evo_min=120.0,
        evo_max=180.0,
        eval_cycles=2,
        average_cycles=1,
        ca_step_deg=4.0,
        n_workers=1,
        objective="brake_efficiency",
        multiples=(1.0,),
        accept_tol=0.0,
        scatter_k=0.0,
    )
    assert len(report["candidates"]) >= 3
    assert "ivc_deg" in report["best"]
    assert "eta_mean" in report["best"]
    assert "eta_std" in report["candidates"][0]
    assert report["objective"] == "brake_efficiency"
    assert report["n_workers"] == 1
    assert all(c.get("objective") == "brake_efficiency" for c in report["candidates"])
