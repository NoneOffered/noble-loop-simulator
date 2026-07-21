"""Phase-2 optimisation: Pareto, smoothing, adaptive, robustness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.optimisation.map_strategy import smooth_map_cells
from noble_loop.optimisation.optimizer.nsga2 import NSGA2Optimiser
from noble_loop.optimisation.sampling import adaptive_infill
from noble_loop.optimisation.schema import (
    MapAxes,
    MapCell,
    SamplingMethod,
)
from noble_loop.optimisation.service import (
    add_adaptive_samples,
    create_study,
    evaluate_pending_samples,
    optimise_map,
    prepare_sampling,
    run_study_robustness,
    smooth_study_maps,
)
from noble_loop.optimisation.variables import apply_preset, default_variables


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_nsga2_pareto_on_synthetic() -> None:
    def f1(x: list[float]) -> float:
        return (x[0] - 0.2) ** 2 + (x[1] - 0.3) ** 2

    def f2(x: list[float]) -> float:
        return (x[0] - 0.8) ** 2 + (x[1] - 0.7) ** 2

    res = NSGA2Optimiser().minimise_multi(
        [f1, f2],
        [(0.0, 1.0), (0.0, 1.0)],
        seed=1,
        maxiter=25,
        pop_size=30,
    )
    assert res["success"]
    assert len(res["pareto_front"]) >= 2


@pytest.mark.unit
def test_smooth_does_not_mutate_raw() -> None:
    cfg = load_config(CONFIG)
    vars_ = apply_preset(default_variables(cfg), "spark_only")
    cells = [
        MapCell(
            speed_rpm=1000,
            load_value=5,
            decision_raw={"spark_timing_deg_aTDC": -20.0},
        ),
        MapCell(
            speed_rpm=1000,
            load_value=8,
            decision_raw={"spark_timing_deg_aTDC": 10.0},
        ),
        MapCell(
            speed_rpm=2000,
            load_value=5,
            decision_raw={"spark_timing_deg_aTDC": -18.0},
        ),
        MapCell(
            speed_rpm=2000,
            load_value=8,
            decision_raw={"spark_timing_deg_aTDC": 8.0},
        ),
    ]
    raws = [dict(c.decision_raw) for c in cells]
    out = smooth_map_cells(cells, vars_, iterations=5)
    for a, b in zip(raws, out, strict=True):
        assert a == b.decision_raw
        assert "spark_timing_deg_aTDC" in b.decision_smoothed
    # Smoothed should be closer between neighbours than raw extremes
    s0 = out[0].decision_smoothed["spark_timing_deg_aTDC"]
    s1 = out[1].decision_smoothed["spark_timing_deg_aTDC"]
    assert abs(s0 - s1) < abs(-20.0 - 10.0)


@pytest.mark.unit
def test_adaptive_infill_deterministic() -> None:
    cfg = load_config(CONFIG)
    vars_ = apply_preset(default_variables(cfg), "spark_only")
    existing = [{"spark_timing_deg_aTDC": -10.0}]
    a = adaptive_infill(vars_, existing, n_new=4, seed=3)
    b = adaptive_infill(vars_, existing, n_new=4, seed=3)
    assert a == b
    assert len(a) == 4


@pytest.mark.unit
def test_phase2_workflow_mock(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="P2", preset="spark_only", repo_root=tmp_path)
    assert study.format_version == 2
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=3000,
        speed_rpm_n=2,
        load_min=6.0,
        load_max=10.0,
        load_n=2,
    )
    study.n_samples = 20
    study.multi_objective_mode = "weighted_sum"
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    # enable second objective
    if len(study.objectives) == 1:
        from noble_loop.optimisation.constraints import default_objectives
        from noble_loop.optimisation.schema import ObjectiveDef

        study.objectives = default_objectives() + [
            ObjectiveDef(
                key="min_bsfc",
                label="Min BSFC",
                metric="BSFC_g_per_kWh",
                sense="minimise",
                weight=0.5,
                enabled=True,
                primary=False,
            )
        ]
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(study, cfg=cfg, use_mock=True, repo_root=tmp_path)
    study = add_adaptive_samples(study, cfg=cfg, n_new=4, repo_root=tmp_path)
    assert any(s.status_reason == "adaptive_infill" or "adaptive" in s.status_reason for s in study.samples)
    study = evaluate_pending_samples(study, cfg=cfg, use_mock=True, repo_root=tmp_path)
    study = optimise_map(study, cfg=cfg, use_mock=True, confirm=True, repo_root=tmp_path)
    assert len(study.map_cells) == 4
    study = smooth_study_maps(study, repo_root=tmp_path)
    assert all(c.decision_raw for c in study.map_cells)
    assert any(c.decision_smoothed for c in study.map_cells)
    study = run_study_robustness(study, cfg=cfg, use_mock=True, n_samples=10, repo_root=tmp_path)
    assert "violation_fraction" in study.robustness_results
    assert "not experimental" in study.robustness_results["label"].lower() or "assumption" in study.robustness_results["label"].lower()
