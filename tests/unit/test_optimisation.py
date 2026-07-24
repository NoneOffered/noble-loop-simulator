"""Unit tests for optimisation study Phase 1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.optimisation.cache import ResultCache
from noble_loop.optimisation.case_builder import input_hash, prepare_case
from noble_loop.optimisation.classification import classify_result
from noble_loop.optimisation.constraints import constraint_margin, default_constraints
from noble_loop.optimisation.evaluator import MockEngineEvaluator
from noble_loop.optimisation.export import export_study
from noble_loop.optimisation.sampling import sample_decision_space, speed_load_grid
from noble_loop.optimisation.schema import (
    FeasibilityClass,
    MapAxes,
    OptimisationStudy,
    SamplingMethod,
)
from noble_loop.optimisation.service import (
    create_study,
    evaluate_pending_samples,
    export_current,
    optimise_map,
    prepare_sampling,
    reclassify_samples,
    save_study,
    load_study,
    update_study,
)
from noble_loop.optimisation.surrogate.rbf import RBFSurrogate
from noble_loop.optimisation.validation import (
    validate_mixture_composition,
    validate_valve_events,
)
from noble_loop.optimisation.variables import apply_preset, default_variables


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_study_schema_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="Roundtrip", repo_root=tmp_path)
    path = save_study(study, tmp_path)
    assert path.is_file()
    loaded = load_study(study.study_id, tmp_path)
    assert loaded.name == "Roundtrip"
    assert loaded.format_version == 2
    assert loaded.disclaimer.startswith("These maps are numerically")


@pytest.mark.unit
def test_variable_bounds_and_preset() -> None:
    cfg = load_config(CONFIG)
    vars_ = apply_preset(default_variables(cfg), "spark_only")
    enabled = [v for v in vars_ if v.enabled]
    assert len(enabled) == 1
    assert enabled[0].key == "spark_timing_deg_aTDC"
    from noble_loop.optimisation.validation import validate_bounds

    errs = validate_bounds({"spark_timing_deg_aTDC": -100.0}, vars_)
    assert errs


@pytest.mark.unit
def test_valve_and_mixture_validation() -> None:
    assert validate_valve_events({"ivo_deg": 340.0, "ivc_deg": 350.0})  # too short
    assert validate_mixture_composition({"H2": 0.5, "O2": 0.4})  # sum != 1
    assert not validate_mixture_composition({"AR": 0.8, "O2": 0.2})


@pytest.mark.unit
def test_constraint_margin_sign() -> None:
    assert constraint_margin("<=", 90.0, 100.0, 5.0) == pytest.approx(5.0)
    assert constraint_margin("<=", 96.0, 100.0, 5.0) < 0
    assert constraint_margin(">=", 1.0, 1.0, 0.0) == pytest.approx(0.0)
    assert constraint_margin(">=", 0.5, 1.0, 0.0) < 0


@pytest.mark.unit
def test_classify_hpc_vs_constraint() -> None:
    status, *_ = classify_result(outputs=None, error="ssh timeout", hpc_failure=True)
    assert status == FeasibilityClass.HPC_FAILURE
    status, *_ = classify_result(outputs={"converged": False})
    assert status == FeasibilityClass.NON_CONVERGENCE
    status, reason, _, _, _ = classify_result(
        outputs={
            "converged": False,
            "kpi_converged": True,
            "P_peak_bar": 50.0,
            "I_max": 0.2,
            "dP_dtheta_max_bar_per_deg": 1.0,
        },
        constraints=default_constraints(),
    )
    assert status == FeasibilityClass.FEASIBLE
    assert "KPI" in reason
    status, reason, _, _, _ = classify_result(
        outputs={"converged": True, "P_peak_bar": 200.0, "I_max": 0.2, "dP_dtheta_max_bar_per_deg": 1.0},
        constraints=default_constraints(),
    )
    assert status == FeasibilityClass.CONSTRAINT_VIOLATION


@pytest.mark.unit
def test_kpi_stability_helper() -> None:
    from noble_loop.convergence import kpi_stability

    hist = [
        {"P_im_mean_bar": 1.0 + 0.2 * (i % 2), "P_em_mean_bar": 1.2, "eta_brake_cycle": 0.3}
        for i in range(10)
    ]
    assert kpi_stability(hist, tol=0.01, window=5)["converged"] is False
    hist_ok = [
        {
            "P_im_mean_bar": 1.0 + 1e-4 * i,
            "P_em_mean_bar": 1.2 + 1e-4 * i,
            "eta_brake_cycle": 0.30 + 1e-5 * i,
        }
        for i in range(10)
    ]
    assert kpi_stability(hist_ok, tol=0.01, window=5)["converged"] is True


@pytest.mark.unit
def test_deterministic_sampling() -> None:
    cfg = load_config(CONFIG)
    vars_ = apply_preset(default_variables(cfg), "spark_only")
    a = sample_decision_space(vars_, n_samples=16, method=SamplingMethod.SOBOL, seed=7)
    b = sample_decision_space(vars_, n_samples=16, method=SamplingMethod.SOBOL, seed=7)
    assert a == b
    c = sample_decision_space(vars_, n_samples=16, method=SamplingMethod.LATIN_HYPERCUBE, seed=7)
    assert len(c) == 16


@pytest.mark.unit
def test_input_hash_cache(tmp_path: Path) -> None:
    h1 = input_hash(
        model_version="1",
        speed_rpm=2000,
        load_value=5.0,
        decision={"spark_timing_deg_aTDC": -10.0},
        baseline_config_hash="abc",
    )
    h2 = input_hash(
        model_version="1",
        speed_rpm=2000,
        load_value=5.0,
        decision={"spark_timing_deg_aTDC": -10.0},
        baseline_config_hash="abc",
    )
    assert h1 == h2
    cache = ResultCache(tmp_path)
    cache.put(h1, {"ok": True, "case_id": "x"})
    assert cache.get(h1)["ok"] is True


@pytest.mark.unit
def test_surrogate_synthetic() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(40, 2))
    y = X[:, 0] ** 2 + 0.5 * X[:, 1]
    model = RBFSurrogate()
    model.fit(X[:30], y[:30])
    m = model.metrics(X[30:], y[30:])
    assert m["r2"] > 0.9


@pytest.mark.unit
def test_mock_end_to_end_optimisation(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="Mock E2E", preset="spark_only", repo_root=tmp_path)
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=2000,
        speed_rpm_n=1,
        load_metric="mdot_o2_g_s",
        load_min=8.0,
        load_max=8.0,
        load_n=1,
    )
    study.n_samples = 24
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(
        study, cfg=cfg, use_mock=True, repo_root=tmp_path
    )
    assert study.n_feasible_samples >= 5
    study = optimise_map(study, cfg=cfg, use_mock=True, confirm=True, repo_root=tmp_path)
    assert study.map_cells
    cell = study.map_cells[0]
    assert "spark_timing_deg_aTDC" in cell.decision_raw
    spark = cell.decision_raw["spark_timing_deg_aTDC"]
    assert -40.0 <= spark <= 20.0
    paths = export_current(study, tmp_path, draft=True)
    assert Path(paths["study"]).is_file()
    assert Path(paths["report"]).read_text(encoding="utf-8").find("not been experimentally") >= 0


@pytest.mark.unit
def test_smoothing_does_not_mutate_raw() -> None:
    from noble_loop.optimisation.schema import MapCell

    cell = MapCell(
        speed_rpm=2000,
        load_value=8,
        decision_raw={"spark_timing_deg_aTDC": -12.0},
        decision_smoothed={"spark_timing_deg_aTDC": -10.0},
    )
    raw = dict(cell.decision_raw)
    cell.decision_smoothed["spark_timing_deg_aTDC"] = -8.0
    assert cell.decision_raw == raw


@pytest.mark.unit
def test_parallel_mock_sampling(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="parallel-mock", preset="spark_only", repo_root=tmp_path)
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=2000,
        speed_rpm_n=1,
        load_metric="mdot_o2_g_s",
        load_min=8.0,
        load_max=8.0,
        load_n=1,
    )
    study.n_samples = 8
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(
        study, cfg=cfg, use_mock=True, n_workers=4, repo_root=tmp_path
    )
    assert study.n_completed_samples == 8
    assert all(s.outputs for s in study.samples if not s.excluded)


@pytest.mark.unit
def test_constraint_edit_reclassifies_cached_samples(tmp_path: Path) -> None:
    """Changing limits must refresh status/margins without re-running the engine."""
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="reclass", preset="spark_only", repo_root=tmp_path)
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=2000,
        speed_rpm_n=1,
        load_metric="mdot_o2_g_s",
        load_min=8.0,
        load_max=8.0,
        load_n=1,
    )
    study.n_samples = 4
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(study, cfg=cfg, use_mock=True, repo_root=tmp_path)
    assert study.n_feasible_samples >= 1

    # Tighten peak pressure so previously feasible cases fail.
    cons = [c.model_copy(deep=True) for c in study.constraints]
    for c in cons:
        if c.key == "max_p_peak":
            c.enabled = True
            c.limit = 1.0  # bar — mock peaks are much higher
    study = update_study(study, {"constraints": [c.model_dump(mode="json") for c in cons]}, tmp_path)
    assert any(s.status == FeasibilityClass.CONSTRAINT_VIOLATION for s in study.samples)

    # Prepare again (cache hits) must keep the new classification.
    study2 = prepare_sampling(load_study(study.study_id, tmp_path), cfg=cfg, repo_root=tmp_path)
    assert any(s.status == FeasibilityClass.CONSTRAINT_VIOLATION for s in study2.samples)
    assert reclassify_samples(study2, repo_root=tmp_path) >= 1


@pytest.mark.unit
def test_existing_config_unaffected() -> None:
    """Optimisation import must not alter SimulatorConfig defaults."""
    cfg = load_config(CONFIG)
    before = cfg.model_dump(mode="json")
    _ = create_study(cfg=cfg, name="noop", repo_root=Path("results/opt_studies"))
    after = load_config(CONFIG).model_dump(mode="json")
    assert before == after


@pytest.mark.unit
def test_nonrectangular_envelope() -> None:
    axes = MapAxes(
        speed_rpm_min=1000,
        speed_rpm_max=3000,
        speed_rpm_n=3,
        load_metric="mdot_o2_g_s",
        load_min=2,
        load_max=13,
        load_n=5,
        load_envelope=[
            {"speed_rpm": 1000, "load_max": 6},
            {"speed_rpm": 3000, "load_max": 13},
        ],
    )
    pts = speed_load_grid(axes)
    assert all(L <= 6.01 for N, L in pts if abs(N - 1000) < 1)
