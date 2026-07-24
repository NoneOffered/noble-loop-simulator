"""Bulk reset / re-queue samples by status (e.g. incomplete_result)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from noble_loop.api import create_app
from noble_loop.config import load_config
from noble_loop.optimisation.cache import ResultCache
from noble_loop.optimisation.schema import FeasibilityClass, OptimisationStudy, SampleCase
from noble_loop.optimisation.service import (
    create_study,
    evaluate_pending_samples,
    load_study,
    prepare_sampling,
    reset_samples_by_status,
    sample_case_dir,
    save_study,
    study_dir,
)
from noble_loop.optimisation.schema import MapAxes, SamplingMethod
from noble_loop.project import load_project, project_from_yaml, save_project

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


def _case(case_id: str, status: FeasibilityClass) -> SampleCase:
    return SampleCase(
        case_id=case_id,
        input_hash=f"h-{case_id}",
        speed_rpm=2000.0,
        load_value=8.0,
        status=status,
        outputs={"eta_brake_thermal": 0.1} if status != FeasibilityClass.PENDING else {},
    )


def test_reset_samples_by_status_incomplete_only(tmp_path: Path) -> None:
    study = OptimisationStudy(study_id="rst", name="t", output_dir=str(tmp_path / "rst"))
    study.samples = [
        _case("a", FeasibilityClass.INCOMPLETE),
        _case("b", FeasibilityClass.FEASIBLE),
        _case("c", FeasibilityClass.INCOMPLETE),
        _case("d", FeasibilityClass.PENDING),
    ]
    ids = reset_samples_by_status(
        study,
        ["incomplete_result"],
        clear_cache=False,
        repo_root=tmp_path,
    )
    assert set(ids) == {"a", "c"}
    by_id = {s.case_id: s for s in study.samples}
    assert by_id["a"].status == FeasibilityClass.PENDING
    assert by_id["c"].status == FeasibilityClass.PENDING
    assert by_id["b"].status == FeasibilityClass.FEASIBLE
    assert by_id["d"].status == FeasibilityClass.PENDING
    assert by_id["a"].outputs == {}


@pytest.mark.unit
def test_overwrite_nc_and_incomplete_in_place(tmp_path: Path) -> None:
    """Failed statuses are wiped + re-evaluated on the same case_id rows."""
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="overwrite-nc", preset="spark_only", repo_root=tmp_path)
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=2000,
        speed_rpm_n=1,
        load_min=8.0,
        load_max=8.0,
        load_n=1,
    )
    study.n_samples = 8
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(study, cfg=cfg, use_mock=True, repo_root=tmp_path)
    assert study.n_completed_samples == 8
    assert len(study.samples) == 8

    feasible = next(s for s in study.samples if s.status == FeasibilityClass.FEASIBLE)
    keep_id = feasible.case_id
    keep_eta = float(feasible.outputs["eta_brake_thermal"])
    keep_hash = feasible.input_hash

    # Poison two as NC and two as incomplete with distinctive stale outputs + cache + artifacts.
    nc_ids = [s.case_id for s in study.samples if s.case_id != keep_id][:2]
    inc_ids = [s.case_id for s in study.samples if s.case_id not in {keep_id, *nc_ids}][:2]
    cache = ResultCache(study_dir(study.study_id, tmp_path))
    stale_eta = -0.999
    for s in study.samples:
        if s.case_id in nc_ids:
            s.status = FeasibilityClass.NON_CONVERGENCE
            s.error = "forced NC"
            s.outputs = {"eta_brake_thermal": stale_eta, "converged": 0.0}
            s.cached = True
            cache.put(s.input_hash, s.model_dump(mode="json"))
            art = sample_case_dir(study.study_id, s.case_id, tmp_path)
            art.mkdir(parents=True, exist_ok=True)
            (art / "cycle.csv").write_text("theta,P\n0,1\n", encoding="utf-8")
        elif s.case_id in inc_ids:
            s.status = FeasibilityClass.INCOMPLETE
            s.error = "forced incomplete"
            s.outputs = {"eta_brake_thermal": stale_eta}
            s.cached = True
            cache.put(s.input_hash, s.model_dump(mode="json"))
            art = sample_case_dir(study.study_id, s.case_id, tmp_path)
            art.mkdir(parents=True, exist_ok=True)
            (art / "cycle.csv").write_text("theta,P\n0,1\n", encoding="utf-8")
    save_study(study, tmp_path)

    case_ids_before = [s.case_id for s in study.samples]
    reset_ids = reset_samples_by_status(
        study,
        ["numerical_non_convergence", "incomplete_result"],
        clear_cache=True,
        repo_root=tmp_path,
    )
    assert set(reset_ids) == set(nc_ids) | set(inc_ids)

    by_id = {s.case_id: s for s in study.samples}
    for cid in reset_ids:
        assert by_id[cid].status == FeasibilityClass.PENDING
        assert by_id[cid].outputs == {}
        assert by_id[cid].cached is False
        assert cache.get(by_id[cid].input_hash) is None
        assert not sample_case_dir(study.study_id, cid, tmp_path).exists()

    # Untouched feasible still has outputs and was not reset.
    assert by_id[keep_id].status == FeasibilityClass.FEASIBLE
    assert float(by_id[keep_id].outputs["eta_brake_thermal"]) == pytest.approx(keep_eta)

    study = evaluate_pending_samples(
        study,
        cfg=cfg,
        use_mock=True,
        repo_root=tmp_path,
        case_ids=reset_ids,
    )
    by_id = {s.case_id: s for s in study.samples}

    # Same rows / same study size — overwrite in place, no duplicates.
    assert [s.case_id for s in study.samples] == case_ids_before
    assert len(study.samples) == 8

    for cid in reset_ids:
        assert by_id[cid].status != FeasibilityClass.PENDING
        assert by_id[cid].outputs
        assert float(by_id[cid].outputs.get("eta_brake_thermal", stale_eta)) != pytest.approx(
            stale_eta
        )
        # Fresh cache entry written for the same input hash.
        assert cache.get(by_id[cid].input_hash) is not None

    assert by_id[keep_id].status == FeasibilityClass.FEASIBLE
    assert by_id[keep_id].input_hash == keep_hash
    assert float(by_id[keep_id].outputs["eta_brake_thermal"]) == pytest.approx(keep_eta)


@pytest.mark.unit
def test_rerun_incomplete_mock_evaluate_only_those(tmp_path: Path) -> None:
    """Reset incomplete → pending, then mock-evaluate: feasible cases stay put."""
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="rerun-inc", preset="spark_only", repo_root=tmp_path)
    study.map_axes = MapAxes(
        speed_rpm_min=2000,
        speed_rpm_max=2000,
        speed_rpm_n=1,
        load_min=8.0,
        load_max=8.0,
        load_n=1,
    )
    study.n_samples = 6
    study.sampling_method = SamplingMethod.LATIN_HYPERCUBE
    study = prepare_sampling(study, cfg=cfg, repo_root=tmp_path)
    study = evaluate_pending_samples(study, cfg=cfg, use_mock=True, repo_root=tmp_path)
    assert study.n_completed_samples == 6

    # Mark two as incomplete; remember a feasible case id + outputs.
    feasible = next(s for s in study.samples if s.status == FeasibilityClass.FEASIBLE)
    keep_id = feasible.case_id
    keep_eta = float(feasible.outputs.get("eta_brake_thermal", float("nan")))
    incomplete_ids = [s.case_id for s in study.samples[:2]]
    for s in study.samples:
        if s.case_id in incomplete_ids:
            s.status = FeasibilityClass.INCOMPLETE
            s.error = "simulated incomplete"
            s.outputs = {}
    save_study(study, tmp_path)

    reset_ids = reset_samples_by_status(
        study, ["incomplete_result"], clear_cache=True, repo_root=tmp_path
    )
    assert set(reset_ids) == set(incomplete_ids)

    study = evaluate_pending_samples(
        study,
        cfg=cfg,
        use_mock=True,
        repo_root=tmp_path,
        case_ids=reset_ids,
    )
    by_id = {s.case_id: s for s in study.samples}
    assert by_id[keep_id].status == FeasibilityClass.FEASIBLE
    assert float(by_id[keep_id].outputs["eta_brake_thermal"]) == pytest.approx(keep_eta)
    for cid in incomplete_ids:
        assert by_id[cid].status != FeasibilityClass.PENDING
        assert by_id[cid].status != FeasibilityClass.INCOMPLETE
        assert by_id[cid].outputs


@pytest.fixture()
def opt_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    default = tmp_path / "default.npl.json"
    doc = project_from_yaml(CONFIG, name="test")
    save_project(doc, default)

    import noble_loop.api.routes.project as proj_routes
    import noble_loop.project as project_mod
    import noble_loop.api.executor as exec_mod

    monkeypatch.setattr(project_mod, "default_project_path", lambda: default)
    monkeypatch.setattr(project_mod, "ensure_default_project", lambda: default)
    monkeypatch.setattr(exec_mod, "get_executor", lambda: "local")
    proj_routes._session["path"] = str(default)
    proj_routes._session["project"] = load_project(default)
    proj_routes._session["dirty"] = False

    app = create_app()
    with TestClient(app) as c:
        # Lifespan sets repo_root to the real checkout — override for isolation.
        app.state.repo_root = tmp_path
        yield c


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 60.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["state"] not in ("queued", "running"):
            return body
        time.sleep(0.15)
    raise AssertionError(f"job {job_id} did not finish in {timeout_s}s")


@pytest.mark.unit
def test_api_rerun_by_status_incomplete_mock(opt_client: TestClient, tmp_path: Path) -> None:
    """API: re-queue incomplete_result and submit mock local job for those cases only."""
    created = opt_client.post(
        "/api/optimisation/studies",
        json={"name": "API incomplete rerun", "preset": "spark_only"},
    )
    assert created.status_code == 200
    study_id = created.json()["study"]["study_id"]

    # Shrink map + samples via patch, then prepare + mock sample.
    patch = opt_client.patch(
        f"/api/optimisation/studies/{study_id}",
        json={
            "patch": {
                "n_samples": 4,
                "operating_mode": "single_operating_point",
                "map_axes": {
                    "speed_rpm_min": 2000,
                    "speed_rpm_max": 2000,
                    "speed_rpm_n": 1,
                    "load_min": 8,
                    "load_max": 8,
                    "load_n": 1,
                    "load_metric": "mdot_o2_g_s",
                    "load_envelope": [],
                },
            }
        },
    )
    assert patch.status_code == 200
    prep = opt_client.post(f"/api/optimisation/studies/{study_id}/prepare-sampling", json={})
    assert prep.status_code == 200

    job = opt_client.post(
        f"/api/optimisation/studies/{study_id}/run-sampling",
        json={"use_mock": True, "n_workers": 2},
    )
    assert job.status_code == 200
    finished = _wait_job(opt_client, job.json()["id"])
    assert finished["state"] == "complete"

    study = load_study(study_id, tmp_path)
    assert len(study.samples) == 4
    incomplete_ids = [s.case_id for s in study.samples[:2]]
    for s in study.samples:
        if s.case_id in incomplete_ids:
            s.status = FeasibilityClass.INCOMPLETE
            s.error = "forced incomplete for test"
            s.outputs = {}
    save_study(study, tmp_path)

    rerun = opt_client.post(
        f"/api/optimisation/studies/{study_id}/rerun-by-status",
        json={
            "statuses": ["incomplete_result"],
            "use_mock": True,
            "n_workers": 2,
            "run_now": True,
        },
    )
    assert rerun.status_code == 200, rerun.text
    body = rerun.json()
    assert set(body["reset_case_ids"]) == set(incomplete_ids)
    assert body["job"] is not None
    finished2 = _wait_job(opt_client, body["job"]["id"])
    assert finished2["state"] == "complete"

    study2 = load_study(study_id, tmp_path)
    by_id = {s.case_id: s for s in study2.samples}
    for cid in incomplete_ids:
        assert by_id[cid].status != FeasibilityClass.INCOMPLETE
        assert by_id[cid].status != FeasibilityClass.PENDING
        assert by_id[cid].outputs
    # Cases that were never marked incomplete should still be finished.
    for s in study2.samples:
        if s.case_id not in incomplete_ids:
            assert s.status != FeasibilityClass.PENDING


@pytest.mark.unit
def test_api_overwrite_nc_and_incomplete(opt_client: TestClient, tmp_path: Path) -> None:
    """API path used by the UI panel overwrites NC + incomplete in place."""
    created = opt_client.post(
        "/api/optimisation/studies",
        json={"name": "API overwrite NC", "preset": "spark_only"},
    )
    assert created.status_code == 200
    study_id = created.json()["study"]["study_id"]

    patch = opt_client.patch(
        f"/api/optimisation/studies/{study_id}",
        json={
            "patch": {
                "n_samples": 6,
                "operating_mode": "single_operating_point",
                "map_axes": {
                    "speed_rpm_min": 2000,
                    "speed_rpm_max": 2000,
                    "speed_rpm_n": 1,
                    "load_min": 8,
                    "load_max": 8,
                    "load_n": 1,
                    "load_metric": "mdot_o2_g_s",
                    "load_envelope": [],
                },
            }
        },
    )
    assert patch.status_code == 200
    assert (
        opt_client.post(f"/api/optimisation/studies/{study_id}/prepare-sampling", json={}).status_code
        == 200
    )
    job = opt_client.post(
        f"/api/optimisation/studies/{study_id}/run-sampling",
        json={"use_mock": True, "n_workers": 2},
    )
    assert job.status_code == 200
    assert _wait_job(opt_client, job.json()["id"])["state"] == "complete"

    study = load_study(study_id, tmp_path)
    ids_before = [s.case_id for s in study.samples]
    feasible = next(s for s in study.samples if s.status == FeasibilityClass.FEASIBLE)
    keep_id = feasible.case_id
    keep_eta = float(feasible.outputs["eta_brake_thermal"])
    others = [s for s in study.samples if s.case_id != keep_id]
    nc_ids = [others[0].case_id, others[1].case_id]
    inc_ids = [others[2].case_id]
    stale = -0.5
    for s in study.samples:
        if s.case_id in nc_ids:
            s.status = FeasibilityClass.NON_CONVERGENCE
            s.outputs = {"eta_brake_thermal": stale}
            s.error = "nc"
        elif s.case_id in inc_ids:
            s.status = FeasibilityClass.INCOMPLETE
            s.outputs = {"eta_brake_thermal": stale}
            s.error = "inc"
    save_study(study, tmp_path)

    rerun = opt_client.post(
        f"/api/optimisation/studies/{study_id}/rerun-by-status",
        json={
            "statuses": ["numerical_non_convergence", "incomplete_result"],
            "use_mock": True,
            "n_workers": 2,
            "run_now": True,
        },
    )
    assert rerun.status_code == 200, rerun.text
    body = rerun.json()
    assert set(body["reset_case_ids"]) == set(nc_ids) | set(inc_ids)
    assert body["job"] is not None
    assert _wait_job(opt_client, body["job"]["id"])["state"] == "complete"

    study2 = load_study(study_id, tmp_path)
    assert [s.case_id for s in study2.samples] == ids_before
    by_id = {s.case_id: s for s in study2.samples}
    assert by_id[keep_id].status == FeasibilityClass.FEASIBLE
    assert float(by_id[keep_id].outputs["eta_brake_thermal"]) == pytest.approx(keep_eta)
    for cid in nc_ids + inc_ids:
        assert by_id[cid].status not in (
            FeasibilityClass.PENDING,
            FeasibilityClass.NON_CONVERGENCE,
            FeasibilityClass.INCOMPLETE,
        )
        assert float(by_id[cid].outputs["eta_brake_thermal"]) != pytest.approx(stale)
