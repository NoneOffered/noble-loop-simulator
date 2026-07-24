"""REST API for virtual constrained optimisation studies."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from noble_loop.api.executor import (
    clamp_n_workers,
    get_executor,
    hamilton_defaults_for_kind,
)
from noble_loop.api.jobs import JobCancelled, JobManager, JobRecord
from noble_loop.config import SimulatorConfig
from noble_loop.optimisation import service as opt_service
from noble_loop.optimisation.constraints import objectives_catalogue_payload
from noble_loop.optimisation.schema import OptimisationStudy, StudyStage
from noble_loop.optimisation.variables import catalogue_payload
from noble_loop.project import ProjectDocument

router = APIRouter()


def _repo(request: Request) -> Path:
    return Path(getattr(request.app.state, "repo_root", Path.cwd()))


def _jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def _project(request: Request) -> ProjectDocument:
    del request
    from noble_loop.api.routes import project as project_routes

    return project_routes._get_project()


def _hamilton_opt_job(
    job: JobRecord,
    *,
    repo: Path,
    study_id: str,
    kind: str,
    payload: dict[str, Any],
    n_points: int | None,
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Upload study tree, run on Hamilton (1-core job array), download study.json.

    Array throttle is sized from partition-wide idle CPUs so tasks can land on
    any free node. ``n_workers`` is an optional concurrency ceiling (toolbar
    Workers). Local fetch pulls ``study.json`` only (not the run-cache tree).
    """
    from noble_loop.api.hamilton_client import run_job_on_hamilton

    study_path = opt_service.study_dir(study_id, repo)
    study_json = study_path / "study.json"
    resources = hamilton_defaults_for_kind(kind, n_points)
    user_workers = clamp_n_workers(n_workers, n_points=n_points)
    remote_payload = {
        **payload,
        "kind": kind,
        "study_id": study_id,
        "n_points": n_points,
        "flexible_capacity": True,
    }
    if user_workers is not None:
        remote_payload["n_workers_max"] = user_workers
    job.log(
        f"Dispatching {kind} to Hamilton "
        f"(study={study_id}, work_items≈{n_points}; "
        f"same 1-core array model as map optimise"
        + (f", workers_max={user_workers}" if user_workers and user_workers > 32 else "")
        + ")",
        source="optimisation",
    )
    return run_job_on_hamilton(
        job,
        repo_root=repo,
        payload=remote_payload,
        upload_artifacts=[study_path],
        local_artifacts=[study_json],
        n_points=n_points,
        **resources,
    )


def _submit_opt_engine_job(
    jobs: JobManager,
    *,
    job_kind: str,
    repo: Path,
    study_id: str,
    hamilton_kind: str,
    payload: dict[str, Any],
    n_points: int,
    n_workers: int | None,
    use_mock: bool,
    local_work,
) -> JobRecord:
    """Common runner: Hamilton 1-core arrays when selected, else local pool work.

    Matches map-optimise behaviour for sampling, map confirm, smooth-confirm,
    and robustness. Export stays synchronous (no engine evaluations).
    """
    executor = get_executor()

    def work(job: JobRecord) -> dict[str, Any]:
        if executor == "hamilton" and not use_mock:
            # Ensure study is on disk before upload
            try:
                opt_service.load_study(study_id, repo)
            except FileNotFoundError:
                pass
            return _hamilton_opt_job(
                job,
                repo=repo,
                study_id=study_id,
                kind=hamilton_kind,
                payload=payload,
                n_points=n_points,
                n_workers=n_workers,
            )
        return local_work(job)

    return jobs.submit(job_kind, work)

class CreateStudyBody(BaseModel):
    name: str = "Untitled optimisation study"
    description: str = ""
    preset: str = "spark_only"


class PatchStudyBody(BaseModel):
    patch: dict[str, Any] = Field(default_factory=dict)


class SampleBody(BaseModel):
    use_mock: bool = False
    n_workers: int | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    case_ids: list[str] | None = None


class SampleRerunBody(BaseModel):
    use_mock: bool = False
    n_workers: int | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    cancel_running_task: bool = True
    run_now: bool = True


class RerunByStatusBody(BaseModel):
    """Reset samples in given statuses to pending, optionally submit them."""

    statuses: list[str] = Field(default_factory=lambda: ["incomplete_result"])
    use_mock: bool = False
    n_workers: int | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    run_now: bool = True


class SampleCycleTracesBody(BaseModel):
    force: bool = False
    max_cycles: int | None = None
    ca_step_deg: float | None = None


class OptimiseBody(BaseModel):
    use_mock: bool = False
    confirm: bool = True
    n_workers: int | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None


class ExportBody(BaseModel):
    draft: bool = False


class AdaptiveBody(BaseModel):
    n_new: int = 8


class SmoothBody(BaseModel):
    confirm_after: bool = True
    use_mock: bool = False
    n_workers: int | None = None


class RobustnessBody(BaseModel):
    use_mock: bool = False
    n_samples: int = 24
    n_workers: int | None = None


@router.get("/catalogue")
def get_catalogue(request: Request) -> dict[str, Any]:
    cfg = SimulatorConfig.model_validate(_project(request).config)
    out = catalogue_payload(cfg)
    out.update(objectives_catalogue_payload())
    out["stages"] = [s.value for s in StudyStage]
    out["multi_objective_modes"] = ["single", "weighted_sum", "pareto"]
    out["surrogate_kinds"] = ["rbf", "gpr", "random_forest"]
    out["optimisers"] = ["differential_evolution", "nsga2"]
    out["phase2"] = {
        "adaptive_sampling": True,
        "map_smoothing": True,
        "pareto": True,
        "robustness": True,
        "gpr_requires": "pip install noble-loop[optimisation]",
    }
    return out


@router.get("/studies")
def get_studies(request: Request) -> dict[str, Any]:
    return {"studies": opt_service.list_studies(_repo(request))}


@router.post("/studies")
def post_study(body: CreateStudyBody, request: Request) -> dict[str, Any]:
    cfg = SimulatorConfig.model_validate(_project(request).config)
    study = opt_service.create_study(
        cfg=cfg,
        name=body.name,
        description=body.description,
        preset=body.preset,
        repo_root=_repo(request),
    )
    return {"study": study.model_dump(mode="json"), "header": study.summary_header()}


@router.get("/studies/{study_id}")
def get_study(
    study_id: str,
    request: Request,
    view: str = "lean",
) -> dict[str, Any]:
    """Return study JSON. Default ``view=lean`` slims sample outputs for UI memory.

    Use ``view=full`` for complete sample outputs, ``view=maps`` to omit samples
    (map review uses ``map_cells`` only).
    """
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {
        "study": opt_service.study_client_dict(study, view=view),
        "header": study.summary_header(),
    }


@router.delete("/studies/{study_id}")
def delete_study(study_id: str, request: Request) -> dict[str, Any]:
    try:
        opt_service.delete_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"ok": True, "study_id": study_id}


class ClearCacheBody(BaseModel):
    reset_samples: bool = True
    clear_plan: bool = True


@router.post("/studies/{study_id}/clear-cache")
def clear_cache(study_id: str, body: ClearCacheBody, request: Request) -> dict[str, Any]:
    """Wipe on-disk case cache and (by default) discard the sample plan."""
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    info = opt_service.clear_study_cache(
        study,
        reset_samples=body.reset_samples,
        clear_plan=body.clear_plan,
        repo_root=_repo(request),
    )
    study = opt_service.load_study(study_id, _repo(request))
    pending = sum(1 for s in study.samples if s.status.value == "pending")
    cached = sum(1 for s in study.samples if s.cached)
    return {
        **info,
        "study": study.model_dump(mode="json"),
        "header": study.summary_header(),
        "plan": {
            "n_cases": len(study.samples),
            "pending": pending,
            "cached": cached,
            "invalid": sum(1 for s in study.samples if s.status.value == "invalid_input"),
            "cases_per_job": study.cases_per_job,
            "estimated_jobs": max(
                1, (pending + study.cases_per_job - 1) // max(study.cases_per_job, 1)
            )
            if pending
            else 0,
        },
    }


@router.patch("/studies/{study_id}")
def patch_study(study_id: str, body: PatchStudyBody, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    study = opt_service.update_study(study, body.patch, _repo(request))
    return {
        "study": opt_service.study_client_dict(study, view="lean"),
        "header": study.summary_header(),
    }



@router.get("/studies/{study_id}/samples/{case_id}")
def get_sample_detail(study_id: str, case_id: str, request: Request) -> dict[str, Any]:
    """Sample KPIs / constraints plus whether crank-angle traces are cached."""
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        return opt_service.sample_cycle_status(study, case_id, repo_root=_repo(request))
    except KeyError as exc:
        raise HTTPException(404, f"Unknown case_id {case_id}") from exc


@router.post("/studies/{study_id}/samples/{case_id}/cycle-traces")
def ensure_sample_cycle_traces(
    study_id: str, case_id: str, body: SampleCycleTracesBody, request: Request
) -> dict[str, Any]:
    """Return cached CA traces or re-simulate this one case and cache ``cycle.csv``.

    Sampling does not store crank-angle series. Viewing P–θ re-runs the real
    engine for this sample only (job), then serves plots via ``/api/results/cycle-plot``.
    """
    jobs = _jobs(request)
    repo = _repo(request)
    try:
        study = opt_service.load_study(study_id, repo)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        status = opt_service.sample_cycle_status(study, case_id, repo_root=repo)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown case_id {case_id}") from exc

    if status["available"] and not body.force:
        return {**status, "job": None, "message": "Using cached crank-angle traces."}

    if jobs.any_running():
        raise HTTPException(
            409,
            "A simulation is already running. Wait for it to finish, then load crank-angle traces.",
        )

    max_cycles = body.max_cycles
    ca_step_deg = body.ca_step_deg

    def work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)

        def progress(msg: str) -> None:
            job.log(msg, source="optimisation")

        return opt_service.ensure_sample_cycle_traces(
            s,
            case_id,
            repo_root=repo,
            force=True,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=progress,
        )

    job = jobs.submit("optimisation_sample_cycle", work)
    return {
        **status,
        "available": False,
        "from_cache": False,
        "job": job.to_dict(),
        "message": "Re-simulating this case for crank-angle traces…",
    }

@router.post("/studies/{study_id}/samples/{case_id}/reset")
def reset_sample(study_id: str, case_id: str, request: Request) -> dict[str, Any]:
    """Reset one sample to pending (clears cache entry)."""
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        opt_service.reset_sample(study, case_id, clear_cache=True, repo_root=_repo(request))
    except KeyError as exc:
        raise HTTPException(404, f"Unknown case_id {case_id}") from exc
    study = opt_service.load_study(study_id, _repo(request))
    return {
        "study": opt_service.study_client_dict(study, view="lean"),
        "header": study.summary_header(),
    }


@router.post("/studies/{study_id}/rerun-by-status")
def rerun_by_status(
    study_id: str, body: RerunByStatusBody, request: Request
) -> dict[str, Any]:
    """Reset all samples in ``statuses`` (default: incomplete_result) and optionally run them."""
    repo = _repo(request)
    try:
        study = opt_service.load_study(study_id, repo)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    statuses = [str(s) for s in (body.statuses or ["incomplete_result"])]
    reset_ids = opt_service.reset_samples_by_status(
        study, statuses, clear_cache=True, repo_root=repo
    )
    study = opt_service.load_study(study_id, repo)
    if not reset_ids:
        return {
            "study": opt_service.study_client_dict(study, view="lean"),
            "header": study.summary_header(),
            "reset_case_ids": [],
            "job": None,
            "message": f"No samples with status in {statuses}.",
        }
    if not body.run_now:
        return {
            "study": opt_service.study_client_dict(study, view="lean"),
            "header": study.summary_header(),
            "reset_case_ids": reset_ids,
            "job": None,
            "message": (
                f"Re-queued {len(reset_ids)} sample(s) as pending. "
                "Click Submit simulations to run them."
            ),
        }

    # Submit only the cases we just re-queued.
    job = run_sampling(
        study_id,
        SampleBody(
            use_mock=body.use_mock,
            n_workers=body.n_workers,
            max_cycles=body.max_cycles,
            ca_step_deg=body.ca_step_deg,
            case_ids=reset_ids,
        ),
        request,
    )
    return {
        "study": opt_service.study_client_dict(study, view="lean"),
        "header": study.summary_header(),
        "reset_case_ids": reset_ids,
        "job": job,
        "message": f"Re-queued and submitted {len(reset_ids)} sample(s).",
    }


@router.post("/studies/{study_id}/samples/{case_id}/rerun")
def rerun_sample(
    study_id: str, case_id: str, body: SampleRerunBody, request: Request
) -> dict[str, Any]:
    """Cancel a stuck Slurm array task if needed, reset the case, optionally run it now."""
    jobs = _jobs(request)
    repo = _repo(request)
    try:
        study = opt_service.load_study(study_id, repo)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not any(s.case_id == case_id for s in study.samples):
        raise HTTPException(404, f"Unknown case_id {case_id}")

    cancelled_task: str | None = None
    parent_job_id: str | None = None
    if body.cancel_running_task:
        case_ids: list[str] = []
        slurm: str | None = None
        for jdict in jobs.list_jobs():
            if jdict.get("state") not in ("queued", "running"):
                continue
            result = jdict.get("result") or {}
            rid = str(result.get("study_id") or "")
            if rid and rid != study_id:
                continue
            kind = str(jdict.get("kind") or "")
            if rid == "" and "optimisation" not in kind:
                continue
            case_ids = [str(x) for x in (result.get("array_case_ids") or [])]
            slurm = jdict.get("hamilton_slurm_id") or result.get("hamilton_slurm_id")
            if case_id in case_ids and slurm:
                parent_job_id = str(jdict.get("id"))
                break
            case_ids = []
            slurm = None

        if not case_ids or not slurm:
            meta_path = opt_service.study_dir(study_id, repo) / "active_array.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    case_ids = [str(x) for x in (meta.get("array_case_ids") or [])]
                    slurm = meta.get("hamilton_slurm_id")
                except Exception:  # noqa: BLE001
                    case_ids, slurm = [], None

        if not case_ids:
            case_ids = [s.case_id for s in study.samples if not s.excluded]

        if case_id in case_ids and slurm:
            task_id = case_ids.index(case_id)
            parent_job_id = parent_job_id  # may be None after API restart
            try:
                from noble_loop.api.hamilton_client import scancel_array_task

                cancelled_task = scancel_array_task(str(slurm), task_id)
                if parent_job_id:
                    parent = jobs.get(parent_job_id)
                    if parent is not None:
                        parent.log(
                            f"Cancelled stuck array task {cancelled_task} for {case_id}",
                            severity="warning",
                            source="optimisation",
                        )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    502, f"Failed to cancel Slurm task for {case_id}: {exc}"
                ) from exc

    try:
        opt_service.reset_sample(study, case_id, clear_cache=True, repo_root=repo)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown case_id {case_id}") from exc

    study = opt_service.load_study(study_id, repo)
    out: dict[str, Any] = {
        "study": study.model_dump(mode="json"),
        "header": study.summary_header(),
        "cancelled_slurm_task": cancelled_task,
        "parent_job_id": parent_job_id,
        "case_id": case_id,
    }

    if not body.run_now:
        out["message"] = (
            "Case reset to pending"
            + (f"; cancelled {cancelled_task}" if cancelled_task else "")
            + ". Click Submit simulations to re-run pending cases."
        )
        return out

    if jobs.any_running():
        out["job"] = None
        out["message"] = (
            "Case reset"
            + (f" and Slurm task {cancelled_task} cancelled" if cancelled_task else "")
            + ". Parent batch still running — click Submit after it finishes to re-run "
            "this pending case."
        )
        return out

    cfg0 = SimulatorConfig.model_validate(study.baseline_config)
    use_mock = bool(body.use_mock)
    n_workers = body.n_workers
    max_cycles = body.max_cycles
    ca_step_deg = body.ca_step_deg

    def local_work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            # Do not raise here — cancel_check drains in-flight workers and
            # saves finished cases; JobManager marks CANCELLED after return.
            job.progress = min(0.99, float(frac))
            job.log(msg, source=source)

        s = opt_service.evaluate_pending_samples(
            s,
            cfg=cfg,
            use_mock=use_mock,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            n_workers=n_workers or 1,
            repo_root=repo,
            progress=progress,
            cancel_check=job.is_cancel_requested,
            job_id=job.id,
            case_ids=[case_id],
        )
        return {
            "study_id": s.study_id,
            "case_id": case_id,
            "completed": s.n_completed_samples,
            "feasible": s.n_feasible_samples,
            "total": len(s.samples),
            "executor": "local",
        }

    job = _submit_opt_engine_job(
        jobs,
        job_kind="optimisation_batch",
        repo=repo,
        study_id=study_id,
        hamilton_kind="optimisation_sampling",
        payload={
            "config": cfg0.model_dump(mode="json"),
            "use_mock": False,
            "max_cycles": max_cycles,
            "ca_step_deg": ca_step_deg,
            "case_ids": [case_id],
            "array_case_ids": [case_id],
        },
        n_points=1,
        n_workers=n_workers or 1,
        use_mock=use_mock,
        local_work=local_work,
    )
    out["job"] = job.to_dict()
    out["message"] = f"Re-running {case_id}"
    return out


@router.post("/studies/{study_id}/prepare-sampling")
def prepare_sampling(study_id: str, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    cfg = SimulatorConfig.model_validate(study.baseline_config or _project(request).config)
    study = opt_service.prepare_sampling(study, cfg=cfg, repo_root=_repo(request))
    pending = sum(1 for s in study.samples if s.status.value == "pending")
    cached = sum(1 for s in study.samples if s.cached)
    invalid = sum(1 for s in study.samples if s.status.value == "invalid_input")
    return {
        "study": study.model_dump(mode="json"),
        "header": study.summary_header(),
        "plan": {
            "n_cases": len(study.samples),
            "pending": pending,
            "cached": cached,
            "invalid": invalid,
            "cases_per_job": study.cases_per_job,
            "estimated_jobs": max(1, (pending + study.cases_per_job - 1) // max(study.cases_per_job, 1)),
        },
    }


@router.post("/studies/{study_id}/run-sampling")
def run_sampling(study_id: str, body: SampleBody, request: Request) -> dict[str, Any]:
    jobs = _jobs(request)
    if jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    repo = _repo(request)
    use_mock = bool(body.use_mock)
    max_cycles = body.max_cycles
    ca_step_deg = body.ca_step_deg
    n_workers = body.n_workers
    case_ids = [str(x) for x in (body.case_ids or [])] or None

    # Prepare plan before submit so Hamilton n_points is accurate.
    cfg0 = SimulatorConfig.model_validate(study.baseline_config)
    if not study.samples:
        study = opt_service.prepare_sampling(study, cfg=cfg0, repo_root=repo)
    pending_ids = [
        c.case_id
        for c in study.samples
        if c.status.value == "pending" and not c.excluded and not c.cached
    ]
    if case_ids:
        want = set(case_ids)
        pending_ids = [cid for cid in pending_ids if cid in want]
    pending0 = len(pending_ids)
    opt_service.save_study(study, repo)
    # Persist array mapping so Re-run can scancel a task after an API restart.
    try:
        run_meta = {
            "study_id": study_id,
            "array_case_ids": pending_ids,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = opt_service.study_dir(study_id, repo) / "active_array.json"
        meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    except OSError:
        pass

    def local_work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Optimisation sampling study={study_id} | pending={pending0} | "
            f"executor=local | mock={use_mock} | workers={n_workers or 'auto'}",
            source="optimisation",
        )

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            # Do not raise here — cancel_check drains in-flight workers and
            # saves finished cases; JobManager marks CANCELLED after return.
            job.progress = min(0.99, float(frac))
            job.log(msg, source=source)

        s = opt_service.evaluate_pending_samples(
            s,
            cfg=cfg,
            use_mock=use_mock,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            n_workers=n_workers,
            repo_root=repo,
            progress=progress,
            cancel_check=job.is_cancel_requested,
            job_id=job.id,
            case_ids=pending_ids if case_ids else None,
        )
        job.log(
            f"Sampling finished: completed={s.n_completed_samples} "
            f"feasible={s.n_feasible_samples} total={len(s.samples)}",
            source="optimisation",
        )
        return {
            "study_id": s.study_id,
            "completed": s.n_completed_samples,
            "feasible": s.n_feasible_samples,
            "total": len(s.samples),
            "use_mock": use_mock,
            "max_cycles": max_cycles,
            "n_workers": n_workers,
            "executor": "local",
        }

    job = _submit_opt_engine_job(
        jobs,
        job_kind="optimisation_batch",
        repo=repo,
        study_id=study_id,
        hamilton_kind="optimisation_sampling",
        payload={
            "config": cfg0.model_dump(mode="json"),
            "use_mock": False,
            "max_cycles": max_cycles,
            "ca_step_deg": ca_step_deg,
            "case_ids": pending_ids if case_ids else None,
            "array_case_ids": pending_ids,
        },
        n_points=pending0 or len(study.samples),
        n_workers=n_workers,
        use_mock=use_mock,
        local_work=local_work,
    )
    return job.to_dict()


@router.get("/studies/{study_id}/hamilton-array")
def get_hamilton_array(study_id: str, request: Request) -> dict[str, Any]:
    """Return ``active_array.json`` metadata used for reattach / cancel-after-restart."""
    from noble_loop.api.hamilton_client import load_active_array_meta

    repo = _repo(request)
    try:
        opt_service.load_study(study_id, repo)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    meta = load_active_array_meta(repo, study_id) or {}
    status = str(meta.get("status") or "")
    terminal_meta = {
        "completed",
        "ended_cancelled",
        "ended_preempted",
        "partial_cancelled",
    }
    can = bool(
        meta.get("hamilton_slurm_id")
        and meta.get("remote_job_dir")
        and status not in terminal_meta
    )
    return {
        "study_id": study_id,
        "active_array": meta or None,
        "can_reattach": can,
    }


@router.post("/studies/{study_id}/reattach-hamilton")
def reattach_hamilton(study_id: str, request: Request) -> dict[str, Any]:
    """Resume polling a Slurm array after API/laptop drop (VPN must be connected).

    Does not re-submit work. Live-merges shards into the local study until the
    array finishes, then pulls ``study.json`` back (not the run cache tree).
    """
    jobs = _jobs(request)
    if jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    if get_executor() != "hamilton":
        raise HTTPException(
            400,
            "Switch executor to Hamilton before reattaching (toolbar Local → Hamilton)",
        )

    from noble_loop.api.hamilton_client import (
        load_active_array_meta,
        reattach_job_on_hamilton,
    )

    repo = _repo(request)
    try:
        opt_service.load_study(study_id, repo)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    meta = load_active_array_meta(repo, study_id)
    if not meta or not meta.get("hamilton_slurm_id") or not meta.get("remote_job_dir"):
        raise HTTPException(
            404,
            "No reattachable Hamilton array for this study "
            "(need active_array.json with slurm id + remote_job_dir). "
            "If the array finished, use Submit simulations for remaining pending cases.",
        )

    study_path = opt_service.study_dir(study_id, repo)
    # Pull study.json only — never SFTP the whole study tree (cache can be 10k+ files).
    study_json = study_path / "study.json"

    def work(job: JobRecord) -> dict[str, Any]:
        job.log(
            f"Reattaching to Hamilton array for study={study_id} "
            f"slurm={meta.get('hamilton_slurm_id')}",
            source="optimisation",
        )
        return reattach_job_on_hamilton(
            job,
            repo_root=repo,
            study_id=study_id,
            local_artifacts=[study_json],
            meta=meta,
        )

    job = jobs.submit("optimisation_batch", work)
    return job.to_dict()


@router.post("/studies/{study_id}/fit-surrogate")
def fit_surrogate(study_id: str, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    result = opt_service.advance_to_surrogate(study, _repo(request))
    s: OptimisationStudy = result["study"]
    return {
        "study": opt_service.study_client_dict(s, view="lean"),
        "header": s.summary_header(),
        "quality": result["quality"],
    }


@router.post("/studies/{study_id}/optimise")
def optimise(study_id: str, body: OptimiseBody, request: Request) -> dict[str, Any]:
    jobs = _jobs(request)
    if jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    try:
        study0 = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    repo = _repo(request)
    use_mock = bool(body.use_mock)
    confirm = bool(body.confirm)
    n_workers = body.n_workers
    n_ops = len(opt_service.operating_points(study0))
    cfg0 = SimulatorConfig.model_validate(study0.baseline_config)
    opt_service.save_study(study0, repo)

    def local_work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Map optimisation study={study_id} | cells≈{n_ops} | "
            f"executor=local | mock={use_mock} | confirm={confirm} | "
            f"workers={n_workers or 'auto'}",
            source="optimisation",
        )
        job.progress = 0.05

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            if job.is_cancel_requested():
                raise JobCancelled("Cancelled")
            job.progress = min(0.99, float(frac))
            job.log(msg, source=source)

        s = opt_service.optimise_map(
            s,
            cfg=cfg,
            use_mock=use_mock,
            confirm=confirm,
            n_workers=n_workers,
            repo_root=repo,
            progress=progress,
        )
        job.progress = 1.0
        from noble_loop.optimisation.confirmation import confirmation_coverage

        cov = confirmation_coverage(s)
        job.log(
            f"Optimisation finished: {len(s.map_cells)} map cells | "
            f"confirmed={cov.get('confirmed')}/{cov.get('n_cells', len(s.map_cells))}",
            source="optimisation",
        )
        return {
            "study_id": s.study_id,
            "n_cells": len(s.map_cells),
            "confirmation": cov,
            "use_mock": use_mock,
            "executor": "local",
            "n_workers": n_workers,
        }

    # Surrogate-only (confirm=False) stays local — no full-model array needed.
    if not confirm or use_mock:
        job = jobs.submit("optimisation_map", local_work)
        return job.to_dict()

    job = _submit_opt_engine_job(
        jobs,
        job_kind="optimisation_map",
        repo=repo,
        study_id=study_id,
        hamilton_kind="optimisation_map",
        payload={
            "config": cfg0.model_dump(mode="json"),
            "use_mock": False,
            "confirm": True,
        },
        n_points=n_ops,
        n_workers=n_workers,
        use_mock=False,
        local_work=local_work,
    )
    return job.to_dict()


@router.post("/studies/{study_id}/adaptive-sample")
def adaptive_sample(study_id: str, body: AdaptiveBody, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    cfg = SimulatorConfig.model_validate(study.baseline_config or _project(request).config)
    study = opt_service.add_adaptive_samples(
        study, cfg=cfg, n_new=int(body.n_new), repo_root=_repo(request)
    )
    return {"study": study.model_dump(mode="json"), "header": study.summary_header()}


@router.post("/studies/{study_id}/smooth-maps")
def smooth_maps(study_id: str, body: SmoothBody, request: Request) -> dict[str, Any]:
    jobs = _jobs(request)
    if body.confirm_after and jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    repo = _repo(request)
    study = opt_service.smooth_study_maps(study, repo)
    if not body.confirm_after:
        return {"study": study.model_dump(mode="json"), "header": study.summary_header()}

    use_mock = bool(body.use_mock)
    n_cells = len(study.map_cells)
    n_workers = body.n_workers
    cfg0 = SimulatorConfig.model_validate(study.baseline_config)
    opt_service.save_study(study, repo)

    def local_work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Confirming smoothed maps… executor=local mock={use_mock} "
            f"cells≈{n_cells} workers={n_workers or 'auto'}",
            source="optimisation",
        )

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            if job.is_cancel_requested():
                raise JobCancelled("Cancelled")
            job.progress = min(0.99, float(frac))
            job.log(msg, source=source)

        s = opt_service.confirm_smoothed_maps(
            s,
            cfg=cfg,
            use_mock=use_mock,
            n_workers=n_workers,
            repo_root=repo,
            progress=progress,
        )
        from noble_loop.optimisation.confirmation import confirmation_coverage

        return {
            "study_id": s.study_id,
            "confirmation": confirmation_coverage(s),
            "executor": "local",
        }

    job = _submit_opt_engine_job(
        jobs,
        job_kind="optimisation_smooth_confirm",
        repo=repo,
        study_id=study_id,
        hamilton_kind="optimisation_smooth_confirm",
        payload={"config": cfg0.model_dump(mode="json"), "use_mock": False},
        n_points=n_cells,
        n_workers=n_workers,
        use_mock=use_mock,
        local_work=local_work,
    )
    return {"job": job.to_dict(), "study": study.model_dump(mode="json")}


@router.post("/studies/{study_id}/robustness")
def robustness(study_id: str, body: RobustnessBody, request: Request) -> dict[str, Any]:
    jobs = _jobs(request)
    if jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not study.map_cells:
        raise HTTPException(400, "No map cells — run optimisation first")

    repo = _repo(request)
    cfg = SimulatorConfig.model_validate(study.baseline_config or _project(request).config)
    use_mock = bool(body.use_mock)
    n_samples = int(body.n_samples)
    n_workers = body.n_workers
    opt_service.save_study(study, repo)

    def local_work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg_i = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Robustness n_samples={n_samples} executor=local "
            f"workers={n_workers or 'auto'} mock={use_mock}",
            source="optimisation",
        )

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            if job.is_cancel_requested():
                raise JobCancelled("Cancelled")
            job.progress = min(0.99, float(frac))
            job.log(msg, source=source)

        try:
            s = opt_service.run_study_robustness(
                s,
                cfg=cfg_i,
                use_mock=use_mock,
                n_samples=n_samples,
                n_workers=n_workers,
                repo_root=repo,
                progress=progress,
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        return {
            "study_id": s.study_id,
            "robustness": s.robustness_results,
            "executor": "local",
            "n_workers": n_workers,
        }

    job = _submit_opt_engine_job(
        jobs,
        job_kind="optimisation_robustness",
        repo=repo,
        study_id=study_id,
        hamilton_kind="optimisation_robustness",
        payload={
            "config": cfg.model_dump(mode="json"),
            "use_mock": False,
            "n_samples": n_samples,
        },
        n_points=n_samples,
        n_workers=n_workers,
        use_mock=use_mock,
        local_work=local_work,
    )
    return {"job": job.to_dict(), "executor": get_executor()}


@router.post("/studies/{study_id}/export")
def export_study_route(study_id: str, body: ExportBody, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        paths = opt_service.export_current(study, _repo(request), draft=body.draft)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"paths": paths, "disclaimer": study.disclaimer, "draft": body.draft}
