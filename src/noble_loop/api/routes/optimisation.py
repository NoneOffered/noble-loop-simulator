"""REST API for virtual constrained optimisation studies."""

from __future__ import annotations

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
    """Upload study tree, run on Hamilton Slurm, download study back.

    CPU width is chosen in ``run_job_on_hamilton`` from live ``shared`` idle
    capacity (same model for sampling, map confirm, smooth-confirm, robustness).
    ``n_workers`` is only an optional upper clamp when set above the soft default.
    """
    from noble_loop.api.hamilton_client import run_job_on_hamilton

    study_path = opt_service.study_dir(study_id, repo)
    resources = hamilton_defaults_for_kind(kind, n_points)
    user_workers = clamp_n_workers(n_workers, n_points=n_points)
    # Soft default cpus are a fallback only; live idle sizing overwrites -c/mem.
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
        f"sizing from live shared idle capacity"
        + (f", workers_max={user_workers}" if user_workers and user_workers > 32 else "")
        + ")",
        source="optimisation",
    )
    return run_job_on_hamilton(
        job,
        repo_root=repo,
        payload=remote_payload,
        upload_artifacts=[study_path],
        local_artifacts=[study_path],
        n_points=n_points,
        **resources,
    )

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
def get_study(study_id: str, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"study": study.model_dump(mode="json"), "header": study.summary_header()}


@router.delete("/studies/{study_id}")
def delete_study(study_id: str, request: Request) -> dict[str, Any]:
    try:
        opt_service.delete_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"ok": True, "study_id": study_id}


class ClearCacheBody(BaseModel):
    reset_samples: bool = True


@router.post("/studies/{study_id}/clear-cache")
def clear_cache(study_id: str, body: ClearCacheBody, request: Request) -> dict[str, Any]:
    """Wipe on-disk case cache so Submit re-runs engine cases (not skip-as-cached)."""
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    info = opt_service.clear_study_cache(
        study, reset_samples=body.reset_samples, repo_root=_repo(request)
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
            ),
        },
    }


@router.patch("/studies/{study_id}")
def patch_study(study_id: str, body: PatchStudyBody, request: Request) -> dict[str, Any]:
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    study = opt_service.update_study(study, body.patch, _repo(request))
    return {"study": study.model_dump(mode="json"), "header": study.summary_header()}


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
    executor = get_executor()

    def work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        if not s.samples:
            s = opt_service.prepare_sampling(s, cfg=cfg, repo_root=repo)
            job.log(
                f"Prepared sample plan: {len(s.samples)} cases "
                f"({sum(1 for c in s.samples if c.status.value == 'pending')} pending)",
                source="optimisation",
            )
        pending0 = sum(
            1
            for c in s.samples
            if c.status.value == "pending" and not c.excluded and not c.cached
        )
        job.log(
            f"Optimisation sampling study={study_id} | pending={pending0} | "
            f"executor={executor} | mock={use_mock} | workers={n_workers or 'auto'} | "
            f"max_cycles={max_cycles or 'cfg'}",
            source="optimisation",
        )

        # Real engine cases → Hamilton when selected; mock stays local.
        if executor == "hamilton" and not use_mock:
            opt_service.save_study(s, repo)
            return _hamilton_opt_job(
                job,
                repo=repo,
                study_id=study_id,
                kind="optimisation_sampling",
                payload={
                    "config": cfg.model_dump(mode="json"),
                    "use_mock": False,
                    "max_cycles": max_cycles,
                    "ca_step_deg": ca_step_deg,
                },
                n_points=pending0 or len(s.samples),
                n_workers=n_workers,
            )

        def progress(frac: float, msg: str, source: str = "optimisation") -> None:
            if job.is_cancel_requested():
                raise JobCancelled("Cancelled")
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
        "study": s.model_dump(mode="json"),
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
    executor = get_executor()
    n_ops = len(opt_service.operating_points(study0))

    def work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Map optimisation study={study_id} | cells≈{n_ops} | "
            f"executor={executor} | mock={use_mock} | confirm={confirm} | "
            f"workers={n_workers or 'auto'}",
            source="optimisation",
        )
        job.progress = 0.05

        # Full-model confirmation is the expensive part → Hamilton when selected.
        if executor == "hamilton" and not use_mock and confirm:
            opt_service.save_study(s, repo)
            result = _hamilton_opt_job(
                job,
                repo=repo,
                study_id=study_id,
                kind="optimisation_map",
                payload={
                    "config": cfg.model_dump(mode="json"),
                    "use_mock": False,
                    "confirm": True,
                },
                n_points=n_ops,
                n_workers=n_workers,
            )
            job.progress = 1.0
            return result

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

    job = jobs.submit("optimisation_map", work)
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
    executor = get_executor()
    n_cells = len(study.map_cells)
    n_workers = body.n_workers

    def work(job: JobRecord) -> dict[str, Any]:
        s = opt_service.load_study(study_id, repo)
        cfg = SimulatorConfig.model_validate(s.baseline_config)
        job.log(
            f"Confirming smoothed maps… executor={executor} mock={use_mock} "
            f"cells≈{n_cells} workers={n_workers or 'auto'}",
            source="optimisation",
        )
        if executor == "hamilton" and not use_mock:
            opt_service.save_study(s, repo)
            return _hamilton_opt_job(
                job,
                repo=repo,
                study_id=study_id,
                kind="optimisation_smooth_confirm",
                payload={"config": cfg.model_dump(mode="json"), "use_mock": False},
                n_points=n_cells,
                n_workers=n_workers,
            )
        s = opt_service.confirm_smoothed_maps(
            s,
            cfg=cfg,
            use_mock=use_mock,
            n_workers=n_workers,
            repo_root=repo,
        )
        from noble_loop.optimisation.confirmation import confirmation_coverage

        return {
            "study_id": s.study_id,
            "confirmation": confirmation_coverage(s),
            "executor": "local",
        }

    job = jobs.submit("optimisation_smooth_confirm", work)
    return {"job": job.to_dict(), "study": study.model_dump(mode="json")}


@router.post("/studies/{study_id}/robustness")
def robustness(study_id: str, body: RobustnessBody, request: Request) -> dict[str, Any]:
    jobs = _jobs(request)
    try:
        study = opt_service.load_study(study_id, _repo(request))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    cfg = SimulatorConfig.model_validate(study.baseline_config or _project(request).config)
    use_mock = bool(body.use_mock)
    n_samples = int(body.n_samples)
    executor = get_executor()
    repo = _repo(request)

    # Cheap mock / local path stays synchronous; Hamilton runs as a job.
    if executor != "hamilton" or use_mock:
        try:
            study = opt_service.run_study_robustness(
                study,
                cfg=cfg,
                use_mock=use_mock,
                n_samples=n_samples,
                repo_root=repo,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "study": study.model_dump(mode="json"),
            "header": study.summary_header(),
            "robustness": study.robustness_results,
            "executor": "local",
        }

    if jobs.any_running():
        raise HTTPException(409, "A simulation job is already running")
    if not study.map_cells:
        raise HTTPException(400, "No map cells — run optimisation first")

    def work(job: JobRecord) -> dict[str, Any]:
        opt_service.save_study(study, repo)
        return _hamilton_opt_job(
            job,
            repo=repo,
            study_id=study_id,
            kind="optimisation_robustness",
            payload={
                "config": cfg.model_dump(mode="json"),
                "use_mock": False,
                "n_samples": n_samples,
            },
            n_points=n_samples,
            n_workers=body.n_workers,
        )

    job = jobs.submit("optimisation_robustness", work)
    return {"job": job.to_dict(), "executor": "hamilton"}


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
