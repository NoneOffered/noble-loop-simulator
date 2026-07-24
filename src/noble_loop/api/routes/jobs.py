"""Simulation job endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from noble_loop.api.executor import (
    MAX_SWEEP_WORKERS,
    clamp_n_workers,
    get_executor,
    hamilton_defaults_for_kind,
    hamilton_mem_for_cpus,
    persisted_executor,
    set_executor,
)
from noble_loop.api.jobs import run_single_point_job, run_sweep_job
from noble_loop.api.routes.project import _get_project, _session

router = APIRouter()


class RunSingleRequest(BaseModel):
    mode: Literal["motored", "fired"] = "fired"
    speed_rpm: float | None = None
    m_o2_g_cycle: float | None = None
    mdot_o2_g_s: float | None = None  # legacy absolute [g/s]
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    out_dir: str = "results/ui_run"


class RunSweepRequest(BaseModel):
    kind: Literal[
        "full_load",
        "speed_load_map",
        "spark_timing",
        "valve_timing",
        "compression_ratio",
        "parameter",
        "injection_location",
    ]
    mode: Literal["motored", "fired"] = "fired"
    speeds_rpm: list[float] | None = None
    m_o2_g_cycle: float | None = None
    mdot_o2_g_s: float | None = None  # legacy absolute [g/s]
    m_o2_g_cycle_list: list[float] | None = None
    mdot_o2_g_s_list: list[float] | None = None  # legacy absolute [g/s] grid
    spark_timings_deg_aTDC: list[float] | None = None
    compression_ratios: list[float] | None = None
    speed_rpm: float | None = None
    x_axis: str | None = None
    x_values: list[float] | None = None
    series_axis: str | None = None
    series_values: list[float] | None = None
    spark_timing_deg_aTDC: float | None = None
    compression_ratio: float | None = None
    valve_event: Literal["ivo", "ivc", "evo", "evc"] | None = None
    axis: Literal["ivo", "ivc", "evo", "evc"] | None = None
    values_deg: list[float] | None = None
    # Injection-location full-load sweep
    h2_targets: list[str] | None = None
    o2_targets: list[str] | None = None
    water_enabled_modes: list[bool] | None = None
    matched_h2_o2: bool | None = None
    water_pulse_mass_kg: float | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    system_pressure_Pa: float | None = None
    intake_temperature_K: float | None = None
    out_csv: str | None = None
    # Parallel sweep workers / Slurm -c. None → auto from hamilton_defaults_for_kind.
    n_workers: int | None = None


class ExecutorBody(BaseModel):
    executor: Literal["local", "hamilton"]


@router.get("")
def list_jobs(request: Request) -> list[dict[str, Any]]:
    return request.app.state.jobs.list_jobs()


@router.get("/executor")
def get_job_executor() -> dict[str, Any]:
    from noble_loop.api.executor import local_cpu_capacity

    local = local_cpu_capacity(reserve=1)
    return {
        "executor": get_executor(),
        "env_default": os.environ.get("NPL_EXECUTOR") or None,
        "persisted": persisted_executor(),
        "max_workers": MAX_SWEEP_WORKERS,
        "local_cpus": os.cpu_count() or 1,
        "local_workers": local,
        "hint": "Use Durham Access VPN when executor=hamilton to avoid MFA. "
        f"Local: uses up to {local} CPUs (machine capacity). "
        f"Hamilton: takes available shared-node idle CPUs. "
        f"Workers >32 is an optional ceiling (1–{MAX_SWEEP_WORKERS}).",
    }


@router.put("/executor")
def put_job_executor(body: ExecutorBody) -> dict[str, Any]:
    return {"executor": set_executor(body.executor)}


@router.post("/cancel-running")
def cancel_running(request: Request) -> dict[str, Any]:
    jobs = request.app.state.jobs
    job = jobs.cancel_running()
    if job is None:
        raise HTTPException(409, "No running job to cancel")
    return job.to_dict()


@router.get("/status")
def sim_status(request: Request) -> dict[str, Any]:
    jobs = request.app.state.jobs
    running = [j for j in jobs.list_jobs() if j["state"] in ("queued", "running")]
    latest = jobs.list_jobs()[-1] if jobs.list_jobs() else None
    state = "Ready"
    if running:
        state = "Running"
    elif latest:
        mapping = {
            "complete": "Complete",
            "warning": "Warning",
            "failed": "Failed",
            "cancelled": "Cancelled",
        }
        state = mapping.get(latest["state"], "Ready")
    return {
        "state": state,
        "any_running": jobs.any_running(),
        "latest": latest,
        "executor": get_executor(),
    }


@router.get("/{job_id}")
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    job = request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job.to_dict()


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> dict[str, Any]:
    jobs = request.app.state.jobs
    try:
        job = jobs.cancel(job_id)
    except KeyError:
        raise HTTPException(404, "Job not found") from None
    return job.to_dict()


@router.post("/run-single")
def run_single(body: RunSingleRequest, request: Request) -> dict[str, Any]:
    jobs = request.app.state.jobs
    if jobs.any_running():
        raise HTTPException(409, "A simulation is already running")
    from ui.sweep_runner import STANDARD_O2_G_CYCLE

    proj = _get_project()
    case = next((c for c in proj.cases if c.id == proj.active_case_id), None)
    speed = body.speed_rpm
    o2_cycle = body.m_o2_g_cycle
    o2_gs = body.mdot_o2_g_s
    if speed is None and case is not None:
        speed = case.speed_rpm
    if o2_cycle is None and case is not None:
        o2_cycle = case.m_o2_g_cycle
    if o2_gs is None and case is not None and o2_cycle is None:
        o2_gs = case.mdot_o2_g_s
    if speed is None:
        speed = float(proj.config.engine.speed_rpm)
    if o2_cycle is None and o2_gs is None:
        o2_cycle = float(STANDARD_O2_G_CYCLE)
    max_cycles = body.max_cycles
    ca_step = body.ca_step_deg
    if max_cycles is None:
        max_cycles = int(proj.config.numerics.max_cycles)
    if ca_step is None:
        ca_step = float(proj.config.numerics.ca_step_deg)

    root: Path = request.app.state.repo_root
    out_dir = Path(body.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    cfg = proj.config
    executor = get_executor()
    load_payload: dict[str, float] = (
        {"m_o2_g_cycle": float(o2_cycle)}
        if o2_cycle is not None
        else {"mdot_o2_g_s": float(o2_gs)}  # type: ignore[arg-type]
    )

    def work(job):
        if executor == "hamilton":
            from noble_loop.api.hamilton_client import run_job_on_hamilton

            resources = hamilton_defaults_for_kind("single")
            payload = {
                "kind": "single",
                "config": cfg.model_dump(mode="json"),
                "mode": body.mode,
                "speed_rpm": float(speed),
                **load_payload,
                "max_cycles": max_cycles,
                "ca_step_deg": ca_step,
                "out_dir": "results/ui_run",
            }
            result = run_job_on_hamilton(
                job,
                repo_root=root,
                payload=payload,
                local_artifacts=[out_dir],
                **resources,
            )
        else:
            result = run_single_point_job(
                job,
                cfg=cfg,
                mode=body.mode,
                speed_rpm=float(speed),
                out_dir=out_dir,
                max_cycles=max_cycles,
                ca_step_deg=ca_step,
                **load_payload,
            )
        proj.last_results_dir = str(out_dir)
        _session["dirty"] = True
        return result

    job = jobs.submit("single", work)
    return job.to_dict()


@router.post("/run-sweep")
def run_sweep_endpoint(body: RunSweepRequest, request: Request) -> dict[str, Any]:
    jobs = request.app.state.jobs
    if jobs.any_running():
        raise HTTPException(409, "A simulation is already running")
    proj = _get_project()
    root: Path = request.app.state.repo_root
    default_csv = {
        "full_load": "results/sweeps/full_load_curve.csv",
        "speed_load_map": "results/sweeps/speed_load_map.csv",
        "spark_timing": "results/sweeps/spark_timing_sweep.csv",
        "valve_timing": "results/sweeps/valve_timing_sweep.csv",
        "compression_ratio": "results/sweeps/compression_ratio_sweep.csv",
        "parameter": "results/sweeps/parameter_sweep.csv",
        "injection_location": "results/sweeps/injection_location_full_load.csv",
    }[body.kind]
    out_csv = Path(body.out_csv or default_csv)
    if not out_csv.is_absolute():
        out_csv = root / out_csv

    if body.kind == "valve_timing":
        if not body.axis or not body.values_deg:
            raise HTTPException(400, "valve_timing requires axis and values_deg")
    if body.kind == "spark_timing" and not body.spark_timings_deg_aTDC:
        raise HTTPException(400, "spark_timing requires spark_timings_deg_aTDC")
    if body.kind == "compression_ratio" and not body.compression_ratios:
        raise HTTPException(400, "compression_ratio requires compression_ratios")
    if body.kind == "parameter":
        if not body.x_axis or not body.x_values:
            raise HTTPException(400, "parameter requires x_axis and x_values")
        if body.series_axis and not body.series_values:
            raise HTTPException(400, "parameter series_axis requires series_values")
    if body.kind == "full_load" and not body.speeds_rpm:
        raise HTTPException(400, "full_load requires speeds_rpm")
    if body.kind == "injection_location":
        if not body.speeds_rpm:
            raise HTTPException(400, "injection_location requires speeds_rpm")
        if not body.h2_targets or not body.o2_targets:
            raise HTTPException(
                400, "injection_location requires h2_targets and o2_targets"
            )
    if body.kind == "speed_load_map" and (
        not body.speeds_rpm
        or not (body.m_o2_g_cycle_list or body.mdot_o2_g_s_list)
    ):
        raise HTTPException(
            400,
            "speed_load_map requires speeds_rpm and m_o2_g_cycle_list "
            "(or legacy mdot_o2_g_s_list)",
        )

    from ui.sweep_runner import STANDARD_O2_G_CYCLE, build_injection_location_cases

    payload = body.model_dump()
    if body.system_pressure_Pa is None:
        payload["system_pressure_Pa"] = float(proj.config.thermo.intake_pressure_Pa)
    if body.intake_temperature_K is None:
        payload["intake_temperature_K"] = float(proj.config.thermo.intake_temperature_K)
    if body.speed_rpm is None:
        payload["speed_rpm"] = float(proj.config.engine.speed_rpm)
    if body.m_o2_g_cycle is None and body.mdot_o2_g_s is None:
        payload["m_o2_g_cycle"] = float(STANDARD_O2_G_CYCLE)
    if body.max_cycles is None:
        payload["max_cycles"] = int(proj.config.numerics.max_cycles)
    if body.ca_step_deg is None:
        payload["ca_step_deg"] = float(proj.config.numerics.ca_step_deg)
    if body.kind == "injection_location" and body.matched_h2_o2 is None:
        payload["matched_h2_o2"] = True
    if body.kind == "injection_location" and body.water_enabled_modes is None:
        payload["water_enabled_modes"] = [False]

    cfg = proj.config
    executor = get_executor()

    n_points = None
    if body.kind == "full_load" and body.speeds_rpm:
        n_points = len(body.speeds_rpm)
    elif body.kind == "speed_load_map" and body.speeds_rpm and (
        body.m_o2_g_cycle_list or body.mdot_o2_g_s_list
    ):
        loads = body.m_o2_g_cycle_list or body.mdot_o2_g_s_list or []
        n_points = len(body.speeds_rpm) * len(loads)
    elif body.kind == "spark_timing" and body.spark_timings_deg_aTDC:
        n_points = len(body.spark_timings_deg_aTDC)
    elif body.kind == "valve_timing" and body.values_deg:
        n_points = len(body.values_deg)
    elif body.kind == "compression_ratio" and body.compression_ratios:
        n_points = len(body.compression_ratios)
    elif body.kind == "parameter" and body.x_values:
        n_points = len(body.x_values) * max(1, len(body.series_values or [1]))
    elif body.kind == "injection_location" and body.speeds_rpm:
        try:
            cases = build_injection_location_cases(
                h2_targets=body.h2_targets or [],
                o2_targets=body.o2_targets or [],
                water_enabled_modes=payload.get("water_enabled_modes") or [False],
                matched_h2_o2=bool(payload.get("matched_h2_o2", True)),
            )
            n_points = len(body.speeds_rpm) * max(1, len(cases))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    user_workers = clamp_n_workers(body.n_workers, n_points=n_points)
    if user_workers is not None:
        payload["n_workers"] = user_workers

    def work(job):
        if executor == "hamilton":
            from noble_loop.api.hamilton_client import run_job_on_hamilton

            resources = hamilton_defaults_for_kind(body.kind, n_points)
            if user_workers is not None:
                resources = {
                    **resources,
                    "cpus": user_workers,
                    "mem": hamilton_mem_for_cpus(user_workers),
                }
            rel_csv = str(out_csv.relative_to(root)).replace("\\", "/")
            n_w = int(resources["cpus"])
            sweep_payload = {**payload, "n_workers": n_w}
            # Request body may include out_csv=None — set the real path last.
            remote_payload = {
                "kind": body.kind,
                "config": cfg.model_dump(mode="json"),
                "sweep_payload": sweep_payload,
                **sweep_payload,
                "out_csv": rel_csv,
            }
            return run_job_on_hamilton(
                job,
                repo_root=root,
                payload=remote_payload,
                local_artifacts=[out_csv],
                n_points=n_points,
                **resources,
            )
        return run_sweep_job(
            job,
            kind=body.kind,
            cfg=cfg,
            payload=payload,
            out_csv=out_csv,
        )

    job = jobs.submit(body.kind, work)
    return job.to_dict()
