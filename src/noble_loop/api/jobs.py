"""Threaded / multi-worker simulation job manager for the CAE API."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from noble_loop.config import SimulatorConfig
from noble_loop.diagnostics import export_all
from noble_loop.engine import Engine


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    WARNING = "warning"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class LogMessage:
    time: str
    severity: str  # info | warning | error
    source: str
    text: str


@dataclass
class JobRecord:
    id: str
    kind: str
    state: JobState = JobState.QUEUED
    progress: float = 0.0
    message: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_s: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[LogMessage] = field(default_factory=list)
    cancel_requested: bool = False
    hamilton_slurm_id: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "state": self.state.value,
                "progress": self.progress,
                "message": self.message,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_s": self.elapsed_s,
                "result": self.result,
                "error": self.error,
                "cancel_requested": self.cancel_requested,
                "hamilton_slurm_id": self.hamilton_slurm_id,
                "logs": [
                    {
                        "time": m.time,
                        "severity": m.severity,
                        "source": m.source,
                        "text": m.text,
                    }
                    for m in self.logs[-500:]
                ],
            }

    def log(self, text: str, *, severity: str = "info", source: str = "solver") -> None:
        msg = LogMessage(
            time=datetime.now(timezone.utc).isoformat(),
            severity=severity,
            source=source,
            text=text,
        )
        with self._lock:
            self.logs.append(msg)
            self.message = text

    def request_cancel(self) -> None:
        with self._lock:
            self.cancel_requested = True

    def is_cancel_requested(self) -> bool:
        with self._lock:
            return self.cancel_requested


class JobCancelled(Exception):
    """Raised when a job is cancelled by the user."""


class JobManager:
    """Process simulation work on a thread pool so the API stays responsive."""

    def __init__(self, *, max_workers: int | None = None) -> None:
        # Default: leave headroom for OS + API; sweeps use ProcessPool inside.
        import os

        n = max_workers if max_workers is not None else min(8, (os.cpu_count() or 4))
        self._pool = ThreadPoolExecutor(
            max_workers=max(2, n), thread_name_prefix="npl-job"
        )
        self._jobs: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.Lock()
        self._listeners: list[Callable[[JobRecord], None]] = []

    def subscribe(self, fn: Callable[[JobRecord], None]) -> None:
        self._listeners.append(fn)

    def _notify(self, job: JobRecord) -> None:
        for fn in list(self._listeners):
            try:
                fn(job)
            except Exception:  # noqa: BLE001
                pass

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    def any_running(self) -> bool:
        with self._lock:
            return any(
                j.state in (JobState.QUEUED, JobState.RUNNING) for j in self._jobs.values()
            )

    def cancel(self, job_id: str) -> JobRecord:
        """Request cancellation of a queued/running job (cooperative + Slurm scancel)."""
        with self._lock:
            job = self._jobs.get(job_id)
            fut = self._futures.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.state not in (JobState.QUEUED, JobState.RUNNING):
            return job

        job.request_cancel()
        job.log("Cancel requested…", severity="warning", source="job")
        self._notify(job)

        # Best-effort: cancel if still queued in the thread pool
        if fut is not None and fut.cancel():
            job.state = JobState.CANCELLED
            job.finished_at = datetime.now(timezone.utc).isoformat()
            job.log("Cancelled before start", severity="warning", source="job")
            self._notify(job)
            return job

        # Hamilton: scancel as soon as we know the Slurm id
        slurm_id = job.hamilton_slurm_id
        if slurm_id:
            try:
                from noble_loop.api.hamilton_client import scancel_job

                scancel_job(str(slurm_id))
                job.log(f"Sent scancel {slurm_id}", severity="warning", source="hamilton")
            except Exception as exc:  # noqa: BLE001
                job.log(f"scancel failed: {exc}", severity="error", source="hamilton")
            self._notify(job)
        return job

    def cancel_running(self) -> JobRecord | None:
        with self._lock:
            active = [
                j
                for j in self._jobs.values()
                if j.state in (JobState.QUEUED, JobState.RUNNING)
            ]
        if not active:
            return None
        return self.cancel(active[-1].id)

    def submit(self, kind: str, fn: Callable[[JobRecord], dict[str, Any]]) -> JobRecord:
        job = JobRecord(id=str(uuid.uuid4()), kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def _runner() -> None:
            job.state = JobState.RUNNING
            job.started_at = datetime.now(timezone.utc).isoformat()
            t0 = time.perf_counter()
            job.log(f"Started {kind}", source="job")
            self._notify(job)
            try:
                if job.is_cancel_requested():
                    raise JobCancelled("Cancelled before work started")
                result = fn(job)
                if job.is_cancel_requested():
                    raise JobCancelled("Cancelled")
                job.result = result
                job.progress = 1.0
                warnings = bool(result.get("warnings"))
                job.state = JobState.WARNING if warnings else JobState.COMPLETE
                job.log(
                    "Finished with warnings" if warnings else "Complete",
                    severity="warning" if warnings else "info",
                    source="job",
                )
            except JobCancelled as exc:
                job.state = JobState.CANCELLED
                job.error = str(exc)
                job.log(str(exc), severity="warning", source="job")
            except Exception as exc:  # noqa: BLE001
                from noble_loop.api.hamilton_client import HamiltonDetached

                if isinstance(exc, HamiltonDetached):
                    # Expected Access VPN ~12h re-login: UI disconnects; Slurm continues.
                    job.result = {
                        **(job.result or {}),
                        "warnings": [str(exc)],
                        "detached": True,
                        "reattach_needed": True,
                        "hamilton_slurm_id": job.hamilton_slurm_id,
                    }
                    job.state = JobState.WARNING
                    job.error = None
                    job.log(str(exc), severity="warning", source="hamilton")
                elif job.is_cancel_requested():
                    job.state = JobState.CANCELLED
                    job.error = f"Cancelled ({exc})"
                    job.log(job.error, severity="warning", source="job")
                else:
                    job.state = JobState.FAILED
                    job.error = str(exc)
                    job.log(str(exc), severity="error", source="job")
                    job.log(traceback.format_exc(), severity="error", source="console")
            finally:
                job.elapsed_s = time.perf_counter() - t0
                job.finished_at = datetime.now(timezone.utc).isoformat()
                self._notify(job)

        fut = self._pool.submit(_runner)
        with self._lock:
            self._futures[job.id] = fut
        return job

    def shutdown(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)


# ---------------------------------------------------------------------------
# Concrete job runners
# ---------------------------------------------------------------------------


def run_single_point_job(
    job: JobRecord,
    *,
    cfg: SimulatorConfig,
    mode: str,
    speed_rpm: float,
    out_dir: Path,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
) -> dict[str, Any]:
    """Apply operating point and run Engine on a worker thread."""
    # Import here so API module load stays light if ui path missing in some envs
    from ui.sweep_runner import STANDARD_O2_G_CYCLE, apply_operating_point

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        m_o2_g_cycle = float(STANDARD_O2_G_CYCLE)

    point_cfg = apply_operating_point(
        cfg,
        speed_rpm=float(speed_rpm),
        m_o2_g_cycle=float(m_o2_g_cycle) if m_o2_g_cycle is not None else None,
        mdot_o2_g_s=(
            None if m_o2_g_cycle is not None else float(mdot_o2_g_s)  # type: ignore[arg-type]
        ),
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
    )
    # Prefer explicit numerics.hot_start_path; else resume from this out_dir if present.
    hs_path = getattr(point_cfg.numerics, "hot_start_path", None)
    if not hs_path:
        candidate = out_dir / "hot_start_state.json"
        if candidate.is_file():
            hs_path = str(candidate)
            point_cfg.numerics = point_cfg.numerics.model_copy(
                update={"hot_start_path": hs_path}
            )
    n_max = int(max_cycles if max_cycles is not None else point_cfg.numerics.max_cycles)

    def on_progress(msg: str) -> None:
        if job.is_cancel_requested():
            raise JobCancelled("Cancelled")
        job.log(msg, source="engine")
        # crude progress from cycle messages if present
        if "cycle" in msg.lower():
            job.progress = min(0.95, job.progress + 0.02)

    eng = Engine(point_cfg, mode=mode)

    def on_cycle(history: list[dict[str, Any]]) -> None:
        if job.is_cancel_requested():
            raise JobCancelled("Cancelled")
        n = len(history)
        job.progress = min(0.9, n / max(n_max, 1))
        job.log(f"Cycle {n}/{n_max}", source="engine")

    result = eng.run(
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
        progress=on_progress,
        on_cycle=on_cycle,
        hot_start_path=hs_path,
    )
    if m_o2_g_cycle is not None:
        result.summary["m_o2_g_cycle"] = float(m_o2_g_cycle)
        result.summary["mdot_o2_g_s"] = float(m_o2_g_cycle) * float(speed_rpm) / 120.0
    else:
        result.summary["mdot_o2_g_s"] = float(mdot_o2_g_s)  # type: ignore[arg-type]
    result.summary["speed_rpm"] = float(speed_rpm)
    export_all(result, out_dir, progress=on_progress)

    return {
        "out_dir": str(out_dir.resolve()),
        "converged": bool(result.converged),
        "cycles_run": int(result.cycles_run),
        "summary": result.summary,
        "warnings": [] if result.converged else ["Did not fully converge"],
    }


def run_sweep_job(
    job: JobRecord,
    *,
    kind: str,
    cfg: SimulatorConfig,
    payload: dict[str, Any],
    out_csv: Path,
) -> dict[str, Any]:
    from ui.sweep_runner import (
        SweepSpec,
        run_full_load_curve,
        run_spark_timing_sweep,
        run_sweep,
        save_sweep_csv,
    )

    def progress(msg: str) -> None:
        if job.is_cancel_requested():
            raise JobCancelled("Cancelled")
        job.log(msg, source="sweep")
        job.progress = min(0.95, job.progress + 0.01)

    n_workers = payload.get("n_workers")
    if n_workers is not None:
        n_workers = int(n_workers)

    from ui.sweep_runner import STANDARD_O2_G_CYCLE, o2_g_s_from_g_cycle

    g_cyc = payload.get("m_o2_g_cycle")
    g_s = payload.get("mdot_o2_g_s")
    if g_cyc is None and g_s is None:
        g_cyc = float(STANDARD_O2_G_CYCLE)

    def _fixed_o2_gs(speed_rpm: float) -> float:
        if g_cyc is not None:
            return float(o2_g_s_from_g_cycle(float(g_cyc), float(speed_rpm)))
        return float(g_s)

    if kind == "full_load":
        df = run_full_load_curve(
            cfg,
            speeds_rpm=payload["speeds_rpm"],
            m_o2_g_cycle=float(g_cyc) if g_cyc is not None else None,
            mdot_o2_g_s=float(g_s) if g_cyc is None and g_s is not None else None,
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            n_workers=n_workers,
            progress=progress,
        )
    elif kind == "speed_load_map":
        cycle_list = payload.get("m_o2_g_cycle_list")
        gs_list = payload.get("mdot_o2_g_s_list")
        df = run_sweep(
            cfg,
            SweepSpec(
                speeds_rpm=payload["speeds_rpm"],
                m_o2_g_cycle=cycle_list if cycle_list is not None else None,
                mdot_o2_g_s=gs_list if cycle_list is None else None,
                mode=payload.get("mode", "fired"),
                max_cycles=int(payload.get("max_cycles", 50)),
                ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
                system_pressure_Pa=payload.get("system_pressure_Pa"),
                intake_temperature_K=payload.get("intake_temperature_K"),
                n_workers=n_workers,
            ),
            progress=progress,
        )
    elif kind == "spark_timing":
        rpm = float(payload["speed_rpm"])
        df = run_spark_timing_sweep(
            cfg,
            spark_timings_deg_aTDC=payload["spark_timings_deg_aTDC"],
            speed_rpm=rpm,
            mdot_o2_g_s=_fixed_o2_gs(rpm),
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            n_workers=n_workers,
            progress=progress,
        )
    elif kind == "compression_ratio":
        from ui.sweep_runner import run_compression_ratio_sweep

        rpm = float(payload["speed_rpm"])
        df = run_compression_ratio_sweep(
            cfg,
            compression_ratios=payload["compression_ratios"],
            speed_rpm=rpm,
            mdot_o2_g_s=_fixed_o2_gs(rpm),
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            n_workers=n_workers,
            progress=progress,
        )
    elif kind == "parameter":
        from ui.sweep_runner import run_parameter_sweep

        rpm = float(payload["speed_rpm"])
        df = run_parameter_sweep(
            cfg,
            x_axis=str(payload["x_axis"]),
            x_values=payload["x_values"],
            series_axis=payload.get("series_axis") or None,
            series_values=payload.get("series_values"),
            speed_rpm=rpm,
            m_o2_g_cycle=float(g_cyc) if g_cyc is not None else None,
            mdot_o2_g_s=float(g_s) if g_cyc is None and g_s is not None else None,
            spark_timing_deg_aTDC=payload.get("spark_timing_deg_aTDC"),
            compression_ratio=payload.get("compression_ratio"),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            valve_event=str(payload.get("valve_event") or payload.get("axis") or "ivc"),
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            n_workers=n_workers,
            progress=progress,
        )
    elif kind == "injection_location":
        from ui.sweep_runner import run_injection_location_full_load_sweep

        df = run_injection_location_full_load_sweep(
            cfg,
            speeds_rpm=payload["speeds_rpm"],
            h2_targets=payload.get("h2_targets"),
            o2_targets=payload.get("o2_targets"),
            water_enabled_modes=payload.get("water_enabled_modes"),
            matched_h2_o2=bool(payload.get("matched_h2_o2", True)),
            m_o2_g_cycle=float(g_cyc) if g_cyc is not None else None,
            mdot_o2_g_s=float(g_s) if g_cyc is None and g_s is not None else None,
            water_pulse_mass_kg=payload.get("water_pulse_mass_kg"),
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            n_workers=n_workers,
            progress=progress,
        )
    elif kind == "valve_timing":
        from ui.sweep_runner import run_valve_timing_sweep

        rpm = float(payload["speed_rpm"])
        df = run_valve_timing_sweep(
            cfg,
            axis=str(payload.get("axis", "ivc")),
            values_deg=payload["values_deg"],
            speed_rpm=rpm,
            mdot_o2_g_s=_fixed_o2_gs(rpm),
            mode=payload.get("mode", "fired"),
            max_cycles=int(payload.get("max_cycles", 50)),
            ca_step_deg=float(payload.get("ca_step_deg", 0.25)),
            system_pressure_Pa=payload.get("system_pressure_Pa"),
            intake_temperature_K=payload.get("intake_temperature_K"),
            n_workers=n_workers,
            progress=progress,
        )
    else:
        raise ValueError(f"Unknown sweep kind: {kind}")

    out_csv = Path(out_csv)
    save_sweep_csv(df, out_csv)
    records = df.where(df.notna(), None).to_dict(orient="records")
    result: dict[str, Any] = {
        "csv": str(out_csv.resolve()),
        "n_points": len(df),
        "rows": records,
    }
    if kind == "spark_timing":
        from ui.sweep_runner import summarize_mbt_spark

        mbt = summarize_mbt_spark(df)
        if mbt:
            result["mbt"] = mbt
    return result
