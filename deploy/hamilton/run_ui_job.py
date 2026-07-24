#!/usr/bin/env python3
"""Run a CAE UI job payload on Hamilton (invoked by Slurm).

Supports Slurm job arrays for optimisation: each task handles a shard of
cases/cells (any node, 1 core) and writes ``shards/<task_id>.json``.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

# Repo root on Hamilton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: run_ui_job.py <job_dir>", file=sys.stderr)
        return 2
    job_dir = Path(sys.argv[1])
    payload_path = job_dir / "job.json"
    status_path = job_dir / "status.json"
    result_path = job_dir / "result.json"

    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    array_count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    payload: dict = {}

    def write_status(state: str, **extra: object) -> None:
        path = status_path
        if array_task is not None:
            shard_dir = job_dir / "shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            path = shard_dir / f"status_{array_task}.json"
        path.write_text(
            json.dumps({"state": state, **extra}, indent=2),
            encoding="utf-8",
        )

    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        write_status("running", kind=payload.get("kind"), array_task=array_task)
        _ntfy_start(payload, array_task=array_task, array_count=array_count)

        from noble_loop.api.jobs import JobRecord, run_single_point_job, run_sweep_job
        from noble_loop.config import SimulatorConfig

        kind = str(payload["kind"])
        job = JobRecord(id=payload.get("job_id", job_dir.name), kind=kind)

        progress_log = job_dir / "progress.log"
        _orig_log = job.log
        source_tag = f"worker-{array_task}" if array_task is not None else "hamilton-worker"

        def _log_and_file(text: str, *, severity: str = "info", source: str = "solver") -> None:
            _orig_log(text, severity=severity, source=source)
            with progress_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{severity}\t{source}\t{text}\n")

        job.log = _log_and_file  # type: ignore[method-assign]
        job.log(
            f"UI job starting kind={kind}"
            + (f" array={array_task}/{array_count}" if array_task is not None else ""),
            source=source_tag,
        )

        if kind.startswith("optimisation_"):
            result = _run_optimisation(
                job,
                payload,
                write_status=write_status,
                job_dir=job_dir,
                array_task=int(array_task) if array_task is not None else None,
                array_count=int(array_count) if array_count is not None else None,
            )
        elif kind == "single":
            cfg = SimulatorConfig.model_validate(payload["config"])
            out_dir = Path(payload["out_dir"])
            if not out_dir.is_absolute():
                out_dir = ROOT / out_dir
            load_kw: dict[str, float] = {}
            if payload.get("m_o2_g_cycle") is not None:
                load_kw["m_o2_g_cycle"] = float(payload["m_o2_g_cycle"])
            elif payload.get("mdot_o2_g_s") is not None:
                load_kw["mdot_o2_g_s"] = float(payload["mdot_o2_g_s"])
            result = run_single_point_job(
                job,
                cfg=cfg,
                mode=str(payload.get("mode", "fired")),
                speed_rpm=float(payload["speed_rpm"]),
                out_dir=out_dir,
                max_cycles=payload.get("max_cycles"),
                ca_step_deg=payload.get("ca_step_deg"),
                **load_kw,
            )
        else:
            cfg = SimulatorConfig.model_validate(payload["config"])
            out_csv = payload.get("out_csv")
            if not out_csv:
                raise ValueError("sweep job payload missing out_csv")
            out_csv = Path(out_csv)
            if not out_csv.is_absolute():
                out_csv = ROOT / out_csv
            job.log(f"Sweep out_csv={out_csv}", source="hamilton-worker")
            result = run_sweep_job(
                job,
                kind=kind,
                cfg=cfg,
                payload=payload.get("sweep_payload") or payload,
                out_csv=out_csv,
            )

        if array_task is None:
            result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            write_status("complete", kind=kind)
            _ntfy_done(payload, kind=kind, job_dir=job_dir, array_task=None, array_count=None)
        else:
            write_status("complete", kind=kind, array_task=array_task)
            _ntfy_done(
                payload,
                kind=kind,
                job_dir=job_dir,
                array_task=int(array_task),
                array_count=int(array_count) if array_count is not None else None,
            )
        print("UI_JOB_COMPLETE", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        write_status("failed", error=str(exc), array_task=array_task)
        err_name = f"error_{array_task}.txt" if array_task is not None else "error.txt"
        (job_dir / err_name).write_text(
            f"{exc}\n\n{traceback.format_exc()}", encoding="utf-8"
        )
        try:
            from noble_loop.notify.ntfy import notify_event

            notify_event(
                f"{payload.get('kind', 'job')} failed"
                + (f" task={array_task}" if array_task is not None else "")
                + f": {exc}",
                title="Noble Loop · failed",
                priority=5,
                tags="x",
                payload=payload,
            )
        except Exception:  # noqa: BLE001
            pass
        print(f"UI_JOB_FAILED: {exc}", file=sys.stderr, flush=True)
        return 1


def _ntfy_start(payload: dict, *, array_task: str | None, array_count: str | None) -> None:
    """One start ping per array (task 0) or single job."""
    if array_task is not None and str(array_task) not in {"0", "00", "000"}:
        # only the first array task announces start
        try:
            if int(array_task) != 0:
                return
        except ValueError:
            return
    try:
        from noble_loop.notify.ntfy import notify_event

        kind = str(payload.get("kind") or "job")
        study = str(payload.get("study_id") or "")
        n = payload.get("n_array_tasks") or array_count or "?"
        notify_event(
            f"Started {kind}"
            + (f" study={study}" if study else "")
            + (f" ({n} Slurm tasks)" if array_task is not None else ""),
            title="Noble Loop · started",
            priority=3,
            tags="rocket",
            payload=payload,
        )
    except Exception:  # noqa: BLE001
        pass


def _ntfy_done(
    payload: dict,
    *,
    kind: str,
    job_dir: Path,
    array_task: int | None,
    array_count: int | None,
) -> None:
    try:
        from noble_loop.notify.ntfy import (
            config_from_job_payload,
            maybe_notify_array_milestone,
            notify_event,
        )

        cfg = config_from_job_payload(payload)
        if cfg is None:
            return
        study_id = str(payload.get("study_id") or "")
        if array_task is not None:
            n_tasks = int(array_count or payload.get("n_array_tasks") or 1)
            maybe_notify_array_milestone(
                job_dir,
                n_tasks=n_tasks,
                kind=kind,
                study_id=study_id,
                config=cfg,
            )
        else:
            notify_event(
                f"Finished {kind}" + (f" study={study_id}" if study_id else ""),
                title="Noble Loop · complete",
                priority=4,
                tags="white_check_mark",
                config=cfg,
            )
    except Exception:  # noqa: BLE001
        pass


def _run_optimisation(
    job,
    payload: dict,
    *,
    write_status,
    job_dir: Path,
    array_task: int | None,
    array_count: int | None,
) -> dict:
    """Optimisation sampling / map confirm / smooth-confirm on the cluster."""
    from noble_loop.config import SimulatorConfig
    from noble_loop.optimisation import service as opt_service
    from noble_loop.optimisation.confirmation import confirmation_coverage
    from noble_loop.optimisation.schema import FeasibilityClass

    kind = str(payload["kind"])
    study_id = str(payload["study_id"])
    study = opt_service.load_study(study_id, ROOT)
    cfg = SimulatorConfig.model_validate(payload.get("config") or study.baseline_config)
    use_mock = bool(payload.get("use_mock", False))
    n_workers = 1 if array_task is not None else int(
        payload.get("n_workers") or os.environ.get("SLURM_CPUS_PER_TASK") or 1
    )
    if array_count is None and payload.get("n_array_tasks") is not None:
        try:
            array_count = int(payload["n_array_tasks"])
        except (TypeError, ValueError):
            array_count = None
    shard = None
    if array_task is not None and array_count is not None and array_count > 0:
        shard = (array_task, array_count)
    source_tag = f"worker-{array_task}" if array_task is not None else "optimisation"

    def progress(frac: float, msg: str, source: str = "optimisation") -> None:
        job.progress = min(0.99, float(frac))
        job.log(msg, source=source if source != "optimisation" else source_tag)
        try:
            write_status(
                "running",
                kind=kind,
                progress=job.progress,
                message=msg,
                source=source_tag,
                array_task=array_task,
            )
        except OSError:
            pass

    if kind in ("optimisation_sampling", "optimisation_batch"):
        if not study.samples:
            study = opt_service.prepare_sampling(study, cfg=cfg, repo_root=ROOT)
            job.log(
                f"Prepared sample plan: {len(study.samples)} cases",
                source=source_tag,
            )
        pending_ids = [
            s.case_id
            for s in study.samples
            if s.status == FeasibilityClass.PENDING and not s.excluded and not s.cached
        ]
        want = payload.get("case_ids")
        if want:
            want_set = {str(x) for x in want}
            pending_ids = [cid for cid in pending_ids if cid in want_set]
        mine_ids = pending_ids
        if shard is not None:
            task_id, n_shards = shard
            mine_ids = pending_ids[task_id::n_shards]
        study = opt_service.evaluate_pending_samples(
            study,
            cfg=cfg,
            use_mock=use_mock,
            max_cycles=payload.get("max_cycles"),
            ca_step_deg=payload.get("ca_step_deg"),
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
            job_id=job.id,
            shard=shard,
            persist=array_task is None,
            case_ids=pending_ids if want else None,
        )
        if array_task is not None:
            by_id = {s.case_id: s for s in study.samples}
            shard_samples = [
                by_id[cid].model_dump(mode="json")
                for cid in mine_ids
                if cid in by_id
            ]
            _write_shard(job_dir, array_task, {"samples": shard_samples, "map_cells": []})
            return {
                "study_id": study.study_id,
                "shard": array_task,
                "n_samples": len(shard_samples),
                "executor": "hamilton",
            }
        return {
            "study_id": study.study_id,
            "completed": study.n_completed_samples,
            "feasible": study.n_feasible_samples,
            "total": len(study.samples),
            "use_mock": use_mock,
            "n_workers": n_workers,
            "executor": "hamilton",
        }

    if kind in ("optimisation_map", "optimisation_confirm"):
        confirm = bool(payload.get("confirm", True))
        n_cells = len(opt_service.operating_points(study))
        job.log(
            f"Map optimisation confirm={confirm} cells≈{n_cells} "
            f"workers={n_workers}"
            + (f" shard={array_task}/{array_count}" if shard else ""),
            source=source_tag,
        )
        study = opt_service.optimise_map(
            study,
            cfg=cfg,
            use_mock=use_mock,
            confirm=confirm,
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
            shard=shard,
            persist=array_task is None,
        )
        if array_task is not None:
            shard_cells = [c.model_dump(mode="json") for c in study.map_cells]
            _write_shard(job_dir, array_task, {"samples": [], "map_cells": shard_cells})
            return {
                "study_id": study.study_id,
                "shard": array_task,
                "n_cells": len(shard_cells),
                "executor": "hamilton",
            }
        cov = confirmation_coverage(study)
        return {
            "study_id": study.study_id,
            "n_cells": len(study.map_cells),
            "confirmation": cov,
            "use_mock": use_mock,
            "n_workers": n_workers,
            "executor": "hamilton",
        }

    if kind == "optimisation_smooth_confirm":
        job.log(
            f"Confirming smoothed maps… workers={n_workers}",
            source=source_tag,
        )
        study = opt_service.confirm_smoothed_maps(
            study,
            cfg=cfg,
            use_mock=use_mock,
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
            shard=shard,
            persist=array_task is None,
        )
        if array_task is not None:
            shard_cells = [c.model_dump(mode="json") for c in study.map_cells]
            _write_shard(job_dir, array_task, {"samples": [], "map_cells": shard_cells})
            return {
                "study_id": study.study_id,
                "shard": array_task,
                "n_cells": len(shard_cells),
                "executor": "hamilton",
            }
        return {
            "study_id": study.study_id,
            "confirmation": confirmation_coverage(study),
            "n_workers": n_workers,
            "executor": "hamilton",
        }

    if kind == "optimisation_robustness":
        n_samples = int(payload.get("n_samples") or 24)
        job.log(
            f"Robustness n_samples={n_samples}"
            + (f" shard={array_task}/{array_count}" if shard else ""),
            source=source_tag,
        )
        study = opt_service.run_study_robustness(
            study,
            cfg=cfg,
            use_mock=use_mock,
            n_samples=n_samples,
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
            shard=shard,
            persist=array_task is None,
        )
        if array_task is not None:
            _write_shard(
                job_dir,
                array_task,
                {
                    "samples": [],
                    "map_cells": [],
                    "robustness_samples": list(
                        (study.robustness_results or {}).get("samples") or []
                    ),
                    "robustness_meta": {
                        "n_samples_total": n_samples,
                        "objective_metric": (study.robustness_results or {}).get(
                            "objective_metric"
                        ),
                    },
                },
            )
            return {
                "study_id": study.study_id,
                "shard": array_task,
                "n_robustness": len(
                    (study.robustness_results or {}).get("samples") or []
                ),
                "executor": "hamilton",
            }
        return {
            "study_id": study.study_id,
            "robustness": study.robustness_results,
            "executor": "hamilton",
        }

    raise ValueError(f"Unknown optimisation kind: {kind}")


def _write_shard(job_dir: Path, task_id: int, payload: dict) -> None:
    shard_dir = job_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"{int(task_id):05d}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
