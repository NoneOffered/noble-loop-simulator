#!/usr/bin/env python3
"""Run a CAE UI job payload on Hamilton (invoked by Slurm)."""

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

    def write_status(state: str, **extra: object) -> None:
        status_path.write_text(
            json.dumps({"state": state, **extra}, indent=2),
            encoding="utf-8",
        )

    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        write_status("running", kind=payload.get("kind"))

        from noble_loop.api.jobs import JobRecord, run_single_point_job, run_sweep_job
        from noble_loop.config import SimulatorConfig

        kind = str(payload["kind"])
        job = JobRecord(id=payload.get("job_id", job_dir.name), kind=kind)

        progress_log = job_dir / "progress.log"
        _orig_log = job.log

        def _log_and_file(text: str, *, severity: str = "info", source: str = "solver") -> None:
            _orig_log(text, severity=severity, source=source)
            with progress_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{severity}\t{source}\t{text}\n")

        job.log = _log_and_file  # type: ignore[method-assign]
        job.log(f"UI job starting kind={kind}", source="hamilton-worker")

        if kind.startswith("optimisation_"):
            result = _run_optimisation(job, payload, write_status=write_status)
        elif kind == "single":
            cfg = SimulatorConfig.model_validate(payload["config"])
            out_dir = Path(payload["out_dir"])
            if not out_dir.is_absolute():
                out_dir = ROOT / out_dir
            result = run_single_point_job(
                job,
                cfg=cfg,
                mode=str(payload.get("mode", "fired")),
                speed_rpm=float(payload["speed_rpm"]),
                mdot_o2_g_s=float(payload["mdot_o2_g_s"]),
                out_dir=out_dir,
                max_cycles=payload.get("max_cycles"),
                ca_step_deg=payload.get("ca_step_deg"),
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

        result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        write_status("complete", kind=kind)
        print("UI_JOB_COMPLETE", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        write_status("failed", error=str(exc))
        (job_dir / "error.txt").write_text(
            f"{exc}\n\n{traceback.format_exc()}", encoding="utf-8"
        )
        print(f"UI_JOB_FAILED: {exc}", file=sys.stderr, flush=True)
        return 1


def _run_optimisation(job, payload: dict, *, write_status) -> dict:
    """Optimisation sampling / map confirm / smooth-confirm on the cluster."""
    from noble_loop.config import SimulatorConfig
    from noble_loop.optimisation import service as opt_service
    from noble_loop.optimisation.confirmation import confirmation_coverage

    kind = str(payload["kind"])
    study_id = str(payload["study_id"])
    study = opt_service.load_study(study_id, ROOT)
    cfg = SimulatorConfig.model_validate(payload.get("config") or study.baseline_config)
    use_mock = bool(payload.get("use_mock", False))
    n_workers = int(
        payload.get("n_workers") or os.environ.get("SLURM_CPUS_PER_TASK") or 1
    )

    def progress(frac: float, msg: str, source: str = "optimisation") -> None:
        job.progress = min(0.99, float(frac))
        job.log(msg, source=source)
        try:
            write_status(
                "running",
                kind=kind,
                progress=job.progress,
                message=msg,
                source=source,
            )
        except OSError:
            pass

    if kind in ("optimisation_sampling", "optimisation_batch"):
        if not study.samples:
            study = opt_service.prepare_sampling(study, cfg=cfg, repo_root=ROOT)
            job.log(
                f"Prepared sample plan: {len(study.samples)} cases",
                source="optimisation",
            )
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
        )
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
            f"Map optimisation confirm={confirm} cells≈{n_cells} workers={n_workers}",
            source="optimisation",
        )
        study = opt_service.optimise_map(
            study,
            cfg=cfg,
            use_mock=use_mock,
            confirm=confirm,
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
        )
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
            source="optimisation",
        )
        study = opt_service.confirm_smoothed_maps(
            study,
            cfg=cfg,
            use_mock=use_mock,
            n_workers=n_workers,
            repo_root=ROOT,
            progress=progress,
        )
        return {
            "study_id": study.study_id,
            "confirmation": confirmation_coverage(study),
            "n_workers": n_workers,
            "executor": "hamilton",
        }

    if kind == "optimisation_robustness":
        n_samples = int(payload.get("n_samples") or 24)
        job.log(f"Robustness n_samples={n_samples}", source="optimisation")
        study = opt_service.run_study_robustness(
            study,
            cfg=cfg,
            use_mock=use_mock,
            n_samples=n_samples,
            repo_root=ROOT,
        )
        return {
            "study_id": study.study_id,
            "robustness": study.robustness_results,
            "executor": "hamilton",
        }

    raise ValueError(f"Unknown optimisation kind: {kind}")


if __name__ == "__main__":
    raise SystemExit(main())
