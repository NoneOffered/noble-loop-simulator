#!/usr/bin/env python3
"""Run a CAE UI job payload on Hamilton (invoked by Slurm)."""

from __future__ import annotations

import json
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

        cfg = SimulatorConfig.model_validate(payload["config"])
        job = JobRecord(id=payload.get("job_id", job_dir.name), kind=str(payload["kind"]))

        progress_log = job_dir / "progress.log"
        _orig_log = job.log

        def _log_and_file(text: str, *, severity: str = "info", source: str = "solver") -> None:
            _orig_log(text, severity=severity, source=source)
            with progress_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{severity}\t{source}\t{text}\n")

        job.log = _log_and_file  # type: ignore[method-assign]
        job.log(f"UI job starting kind={payload.get('kind')}", source="hamilton-worker")

        kind = str(payload["kind"])
        if kind == "single":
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


if __name__ == "__main__":
    raise SystemExit(main())
