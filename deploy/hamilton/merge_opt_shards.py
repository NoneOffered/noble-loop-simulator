"""Merge optimisation array-task shards into the study on Hamilton."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def merge_shards(job_dir: Path) -> dict:
    from noble_loop.optimisation import service as opt_service
    from noble_loop.optimisation.confirmation import confirmation_coverage
    from noble_loop.optimisation.schema import MapCell, SampleCase, StudyStage, StudyStatus

    payload = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    study_id = str(payload["study_id"])
    kind = str(payload.get("kind") or "")
    study = opt_service.load_study(study_id, ROOT)
    shard_dir = job_dir / "shards"
    if not shard_dir.is_dir():
        return {"merged": 0, "study_id": study_id, "warning": "no shards dir"}

    sample_by_id = {s.case_id: s for s in study.samples}
    cell_by_key: dict[tuple[float, float], MapCell] = {
        (float(c.speed_rpm), float(c.load_value)): c for c in study.map_cells
    }
    n_samples = 0
    n_cells = 0
    robustness_samples: list[dict] = []
    robustness_meta: dict = {}
    for path in sorted(shard_dir.glob("*.json")):
        if path.name.startswith("status_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for raw in data.get("samples") or []:
            case = SampleCase.model_validate(raw)
            sample_by_id[case.case_id] = case
            n_samples += 1
        for raw in data.get("map_cells") or []:
            cell = MapCell.model_validate(raw)
            cell_by_key[(float(cell.speed_rpm), float(cell.load_value))] = cell
            n_cells += 1
        if data.get("robustness_samples"):
            robustness_samples.extend(list(data["robustness_samples"]))
        if data.get("robustness_meta"):
            robustness_meta = dict(data["robustness_meta"])

    if sample_by_id:
        ordered = []
        seen = set()
        for s in study.samples:
            ordered.append(sample_by_id.get(s.case_id, s))
            seen.add(s.case_id)
        for cid, s in sample_by_id.items():
            if cid not in seen:
                ordered.append(s)
        study.samples = ordered

    if cell_by_key:
        if study.map_cells:
            study.map_cells = [
                cell_by_key.get((float(c.speed_rpm), float(c.load_value)), c)
                for c in study.map_cells
            ]
            for key, cell in cell_by_key.items():
                if not any(
                    abs(float(c.speed_rpm) - key[0]) < 1e-9
                    and abs(float(c.load_value) - key[1]) < 1e-9
                    for c in study.map_cells
                ):
                    study.map_cells.append(cell)
        else:
            study.map_cells = list(cell_by_key.values())

    if kind in ("optimisation_sampling", "optimisation_batch"):
        study.stage = StudyStage.SAMPLING
        study.status = StudyStatus.SAMPLING
    elif kind in ("optimisation_map", "optimisation_confirm"):
        confirm = bool(payload.get("confirm", True))
        study.stage = StudyStage.MAP_REVIEW if not confirm else StudyStage.CONFIRMATION
        cov = confirmation_coverage(study) if study.map_cells else {"confirmed": 0}
        study.status = (
            StudyStatus.COMPLETE
            if confirm and cov.get("confirmed") == len(study.map_cells) and study.map_cells
            else StudyStatus.OPTIMISING
        )
    elif kind == "optimisation_smooth_confirm":
        study.stage = StudyStage.CONFIRMATION
        study.status = StudyStatus.OPTIMISING
    elif kind == "optimisation_robustness" and robustness_samples:
        from noble_loop.optimisation.robustness import summarize_robustness_samples

        n_total = int(
            robustness_meta.get("n_samples_total")
            or payload.get("n_samples")
            or len(robustness_samples)
        )
        metric = str(
            robustness_meta.get("objective_metric")
            or next(
                (o.metric for o in study.objectives if o.enabled and o.primary),
                "eta_brake_thermal",
            )
        )
        study.robustness_results = summarize_robustness_samples(
            robustness_samples,
            n_samples=n_total,
            obj_metric=metric,
        )
        study.stage = StudyStage.CONFIRMATION
        study.status = StudyStatus.OPTIMISING

    study.touch()
    opt_service.save_study(study, ROOT)
    result = {
        "study_id": study.study_id,
        "merged_samples": n_samples,
        "merged_map_cells": n_cells,
        "merged_robustness": len(robustness_samples),
        "completed": study.n_completed_samples,
        "feasible": study.n_feasible_samples,
        "total": len(study.samples),
        "n_cells": len(study.map_cells),
        "executor": "hamilton",
        "array_merge": True,
    }
    if study.robustness_results:
        result["robustness"] = study.robustness_results
    (job_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    (job_dir / "status.json").write_text(
        json.dumps({"state": "complete", "kind": kind, **result}, indent=2),
        encoding="utf-8",
    )
    try:
        from noble_loop.notify.ntfy import config_from_job_payload, notify_event

        notify_event(
            f"Merged {kind} study={study_id}: "
            f"samples={result.get('completed')}/{result.get('total')} "
            f"cells={result.get('n_cells')}",
            title="Noble Loop · array merged",
            priority=4,
            tags="white_check_mark",
            payload=payload,
        )
    except Exception:  # noqa: BLE001
        pass
    return result


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: merge_opt_shards.py <job_dir>", file=sys.stderr)
        return 2
    out = merge_shards(Path(sys.argv[1]))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
