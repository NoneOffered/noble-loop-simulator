"""Study persistence and orchestration (resume-safe)."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.cache import ResultCache
from noble_loop.optimisation.case_builder import prepare_case
from noble_loop.optimisation.classification import apply_classification
from noble_loop.optimisation.constraints import default_constraints, default_objectives
from noble_loop.optimisation.evaluator import EngineEvaluator, MockEngineEvaluator, RealEngineEvaluator
from noble_loop.optimisation.export import export_study
from noble_loop.optimisation.quality import run_quality_checks
from noble_loop.optimisation.runner import fit_surrogates, run_surrogate_optimisation
from noble_loop.optimisation.sampling import build_sample_plan, operating_points
from noble_loop.optimisation.schema import (
    FeasibilityClass,
    MapCell,
    OptimisationStudy,
    SampleCase,
    StudyStage,
    StudyStatus,
)
from noble_loop.optimisation.variables import apply_preset, default_variables, normalize_valve_variables
from noble_loop.optimisation.confirmation import confirm_candidate, confirmation_coverage


def studies_root(repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    d = root / "results" / "opt_studies"
    d.mkdir(parents=True, exist_ok=True)
    return d


def study_dir(study_id: str, repo_root: Path | None = None) -> Path:
    return studies_root(repo_root) / study_id


def save_study(study: OptimisationStudy, repo_root: Path | None = None) -> Path:
    study.touch()
    d = study_dir(study.study_id, repo_root)
    d.mkdir(parents=True, exist_ok=True)
    if not study.output_dir:
        study.output_dir = str(d)
    path = d / "study.json"
    # Compact JSON — 10k-sample studies are huge with indent=2.
    path.write_text(json.dumps(study.model_dump(mode="json"), separators=(",", ":")), encoding="utf-8")
    return path


_SLIM_OUTPUT_KEYS = frozenset(
    {
        "converged",
        "kpi_converged",
        "cycles_run",
        "max_cycles_limit",
        "eta_brake_thermal",
        "eta_indicated_thermal",
        "P_peak_bar",
        "dP_dtheta_max_bar_per_deg",
        "I_max",
        "BSFC_g_per_kWh",
        "brake_torque_Nm",
        "brake_power_est_kW",
        "IMEP_bar_mean",
        "BMEP_bar_mean",
        "warning",
    }
)


def study_client_dict(
    study: OptimisationStudy,
    *,
    view: str = "full",
) -> dict[str, Any]:
    """Serialize study for the UI.

    ``view``:
    - ``full`` — complete dump (Details / rare)
    - ``lean`` — slim sample outputs (sampling table + most stages)
    - ``maps`` — drop samples entirely (map review only needs ``map_cells``)
    """
    data = study.model_dump(mode="json")
    view_l = (view or "full").strip().lower()
    if view_l == "maps":
        data["samples"] = []
        data["_view"] = "maps"
        return data
    if view_l == "lean":
        slim: list[dict[str, Any]] = []
        for raw in data.get("samples") or []:
            outs = raw.get("outputs") or {}
            if isinstance(outs, dict) and outs:
                raw = {
                    **raw,
                    "outputs": {k: outs[k] for k in _SLIM_OUTPUT_KEYS if k in outs},
                }
            # Drop bulky unused fields from list view
            raw.pop("constraint_values", None)
            raw.pop("constraint_margins", None)
            slim.append(raw)
        data["samples"] = slim
        data["_view"] = "lean"
        return data
    data["_view"] = "full"
    return data


def load_study(study_id: str, repo_root: Path | None = None) -> OptimisationStudy:
    path = study_dir(study_id, repo_root) / "study.json"
    if not path.is_file():
        raise FileNotFoundError(f"Study not found: {study_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    # Migrate v1 → v2 (new fields have defaults)
    if int(data.get("format_version") or 1) < 2:
        data["format_version"] = 2
    study = OptimisationStudy.model_validate(data)
    study.variables = normalize_valve_variables(study.variables)
    return study


def list_studies(repo_root: Path | None = None) -> list[dict[str, Any]]:
    root = studies_root(repo_root)
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob("*/study.json")):
        try:
            s = OptimisationStudy.model_validate(json.loads(p.read_text(encoding="utf-8")))
            out.append(s.summary_header())
        except Exception:  # noqa: BLE001
            continue
    return out


def delete_study(study_id: str, repo_root: Path | None = None) -> None:
    """Remove a study directory (study.json, cache, exports).

    On Windows/OneDrive, cache folders can be briefly locked — ``study.json`` is
    removed first so the study disappears from the catalogue even if a full
    rmtree is blocked.
    """
    import os
    import shutil
    import stat
    import time

    d = study_dir(study_id, repo_root)
    if not d.is_dir():
        raise FileNotFoundError(f"Study not found: {study_id}")

    study_json = d / "study.json"
    if study_json.is_file():
        study_json.unlink()

    def _force_remove(func: Any, path: str, _exc: BaseException) -> None:
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            pass

    for _ in range(3):
        if not d.exists():
            return
        shutil.rmtree(d, onexc=_force_remove)
        if not d.exists():
            return
        time.sleep(0.15)

    # Catalogue already dropped (study.json gone); leftover empty/locked dirs are OK.
    if d.is_dir() and not any(d.rglob("study.json")):
        return
    raise PermissionError(f"Could not fully remove study directory: {d}")


def clear_study_cache(
    study: OptimisationStudy,
    *,
    reset_samples: bool = True,
    clear_plan: bool = True,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Wipe on-disk case cache and sample results.

    ``reset_samples`` clears outputs/status so Submit re-runs.
    ``clear_plan`` also discards the case list (Prepare sample plan again).
    """
    cache = ResultCache(study_dir(study.study_id, repo_root))
    n_files = cache.clear()
    n_reset = 0
    n_removed = 0
    if reset_samples and study.samples:
        if clear_plan:
            n_removed = len(study.samples)
            study.samples = []
            n_reset = n_removed
        else:
            for case in study.samples:
                if case.excluded:
                    continue
                case.cached = False
                case.status = FeasibilityClass.PENDING
                case.status_reason = ""
                case.error = ""
                case.outputs = {}
                case.constraint_values = {}
                case.constraint_margins = {}
                case.limiting_constraint = None
                case.finished_at = None
                case.job_id = None
                n_reset += 1
        study.stage = StudyStage.SAMPLING
        study.status = StudyStatus.SAMPLING
        study.surrogate_metrics = []
        study.map_cells = []
        study.optimisation_runs = []
        study.pareto_front = []
        study.robustness_results = {}
        study.touch()
        save_study(study, repo_root)
    return {
        "cleared_files": n_files,
        "samples_reset": n_reset,
        "samples_removed": n_removed,
        "plan_cleared": bool(clear_plan and reset_samples),
        "study_id": study.study_id,
    }


def reset_sample(
    study: OptimisationStudy,
    case_id: str,
    *,
    clear_cache: bool = True,
    repo_root: Path | None = None,
) -> SampleCase:
    """Reset one sample to PENDING so it can be re-run (overwrites prior outputs)."""
    case = next((s for s in study.samples if s.case_id == case_id), None)
    if case is None:
        raise KeyError(case_id)
    if clear_cache and case.input_hash:
        ResultCache(study_dir(study.study_id, repo_root)).delete(case.input_hash)
    _clear_case_artifacts(study.study_id, case.case_id, repo_root=repo_root)
    case.cached = False
    case.status = FeasibilityClass.PENDING
    case.status_reason = ""
    case.error = ""
    case.outputs = {}
    case.constraint_values = {}
    case.constraint_margins = {}
    case.limiting_constraint = None
    case.finished_at = None
    case.job_id = None
    case.hamilton_slurm_id = None
    case.excluded = False
    case.exclude_reason = ""
    study.stage = StudyStage.SAMPLING
    study.status = StudyStatus.SAMPLING
    study.touch()
    save_study(study, repo_root)
    return case


def reset_samples_by_status(
    study: OptimisationStudy,
    statuses: list[str] | set[str],
    *,
    clear_cache: bool = True,
    repo_root: Path | None = None,
) -> list[str]:
    """Reset matching samples to PENDING and wipe their prior results/cache.

    Same ``case_id`` rows are overwritten on the next evaluate — no duplicates.
    Returns the list of reset ``case_id``s.
    """
    want = {str(s).strip().lower() for s in statuses if str(s).strip()}
    if not want:
        return []
    cache = ResultCache(study_dir(study.study_id, repo_root)) if clear_cache else None
    reset_ids: list[str] = []
    for case in study.samples:
        if case.excluded:
            continue
        if str(case.status.value).lower() not in want:
            continue
        if cache is not None and case.input_hash:
            cache.delete(case.input_hash)
        _clear_case_artifacts(study.study_id, case.case_id, repo_root=repo_root)
        case.cached = False
        case.status = FeasibilityClass.PENDING
        case.status_reason = ""
        case.error = ""
        case.outputs = {}
        case.constraint_values = {}
        case.constraint_margins = {}
        case.limiting_constraint = None
        case.finished_at = None
        case.job_id = None
        case.hamilton_slurm_id = None
        reset_ids.append(case.case_id)
    if reset_ids:
        study.stage = StudyStage.SAMPLING
        study.status = StudyStatus.SAMPLING
        study.touch()
        save_study(study, repo_root)
    return reset_ids


def _clear_case_artifacts(
    study_id: str,
    case_id: str,
    *,
    repo_root: Path | None = None,
) -> None:
    """Remove on-disk crank-angle / case outputs so a re-run cannot show stale traces."""
    out = sample_case_dir(study_id, case_id, repo_root)
    if out.is_dir():
        shutil.rmtree(out, ignore_errors=True)


def apply_shard_payloads(
    study: OptimisationStudy,
    shard_payloads: list[dict[str, Any]],
    *,
    repo_root: Path | None = None,
    update_cache: bool = True,
    persist: bool = True,
) -> dict[str, Any]:
    """Fold completed Hamilton shard JSON payloads into the local study."""
    sample_by_id = {s.case_id: s for s in study.samples}
    cell_by_key: dict[tuple[float, float], MapCell] = {
        (float(c.speed_rpm), float(c.load_value)): c for c in study.map_cells
    }
    n_samples = 0
    n_cells = 0
    cache = ResultCache(study_dir(study.study_id, repo_root)) if update_cache else None
    for data in shard_payloads:
        for raw in data.get("samples") or []:
            case = SampleCase.model_validate(raw)
            sample_by_id[case.case_id] = case
            n_samples += 1
            if cache is not None and case.input_hash and case.status != FeasibilityClass.PENDING:
                case.cached = True
                cache.put(case.input_hash, case.model_dump(mode="json"))
        for raw in data.get("map_cells") or []:
            cell = MapCell.model_validate(raw)
            cell_by_key[(float(cell.speed_rpm), float(cell.load_value))] = cell
            n_cells += 1

    if sample_by_id:
        ordered: list[SampleCase] = []
        seen: set[str] = set()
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

    study.touch()
    if persist:
        save_study(study, repo_root)
    return {
        "merged_samples": n_samples,
        "merged_map_cells": n_cells,
        "completed": study.n_completed_samples,
        "feasible": study.n_feasible_samples,
        "total": len(study.samples),
    }


def merge_local_shard_dir(
    study_id: str,
    shard_dir: Path,
    *,
    repo_root: Path | None = None,
    seen_names: set[str] | None = None,
) -> dict[str, Any]:
    """Merge new ``*.json`` shard files from ``shard_dir`` into the local study."""
    shard_dir = Path(shard_dir)
    if not shard_dir.is_dir():
        return {"merged_samples": 0, "new_files": 0}
    study = load_study(study_id, repo_root)
    payloads: list[dict[str, Any]] = []
    new_names: list[str] = []
    for path in sorted(shard_dir.glob("*.json")):
        if path.name.startswith("status_"):
            continue
        if seen_names is not None and path.name in seen_names:
            continue
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
        new_names.append(path.name)
    if not payloads:
        return {"merged_samples": 0, "new_files": 0}
    out = apply_shard_payloads(study, payloads, repo_root=repo_root, update_cache=True)
    if seen_names is not None:
        seen_names.update(new_names)
    out["new_files"] = len(new_names)
    return out


def create_study(
    *,
    cfg: SimulatorConfig,
    name: str = "Untitled optimisation study",
    description: str = "",
    preset: str = "spark_only",
    repo_root: Path | None = None,
) -> OptimisationStudy:
    study_id = uuid.uuid4().hex[:12]
    model_version = str(getattr(cfg.meta, "version", "") or "0")
    variables = normalize_valve_variables(apply_preset(default_variables(cfg), preset))
    study = OptimisationStudy(
        study_id=study_id,
        name=name,
        description=description,
        model_version=model_version,
        baseline_config=cfg.model_dump(mode="json"),
        variables=variables,
        variable_preset=preset,
        objectives=default_objectives(),
        constraints=default_constraints(),
        output_dir=str(study_dir(study_id, repo_root)),
        stage=StudyStage.SETUP,
        status=StudyStatus.DRAFT,
    )
    save_study(study, repo_root)
    return study


def update_study(study: OptimisationStudy, patch: dict[str, Any], repo_root: Path | None = None) -> OptimisationStudy:
    data = study.model_dump(mode="json")
    # Shallow merge for top-level fields; nested models re-validated
    for k, v in patch.items():
        if k in {"study_id", "format", "format_version"}:
            continue
        data[k] = v
    updated = OptimisationStudy.model_validate(data)
    updated.variables = normalize_valve_variables(updated.variables)
    if "constraints" in patch:
        # Re-score existing engine outputs against the new limits (no re-sim).
        reclassify_samples(updated, repo_root=repo_root)
    # Objectives / NC-include change → existing map_cells are for a different problem.
    if any(
        k in patch
        for k in (
            "objectives",
            "multi_objective_mode",
            "include_nonconverged_in_fit",
        )
    ):
        updated.map_cells = []
        updated.optimisation_runs = []
        updated.pareto_front = []
        updated.gradient_violations = []
    # Keep min_converged hard constraint aligned with the fit toggle.
    if "include_nonconverged_in_fit" in patch:
        want_require = not bool(updated.include_nonconverged_in_fit)
        for c in updated.constraints:
            if c.key == "min_converged":
                c.enabled = want_require
        if "constraints" not in patch:
            reclassify_samples(updated, repo_root=repo_root)
    save_study(updated, repo_root)
    return updated


def reclassify_samples(
    study: OptimisationStudy,
    *,
    repo_root: Path | None = None,
    update_cache: bool = True,
) -> int:
    """Re-apply current constraints to samples that already have engine outputs.

    Input hashes do not include constraint limits, so cache hits and prior runs
    would otherwise leave the sampling table stuck on old status / margins.
    """
    cache = ResultCache(study_dir(study.study_id, repo_root)) if update_cache else None
    n = 0
    for case in study.samples:
        if case.excluded or not case.outputs:
            continue
        if case.status in (FeasibilityClass.PENDING, FeasibilityClass.INVALID_INPUT):
            continue
        apply_classification(
            case,
            outputs=case.outputs,
            constraints=study.constraints,
            speed_rpm=case.speed_rpm,
            load_value=case.load_value,
            error=case.error,
        )
        if cache is not None and case.input_hash:
            cache.put(case.input_hash, case.model_dump(mode="json"))
        n += 1
    if n:
        study.touch()
    return n


def prepare_sampling(study: OptimisationStudy, *, cfg: SimulatorConfig, repo_root: Path | None = None) -> OptimisationStudy:
    plan = build_sample_plan(study)
    cache = ResultCache(study_dir(study.study_id, repo_root))
    samples: list[SampleCase] = []
    baseline_defaults = {
        v.key: float(v.default) for v in study.variables if v.default is not None
    }
    now = datetime.now(timezone.utc).isoformat()
    for i, item in enumerate(plan):
        decision = dict(item["decision"])
        case_id, h, errs, locked = prepare_case(
            index=i,
            cfg=cfg,
            model_version=study.model_version,
            speed_rpm=float(item["speed_rpm"]),
            load_value=float(item["load_value"]),
            decision=decision,
            variables=study.variables,
            baseline_defaults=baseline_defaults,
        )
        cached = cache.get(h)
        if cached:
            sc = SampleCase.model_validate(cached)
            sc.cached = True
            samples.append(sc)
            continue
        sc = SampleCase(
            case_id=case_id,
            input_hash=h,
            speed_rpm=float(item["speed_rpm"]),
            load_value=float(item["load_value"]),
            decision=locked,
            model_version=study.model_version,
            created_at=now,
            status=FeasibilityClass.INVALID_INPUT if errs else FeasibilityClass.PENDING,
            status_reason="; ".join(errs) if errs else "",
            error="; ".join(errs) if errs else "",
        )
        samples.append(sc)
    study.samples = samples
    # Cache may hold status from a previous constraint set — refresh margins/status.
    reclassify_samples(study, repo_root=repo_root, update_cache=True)
    study.stage = StudyStage.SAMPLING
    study.status = StudyStatus.SAMPLING
    save_study(study, repo_root)
    return study


def evaluate_pending_samples(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    evaluator: EngineEvaluator | None = None,
    repo_root: Path | None = None,
    use_mock: bool = False,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    n_workers: int | None = None,
    progress: Any = None,
    cancel_check: Any = None,
    job_id: str | None = None,
    shard: tuple[int, int] | None = None,
    persist: bool = True,
    case_ids: list[str] | None = None,
) -> OptimisationStudy:
    """Evaluate PENDING samples (skip cache hits and invalid).

    Local runs use a process pool sized like sweeps (all CPUs by default, or
    ``n_workers`` / the toolbar Workers value). Custom ``evaluator`` instances
    stay sequential (they may not pickle).

    ``shard=(task_id, n_shards)`` evaluates ``pending[task_id::n_shards]`` only
    (for Slurm job arrays). Set ``persist=False`` when array workers write shard
    files so they do not race on ``study.json``.

    ``case_ids`` restricts evaluation to those case ids (after pending filter).
    """
    from concurrent.futures import CancelledError, ProcessPoolExecutor, as_completed

    from ui.sweep_runner import effective_sweep_workers

    from noble_loop.optimisation.evaluator import evaluate_sample_job

    # Constraint edits do not change input hashes — refresh status/margins first.
    reclassify_samples(study, repo_root=repo_root)

    id_filter = {str(x) for x in case_ids} if case_ids else None
    pending = [
        s
        for s in study.samples
        if s.status == FeasibilityClass.PENDING
        and not s.excluded
        and not s.cached
        and (id_filter is None or s.case_id in id_filter)
    ]
    if shard is not None:
        task_id, n_shards = int(shard[0]), max(1, int(shard[1]))
        pending = pending[task_id::n_shards]
    n = len(pending)
    if n == 0:
        if persist:
            study.touch()
            save_study(study, repo_root)
        return study

    from noble_loop.hot_start import study_hot_start_bank_dir

    sdir = study_dir(study.study_id, repo_root)
    cache = ResultCache(sdir)
    bank_dir = str(study_hot_start_bank_dir(sdir))
    load_metric = (
        study.map_axes.load_metric if study.map_axes is not None else "m_o2_g_cycle"
    )
    from noble_loop.optimisation.evaluator import load_kwargs_for_metric

    def _apply_result(case: SampleCase, outputs: dict[str, Any] | None, error: str | None) -> None:
        if error or outputs is None:
            apply_classification(case, outputs=None, error=error or "no outputs", hpc_failure=False)
            case.error = error or "no outputs"
            case.finished_at = datetime.now(timezone.utc).isoformat()
            return
        apply_classification(
            case,
            outputs=outputs,
            constraints=study.constraints,
            speed_rpm=case.speed_rpm,
            load_value=case.load_value,
        )
        case.outputs = {
            k: float(v)
            for k, v in outputs.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if "converged" in outputs:
            case.outputs["converged"] = 1.0 if outputs["converged"] else 0.0
        case.finished_at = datetime.now(timezone.utc).isoformat()
        case.job_id = job_id
        if persist:
            cache.put(case.input_hash, case.model_dump(mode="json"))

    def _progress_line(done: int, total: int, case: SampleCase, *, workers: int | None = None) -> str:
        spark = case.decision.get("spark_timing_deg_aTDC")
        spark_s = f"{float(spark):+.1f}°" if spark is not None else "—"
        parts = [
            f"[{done}/{total}]",
            str(case.case_id),
            f"N={case.speed_rpm:.0f} rpm",
            f"O₂={case.load_value:.2f} g/cycle",
            f"spark={spark_s}",
            str(case.status.value),
        ]
        if workers is not None and workers > 1:
            parts.insert(2, f"{workers} workers")
        outs = case.outputs or {}
        if "cycles_run" in outs:
            parts.append(f"cycles={int(outs['cycles_run'])}")
        if "eta_brake_thermal" in outs:
            parts.append(f"ηb={100.0 * float(outs['eta_brake_thermal']):.1f}%")
        if "P_peak_bar" in outs:
            parts.append(f"Ppeak={float(outs['P_peak_bar']):.1f} bar")
        if case.limiting_constraint:
            parts.append(f"limit={case.limiting_constraint}")
        if case.error:
            parts.append(f"err={case.error[:80]}")
        return " | ".join(parts)

    def _emit(frac: float, msg: str, source: str = "optimisation") -> None:
        if not progress:
            return
        try:
            progress(frac, msg, source)
        except TypeError:
            progress(frac, msg)

    # Custom evaluators: sequential only
    if evaluator is not None:
        for i, case in enumerate(pending):
            if cancel_check and cancel_check():
                study.status = StudyStatus.CANCELLED
                save_study(study, repo_root)
                return study
            _emit(i / max(n, 1), f"Starting {case.case_id} ({i + 1}/{n})")
            try:
                outputs = evaluator.evaluate(
                    cfg=cfg,
                    speed_rpm=case.speed_rpm,
                    decision=case.decision,
                    max_cycles=max_cycles,
                    ca_step_deg=ca_step_deg,
                    hot_start_bank_dir=bank_dir,
                    case_id=case.case_id,
                    **load_kwargs_for_metric(load_metric, case.load_value),
                )
                _apply_result(case, outputs, None)
            except Exception as exc:  # noqa: BLE001
                _apply_result(case, None, str(exc))
            _emit((i + 1) / max(n, 1), _progress_line(i + 1, n, case))
            if persist:
                save_study(study, repo_root)
    else:
        workers = effective_sweep_workers(n, n_workers)
        kind = "mock" if use_mock else "real"
        cfg_dict = cfg.model_dump(mode="python")
        payloads = [
            (
                i,
                kind,
                cfg_dict,
                float(case.speed_rpm),
                float(case.load_value),
                dict(case.decision),
                max_cycles,
                ca_step_deg,
                bank_dir,
                str(case.case_id),
                str(load_metric),
            )
            for i, case in enumerate(pending)
        ]
        if workers <= 1:
            for i, case in enumerate(pending):
                if cancel_check and cancel_check():
                    study.status = StudyStatus.CANCELLED
                    save_study(study, repo_root)
                    return study
                _emit(i / max(n, 1), f"Starting {case.case_id} ({i + 1}/{n})", "worker-1")
                _idx, outputs, err, wtag = evaluate_sample_job(payloads[i])
                _apply_result(case, outputs, err)
                _emit((i + 1) / max(n, 1), _progress_line(i + 1, n, case), wtag)
                if persist:
                    save_study(study, repo_root)
        else:
            _emit(
                0.0,
                f"Parallel sampling: {n} pending cases on {workers} workers "
                f"({'mock' if use_mock else 'real engine'}) "
                f"— e.g. {pending[0].case_id}"
                + (f" … {pending[-1].case_id}" if n > 1 else ""),
            )
            done = 0
            draining = False
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(evaluate_sample_job, p): int(p[0]) for p in payloads}
                for fut in as_completed(futures):
                    if not draining and cancel_check and cancel_check():
                        # Stop queueing: cancel not-started futures, then drain
                        # in-flight workers one-by-one so finished cases are saved.
                        skipped = sum(1 for f in futures if f.cancel())
                        draining = True
                        _emit(
                            done / max(n, 1),
                            f"Cancel requested — draining in-flight workers "
                            f"(skipped {skipped} queued)",
                            "optimisation",
                        )
                    try:
                        idx, outputs, err, wtag = fut.result()
                    except CancelledError:
                        continue
                    except Exception:
                        if draining:
                            continue
                        raise
                    _apply_result(pending[idx], outputs, err)
                    done += 1
                    suffix = " (draining)" if draining else ""
                    _emit(
                        done / max(n, 1),
                        _progress_line(done, n, pending[idx], workers=workers) + suffix,
                        wtag,
                    )
                    if persist:
                        save_study(study, repo_root)
            if draining:
                study.status = StudyStatus.CANCELLED
                by_id = {s.case_id: s for s in pending}
                study.samples = [by_id.get(s.case_id, s) for s in study.samples]
                save_study(study, repo_root)
                return study

    by_id = {s.case_id: s for s in pending}
    study.samples = [by_id.get(s.case_id, s) for s in study.samples]
    study.touch()
    if persist:
        save_study(study, repo_root)
    return study


def advance_to_surrogate(study: OptimisationStudy, repo_root: Path | None = None) -> dict[str, Any]:
    quality = run_quality_checks(study)
    study = fit_surrogates(study)
    study.stage = StudyStage.SURROGATE
    study.status = StudyStatus.FITTING
    save_study(study, repo_root)
    return {"study": study, "quality": quality}


def optimise_map(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    evaluator: EngineEvaluator | None = None,
    use_mock: bool = False,
    repo_root: Path | None = None,
    confirm: bool = True,
    n_workers: int | None = None,
    progress: Any = None,
    shard: tuple[int, int] | None = None,
    persist: bool = True,
) -> OptimisationStudy:
    """Per-cell surrogate optimisation + optional full-model confirmation.

    Surrogate search is sequential (cheap). Full-model confirms run in a
    process pool sized like sweeps (``n_workers`` / Slurm ``-c``).
    ``progress`` may be ``(frac, msg)`` or ``(frac, msg, source)``.
    ``shard=(task_id, n_shards)`` handles only ``ops[task_id::n_shards]``.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from ui.sweep_runner import effective_sweep_workers

    from noble_loop.hot_start import study_hot_start_bank_dir
    from noble_loop.optimisation.confirmation import confirm_candidate, confirm_cell_job

    def _emit(frac: float, msg: str, source: str = "optimisation") -> None:
        if not progress:
            return
        try:
            progress(frac, msg, source)
        except TypeError:
            progress(frac, msg)

    study = fit_surrogates(study)
    ops = operating_points(study)
    if shard is not None:
        task_id, n_shards = int(shard[0]), max(1, int(shard[1]))
        ops = ops[task_id::n_shards]
    cells: list[MapCell] = []
    runs = []
    ev = evaluator or (MockEngineEvaluator() if use_mock else RealEngineEvaluator())
    obj_metric = next(
        (o.metric for o in study.objectives if o.enabled and o.primary),
        "eta_brake_thermal",
    )
    confirm_jobs: list[tuple[Any, ...]] = []
    n_ops = max(len(ops), 1)
    bank_dir = str(study_hot_start_bank_dir(study_dir(study.study_id, repo_root)))
    load_metric = (
        study.map_axes.load_metric if study.map_axes is not None else "m_o2_g_cycle"
    )

    _emit(0.02, f"Fitting surrogates + searching {len(ops)} map cells…")
    for i, (speed_rpm, load_value) in enumerate(ops):
        run = run_surrogate_optimisation(study, speed_rpm=speed_rpm, load_value=load_value)
        runs.append(run)
        best = run.best or {}
        decision = dict(best.get("decision") or {})
        cell = MapCell(
            speed_rpm=speed_rpm,
            load_value=load_value,
            decision_raw=decision,
            objectives={obj_metric: float(best.get("predicted_objective") or float("nan"))},
            status=FeasibilityClass.PENDING,
        )
        cells.append(cell)
        if confirm and decision:
            if evaluator is not None:
                # Custom evaluator: sequential (may not pickle)
                result = confirm_candidate(
                    evaluator=ev,
                    cfg=cfg,
                    speed_rpm=speed_rpm,
                    load_value=load_value,
                    decision=decision,
                    constraints=study.constraints,
                    predicted_objective=best.get("predicted_objective"),
                    objective_metric=obj_metric,
                    confirmation_tol=study.stopping.confirmation_tol,
                    hot_start_bank_dir=bank_dir,
                    case_id=f"confirm_{speed_rpm:.0f}_{load_value:.3f}",
                    load_metric=load_metric,
                )
                _apply_confirm_to_cell(cell, result, run)
                _emit(
                    0.1 + 0.9 * (i + 1) / n_ops,
                    f"[{i + 1}/{len(ops)}] confirmed N={speed_rpm:.0f} O₂={load_value:.2f} "
                    f"accepted={result['accepted']}",
                )
            else:
                confirm_jobs.append(
                    (
                        len(cells) - 1,
                        "mock" if use_mock else "real",
                        cfg.model_dump(mode="python"),
                        float(speed_rpm),
                        float(load_value),
                        decision,
                        [c.model_dump(mode="python") for c in study.constraints],
                        best.get("predicted_objective"),
                        obj_metric,
                        float(study.stopping.confirmation_tol),
                        None,
                        None,
                        bank_dir,
                        f"confirm_{speed_rpm:.0f}_{load_value:.3f}",
                        str(load_metric),
                    )
                )
        _emit(0.05 + 0.05 * (i + 1) / n_ops, f"Surrogate search [{i + 1}/{len(ops)}]")

    if confirm_jobs:
        workers = effective_sweep_workers(len(confirm_jobs), n_workers)
        _emit(
            0.12,
            f"Parallel confirm: {len(confirm_jobs)} cells on {workers} workers",
        )
        done = 0
        n_c = len(confirm_jobs)
        if workers <= 1:
            for payload in confirm_jobs:
                idx, result, err, wtag = confirm_cell_job(payload)
                if err or result is None:
                    cells[idx].status = FeasibilityClass.INCOMPLETE
                else:
                    _apply_confirm_to_cell(cells[idx], result, runs[idx])
                done += 1
                acc = bool(result and result.get("accepted"))
                line = (
                    f"[{done}/{n_c}] N={cells[idx].speed_rpm:.0f} "
                    f"O₂={cells[idx].load_value:.2f} accepted={acc}"
                )
                if err:
                    line = f"{line} | {err}"
                _emit(0.15 + 0.84 * done / n_c, line, wtag)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(confirm_cell_job, p): int(p[0]) for p in confirm_jobs}
                for fut in as_completed(futures):
                    idx, result, err, wtag = fut.result()
                    if err or result is None:
                        cells[idx].status = FeasibilityClass.INCOMPLETE
                    else:
                        _apply_confirm_to_cell(cells[idx], result, runs[idx])
                    done += 1
                    acc = bool(result and result.get("accepted"))
                    line = (
                        f"[{done}/{n_c}] N={cells[idx].speed_rpm:.0f} "
                        f"O₂={cells[idx].load_value:.2f} accepted={acc}"
                    )
                    if err:
                        line = f"{line} | {err}"
                    _emit(0.15 + 0.84 * done / n_c, line, wtag)

    # Array workers keep shard-only cells so merge can combine without races.
    study.map_cells = cells
    study.optimisation_runs = runs if shard is None else (list(study.optimisation_runs or []) + runs)
    pareto: list[dict[str, Any]] = []
    for run in runs:
        best = run.best or {}
        for p in best.get("pareto_front") or []:
            pareto.append(
                {
                    **p,
                    "speed_rpm": run.settings.get("speed_rpm"),
                    "load_value": run.settings.get("load_value"),
                }
            )
    if shard is None:
        study.pareto_front = pareto
        study.stage = StudyStage.MAP_REVIEW if not confirm else StudyStage.CONFIRMATION
        study.status = (
            StudyStatus.COMPLETE
            if confirm and confirmation_coverage(study)["confirmed"] == len(cells)
            else StudyStatus.OPTIMISING
        )
    if persist:
        save_study(study, repo_root)
    _emit(1.0, f"Map optimisation finished: {len(cells)} cells")
    return study


def _apply_confirm_to_cell(cell: MapCell, result: dict[str, Any], run: Any) -> None:
    cell.confirmed = bool(result["accepted"])
    cell.confirmation_error = result["confirmation_error"]
    cell.decision_confirmed = result["decision"] if result["accepted"] else {}
    cell.constraint_margins = result["constraint_margins"]
    cell.limiting_constraint = result["limiting_constraint"]
    cell.status = FeasibilityClass(result["status"])
    cell.objectives.update(
        {
            k: float(v)
            for k, v in result["outputs"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    )
    if hasattr(run, "n_full_model_evals"):
        run.n_full_model_evals += 1


def smooth_study_maps(study: OptimisationStudy, repo_root: Path | None = None) -> OptimisationStudy:
    from noble_loop.optimisation.map_strategy import neighbour_gradient_violations, smooth_map_cells

    raw_copy = [c.model_copy(deep=True) for c in study.map_cells]
    study.map_cells = smooth_map_cells(
        study.map_cells,
        study.variables,
        iterations=study.smooth_iterations,
        relax=study.smooth_relax,
    )
    # Guard: raw must be unchanged
    for a, b in zip(raw_copy, study.map_cells, strict=False):
        if a.decision_raw != b.decision_raw:
            b.decision_raw = dict(a.decision_raw)
    study.gradient_violations = neighbour_gradient_violations(
        study.map_cells, study.variables, use="smoothed"
    )
    study.stage = StudyStage.MAP_REVIEW
    save_study(study, repo_root)
    return study


def confirm_smoothed_maps(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    use_mock: bool = False,
    repo_root: Path | None = None,
    n_workers: int | None = None,
    progress: Any = None,
    shard: tuple[int, int] | None = None,
    persist: bool = True,
) -> OptimisationStudy:
    """Re-run full model on smoothed decisions; reject constraint violators."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from ui.sweep_runner import effective_sweep_workers

    from noble_loop.hot_start import study_hot_start_bank_dir
    from noble_loop.optimisation.confirmation import confirm_cell_job

    def _emit(frac: float, msg: str, source: str = "optimisation") -> None:
        if not progress:
            return
        try:
            progress(frac, msg, source)
        except TypeError:
            progress(frac, msg)

    obj_metric = next(
        (o.metric for o in study.objectives if o.enabled and o.primary),
        "eta_brake_thermal",
    )
    cells = list(study.map_cells)
    if shard is not None:
        task_id, n_shards = int(shard[0]), max(1, int(shard[1]))
        cells = cells[task_id::n_shards]
    bank_dir = str(study_hot_start_bank_dir(study_dir(study.study_id, repo_root)))
    load_metric = (
        study.map_axes.load_metric if study.map_axes is not None else "m_o2_g_cycle"
    )
    jobs: list[tuple[Any, ...]] = []
    for i, cell in enumerate(cells):
        decision = cell.decision_smoothed or cell.decision_raw
        if not decision:
            continue
        jobs.append(
            (
                i,
                "mock" if use_mock else "real",
                cfg.model_dump(mode="python"),
                float(cell.speed_rpm),
                float(cell.load_value),
                dict(decision),
                [c.model_dump(mode="python") for c in study.constraints],
                cell.objectives.get(obj_metric),
                obj_metric,
                float(study.stopping.confirmation_tol),
                None,
                None,
                bank_dir,
                f"smooth_{cell.speed_rpm:.0f}_{cell.load_value:.3f}",
                str(load_metric),
            )
        )

    def _apply(i: int, result: dict[str, Any]) -> None:
        cell = cells[i]
        if result["accepted"]:
            cells[i] = cell.model_copy(
                update={
                    "decision_confirmed": result["decision"],
                    "confirmed": True,
                    "confirmation_error": result["confirmation_error"],
                    "constraint_margins": result["constraint_margins"],
                    "limiting_constraint": result["limiting_constraint"],
                    "status": FeasibilityClass(result["status"]),
                }
            )
        else:
            cells[i] = cell.model_copy(
                update={
                    "decision_confirmed": {},
                    "confirmed": False,
                    "confirmation_error": result["confirmation_error"],
                    "constraint_margins": result["constraint_margins"],
                    "limiting_constraint": result["limiting_constraint"],
                    "status": FeasibilityClass(result["status"]),
                }
            )

    if not jobs:
        study.map_cells = cells
        if shard is None:
            study.stage = StudyStage.CONFIRMATION
        if persist:
            save_study(study, repo_root)
        return study

    workers = effective_sweep_workers(len(jobs), n_workers)
    _emit(0.05, f"Smooth confirm: {len(jobs)} cells on {workers} workers")
    done = 0
    n_c = len(jobs)
    if workers <= 1:
        for payload in jobs:
            idx, result, err, wtag = confirm_cell_job(payload)
            if result is not None:
                _apply(idx, result)
            done += 1
            _emit(
                done / n_c,
                f"[{done}/{n_c}] smooth confirm"
                + (f" | {err}" if err else ""),
                wtag,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(confirm_cell_job, p): int(p[0]) for p in jobs}
            for fut in as_completed(futures):
                idx, result, err, wtag = fut.result()
                if result is not None:
                    _apply(idx, result)
                done += 1
                _emit(
                    done / n_c,
                    f"[{done}/{n_c}] smooth confirm"
                    + (f" | {err}" if err else ""),
                    wtag,
                )

    study.map_cells = cells
    if shard is None:
        study.stage = StudyStage.CONFIRMATION
    if persist:
        save_study(study, repo_root)
    _emit(1.0, "Smooth confirmation finished")
    return study


def add_adaptive_samples(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    n_new: int = 8,
    repo_root: Path | None = None,
) -> OptimisationStudy:
    from datetime import datetime, timezone

    from noble_loop.optimisation.case_builder import prepare_case
    from noble_loop.optimisation.sampling import adaptive_infill

    existing_dec = [dict(s.decision) for s in study.samples]
    # Uncertainty proxy: inverse feasible density / high constraint pressure
    scores = []
    for s in study.samples:
        if s.constraint_margins:
            scores.append(max(0.0, -min(s.constraint_margins.values())))
        else:
            scores.append(1.0 if s.status != FeasibilityClass.FEASIBLE else 0.2)
    new_decs = adaptive_infill(
        study.variables,
        existing_dec,
        n_new=n_new,
        seed=study.random_seed + len(study.samples),
        uncertainty_scores=scores if len(scores) == len(existing_dec) else None,
    )
    ops = operating_points(study)
    baseline_defaults = {
        v.key: float(v.default) for v in study.variables if v.default is not None
    }
    now = datetime.now(timezone.utc).isoformat()
    start_i = len(study.samples)
    for j, dec in enumerate(new_decs):
        n_rpm, load = ops[j % max(len(ops), 1)] if ops else (2000.0, 8.0)
        case_id, h, errs, locked = prepare_case(
            index=start_i + j,
            cfg=cfg,
            model_version=study.model_version,
            speed_rpm=n_rpm,
            load_value=load,
            decision=dec,
            variables=study.variables,
            baseline_defaults=baseline_defaults,
        )
        study.samples.append(
            SampleCase(
                case_id=case_id,
                input_hash=h,
                speed_rpm=n_rpm,
                load_value=load,
                decision=locked,
                model_version=study.model_version,
                created_at=now,
                status=FeasibilityClass.INVALID_INPUT if errs else FeasibilityClass.PENDING,
                status_reason="; ".join(errs) if errs else "adaptive_infill",
                error="; ".join(errs) if errs else "",
            )
        )
    study.sampling_method = study.sampling_method  # keep
    study.stage = StudyStage.SAMPLING
    study.status = StudyStatus.SAMPLING
    save_study(study, repo_root)
    return study


def run_study_robustness(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    use_mock: bool = False,
    n_samples: int = 24,
    n_workers: int | None = None,
    repo_root: Path | None = None,
    progress: Any = None,
    shard: tuple[int, int] | None = None,
    persist: bool = True,
) -> OptimisationStudy:
    from noble_loop.optimisation.robustness import run_robustness

    if not study.map_cells:
        raise ValueError("No map cells — run optimisation first")
    cell = study.map_cells[0]
    decision = cell.decision_confirmed or cell.decision_smoothed or cell.decision_raw
    study.robustness_results = run_robustness(
        study,
        cfg=cfg,
        speed_rpm=cell.speed_rpm,
        load_value=cell.load_value,
        decision=decision,
        n_samples=n_samples,
        seed=study.random_seed,
        use_mock=use_mock,
        n_workers=n_workers,
        progress=progress,
        shard=shard,
    )
    if persist:
        save_study(study, repo_root)
    return study


def export_current(study: OptimisationStudy, repo_root: Path | None = None, *, draft: bool = False) -> dict[str, str]:
    if not draft:
        cov = confirmation_coverage(study)
        if cov["total"] and cov["confirmed"] < cov["total"]:
            raise ValueError(
                f"Final export blocked: {cov['confirmed']}/{cov['total']} cells confirmed. "
                "Pass draft=true for a clearly labelled draft export."
            )
    paths = export_study(study, study_dir(study.study_id, repo_root))
    study.stage = StudyStage.EXPORT
    save_study(study, repo_root)
    return paths


def sample_case_dir(study_id: str, case_id: str, repo_root: Path | None = None) -> Path:
    """Directory for on-demand crank-angle archives of one sample."""
    return study_dir(study_id, repo_root) / "cases" / case_id


def _rel_out_dir(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path(repo_root).resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def get_sample(study: OptimisationStudy, case_id: str) -> SampleCase:
    case = next((s for s in study.samples if s.case_id == case_id), None)
    if case is None:
        raise KeyError(case_id)
    return case


def sample_cycle_status(
    study: OptimisationStudy,
    case_id: str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Return sample detail + whether a cached ``cycle.csv`` exists (no re-sim)."""
    root = Path(repo_root) if repo_root else Path.cwd()
    case = get_sample(study, case_id)
    out = sample_case_dir(study.study_id, case_id, root)
    available = (out / "cycle.csv").is_file()
    return {
        "case": case.model_dump(mode="json"),
        "out_dir": _rel_out_dir(out, root),
        "available": available,
        "from_cache": available,
    }


def ensure_sample_cycle_traces(
    study: OptimisationStudy,
    case_id: str,
    *,
    repo_root: Path | None = None,
    force: bool = False,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Ensure crank-angle archives exist for one sample (re-sim if needed).

    Sampling only stores KPI scalars. Viewing P-theta etc. re-runs the engine once
    for this case and writes ``cycle.csv`` under ``cases/<case_id>/``.
    """
    from noble_loop.diagnostics import export_sweep_point_ca
    from noble_loop.optimisation.case_builder import apply_decision_to_config
    from ui.sweep_runner import run_operating_point

    root = Path(repo_root) if repo_root else Path.cwd()
    case = get_sample(study, case_id)
    out = sample_case_dir(study.study_id, case_id, root)
    cycle_csv = out / "cycle.csv"
    if cycle_csv.is_file() and not force:
        return {
            "case": case.model_dump(mode="json"),
            "out_dir": _rel_out_dir(out, root),
            "available": True,
            "from_cache": True,
            "message": "Using cached crank-angle traces.",
        }

    if progress is not None:
        progress(f"Re-simulating {case_id} for crank-angle traces…")

    cfg = SimulatorConfig.model_validate(study.baseline_config)
    decision = dict(case.decision)
    spark = decision.get("spark_timing_deg_aTDC")
    p_bar = decision.get("system_pressure_bar")
    from noble_loop.optimisation.evaluator import load_kwargs_for_metric

    load_metric = (
        study.map_axes.load_metric if study.map_axes is not None else "m_o2_g_cycle"
    )
    load_kw = load_kwargs_for_metric(load_metric, float(case.load_value))
    point_cfg = apply_decision_to_config(
        cfg,
        decision,
        speed_rpm=float(case.speed_rpm),
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
        **load_kw,
    )
    _row, result = run_operating_point(
        point_cfg,
        mode="fired",
        speed_rpm=float(case.speed_rpm),
        system_pressure_Pa=float(p_bar) * 1e5 if p_bar is not None else None,
        spark_timing_deg_aTDC=float(spark) if spark is not None else None,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
        progress=progress,
        log_engine_cycles=False,
        **load_kw,
    )
    export_sweep_point_ca(result, out)
    if progress is not None:
        progress(f"Wrote crank-angle archive → {_rel_out_dir(out, root)}")
    return {
        "case": case.model_dump(mode="json"),
        "out_dir": _rel_out_dir(out, root),
        "available": True,
        "from_cache": False,
        "message": "Crank-angle traces simulated and cached for this case.",
    }
