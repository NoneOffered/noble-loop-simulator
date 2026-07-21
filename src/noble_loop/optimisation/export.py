"""CSV / JSON export of numerically optimised maps."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from noble_loop.optimisation.schema import DISCLAIMER, OptimisationStudy


def export_study(study: OptimisationStudy, out_dir: Path | None = None) -> dict[str, str]:
    base = Path(out_dir or study.output_dir or f"results/opt_studies/{study.study_id}")
    base.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    study_path = base / "study.json"
    study_path.write_text(
        json.dumps(study.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    paths["study"] = str(study_path)

    # Samples CSV
    samples_path = base / "samples.csv"
    if study.samples:
        keys = sorted({k for s in study.samples for k in s.decision})
        out_keys = sorted({k for s in study.samples for k in s.outputs})
        fieldnames = (
            ["case_id", "input_hash", "speed_rpm", "load_value", "status", "status_reason", "excluded"]
            + [f"x_{k}" for k in keys]
            + [f"y_{k}" for k in out_keys]
            + ["limiting_constraint", "error"]
        )
        with samples_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for s in study.samples:
                row = {
                    "case_id": s.case_id,
                    "input_hash": s.input_hash,
                    "speed_rpm": s.speed_rpm,
                    "load_value": s.load_value,
                    "status": s.status.value,
                    "status_reason": s.status_reason,
                    "excluded": s.excluded,
                    "limiting_constraint": s.limiting_constraint,
                    "error": s.error,
                }
                for k in keys:
                    row[f"x_{k}"] = s.decision.get(k)
                for k in out_keys:
                    row[f"y_{k}"] = s.outputs.get(k)
                w.writerow(row)
        paths["samples"] = str(samples_path)

    # Map CSV
    map_path = base / "map_raw.csv"
    if study.map_cells:
        dkeys = sorted({k for c in study.map_cells for k in c.decision_raw})
        fieldnames = (
            ["speed_rpm", "load_value", "status", "confirmed", "limiting_constraint"]
            + [f"raw_{k}" for k in dkeys]
            + [f"confirmed_{k}" for k in dkeys]
            + ["confirmation_error"]
        )
        with map_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for c in study.map_cells:
                row = {
                    "speed_rpm": c.speed_rpm,
                    "load_value": c.load_value,
                    "status": c.status.value,
                    "confirmed": c.confirmed,
                    "limiting_constraint": c.limiting_constraint,
                    "confirmation_error": c.confirmation_error,
                }
                for k in dkeys:
                    row[f"raw_{k}"] = c.decision_raw.get(k)
                    row[f"confirmed_{k}"] = c.decision_confirmed.get(k)
                w.writerow(row)
        paths["map_raw"] = str(map_path)

    report = base / "optimisation_report.txt"
    report.write_text(_report_text(study), encoding="utf-8")
    paths["report"] = str(report)
    return paths


def _report_text(study: OptimisationStudy) -> str:
    lines = [
        "Noble Loop — Optimisation Study Report",
        "=" * 48,
        "",
        DISCLAIMER,
        "",
        f"Study: {study.name} ({study.study_id})",
        f"Status: {study.status.value}",
        f"Model version: {study.model_version}",
        f"Sampling: {study.sampling_method.value}, n={study.n_samples}, seed={study.random_seed}",
        f"Samples completed: {study.n_completed_samples}, feasible: {study.n_feasible_samples}",
        f"Optimiser: {study.optimiser.value}",
        f"Surrogate: {study.surrogate_kind.value}",
        "",
        "Variables:",
    ]
    for v in study.variables:
        if v.enabled:
            lines.append(f"  - {v.key}: [{v.lower}, {v.upper}] {v.units}")
    lines.append("")
    lines.append("Objectives:")
    for o in study.objectives:
        if o.enabled:
            lines.append(f"  - {o.label} ({o.sense} {o.metric})")
    lines.append("")
    lines.append("Constraints:")
    for c in study.constraints:
        if c.enabled:
            kind = "hard" if c.hard else "advisory"
            lines.append(f"  - {c.label}: {c.metric} {c.operator} {c.limit} ({kind})")
    lines.append("")
    lines.append("Surrogate metrics:")
    for m in study.surrogate_metrics:
        lines.append(
            f"  - {m.metric}: R²={m.r2:.3f}, RMSE={m.rmse:.4g}, n_train={m.n_train}, n_val={m.n_val}"
        )
        for w in m.warnings:
            lines.append(f"    warning: {w}")
    conf = sum(1 for c in study.map_cells if c.confirmed)
    lines.append("")
    lines.append(f"Confirmation coverage: {conf}/{len(study.map_cells)}")
    lines.append(f"Multi-objective mode: {study.multi_objective_mode}")
    lines.append(f"Surrogate kind: {study.surrogate_kind}")
    if study.gradient_violations:
        lines.append(f"Neighbour-gradient violations after smoothing: {len(study.gradient_violations)}")
    if study.pareto_front:
        lines.append(f"Pareto candidates stored: {len(study.pareto_front)}")
    if study.robustness_results:
        r = study.robustness_results
        lines.append("")
        lines.append("Robustness (propagated model-assumption ranges — not experimental CI):")
        lines.append(f"  objective range: [{r.get('objective_min')}, {r.get('objective_max')}]")
        lines.append(f"  violation fraction: {r.get('violation_fraction')}")
        lines.append(f"  worst-case constraint margin: {r.get('worst_case_constraint_margin')}")
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines) + "\n"
