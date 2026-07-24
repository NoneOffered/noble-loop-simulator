"""Pre-surrogate data-quality checks with exclusion audit trail."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.optimisation.schema import FeasibilityClass, OptimisationStudy, SampleCase


def run_quality_checks(study: OptimisationStudy) -> dict[str, Any]:
    samples = [s for s in study.samples if not s.excluded]
    issues: list[dict[str, Any]] = []
    n = len(samples)
    if n == 0:
        return {"ok": False, "issues": [{"code": "no_samples", "message": "No samples"}], "n": 0}

    # Duplicate inputs
    seen: dict[str, str] = {}
    for s in samples:
        if s.input_hash in seen:
            issues.append(
                {
                    "code": "duplicate_input",
                    "case_id": s.case_id,
                    "message": f"duplicate of {seen[s.input_hash]}",
                }
            )
        else:
            seen[s.input_hash] = s.case_id

    feasible = [s for s in samples if s.status == FeasibilityClass.FEASIBLE]
    nonconv = [s for s in samples if s.status == FeasibilityClass.NON_CONVERGENCE]
    hpc = [s for s in samples if s.status == FeasibilityClass.HPC_FAILURE]
    include_nc = bool(getattr(study, "include_nonconverged_in_fit", False))
    usable = list(feasible)
    if include_nc:
        usable.extend(nonconv)
    missing = 0
    nan_count = 0
    for s in samples:
        if not s.outputs:
            missing += 1
            continue
        for v in s.outputs.values():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                nan_count += 1
                continue
            if not np.isfinite(fv):
                nan_count += 1

    if missing:
        issues.append({"code": "missing_outputs", "message": f"{missing} cases lack outputs"})
    if nan_count:
        issues.append({"code": "nan_inf", "message": f"{nan_count} non-finite output values"})
    if len(usable) < max(5, n // 5):
        issues.append(
            {
                "code": "insufficient_feasible",
                "message": (
                    f"only {len(usable)}/{n} usable for fit "
                    f"(feasible={len(feasible)}"
                    + (f", nonconverged_included={len(nonconv)}" if include_nc else "")
                    + ") — additional sampling recommended"
                ),
            }
        )
    if nonconv:
        if include_nc:
            issues.append(
                {
                    "code": "non_converged_included",
                    "message": (
                        f"{len(nonconv)} non-converged included in fit "
                        "(include_nonconverged_in_fit=True)"
                    ),
                }
            )
        else:
            issues.append(
                {
                    "code": "non_converged",
                    "message": f"{len(nonconv)} non-converged (excluded from fit)",
                }
            )
    if hpc:
        issues.append({"code": "hpc_failures", "message": f"{len(hpc)} HPC failures (not physical infeasibility)"})

    ok = not any(i["code"] in {"no_samples", "insufficient_feasible"} for i in issues)
    return {
        "ok": ok,
        "n": n,
        "n_feasible": len(feasible),
        "n_usable_for_fit": len(usable),
        "include_nonconverged_in_fit": include_nc,
        "issues": issues,
        "additional_sampling_recommended": any(
            i["code"] == "insufficient_feasible" for i in issues
        ),
    }


def exclude_case(case: SampleCase, reason: str) -> SampleCase:
    case.excluded = True
    case.exclude_reason = reason
    return case
