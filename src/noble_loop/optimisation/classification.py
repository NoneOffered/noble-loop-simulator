"""Feasibility classification — keep HPC/solver failures distinct from physics."""

from __future__ import annotations

from typing import Any

from noble_loop.optimisation.constraints import evaluate_constraints
from noble_loop.optimisation.schema import ConstraintDef, FeasibilityClass, SampleCase


def classify_result(
    *,
    outputs: dict[str, Any] | None,
    error: str = "",
    invalid_input: bool = False,
    constraints: list[ConstraintDef] | None = None,
    speed_rpm: float | None = None,
    load_value: float | None = None,
    hpc_failure: bool = False,
) -> tuple[FeasibilityClass, str, dict[str, float], dict[str, float], str | None]:
    if hpc_failure:
        return (
            FeasibilityClass.HPC_FAILURE,
            error or "HPC / infrastructure failure",
            {},
            {},
            None,
        )
    if invalid_input:
        return (
            FeasibilityClass.INVALID_INPUT,
            error or "invalid input",
            {},
            {},
            None,
        )
    if outputs is None:
        return (
            FeasibilityClass.INCOMPLETE,
            error or "incomplete result",
            {},
            {},
            None,
        )
    if error and not outputs:
        # Infrastructure-ish errors without outputs
        low = error.lower()
        if any(k in low for k in ("ssh", "slurm", "timeout", "sbatch", "hamilton")):
            return FeasibilityClass.HPC_FAILURE, error, {}, {}, None
        return FeasibilityClass.INCOMPLETE, error, {}, {}, None

    state_converged = bool(outputs.get("converged", True))
    kpi_converged = bool(outputs.get("kpi_converged", False))
    # Accept weak / KPI-stable points when the full state vector still chatters
    # (typical low-rpm EM–condenser limit cycle) but engineering KPIs settled.
    if not state_converged and not kpi_converged:
        return (
            FeasibilityClass.NON_CONVERGENCE,
            "numerical non-convergence",
            {},
            {},
            None,
        )
    feasible_reason = (
        "feasible"
        if state_converged
        else "weak KPI convergence (state residual above tol)"
    )

    values: dict[str, float] = {}
    margins: dict[str, float] = {}
    limiting: str | None = None
    hard_ok = True
    if constraints:
        values, margins, limiting, hard_ok = evaluate_constraints(
            outputs,
            constraints,
            speed_rpm=speed_rpm,
            load_value=load_value,
        )
        if not hard_ok:
            return (
                FeasibilityClass.CONSTRAINT_VIOLATION,
                f"hard constraint violated: {limiting}",
                values,
                margins,
                limiting,
            )
    # Feasible: keep margins for diagnostics, but do not label a "limiting"
    # constraint (that reads as a failure in the sampling table).
    return FeasibilityClass.FEASIBLE, feasible_reason, values, margins, None


def apply_classification(case: SampleCase, **kwargs: Any) -> SampleCase:
    status, reason, values, margins, limiting = classify_result(**kwargs)
    case.status = status
    case.status_reason = reason
    case.constraint_values = values
    case.constraint_margins = margins
    case.limiting_constraint = limiting
    return case
