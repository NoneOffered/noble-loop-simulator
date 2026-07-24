"""Full-model confirmation of surrogate candidates."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.classification import classify_result
from noble_loop.optimisation.evaluator import EngineEvaluator, MockEngineEvaluator, RealEngineEvaluator
from noble_loop.optimisation.schema import (
    ConstraintDef,
    FeasibilityClass,
    MapCell,
    OptimisationStudy,
)


def confirm_candidate(
    *,
    evaluator: EngineEvaluator,
    cfg: SimulatorConfig,
    speed_rpm: float,
    load_value: float,
    decision: dict[str, float],
    constraints: list[ConstraintDef],
    predicted_objective: float | None,
    objective_metric: str,
    confirmation_tol: float,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
    hot_start_bank_dir: str | None = None,
    case_id: str | None = None,
    load_metric: str | None = None,
) -> dict[str, Any]:
    from noble_loop.optimisation.evaluator import load_kwargs_for_metric

    outputs = evaluator.evaluate(
        cfg=cfg,
        speed_rpm=speed_rpm,
        decision=decision,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
        hot_start_bank_dir=hot_start_bank_dir,
        case_id=case_id,
        **load_kwargs_for_metric(load_metric, load_value),
    )
    status, reason, values, margins, limiting = classify_result(
        outputs=outputs,
        constraints=constraints,
        speed_rpm=speed_rpm,
        load_value=load_value,
    )
    confirmed_obj = float(outputs.get(objective_metric, float("nan")))
    err = None
    if predicted_objective is not None and abs(predicted_objective) > 1e-12:
        err = abs(confirmed_obj - predicted_objective) / abs(predicted_objective)
    elif predicted_objective is not None:
        err = abs(confirmed_obj - predicted_objective)

    accept = (
        status == FeasibilityClass.FEASIBLE
        and (err is None or err <= confirmation_tol)
    )
    return {
        "accepted": accept,
        "status": status.value,
        "status_reason": reason,
        "outputs": outputs,
        "constraint_values": values,
        "constraint_margins": margins,
        "limiting_constraint": limiting,
        "confirmed_objective": confirmed_obj,
        "confirmation_error": err,
        "decision": decision,
    }


def confirm_cell_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any] | None, str | None, str]:
    """Process-pool worker: confirm one map cell. Returns (idx, result, error, worker_tag).

    Payload is a 12-tuple (legacy), 14-tuple with ``(hot_start_bank_dir, case_id)``,
    or 15-tuple with trailing ``load_metric``.
    """
    if len(payload) < 12:
        raise ValueError(f"confirm_cell_job payload too short: {len(payload)}")
    (
        idx,
        kind,
        cfg_dict,
        speed_rpm,
        load_value,
        decision,
        constraints_data,
        predicted_objective,
        objective_metric,
        confirmation_tol,
        max_cycles,
        ca_step_deg,
    ) = payload[:12]
    bank_dir = str(payload[12]) if len(payload) > 12 and payload[12] else None
    case_id = str(payload[13]) if len(payload) > 13 and payload[13] else None
    load_metric = str(payload[14]) if len(payload) > 14 and payload[14] else "m_o2_g_cycle"
    # ProcessPool names look like SpawnProcess-3 / ForkProcess-3 / Process-3
    import re

    m = re.search(r"(\d+)$", mp.current_process().name)
    worker_tag = f"worker-{m.group(1)}" if m else "worker-1"
    try:
        cfg = SimulatorConfig.model_validate(cfg_dict)
        constraints = [ConstraintDef.model_validate(c) for c in constraints_data]
        ev: EngineEvaluator = (
            MockEngineEvaluator() if kind == "mock" else RealEngineEvaluator()
        )
        result = confirm_candidate(
            evaluator=ev,
            cfg=cfg,
            speed_rpm=float(speed_rpm),
            load_value=float(load_value),
            decision=dict(decision),
            constraints=constraints,
            predicted_objective=predicted_objective,
            objective_metric=str(objective_metric),
            confirmation_tol=float(confirmation_tol),
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            hot_start_bank_dir=bank_dir,
            case_id=case_id,
            load_metric=load_metric,
        )
        return int(idx), result, None, worker_tag
    except Exception as exc:  # noqa: BLE001
        return int(idx), None, str(exc), worker_tag


def confirm_map_cells(
    study: OptimisationStudy,
    *,
    evaluator: EngineEvaluator,
    cfg: SimulatorConfig,
) -> OptimisationStudy:
    """Confirm every map cell that has a raw optimum decision."""
    cells: list[MapCell] = []
    obj_metric = "eta_brake_thermal"
    for o in study.objectives:
        if o.enabled and o.primary:
            obj_metric = o.metric
            break
    load_metric = study.map_axes.load_metric if study.map_axes else "m_o2_g_cycle"
    for cell in study.map_cells:
        decision = cell.decision_raw or cell.decision_smoothed
        if not decision:
            cells.append(cell)
            continue
        result = confirm_candidate(
            evaluator=evaluator,
            cfg=cfg,
            speed_rpm=cell.speed_rpm,
            load_value=cell.load_value,
            decision=decision,
            constraints=study.constraints,
            predicted_objective=cell.objectives.get(obj_metric),
            objective_metric=obj_metric,
            confirmation_tol=study.stopping.confirmation_tol,
            load_metric=load_metric,
        )
        cell = cell.model_copy(
            update={
                "decision_confirmed": result["decision"] if result["accepted"] else {},
                "confirmed": bool(result["accepted"]),
                "confirmation_error": result["confirmation_error"],
                "objectives": {
                    **cell.objectives,
                    **{
                        k: float(v)
                        for k, v in result["outputs"].items()
                        if isinstance(v, (int, float))
                    },
                },
                "constraint_margins": result["constraint_margins"],
                "limiting_constraint": result["limiting_constraint"],
                "status": FeasibilityClass(result["status"]),
            }
        )
        cells.append(cell)
    study.map_cells = cells
    study.touch()
    return study


def confirmation_coverage(study: OptimisationStudy) -> dict[str, int]:
    total = len(study.map_cells)
    confirmed = sum(1 for c in study.map_cells if c.confirmed)
    return {"confirmed": confirmed, "total": total}
