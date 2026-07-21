"""Propagated model-assumption uncertainty (not experimental CI)."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.classification import classify_result
from noble_loop.optimisation.evaluator import EngineEvaluator, MockEngineEvaluator
from noble_loop.optimisation.schema import ConstraintDef, OptimisationStudy


UNCERTAIN_PARAMS = [
    {"key": "wiebe_a", "path": "combustion_placeholder.wiebe_a", "rel": 0.15},
    {"key": "wiebe_m", "path": "combustion_placeholder.wiebe_m", "rel": 0.15},
    {"key": "duration_deg", "path": "combustion_placeholder.duration_deg", "rel": 0.2},
    {"key": "combustion_efficiency", "path": "combustion_placeholder.combustion_efficiency", "rel": 0.05},
]


def _set_path(cfg: SimulatorConfig, path: str, value: float) -> SimulatorConfig:
    parts = path.split(".")
    data = cfg.model_dump(mode="python")
    cur: Any = data
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value
    return SimulatorConfig.model_validate(data)


def run_robustness(
    study: OptimisationStudy,
    *,
    cfg: SimulatorConfig,
    speed_rpm: float,
    load_value: float,
    decision: dict[str, float],
    evaluator: EngineEvaluator | None = None,
    n_samples: int = 24,
    seed: int = 42,
    use_mock: bool = False,
) -> dict[str, Any]:
    """Monte Carlo over selected uncertain parameters at one calibration point.

    Reported ranges are *propagated model-assumption ranges*, not experimental
    confidence intervals.
    """
    ev = evaluator or (MockEngineEvaluator() if use_mock else None)
    if ev is None:
        from noble_loop.optimisation.evaluator import RealEngineEvaluator

        ev = RealEngineEvaluator()

    rng = np.random.default_rng(seed)
    obj_metric = next(
        (o.metric for o in study.objectives if o.enabled and o.primary),
        "eta_brake_thermal",
    )
    objectives: list[float] = []
    violations = 0
    worst_margin = float("inf")
    samples_out: list[dict[str, Any]] = []

    for i in range(max(1, n_samples)):
        cfg_i = cfg
        draws: dict[str, float] = {}
        for p in UNCERTAIN_PARAMS:
            # Resolve nominal
            parts = p["path"].split(".")
            cur: Any = cfg
            for part in parts:
                cur = getattr(cur, part)
            nom = float(cur)
            val = float(nom * (1.0 + rng.uniform(-p["rel"], p["rel"])))
            if p["key"] == "combustion_efficiency":
                val = float(np.clip(val, 0.5, 1.0))
            if p["key"] == "wiebe_a":
                val = max(val, 0.1)
            if p["key"] == "duration_deg":
                val = max(val, 3.0)
            draws[p["key"]] = val
            cfg_i = _set_path(cfg_i, p["path"], val)
        try:
            if use_mock:
                # Mock ignores cfg perturbations — perturb outputs synthetically
                out = ev.evaluate(
                    cfg=cfg_i,
                    speed_rpm=speed_rpm,
                    mdot_o2_g_s=load_value,
                    decision=decision,
                )
                scale = 1.0 + 0.05 * rng.normal()
                if obj_metric in out:
                    out[obj_metric] = float(out[obj_metric]) * scale
            else:
                out = ev.evaluate(
                    cfg=cfg_i,
                    speed_rpm=speed_rpm,
                    mdot_o2_g_s=load_value,
                    decision=decision,
                )
        except Exception as exc:  # noqa: BLE001
            samples_out.append({"error": str(exc), "draws": draws})
            violations += 1
            continue

        status, _reason, _vals, margins, _lim = classify_result(
            outputs=out,
            constraints=study.constraints,
            speed_rpm=speed_rpm,
            load_value=load_value,
        )
        obj = float(out.get(obj_metric, float("nan")))
        objectives.append(obj)
        if margins:
            worst_margin = min(worst_margin, min(margins.values()))
        if status.value != "feasible":
            violations += 1
        samples_out.append(
            {
                "draws": draws,
                "objective": obj,
                "status": status.value,
                "worst_margin": min(margins.values()) if margins else None,
            }
        )

    objs = np.asarray(objectives, dtype=float)
    objs = objs[np.isfinite(objs)]
    return {
        "label": "propagated model-assumption ranges (not experimental CI)",
        "n_samples": n_samples,
        "objective_metric": obj_metric,
        "objective_min": float(np.min(objs)) if len(objs) else float("nan"),
        "objective_max": float(np.max(objs)) if len(objs) else float("nan"),
        "objective_mean": float(np.mean(objs)) if len(objs) else float("nan"),
        "violation_fraction": float(violations / max(n_samples, 1)),
        "worst_case_constraint_margin": float(worst_margin)
        if np.isfinite(worst_margin)
        else float("nan"),
        "uncertain_parameters": UNCERTAIN_PARAMS,
        "samples": samples_out[:50],
    }
