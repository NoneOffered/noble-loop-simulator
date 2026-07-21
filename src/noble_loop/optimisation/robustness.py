"""Propagated model-assumption uncertainty (not experimental CI)."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.classification import classify_result
from noble_loop.optimisation.evaluator import EngineEvaluator, MockEngineEvaluator
from noble_loop.optimisation.schema import ConstraintDef, FeasibilityClass, OptimisationStudy


UNCERTAIN_PARAMS = [
    {"key": "wiebe_a", "path": "combustion_placeholder.wiebe_a", "rel": 0.15},
    {"key": "wiebe_m", "path": "combustion_placeholder.wiebe_m", "rel": 0.15},
    {"key": "duration_deg", "path": "combustion_placeholder.duration_deg", "rel": 0.2},
    {
        "key": "combustion_efficiency",
        "path": "combustion_placeholder.combustion_efficiency",
        "rel": 0.05,
    },
]


def _set_path(cfg: SimulatorConfig, path: str, value: float) -> SimulatorConfig:
    parts = path.split(".")
    data = cfg.model_dump(mode="python")
    cur: Any = data
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value
    return SimulatorConfig.model_validate(data)


def _nominal(cfg: SimulatorConfig, path: str) -> float:
    cur: Any = cfg
    for part in path.split("."):
        cur = getattr(cur, part)
    return float(cur)


def make_robustness_draws(
    cfg: SimulatorConfig,
    *,
    n_samples: int,
    seed: int,
) -> list[dict[str, float]]:
    """Deterministic MC draws so shards/workers agree on the same ensemble."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, float]] = []
    for _ in range(max(1, int(n_samples))):
        draws: dict[str, float] = {}
        for p in UNCERTAIN_PARAMS:
            nom = _nominal(cfg, p["path"])
            val = float(nom * (1.0 + rng.uniform(-p["rel"], p["rel"])))
            if p["key"] == "combustion_efficiency":
                val = float(np.clip(val, 0.5, 1.0))
            if p["key"] == "wiebe_a":
                val = max(val, 0.1)
            if p["key"] == "duration_deg":
                val = max(val, 3.0)
            draws[p["key"]] = val
        out.append(draws)
    return out


def apply_draws(cfg: SimulatorConfig, draws: dict[str, float]) -> SimulatorConfig:
    cfg_i = cfg
    by_key = {p["key"]: p["path"] for p in UNCERTAIN_PARAMS}
    for key, val in draws.items():
        path = by_key.get(key)
        if path:
            cfg_i = _set_path(cfg_i, path, float(val))
    return cfg_i


def summarize_robustness_samples(
    samples_out: list[dict[str, Any]],
    *,
    n_samples: int,
    obj_metric: str,
) -> dict[str, Any]:
    objectives = [
        float(s["objective"])
        for s in samples_out
        if s.get("objective") is not None and np.isfinite(float(s["objective"]))
    ]
    violations = sum(
        1
        for s in samples_out
        if s.get("error") or str(s.get("status") or "") != FeasibilityClass.FEASIBLE.value
    )
    margins = [
        float(s["worst_margin"])
        for s in samples_out
        if s.get("worst_margin") is not None and np.isfinite(float(s["worst_margin"]))
    ]
    objs = np.asarray(objectives, dtype=float)
    return {
        "label": "propagated model-assumption ranges (not experimental CI)",
        "n_samples": int(n_samples),
        "objective_metric": obj_metric,
        "objective_min": float(np.min(objs)) if len(objs) else float("nan"),
        "objective_max": float(np.max(objs)) if len(objs) else float("nan"),
        "objective_mean": float(np.mean(objs)) if len(objs) else float("nan"),
        "violation_fraction": float(violations / max(int(n_samples), 1)),
        "worst_case_constraint_margin": float(min(margins)) if margins else float("nan"),
        "uncertain_parameters": UNCERTAIN_PARAMS,
        "samples": samples_out[:50],
    }


def evaluate_robustness_draw_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any], str]:
    """Picklable worker: one MC draw → one sample record + worker tag."""
    import re
    from multiprocessing import current_process

    (
        idx,
        kind,
        cfg_dict,
        speed_rpm,
        load_value,
        decision,
        constraints_raw,
        draws,
        obj_metric,
    ) = payload
    m = re.search(r"(\d+)$", current_process().name or "")
    wtag = f"worker-{m.group(1)}" if m else "worker-1"
    cfg = SimulatorConfig.model_validate(cfg_dict)
    cfg_i = apply_draws(cfg, dict(draws))
    constraints = [ConstraintDef.model_validate(c) for c in constraints_raw]
    try:
        if kind == "mock":
            ev: EngineEvaluator = MockEngineEvaluator()
            out = ev.evaluate(
                cfg=cfg_i,
                speed_rpm=float(speed_rpm),
                mdot_o2_g_s=float(load_value),
                decision=dict(decision),
            )
            # Mock ignores cfg — small synthetic objective jitter from draw index
            scale = 1.0 + 0.02 * ((int(idx) % 7) - 3)
            if obj_metric in out:
                out[obj_metric] = float(out[obj_metric]) * scale
        else:
            from noble_loop.optimisation.evaluator import RealEngineEvaluator

            out = RealEngineEvaluator().evaluate(
                cfg=cfg_i,
                speed_rpm=float(speed_rpm),
                mdot_o2_g_s=float(load_value),
                decision=dict(decision),
            )
    except Exception as exc:  # noqa: BLE001
        return int(idx), {"error": str(exc), "draws": dict(draws)}, wtag

    status, _reason, _vals, margins, _lim = classify_result(
        outputs=out,
        constraints=constraints,
        speed_rpm=float(speed_rpm),
        load_value=float(load_value),
    )
    obj = float(out.get(obj_metric, float("nan")))
    return (
        int(idx),
        {
            "draws": dict(draws),
            "objective": obj,
            "status": status.value,
            "worst_margin": min(margins.values()) if margins else None,
        },
        wtag,
    )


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
    n_workers: int | None = None,
    progress: Any = None,
    shard: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Monte Carlo over selected uncertain parameters at one calibration point.

    Local runs use a process pool (same capacity model as sampling/confirm).
    ``shard=(task_id, n_shards)`` evaluates a stride of draws for Slurm arrays.

    Reported ranges are *propagated model-assumption ranges*, not experimental
    confidence intervals.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from ui.sweep_runner import effective_sweep_workers

    del evaluator  # always use picklable workers / mock for pool path

    obj_metric = next(
        (o.metric for o in study.objectives if o.enabled and o.primary),
        "eta_brake_thermal",
    )
    all_draws = make_robustness_draws(cfg, n_samples=n_samples, seed=seed)
    indices = list(range(len(all_draws)))
    if shard is not None:
        task_id, n_shards = int(shard[0]), max(1, int(shard[1]))
        indices = indices[task_id::n_shards]
    n = len(indices)

    def _emit(frac: float, msg: str, source: str = "optimisation") -> None:
        if not progress:
            return
        try:
            progress(frac, msg, source)
        except TypeError:
            progress(frac, msg)

    if n == 0:
        return summarize_robustness_samples(
            [], n_samples=n_samples, obj_metric=obj_metric
        )

    kind = "mock" if use_mock else "real"
    cfg_dict = cfg.model_dump(mode="python")
    constraints_raw = [c.model_dump(mode="python") for c in study.constraints]
    payloads = [
        (
            i,
            kind,
            cfg_dict,
            float(speed_rpm),
            float(load_value),
            dict(decision),
            constraints_raw,
            dict(all_draws[i]),
            obj_metric,
        )
        for i in indices
    ]

    workers = effective_sweep_workers(n, n_workers)
    samples_by_idx: dict[int, dict[str, Any]] = {}
    done = 0
    _emit(0.0, f"Robustness: {n} draws on {workers} workers")

    if workers <= 1:
        for p in payloads:
            idx, sample, wtag = evaluate_robustness_draw_job(p)
            samples_by_idx[idx] = sample
            done += 1
            _emit(done / n, f"[{done}/{n}] robustness draw {idx}", wtag)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate_robustness_draw_job, p): int(p[0]) for p in payloads}
            for fut in as_completed(futures):
                idx, sample, wtag = fut.result()
                samples_by_idx[idx] = sample
                done += 1
                _emit(done / n, f"[{done}/{n}] robustness draw {idx}", wtag)

    samples_out = [samples_by_idx[i] for i in sorted(samples_by_idx)]
    result = summarize_robustness_samples(
        samples_out, n_samples=n_samples if shard is None else n, obj_metric=obj_metric
    )
    if shard is not None:
        # Full-ensemble n_samples for merge; keep all shard samples (not truncated).
        result["n_samples_total"] = int(n_samples)
        result["samples"] = samples_out
        result["shard"] = [int(shard[0]), int(shard[1])]
    return result
