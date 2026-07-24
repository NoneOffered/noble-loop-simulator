"""Fit surrogates and run constrained optimisation (single / weighted / Pareto)."""

from __future__ import annotations

from typing import Any

import numpy as np

from noble_loop.optimisation.constraints import constraint_margin
from noble_loop.optimisation.optimizer.nsga2 import NSGA2Optimiser
from noble_loop.optimisation.optimizer.scipy_de import DifferentialEvolutionOptimiser
from noble_loop.optimisation.schema import (
    FeasibilityClass,
    ObjectiveDef,
    OptimisationRun,
    OptimisationStudy,
    OptimiserKind,
    SurrogateKind,
    SurrogateMetrics,
)
from noble_loop.optimisation.surrogate.factory import make_surrogate
from noble_loop.optimisation.variables import (
    apply_fixed_valve_durations,
    effective_free_bounds,
    free_decision_variables,
)


def sample_usable_for_fit(sample: Any, *, include_nonconverged: bool) -> bool:
    """Whether a sample may enter the surrogate / map-search training set."""
    if getattr(sample, "excluded", False):
        return False
    if not getattr(sample, "outputs", None):
        return False
    status = getattr(sample, "status", None)
    if status == FeasibilityClass.FEASIBLE:
        return True
    if include_nonconverged and status == FeasibilityClass.NON_CONVERGENCE:
        return True
    return False


def _feature_matrix(
    study: OptimisationStudy,
) -> tuple[np.ndarray, list[str], list[str]]:
    keys = [v.key for v in free_decision_variables(study.variables)]
    feat_keys = ["speed_rpm", "load_value", *keys]
    rows = []
    ids = []
    include_nc = bool(getattr(study, "include_nonconverged_in_fit", False))
    for s in study.samples:
        if not sample_usable_for_fit(s, include_nonconverged=include_nc):
            continue
        vec = [s.speed_rpm, s.load_value] + [float(s.decision.get(k, 0.0)) for k in keys]
        rows.append(vec)
        ids.append(s.case_id)
    if not rows:
        return np.zeros((0, len(feat_keys))), feat_keys, []
    return np.asarray(rows, dtype=float), feat_keys, ids


def fit_surrogates(study: OptimisationStudy) -> OptimisationStudy:
    X, feat_keys, ids = _feature_matrix(study)
    if len(X) < 4:
        study.surrogate_metrics = [
            SurrogateMetrics(
                metric="__none__",
                warnings=["insufficient feasible points for surrogate fit"],
            )
        ]
        return study

    rng = np.random.default_rng(study.random_seed)
    kind = study.surrogate_kind.value if hasattr(study.surrogate_kind, "value") else str(study.surrogate_kind)
    targets: list[str] = []
    for obj in study.objectives:
        if obj.enabled:
            targets.append(obj.metric)
    for c in study.constraints:
        if c.enabled:
            targets.append(c.metric)

    feasible = [
        s
        for s in study.samples
        if sample_usable_for_fit(
            s, include_nonconverged=bool(study.include_nonconverged_in_fit)
        )
    ]
    metrics_out: list[SurrogateMetrics] = []
    for metric in targets:
        y = []
        keep = []
        for i, s in enumerate(feasible):
            if metric not in s.outputs:
                continue
            y.append(float(s.outputs[metric]))
            keep.append(i)
        if len(y) < 4:
            metrics_out.append(
                SurrogateMetrics(metric=metric, warnings=[f"skip {metric}: only {len(y)} points"])
            )
            continue
        X_m = X[keep]
        y_arr = np.asarray(y, dtype=float)
        n_m = len(y_arr)
        idx_m = np.arange(n_m)
        rng.shuffle(idx_m)
        n_val_m = max(1, n_m // 5)
        val_i = idx_m[:n_val_m]
        tr_i = idx_m[n_val_m:] if len(idx_m) - n_val_m >= 3 else idx_m
        model = make_surrogate(kind)
        model.fit(X_m[tr_i], y_arr[tr_i])
        m = model.metrics(X_m[val_i], y_arr[val_i])
        warnings = []
        if m["r2"] < 0.5 or (
            np.isfinite(m["normalised_max_error"]) and m["normalised_max_error"] > 0.35
        ):
            warnings.append("additional sampling recommended — surrogate quality low")
        sk = SurrogateKind.RBF
        if kind in ("gpr", "gaussian_process"):
            sk = SurrogateKind.GPR
        elif kind in ("random_forest", "rf"):
            sk = SurrogateKind.RANDOM_FOREST
        metrics_out.append(
            SurrogateMetrics(
                metric=metric,
                model_kind=sk,
                n_train=int(len(tr_i)),
                n_val=int(len(val_i)),
                rmse=m["rmse"],
                mae=m["mae"],
                r2=m["r2"],
                max_abs_error=m["max_abs_error"],
                normalised_max_error=m["normalised_max_error"],
                hyperparameters=model.to_meta(),
                train_case_ids=[ids[keep[j]] for j in tr_i if keep[j] < len(ids)],
                warnings=warnings,
            )
        )
    study.surrogate_metrics = metrics_out
    study.touch()
    return study


def _primary_objective(study: OptimisationStudy) -> ObjectiveDef:
    for o in study.objectives:
        if o.enabled and o.primary:
            return o
    for o in study.objectives:
        if o.enabled:
            return o
    return ObjectiveDef(
        key="max_eta_brake",
        label="Maximise brake efficiency",
        metric="eta_brake_thermal",
        sense="maximise",
        primary=True,
    )


def _enabled_objectives(study: OptimisationStudy) -> list[ObjectiveDef]:
    return [o for o in study.objectives if o.enabled]


def run_surrogate_optimisation(
    study: OptimisationStudy,
    *,
    speed_rpm: float,
    load_value: float,
) -> OptimisationRun:
    """Search surrogates at a fixed operating point; return candidate run."""
    _X_all, feat_keys, _ids = _feature_matrix(study)
    keys = [v.key for v in free_decision_variables(study.variables)]
    bounds = [effective_free_bounds(v, study.variables) for v in free_decision_variables(study.variables)]
    objs = _enabled_objectives(study)
    obj = _primary_objective(study)
    kind = study.surrogate_kind.value if hasattr(study.surrogate_kind, "value") else str(study.surrogate_kind)
    feasible = [
        s
        for s in study.samples
        if sample_usable_for_fit(
            s, include_nonconverged=bool(study.include_nonconverged_in_fit)
        )
    ]
    if not feasible or not keys:
        return OptimisationRun(
            run_id="empty",
            stopped_reason="no feasible samples or no decision variables",
        )

    def _fit_metric(metric: str):
        rows, ys = [], []
        for s in feasible:
            if metric not in s.outputs:
                continue
            rows.append(
                [s.speed_rpm, s.load_value]
                + [float(s.decision.get(k, 0.0)) for k in keys]
            )
            ys.append(float(s.outputs[metric]))
        if len(ys) < 4:
            return None
        m = make_surrogate(kind)
        m.fit(np.asarray(rows), np.asarray(ys))
        return m

    models: dict[str, Any] = {}
    for o in objs:
        models[o.metric] = _fit_metric(o.metric) or make_surrogate(kind)
    for c in study.constraints:
        if c.enabled:
            models[c.metric] = _fit_metric(c.metric) or models.get(obj.metric)

    def pack(x: list[float]) -> np.ndarray:
        return np.asarray([[speed_rpm, load_value, *x]], dtype=float)

    cons_fns = []
    for c in study.constraints:
        if not c.enabled or not c.hard:
            continue
        model = models.get(c.metric)
        if model is None:
            continue

        def _cfun(x: list[float], c=c, model=model) -> float:
            pred = float(model.predict(pack(x))[0])
            return constraint_margin(c.operator, pred, c.limit, c.safety_margin)

        cons_fns.append(_cfun)

    mode = study.multi_objective_mode
    pareto_front: list[dict[str, Any]] = []

    if mode == "pareto" and len(objs) >= 2:
        funs = []
        for o in objs:

            def _f(x: list[float], o=o) -> float:
                pred = float(models[o.metric].predict(pack(x))[0])
                return -pred if o.sense == "maximise" else pred

            funs.append(_f)
        nsga = NSGA2Optimiser()
        result = nsga.minimise_multi(
            funs,
            bounds if bounds else [(0.0, 1.0)],
            seed=study.random_seed,
            maxiter=min(60, study.stopping.max_iterations),
            constraints=cons_fns or None,
        )
        for p in result.get("pareto_front") or []:
            dec = apply_fixed_valve_durations(
                {keys[i]: float(p["x"][i]) for i in range(len(keys))},
                study.variables,
            )
            pred = {
                objs[j].metric: float(
                    models[objs[j].metric].predict(pack(p["x"]))[0]
                )
                for j in range(len(objs))
            }
            pareto_front.append({"decision": dec, "predicted": pred})
        x_best = result["x"]
        decision = apply_fixed_valve_durations(
            {keys[i]: float(x_best[i]) for i in range(len(keys))},
            study.variables,
        )
        pred_obj = float(models[obj.metric].predict(pack(x_best))[0])
        msg = result.get("message") or "pareto complete"
        hist = result.get("history") or []
        opt_kind = OptimiserKind.NSGA2
    else:
        # single or weighted_sum
        def objective(x: list[float]) -> float:
            if mode == "weighted_sum" and len(objs) >= 2:
                total = 0.0
                wsum = sum(max(float(o.weight), 0.0) for o in objs) or 1.0
                for o in objs:
                    pred = float(models[o.metric].predict(pack(x))[0])
                    val = -pred if o.sense == "maximise" else pred
                    total += (float(o.weight) / wsum) * val
                return total
            pred = float(models[obj.metric].predict(pack(x))[0])
            return -pred if obj.sense == "maximise" else pred

        opt = DifferentialEvolutionOptimiser()
        result = opt.minimise(
            objective,
            bounds if bounds else [(0.0, 1.0)],
            seed=study.random_seed,
            maxiter=study.stopping.max_iterations,
            constraints=cons_fns or None,
        )
        x_best = result["x"]
        decision = apply_fixed_valve_durations(
            {keys[i]: float(x_best[i]) for i in range(len(keys))},
            study.variables,
        )
        pred_obj = float(models[obj.metric].predict(pack(x_best))[0])
        msg = result.get("message") or "complete"
        hist = result.get("history") or []
        opt_kind = study.optimiser

    unc = None
    model_p = models.get(obj.metric)
    if model_p is not None and hasattr(model_p, "predict_std"):
        try:
            unc = float(model_p.predict_std(pack(x_best))[0])
        except Exception:  # noqa: BLE001
            unc = None

    return OptimisationRun(
        run_id=f"opt_{speed_rpm:.0f}_{load_value:.2f}",
        optimiser=opt_kind,
        settings={
            "speed_rpm": speed_rpm,
            "load_value": load_value,
            "feat_keys": feat_keys,
            "multi_objective_mode": mode,
        },
        history=hist,
        candidates=[{"decision": decision, "predicted_objective": pred_obj}, *pareto_front[:8]],
        best={
            "decision": decision,
            "predicted_objective": pred_obj,
            "objective_metric": obj.metric,
            "sense": obj.sense,
            "surrogate_uncertainty": unc,
            "pareto_front": pareto_front,
        },
        n_full_model_evals=0,
        stopped_reason=msg,
    )
