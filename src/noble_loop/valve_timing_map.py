"""IVC/EVO *phase* map for thermal efficiency (indicated or brake).

After a main-process warmup, evaluate a small star of timings (ProcessPoolExecutor
or sequential), each from a hot-started config snapshot. Candidates shift whole
valve events (fixed open duration).

Ranking is noise-aware: the winner must beat baseline by
``max(accept_tol, scatter_k * eta_scatter)``. Unsettled candidates (high η
variance in the averaging window) can be down-weighted / rejected.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Literal, Sequence

from noble_loop.config import SimulatorConfig
from noble_loop.valve_timing_opt import (
    eta_window_stats,
    improvement_margin,
    significant_improvement,
)

ProgressFn = Callable[[str], None] | None

ObjectiveName = Literal["indicated_efficiency", "brake_efficiency"]

_OBJECTIVE_HISTORY_KEY = {
    "indicated_efficiency": "eta_indicated_cycle",
    "brake_efficiency": "eta_brake_cycle",
}
_OBJECTIVE_PERF_KEY = {
    "indicated_efficiency": "eta_indicated_thermal",
    "brake_efficiency": "eta_brake_thermal",
}


def resolve_objective(name: str | None) -> ObjectiveName:
    """Normalise objective name; unknown/None → indicated (callers pass YAML explicitly)."""
    if name == "brake_efficiency":
        return "brake_efficiency"
    return "indicated_efficiency"


def timing_candidate_star(
    ivc_deg: float,
    evo_deg: float,
    *,
    step_deg: float,
    ivc_min: float,
    ivc_max: float,
    evo_min: float,
    evo_max: float,
    multiples: Sequence[float] | None = None,
) -> list[tuple[str, float, float]]:
    """Baseline + IVC/EVO ± (m·step) for each multiple, clamped, de-duplicated.

    ``multiples`` defaults to ``(1,)``. Coarse maps often use ``(1, 2)`` so a
    single round covers ±step and ±2·step.
    """
    step = float(step_deg)
    mults = [float(m) for m in (multiples if multiples is not None else (1.0,))]
    mults = [m for m in mults if m > 0.0]
    if not mults:
        mults = [1.0]

    raw: list[tuple[str, float, float]] = [
        ("baseline", float(ivc_deg), float(evo_deg)),
    ]
    for m in mults:
        s = step * m
        tag = "" if abs(m - 1.0) < 1e-12 else f"x{m:g}"
        raw.extend(
            [
                (f"IVC+{tag}", float(ivc_deg) + s, float(evo_deg)),
                (f"IVC-{tag}", float(ivc_deg) - s, float(evo_deg)),
                (f"EVO+{tag}", float(ivc_deg), float(evo_deg) + s),
                (f"EVO-{tag}", float(ivc_deg), float(evo_deg) - s),
            ]
        )
    out: list[tuple[str, float, float]] = []
    seen: set[tuple[float, float]] = set()
    for label, ivc, evo in raw:
        ivc_c = float(min(ivc_max, max(ivc_min, ivc)))
        evo_c = float(min(evo_max, max(evo_min, evo)))
        key = (round(ivc_c, 4), round(evo_c, 4))
        if key in seen:
            continue
        seen.add(key)
        out.append((label, ivc_c, evo_c))
    return out


def snapshot_hot_start_thermo(eng: Any) -> dict[str, Any]:
    """Capture manifold P/T/X for short parallel restarts."""
    im = eng.intake_manifold
    em = eng.exhaust_manifold
    im.refresh_state()
    X_im = eng.backend.mole_fractions_dict()
    em.refresh_state()
    X_em = eng.backend.mole_fractions_dict()
    out: dict[str, Any] = {
        "intake_pressure_Pa": float(im.state.P),
        "intake_temperature_K": float(im.state.T),
        "intake_composition": {k: float(v) for k, v in X_im.items() if float(v) > 1e-16},
        "exhaust_pressure_Pa": float(em.state.P),
        "exhaust_temperature_K": float(em.state.T),
        "exhaust_composition": {k: float(v) for k, v in X_em.items() if float(v) > 1e-16},
    }
    if eng.condenser is not None:
        out["condenser_Tw_K"] = float(eng.cfg.condenser.Tw_K)
    return out


def _objective_window_from_history(
    history: list[dict[str, Any]], n: int, objective: ObjectiveName
) -> list[float]:
    key = _OBJECTIVE_HISTORY_KEY[objective]
    fallback = "eta_indicated_cycle"
    etas: list[float] = []
    for h in history:
        e = h.get(key)
        if e is None and key != fallback:
            e = h.get(fallback)
        if e is None:
            continue
        try:
            ef = float(e)
        except (TypeError, ValueError):
            continue
        if ef == ef and ef > 0.0:
            etas.append(ef)
    if not etas:
        return []
    return etas[-max(1, int(n)) :]


def _mean_objective_from_history(
    history: list[dict[str, Any]], n: int, objective: ObjectiveName
) -> float:
    mean, _ = eta_window_stats(_objective_window_from_history(history, n, objective))
    return mean


def select_map_winner(
    rows: list[dict[str, Any]],
    *,
    accept_tol: float = 1e-4,
    scatter_k: float = 1.0,
    max_eta_scatter: float | None = None,
) -> dict[str, Any]:
    """Pick best map candidate with a noise band vs baseline.

    - Prefer finite ``eta_mean``.
    - Optionally reject candidates whose own ``eta_std`` exceeds ``max_eta_scatter``.
    - Accept a non-baseline winner only if Δη > max(accept_tol, k·scatter),
      where scatter is max(baseline_std, candidate_std).
    - Otherwise keep baseline (or the row labelled ``baseline``, else first row).
    """
    if not rows:
        raise ValueError("select_map_winner: empty candidate list")

    def _baseline_row() -> dict[str, Any]:
        for r in rows:
            if r.get("label") == "baseline":
                return r
        return rows[0]

    baseline = _baseline_row()
    finite = [r for r in rows if r.get("eta_mean") == r.get("eta_mean")]
    if not finite:
        return baseline

    settled = finite
    if max_eta_scatter is not None and max_eta_scatter > 0.0:
        kept = [
            r
            for r in finite
            if float(r.get("eta_std") or 0.0) <= float(max_eta_scatter)
            or r.get("label") == "baseline"
        ]
        if kept:
            settled = kept

    best = max(settled, key=lambda r: float(r["eta_mean"]))
    if best.get("label") == "baseline" or best is baseline:
        return baseline

    base_eta = float(baseline.get("eta_mean") or float("nan"))
    cand_eta = float(best.get("eta_mean") or float("nan"))
    scatter = max(
        float(baseline.get("eta_std") or 0.0),
        float(best.get("eta_std") or 0.0),
    )
    if significant_improvement(
        cand_eta,
        base_eta,
        accept_tol=accept_tol,
        scatter=scatter,
        scatter_k=scatter_k,
    ):
        best = dict(best)
        best["accepted"] = True
        best["accept_margin"] = improvement_margin(accept_tol, scatter, scatter_k)
        return best

    out = dict(baseline)
    out["accepted"] = False
    out["accept_margin"] = improvement_margin(accept_tol, scatter, scatter_k)
    out["rejected_best_label"] = best.get("label")
    out["rejected_best_eta"] = cand_eta
    return out


def _timing_eval_job(
    payload: tuple[dict[str, Any], str, str, float, float, int, float, int, str],
) -> dict[str, Any]:
    """Worker: hot-started short run at fixed valve phase (IVC/EVO)."""
    from noble_loop.diagnostics import engine_performance
    from noble_loop.engine import Engine
    from noble_loop.valve import apply_independent_ivc_evo, shift_events_fixed_duration

    cfg_dict, mode, label, ivc, evo, max_cycles, ca_step, avg_n, objective_raw = payload
    objective = resolve_objective(objective_raw)
    cfg = SimulatorConfig.model_validate(cfg_dict)
    timing_mode = str(
        getattr(getattr(cfg, "valve_timing_opt", None), "mode", "fixed_duration")
        or "fixed_duration"
    )
    if timing_mode == "independent_events":
        ivo, ivc_a, evo_a, evc = apply_independent_ivc_evo(
            intake_open_deg=cfg.valves.intake.open_deg,
            intake_close_deg=cfg.valves.intake.close_deg,
            exhaust_open_deg=cfg.valves.exhaust.open_deg,
            exhaust_close_deg=cfg.valves.exhaust.close_deg,
            new_ivc_deg=float(ivc),
            new_evo_deg=float(evo),
        )
    else:
        ivo, ivc_a, evo_a, evc = shift_events_fixed_duration(
            intake_open_deg=cfg.valves.intake.open_deg,
            intake_close_deg=cfg.valves.intake.close_deg,
            exhaust_open_deg=cfg.valves.exhaust.open_deg,
            exhaust_close_deg=cfg.valves.exhaust.close_deg,
            new_ivc_deg=float(ivc),
            new_evo_deg=float(evo),
        )
    cfg.valves.intake.open_deg = ivo
    cfg.valves.intake.close_deg = ivc_a
    cfg.valves.exhaust.open_deg = evo_a
    cfg.valves.exhaust.close_deg = evc
    cfg.valve_timing_opt.enabled = False
    cfg.numerics.max_cycles = int(max_cycles)
    # Always use the full eval window — early exit would bias η vs noisy peers.
    cfg.numerics.stop_on_convergence = False
    eng = Engine(cfg, mode=mode)
    result = eng.run(
        max_cycles=int(max_cycles),
        ca_step_deg=float(ca_step),
        lite_logging=True,
    )
    window = _objective_window_from_history(result.convergence_history, avg_n, objective)
    eta_hist, eta_std = eta_window_stats(window)
    # Last-cycle residuals as a cheap “settled?” hook (not a hard gate alone).
    last_mass_res = float("nan")
    last_energy_res = float("nan")
    last_state_diff = float("nan")
    hist = result.convergence_history or []
    if hist:
        last = hist[-1]
        try:
            last_mass_res = float(last.get("mass_residual_rel", float("nan")))
        except (TypeError, ValueError):
            pass
        try:
            last_energy_res = float(last.get("energy_residual_rel", float("nan")))
        except (TypeError, ValueError):
            pass
        try:
            last_state_diff = float(last.get("state_diff", float("nan")))
        except (TypeError, ValueError):
            pass

    perf = engine_performance(result)
    eta_perf = float(perf.get(_OBJECTIVE_PERF_KEY[objective]) or float("nan"))
    eta = eta_hist if eta_hist == eta_hist else eta_perf
    return {
        "label": label,
        "ivc_deg": float(ivc_a),
        "evo_deg": float(evo_a),
        "ivo_deg": float(ivo),
        "evc_deg": float(evc),
        "eta_mean": float(eta),
        "eta_std": float(eta_std),
        "eta_perf": eta_perf,
        "objective": objective,
        "cycles_run": int(result.cycles_run),
        "converged": bool(result.converged),
        "mass_residual_rel": last_mass_res,
        "energy_residual_rel": last_energy_res,
        "state_diff": last_state_diff,
    }


def apply_hot_start_to_cfg(cfg: SimulatorConfig, snap: dict[str, Any]) -> SimulatorConfig:
    """Return a deep copy of cfg with thermo ICs from a warmup snapshot."""
    out = cfg.model_copy(deep=True)
    thermo_upd = {
        "intake_pressure_Pa": float(snap["intake_pressure_Pa"]),
        "intake_temperature_K": float(snap["intake_temperature_K"]),
        "intake_composition": dict(snap["intake_composition"]),
        "exhaust_pressure_Pa": float(snap["exhaust_pressure_Pa"]),
        "exhaust_temperature_K": float(snap["exhaust_temperature_K"]),
        "exhaust_composition": dict(snap["exhaust_composition"]),
    }
    out.thermo = out.thermo.model_copy(update=thermo_upd)
    out.valve_timing_opt = out.valve_timing_opt.model_copy(update={"enabled": False})
    return out


def _default_n_workers(n_jobs: int, n_workers: int | None) -> int:
    """Choose worker count; force sequential on Windows (spawn + Cantera crashes)."""
    if n_jobs <= 1:
        return 1
    if sys.platform == "win32":
        return 1
    if n_workers is not None:
        return min(n_jobs, max(1, int(n_workers)))
    return min(n_jobs, os.cpu_count() or 1)


def run_parallel_timing_map(
    cfg: SimulatorConfig,
    *,
    mode: str,
    ivc_deg: float,
    evo_deg: float,
    hot_start: dict[str, Any],
    step_deg: float,
    ivc_min: float,
    ivc_max: float,
    evo_min: float,
    evo_max: float,
    eval_cycles: int,
    average_cycles: int,
    ca_step_deg: float,
    n_workers: int | None = None,
    objective: str | None = None,
    progress: ProgressFn = None,
    multiples: Sequence[float] | None = None,
    accept_tol: float = 1e-4,
    scatter_k: float = 1.0,
    max_eta_scatter: float | None = None,
) -> dict[str, Any]:
    """Evaluate timing star; return noise-aware best + all rows."""
    obj = resolve_objective(
        objective
        if objective is not None
        else getattr(getattr(cfg, "valve_timing_opt", None), "objective", None)
    )
    # Solver cycle-to-cycle noise: need a long enough window before ranking η.
    avg_n = max(1, int(average_cycles))
    eval_n = max(int(eval_cycles), 10, avg_n)
    candidates = timing_candidate_star(
        ivc_deg,
        evo_deg,
        step_deg=step_deg,
        ivc_min=ivc_min,
        ivc_max=ivc_max,
        evo_min=evo_min,
        evo_max=evo_max,
        multiples=multiples,
    )
    base = apply_hot_start_to_cfg(cfg, hot_start)
    cfg_dict = base.model_dump(mode="python")
    payloads = [
        (
            cfg_dict,
            mode,
            label,
            ivc,
            evo,
            int(eval_n),
            float(ca_step_deg),
            int(avg_n),
            obj,
        )
        for label, ivc, evo in candidates
    ]
    n = len(payloads)
    workers = _default_n_workers(n, n_workers)
    if progress:
        progress(
            f"Valve-timing map ({obj}) | {n} scenarios | {workers} workers | "
            f"step={float(step_deg):.1f}° | {eval_n} cycles each (avg last {avg_n})"
        )

    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for p in payloads:
            rows.append(_timing_eval_job(p))
            if progress:
                progress(
                    f"  map {len(rows)}/{n}: {rows[-1]['label']} "
                    f"eta={rows[-1]['eta_mean']:.4f}±{rows[-1].get('eta_std', 0):.4f}"
                )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_timing_eval_job, p): p[2] for p in payloads}
            done = 0
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                done += 1
                if progress:
                    progress(
                        f"  map {done}/{n}: {row['label']} "
                        f"IVC={row['ivc_deg']:.1f} EVO={row['evo_deg']:.1f} "
                        f"eta={row['eta_mean']:.4f}±{row.get('eta_std', 0):.4f}"
                    )

    opt_cfg = getattr(cfg, "valve_timing_opt", None)
    tol = float(accept_tol if accept_tol is not None else getattr(opt_cfg, "accept_tol", 1e-4))
    k = float(scatter_k if scatter_k is not None else getattr(opt_cfg, "scatter_k", 1.0))
    max_sc = max_eta_scatter
    if max_sc is None and opt_cfg is not None:
        max_sc = getattr(opt_cfg, "max_eta_scatter", None)
    best = select_map_winner(
        rows,
        accept_tol=tol,
        scatter_k=k,
        max_eta_scatter=float(max_sc) if max_sc is not None else None,
    )
    return {
        "candidates": rows,
        "best": best,
        "objective": obj,
        "n_workers": workers,
        "eval_cycles": int(eval_n),
        "average_cycles": int(avg_n),
        "step_deg": float(step_deg),
        "accept_tol": tol,
        "scatter_k": k,
        "accept_margin": best.get("accept_margin"),
        "accepted": bool(best.get("accepted", best.get("label") != "baseline")),
    }
