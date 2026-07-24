"""Runtime wiring for optional end-gas autoignition (Livengood–Wu).

Evaluates a delay model on the closed-cycle trajectory's unburned state
(``T_u``, shared ``P``, ``Y_u`` / IVC composition). Does not modify Wiebe
combustion; knock is a diagnostic / prediction overlay.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from noble_loop.combustion.autoignition_delay_table import (
    DouaudEyzatDelayModel,
    TableDelayModel,
    load_autoignition_table,
)
from noble_loop.combustion.autoignition_mixture import (
    AutoignitionMixture,
    axes_from_mass_fractions,
)
from noble_loop.combustion.livengood_wu import (
    DelayModel,
    LivengoodWuResult,
    integrate_livengood_wu,
    trajectory_to_end_gas_states,
)
from noble_loop.config import AutoignitionConfig


@dataclass
class AutoignitionRuntime:
    """Loaded delay model + config for per-event evaluation."""

    cfg: AutoignitionConfig
    delay_model: DelayModel
    table_path: Path | None = None

    @classmethod
    def from_config(
        cls,
        cfg: AutoignitionConfig,
        *,
        repo_root: Path | None = None,
    ) -> AutoignitionRuntime | None:
        if not cfg.enabled:
            return None
        if cfg.model == "lookup_table":
            if not cfg.table_path:
                raise ValueError("autoignition.table_path required for model=lookup_table")
            path = Path(cfg.table_path)
            if not path.is_absolute():
                roots = [Path.cwd(), repo_root] if repo_root else [Path.cwd()]
                resolved = next((r / path for r in roots if r is not None and (r / path).is_file()), None)
                if resolved is None:
                    raise FileNotFoundError(
                        f"Autoignition table not found: {cfg.table_path} "
                        f"(cwd={Path.cwd()})"
                    )
                path = resolved
            table = load_autoignition_table(path)
            model: DelayModel = TableDelayModel(table, out_of_range=cfg.out_of_range)
            return cls(cfg=cfg, delay_model=model, table_path=path)
        if cfg.model == "douaud_eyzat":
            return cls(
                cfg=cfg,
                delay_model=DouaudEyzatDelayModel(octane_number=cfg.octane_number),
            )
        raise ValueError(f"Unknown autoignition model {cfg.model!r}")


def _ivc_mixture_from_traj(
    traj: Mapping[str, Any],
    species_masses_kg: Mapping[str, float] | None = None,
) -> AutoignitionMixture | None:
    if "Y_u" in traj and traj["Y_u"]:
        y0 = traj["Y_u"][0]
        if y0:
            return axes_from_mass_fractions(y0)
    if "Y" in traj and traj["Y"]:
        y0 = traj["Y"][0]
        if y0:
            return axes_from_mass_fractions(y0)
    if species_masses_kg:
        total = sum(float(m) for m in species_masses_kg.values())
        if total > 0.0:
            Y = {sp: float(m) / total for sp, m in species_masses_kg.items()}
            return axes_from_mass_fractions(Y)
    return None


def evaluate_trajectory_autoignition(
    runtime: AutoignitionRuntime,
    traj: Mapping[str, Any],
    *,
    speed_rpm: float,
    spark_timing_deg_aTDC: float | None = None,
    species_masses_kg: Mapping[str, float] | None = None,
) -> LivengoodWuResult:
    """Run Livengood–Wu on a closed-cycle trajectory dict."""
    cfg = runtime.cfg
    if "T_u" not in traj or not traj["T_u"]:
        # One-zone / motored path: document limitation via notes after integrate
        states = trajectory_to_end_gas_states(traj, prefer_unburned=False)
        used_bulk = True
    else:
        states = trajectory_to_end_gas_states(traj, prefer_unburned=True)
        used_bulk = False

    mix = _ivc_mixture_from_traj(traj, species_masses_kg)
    spark = spark_timing_deg_aTDC
    if cfg.integral_start == "spark_timing" and spark is None:
        spark = 0.0  # firing TDC fallback; caller should pass spark when known

    soc = traj.get("soc_deg")
    dur = traj.get("duration_deg")
    wiebe_soc = float(soc) if soc is not None else None
    wiebe_eoc = None
    if wiebe_soc is not None and dur is not None:
        wiebe_eoc = float(wiebe_soc) + float(dur)

    result = integrate_livengood_wu(
        states,
        delay_model=runtime.delay_model,
        speed_rpm=speed_rpm,
        mix=mix,
        integral_start=cfg.integral_start,
        spark_timing_deg_aTDC=spark,
        no_ignition_policy=cfg.no_ignition_policy,
        wiebe_soc_deg=wiebe_soc,
        wiebe_eoc_deg=wiebe_eoc,
        only_during_wiebe=True,
    )
    if used_bulk:
        result.notes.append(
            "LIMITATION: trajectory has no T_u — used bulk cylinder temperature T. "
            "Enable combustion_zones=2 for true unburned end-gas temperature."
        )
    return result


def _finite_positive_tau_ms(tau_s: Any) -> np.ndarray:
    """Finite positive delays [ms], excluding inf / NaN (no-ignition cells)."""
    tau = np.asarray(tau_s, dtype=float).ravel()
    if tau.size == 0:
        return np.asarray([], dtype=float)
    ok = np.isfinite(tau) & (tau > 0.0)
    return tau[ok] * 1.0e3


def result_summary_dict(result: LivengoodWuResult) -> dict[str, Any]:
    """Compact KPI dict for engine summary / diagnostics."""
    tau_ms = _finite_positive_tau_ms(result.tau_s)
    out: dict[str, Any] = {
        "model": result.model,
        "autoignition_detected": result.autoignition_detected,
        "theta_autoignition_deg": (
            float(result.theta_autoignition_deg)
            if result.autoignition_detected
            and result.theta_autoignition_deg is not None
            and np.isfinite(float(result.theta_autoignition_deg))
            else None
        ),
        "I_max": float(result.I.max()) if result.I.size else None,
        "tau_mean_ms": float(np.mean(tau_ms)) if tau_ms.size else None,
        "tau_min_ms": float(np.min(tau_ms)) if tau_ms.size else None,
        "integral_start": result.integral_start,
        "notes": list(result.notes),
    }
    if result.composition is not None:
        out["phi"] = result.composition.phi
        out["X_H2O"] = result.composition.X_H2O
        out["X_Ar"] = result.composition.X_Ar
    return out


def autoignition_kpis_from_summary(summary: Mapping[str, Any] | None) -> dict[str, float]:
    """Engine-level autoignition scalars for sweep / dashboard KPI rows.

    Mean / min end-gas τ are NaN when no finite delay is available (e.g. all
    ``inf`` no-ignition cells). ``theta_autoignition_deg`` is NaN unless
    autoignition was detected — never report 0 as a sentinel.
    """
    nan = float("nan")
    out: dict[str, float] = {
        "tau_mean_ms": nan,
        "tau_min_ms": nan,
        "I_max": nan,
        "theta_autoignition_deg": nan,
        "autoignition_detected": 0.0,
    }
    if not summary:
        return out
    block = summary.get("autoignition") or {}
    if not block.get("enabled"):
        return out

    tau_means: list[float] = []
    tau_mins: list[float] = []
    i_maxes: list[float] = []
    thetas: list[float] = []
    any_ai = False

    histories = block.get("histories") or {}
    if isinstance(histories, dict):
        hist_iter = histories.values()
    else:
        hist_iter = histories
    for hist in hist_iter:
        if not isinstance(hist, Mapping):
            continue
        tau_ms = _finite_positive_tau_ms(hist.get("tau_s"))
        if tau_ms.size:
            tau_means.append(float(np.mean(tau_ms)))
            tau_mins.append(float(np.min(tau_ms)))
        I = np.asarray(hist.get("I") or [], dtype=float)
        if I.size and np.any(np.isfinite(I)):
            i_maxes.append(float(np.nanmax(I)))
        if hist.get("autoignition_detected"):
            any_ai = True
            th = hist.get("theta_autoignition_deg")
            if th is not None and np.isfinite(float(th)):
                thetas.append(float(th))

    # Fallback: compact events from the last cycle (no full τ histories)
    if not tau_means and not i_maxes:
        for ev in block.get("events") or []:
            if not isinstance(ev, Mapping):
                continue
            tm = ev.get("tau_mean_ms")
            if tm is not None and np.isfinite(float(tm)) and float(tm) > 0.0:
                tau_means.append(float(tm))
            tn = ev.get("tau_min_ms")
            if tn is not None and np.isfinite(float(tn)) and float(tn) > 0.0:
                tau_mins.append(float(tn))
            im = ev.get("I_max")
            if im is not None and np.isfinite(float(im)):
                i_maxes.append(float(im))
            if ev.get("autoignition_detected"):
                any_ai = True
                th = ev.get("theta_autoignition_deg")
                if th is not None and np.isfinite(float(th)):
                    thetas.append(float(th))

    if tau_means:
        out["tau_mean_ms"] = float(np.mean(tau_means))
    if tau_mins:
        out["tau_min_ms"] = float(np.min(tau_mins))
    if i_maxes:
        out["I_max"] = float(np.max(i_maxes))
    # Autoignition crank angle only when I crossed 1 — never invent 0
    if any_ai and thetas:
        out["theta_autoignition_deg"] = float(np.min(thetas))
    out["autoignition_detected"] = 1.0 if any_ai else 0.0
    return out
