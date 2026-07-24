"""Engine evaluators: real ``run_operating_point`` and lightweight mock for tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.case_builder import apply_decision_to_config


def load_kwargs_for_metric(load_metric: str | None, load_value: float) -> dict[str, float]:
    """Map study ``load_value`` onto apply/run kwargs from ``load_metric``."""
    if str(load_metric or "m_o2_g_cycle") == "mdot_o2_g_s":
        return {"mdot_o2_g_s": float(load_value)}
    return {"m_o2_g_cycle": float(load_value)}


class EngineEvaluator(Protocol):
    def evaluate(
        self,
        *,
        cfg: SimulatorConfig,
        speed_rpm: float,
        decision: dict[str, float],
        m_o2_g_cycle: float | None = None,
        mdot_o2_g_s: float | None = None,
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        hot_start_bank_dir: str | Path | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        ...


class RealEngineEvaluator:
    """Authoritative high-fidelity evaluator (existing sweep path).

    When ``hot_start_bank_dir`` is set, seeds the ODE from the nearest previously
    converged snapshot in that bank (same study / batch), then stores the new
    snapshot back for later neighbours.
    """

    def evaluate(
        self,
        *,
        cfg: SimulatorConfig,
        speed_rpm: float,
        decision: dict[str, float],
        m_o2_g_cycle: float | None = None,
        mdot_o2_g_s: float | None = None,
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        hot_start_bank_dir: str | Path | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        from ui.sweep_runner import run_operating_point

        from noble_loop.hot_start import HotStartBank

        if m_o2_g_cycle is None and mdot_o2_g_s is None:
            raise ValueError("Need m_o2_g_cycle or mdot_o2_g_s")

        point_cfg = apply_decision_to_config(
            cfg,
            decision,
            speed_rpm=speed_rpm,
            m_o2_g_cycle=m_o2_g_cycle,
            mdot_o2_g_s=None if m_o2_g_cycle is not None else mdot_o2_g_s,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
        )
        spark = decision.get("spark_timing_deg_aTDC")
        spark_f = float(spark) if spark is not None else None
        p_bar = decision.get("system_pressure_bar")
        load_key = float(m_o2_g_cycle if m_o2_g_cycle is not None else mdot_o2_g_s)

        hs_path = None
        bank: HotStartBank | None = None
        if hot_start_bank_dir:
            bank = HotStartBank(hot_start_bank_dir)
            found = bank.find_nearest(
                speed_rpm=float(speed_rpm),
                load=load_key,
                spark=spark_f,
            )
            if found is not None:
                hs_path = found

        row, result = run_operating_point(
            point_cfg,
            mode="fired",
            speed_rpm=float(speed_rpm),
            m_o2_g_cycle=float(m_o2_g_cycle) if m_o2_g_cycle is not None else None,
            mdot_o2_g_s=(
                None if m_o2_g_cycle is not None else float(mdot_o2_g_s)  # type: ignore[arg-type]
            ),
            system_pressure_Pa=float(p_bar) * 1e5 if p_bar is not None else None,
            spark_timing_deg_aTDC=spark_f,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
            hot_start_path=hs_path,
        )
        out = dict(row)

        if bank is not None:
            snap = result.summary.get("hot_start_snapshot")
            ok = bool(result.converged) or bool(result.summary.get("kpi_converged"))
            if isinstance(snap, dict) and ok:
                bank.store(
                    snap,
                    speed_rpm=float(speed_rpm),
                    load=load_key,
                    spark=spark_f,
                    case_id=case_id,
                    converged=True,
                )
        return out


class MockEngineEvaluator:
    """Smooth synthetic engine for unit tests (no Cantera / HPC).

    Peak efficiency near spark≈−12°, mild valve sensitivity, constraints from
    peak pressure and dP/dθ rising with advanced spark and load.
    """

    def evaluate(
        self,
        *,
        cfg: SimulatorConfig,
        speed_rpm: float,
        decision: dict[str, float],
        m_o2_g_cycle: float | None = None,
        mdot_o2_g_s: float | None = None,
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        hot_start_bank_dir: str | Path | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        del cfg, max_cycles, ca_step_deg, hot_start_bank_dir, case_id
        if m_o2_g_cycle is None and mdot_o2_g_s is None:
            raise ValueError("Need m_o2_g_cycle or mdot_o2_g_s")
        spark = float(decision.get("spark_timing_deg_aTDC", -10.0))
        ivc = float(decision.get("ivc_deg", 580.0))
        # Synthetic response keyed on numeric load; scale differs by metric family.
        load = float(m_o2_g_cycle if m_o2_g_cycle is not None else mdot_o2_g_s)
        # Normalise g/cycle (~0.4–0.8) toward the historical g/s mid-range used below.
        load_s = load * (13.0 / 0.78) if m_o2_g_cycle is not None else load
        rpm = float(speed_rpm)

        # Synthetic MBT-ish efficiency peak
        eta_b = 0.38 - 0.0008 * (spark + 12.0) ** 2 - 0.00001 * (ivc - 580.0) ** 2
        eta_b *= 1.0 - 0.01 * abs(load_s - 8.0) / 8.0
        eta_b = float(np.clip(eta_b, 0.05, 0.45))
        eta_i = eta_b / 0.9

        p_peak = 40.0 + 2.5 * load_s + max(0.0, -spark) * 1.2
        dp = 2.0 + 0.35 * load_s + max(0.0, -spark - 5.0) * 0.4
        I_max = 0.3 + 0.04 * load_s + max(0.0, -spark - 15.0) * 0.08
        torque = 20.0 + 8.0 * load_s * (eta_b / 0.35)
        power = torque * rpm * 2.0 * np.pi / 60.0 / 1000.0
        bsfc = 90.0 / max(eta_b, 0.05)

        out: dict[str, Any] = {
            "speed_rpm": rpm,
            "converged": True,
            "cycles_run": 5,
            "eta_brake_thermal": eta_b,
            "eta_indicated_thermal": eta_i,
            "BSFC_g_per_kWh": bsfc,
            "fuel_mass_kg_cycle": 1e-4 * load_s,
            "brake_torque_Nm": torque,
            "brake_power_est_kW": float(power),
            "indicated_power_kW": float(power / 0.9),
            "IMEP_bar_mean": 4.0 + 0.6 * load_s,
            "BMEP_bar_mean": 3.5 + 0.55 * load_s,
            "PMEP_loss_bar_mean": 0.3 + 0.02 * load_s,
            "P_peak_bar": float(p_peak),
            "dP_dtheta_max_bar_per_deg": float(dp),
            "I_max": float(I_max),
            "combustion_duration_deg": 25.0 + 0.1 * abs(spark),
            "spark_timing_deg_aTDC": spark,
            "P_im_mean_bar": float(decision.get("system_pressure_bar", 1.0)),
            "system_total_mass_kg": 0.002,
        }
        if m_o2_g_cycle is not None:
            out["m_o2_g_cycle"] = float(m_o2_g_cycle)
            out["mdot_o2_g_s"] = float(m_o2_g_cycle) * float(rpm) / 120.0
        else:
            out["mdot_o2_g_s"] = float(mdot_o2_g_s)
        return out


def _unpack_sample_payload(
    payload: tuple[Any, ...],
) -> tuple[
    int,
    str,
    dict[str, Any],
    float,
    float,
    dict[str, float],
    int | None,
    float | None,
    str | None,
    str | None,
    str,
]:
    """Support 8-tuple (legacy), 10-tuple (+ bank/case), 11-tuple (+ load_metric)."""
    if len(payload) < 8:
        raise ValueError(f"evaluate_sample_job payload too short: {len(payload)}")
    idx, kind, cfg_dict, speed_rpm, load, decision, max_cycles, ca_step_deg = payload[:8]
    bank_dir = str(payload[8]) if len(payload) > 8 and payload[8] else None
    case_id = str(payload[9]) if len(payload) > 9 and payload[9] else None
    load_metric = str(payload[10]) if len(payload) > 10 and payload[10] else "m_o2_g_cycle"
    return (
        int(idx),
        str(kind),
        cfg_dict,
        float(speed_rpm),
        float(load),
        dict(decision),
        max_cycles,
        ca_step_deg,
        bank_dir,
        case_id,
        load_metric,
    )


def evaluate_sample_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any] | None, str | None, str]:
    """Process-pool worker: evaluate one optimisation sample.

    ``payload`` =
    ``(index, kind, cfg_dict, speed_rpm, load, decision, max_cycles, ca_step_deg
       [, hot_start_bank_dir, case_id [, load_metric]])``
    where ``kind`` is ``\"mock\"`` or ``\"real\"``.

    Returns ``(index, outputs, error, worker_tag)``.
    """
    import multiprocessing as mp
    import re

    (
        idx,
        kind,
        cfg_dict,
        speed_rpm,
        load,
        decision,
        max_cycles,
        ca_step_deg,
        bank_dir,
        case_id,
        load_metric,
    ) = _unpack_sample_payload(payload)
    m = re.search(r"(\d+)$", mp.current_process().name)
    worker_tag = f"worker-{m.group(1)}" if m else "worker-1"
    cfg = SimulatorConfig.model_validate(cfg_dict)
    ev: EngineEvaluator = MockEngineEvaluator() if kind == "mock" else RealEngineEvaluator()
    try:
        outputs = ev.evaluate(
            cfg=cfg,
            speed_rpm=float(speed_rpm),
            decision=dict(decision),
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            hot_start_bank_dir=bank_dir,
            case_id=case_id,
            **load_kwargs_for_metric(load_metric, load),
        )
        return int(idx), outputs, None, worker_tag
    except Exception as exc:  # noqa: BLE001
        return int(idx), None, str(exc), worker_tag
