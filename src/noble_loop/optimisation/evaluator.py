"""Engine evaluators: real ``run_operating_point`` and lightweight mock for tests."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.case_builder import apply_decision_to_config


class EngineEvaluator(Protocol):
    def evaluate(
        self,
        *,
        cfg: SimulatorConfig,
        speed_rpm: float,
        mdot_o2_g_s: float,
        decision: dict[str, float],
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
    ) -> dict[str, Any]:
        ...


class RealEngineEvaluator:
    """Authoritative high-fidelity evaluator (existing sweep path)."""

    def evaluate(
        self,
        *,
        cfg: SimulatorConfig,
        speed_rpm: float,
        mdot_o2_g_s: float,
        decision: dict[str, float],
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
    ) -> dict[str, Any]:
        from ui.sweep_runner import run_operating_point

        point_cfg = apply_decision_to_config(
            cfg,
            decision,
            speed_rpm=speed_rpm,
            mdot_o2_g_s=mdot_o2_g_s,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
        )
        spark = decision.get("spark_timing_deg_aTDC")
        p_bar = decision.get("system_pressure_bar")
        row, _result = run_operating_point(
            point_cfg,
            mode="fired",
            speed_rpm=float(speed_rpm),
            mdot_o2_g_s=float(mdot_o2_g_s),
            system_pressure_Pa=float(p_bar) * 1e5 if p_bar is not None else None,
            spark_timing_deg_aTDC=float(spark) if spark is not None else None,
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
            progress=None,
            log_engine_cycles=False,
        )
        return dict(row)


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
        mdot_o2_g_s: float,
        decision: dict[str, float],
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
    ) -> dict[str, Any]:
        del cfg, max_cycles, ca_step_deg
        spark = float(decision.get("spark_timing_deg_aTDC", -10.0))
        ivc = float(decision.get("ivc_deg", 580.0))
        load = float(mdot_o2_g_s)
        rpm = float(speed_rpm)

        # Synthetic MBT-ish efficiency peak
        eta_b = 0.38 - 0.0008 * (spark + 12.0) ** 2 - 0.00001 * (ivc - 580.0) ** 2
        eta_b *= 1.0 - 0.01 * abs(load - 8.0) / 8.0
        eta_b = float(np.clip(eta_b, 0.05, 0.45))
        eta_i = eta_b / 0.9

        p_peak = 40.0 + 2.5 * load + max(0.0, -spark) * 1.2
        dp = 2.0 + 0.35 * load + max(0.0, -spark - 5.0) * 0.4
        I_max = 0.3 + 0.04 * load + max(0.0, -spark - 15.0) * 0.08
        torque = 20.0 + 8.0 * load * (eta_b / 0.35)
        power = torque * rpm * 2.0 * np.pi / 60.0 / 1000.0
        bsfc = 90.0 / max(eta_b, 0.05)

        return {
            "speed_rpm": rpm,
            "mdot_o2_g_s": load,
            "converged": True,
            "cycles_run": 5,
            "eta_brake_thermal": eta_b,
            "eta_indicated_thermal": eta_i,
            "BSFC_g_per_kWh": bsfc,
            "fuel_mass_kg_cycle": 1e-4 * load,
            "brake_torque_Nm": torque,
            "brake_power_est_kW": float(power),
            "indicated_power_kW": float(power / 0.9),
            "IMEP_bar_mean": 4.0 + 0.6 * load,
            "BMEP_bar_mean": 3.5 + 0.55 * load,
            "PMEP_loss_bar_mean": 0.3 + 0.02 * load,
            "P_peak_bar": float(p_peak),
            "dP_dtheta_max_bar_per_deg": float(dp),
            "I_max": float(I_max),
            "combustion_duration_deg": 25.0 + 0.1 * abs(spark),
            "spark_timing_deg_aTDC": spark,
            "P_im_mean_bar": float(decision.get("system_pressure_bar", 1.0)),
            "system_total_mass_kg": 0.002,
        }


def evaluate_sample_job(
    payload: tuple[Any, ...],
) -> tuple[int, dict[str, Any] | None, str | None, str]:
    """Process-pool worker: evaluate one optimisation sample.

    ``payload`` =
    ``(index, kind, cfg_dict, speed_rpm, load, decision, max_cycles, ca_step_deg)``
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
    ) = payload
    m = re.search(r"(\d+)$", mp.current_process().name)
    worker_tag = f"worker-{m.group(1)}" if m else "worker-1"
    cfg = SimulatorConfig.model_validate(cfg_dict)
    ev: EngineEvaluator = MockEngineEvaluator() if kind == "mock" else RealEngineEvaluator()
    try:
        outputs = ev.evaluate(
            cfg=cfg,
            speed_rpm=float(speed_rpm),
            mdot_o2_g_s=float(load),
            decision=dict(decision),
            max_cycles=max_cycles,
            ca_step_deg=ca_step_deg,
        )
        return int(idx), outputs, None, worker_tag
    except Exception as exc:  # noqa: BLE001
        return int(idx), None, str(exc), worker_tag
