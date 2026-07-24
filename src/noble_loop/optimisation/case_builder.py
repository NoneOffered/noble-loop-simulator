"""Deterministic case IDs, input hashing, and config application."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.schema import DecisionVariable
from noble_loop.optimisation.validation import validate_decision
from noble_loop.optimisation.variables import apply_fixed_valve_durations


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def input_hash(
    *,
    model_version: str,
    speed_rpm: float,
    load_value: float,
    decision: dict[str, float],
    baseline_config_hash: str,
) -> str:
    payload = {
        "model_version": model_version,
        "speed_rpm": round(float(speed_rpm), 6),
        "load_value": round(float(load_value), 6),
        "decision": {k: round(float(v), 8) for k, v in sorted(decision.items())},
        "baseline_config_hash": baseline_config_hash,
    }
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()[:24]


def config_content_hash(cfg: SimulatorConfig | dict[str, Any]) -> str:
    if isinstance(cfg, SimulatorConfig):
        data = cfg.model_dump(mode="json")
    else:
        data = cfg
    return hashlib.sha256(stable_json(data).encode("utf-8")).hexdigest()[:16]


def make_case_id(input_hash_str: str, index: int) -> str:
    return f"opt_{index:05d}_{input_hash_str[:10]}"


def apply_decision_to_config(
    cfg: SimulatorConfig,
    decision: dict[str, float],
    *,
    speed_rpm: float,
    m_o2_g_cycle: float | None = None,
    mdot_o2_g_s: float | None = None,
    max_cycles: int | None = None,
    ca_step_deg: float | None = None,
) -> SimulatorConfig:
    """Map decision keys onto ``apply_operating_point`` + valve angles.

    Prefer ``m_o2_g_cycle`` (O₂ g/cycle). Legacy ``mdot_o2_g_s`` (absolute g/s)
    remains accepted for older studies.
    """
    from ui.sweep_runner import apply_operating_point

    if m_o2_g_cycle is None and mdot_o2_g_s is None:
        raise ValueError("Need m_o2_g_cycle or mdot_o2_g_s")

    # Keep IVC/EVC locked to baseline open durations when open events are set.
    # Caller may already have done this; safe to re-apply.
    # Note: variables list is not available here — durations must already be in
    # ``decision`` from sampling / prepare_case.
    spark = decision.get("spark_timing_deg_aTDC")
    p_bar = decision.get("system_pressure_bar")
    system_P = float(p_bar) * 1.0e5 if p_bar is not None else None

    out = apply_operating_point(
        cfg,
        speed_rpm=float(speed_rpm),
        m_o2_g_cycle=float(m_o2_g_cycle) if m_o2_g_cycle is not None else None,
        mdot_o2_g_s=(
            None if m_o2_g_cycle is not None else float(mdot_o2_g_s)  # type: ignore[arg-type]
        ),
        system_pressure_Pa=system_P,
        spark_timing_deg_aTDC=float(spark) if spark is not None else None,
        max_cycles=max_cycles,
        ca_step_deg=ca_step_deg,
    )
    valves_upd: dict[str, Any] = {}
    if "ivo_deg" in decision or "ivc_deg" in decision:
        iv = out.valves.intake.model_copy(
            update={
                **({"open_deg": float(decision["ivo_deg"])} if "ivo_deg" in decision else {}),
                **({"close_deg": float(decision["ivc_deg"])} if "ivc_deg" in decision else {}),
            }
        )
        valves_upd["intake"] = iv
    if "evo_deg" in decision or "evc_deg" in decision:
        ev = out.valves.exhaust.model_copy(
            update={
                **({"open_deg": float(decision["evo_deg"])} if "evo_deg" in decision else {}),
                **({"close_deg": float(decision["evc_deg"])} if "evc_deg" in decision else {}),
            }
        )
        valves_upd["exhaust"] = ev
    if valves_upd:
        out.valves = out.valves.model_copy(update=valves_upd)
    return out


def prepare_case(
    *,
    index: int,
    cfg: SimulatorConfig,
    model_version: str,
    speed_rpm: float,
    load_value: float,
    decision: dict[str, float],
    variables: list[DecisionVariable],
    baseline_defaults: dict[str, float] | None = None,
) -> tuple[str, str, list[str], dict[str, float]]:
    """Return (case_id, hash, validation_errors, locked_decision)."""
    locked = apply_fixed_valve_durations(decision, variables)
    errs = validate_decision(locked, variables, baseline=baseline_defaults)
    cfg_hash = config_content_hash(cfg)
    h = input_hash(
        model_version=model_version,
        speed_rpm=speed_rpm,
        load_value=load_value,
        decision=locked,
        baseline_config_hash=cfg_hash,
    )
    return make_case_id(h, index), h, errs, locked
