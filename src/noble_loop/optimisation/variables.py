"""Decision-variable catalogue and presets (from existing model parameters)."""

from __future__ import annotations

from typing import Any

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.schema import DecisionVariable

# Cam phasing: open event is free; close tracks open at a fixed duration taken
# from the study/catalogue defaults (baseline valve timings).
VALVE_PHASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("ivo_deg", "ivc_deg"),
    ("evo_deg", "evc_deg"),
)


def _spark_default(cfg: SimulatorConfig) -> float:
    cp = cfg.combustion_placeholder
    if cp.spark_timing_deg_aTDC is not None:
        return float(cp.spark_timing_deg_aTDC)
    return float(cp.start_of_combustion_deg)


def valve_pair_duration_deg(
    variables: list[DecisionVariable],
    open_key: str,
    close_key: str,
) -> float | None:
    """Baseline open→close span [degCA] from catalogue defaults (not wrapped)."""
    by = {v.key: v for v in variables}
    o, c = by.get(open_key), by.get(close_key)
    if o is None or c is None or o.default is None or c.default is None:
        return None
    return float(c.default) - float(o.default)


def dependent_valve_keys(variables: list[DecisionVariable]) -> set[str]:
    """Close events are never independently sampled / optimised."""
    present = {v.key for v in variables}
    return {close_k for _open_k, close_k in VALVE_PHASE_PAIRS if close_k in present}


def normalize_valve_variables(
    variables: list[DecisionVariable],
) -> list[DecisionVariable]:
    """Force IVC/EVC hidden + disabled; they only define fixed open durations."""
    close_keys = {close_k for _o, close_k in VALVE_PHASE_PAIRS}
    out: list[DecisionVariable] = []
    for v in variables:
        if v.key in close_keys:
            out.append(v.model_copy(update={"enabled": False, "ui_hidden": True}))
        else:
            out.append(v)
    return out


def free_decision_variables(variables: list[DecisionVariable]) -> list[DecisionVariable]:
    """Enabled variables that are independently sampled / optimised."""
    dep = dependent_valve_keys(variables)
    return [v for v in enabled_variables(variables) if v.key not in dep]


def effective_free_bounds(
    var: DecisionVariable,
    variables: list[DecisionVariable],
) -> tuple[float, float]:
    """Sampling/search bounds for a free variable.

    For cam open events, shrink the range so ``open + baseline_duration`` stays
    inside the close-event bounds.
    """
    lo = float(var.lower if var.lower is not None else 0.0)
    hi = float(var.upper if var.upper is not None else 1.0)
    by = {v.key: v for v in variables}
    for open_k, close_k in VALVE_PHASE_PAIRS:
        if var.key != open_k:
            continue
        dur = valve_pair_duration_deg(variables, open_k, close_k)
        close = by.get(close_k)
        if dur is None or close is None:
            continue
        if close.lower is not None:
            lo = max(lo, float(close.lower) - float(dur))
        if close.upper is not None:
            hi = min(hi, float(close.upper) - float(dur))
    if hi < lo:
        mid = 0.5 * (lo + hi)
        lo = hi = mid
    return lo, hi


def apply_fixed_valve_durations(
    decision: dict[str, float],
    variables: list[DecisionVariable],
) -> dict[str, float]:
    """Set IVC/EVC from IVO/EVO + baseline duration whenever the open event is present.

    Close events are overwritten so independently drawn closes cannot break the
    fixed cam duration.
    """
    out = {str(k): float(v) for k, v in decision.items()}
    for open_k, close_k in VALVE_PHASE_PAIRS:
        if open_k not in out:
            continue
        dur = valve_pair_duration_deg(variables, open_k, close_k)
        if dur is None:
            continue
        out[close_k] = float(out[open_k]) + float(dur)
    return out


def default_variables(cfg: SimulatorConfig | None = None) -> list[DecisionVariable]:
    """Catalogue of Phase-1 optimisable variables with model defaults."""
    spark = -10.0
    ivo, ivc, evo, evc = 340.0, 580.0, 140.0, 390.0
    p_bar = 1.0
    if cfg is not None:
        spark = _spark_default(cfg)
        ivo = float(cfg.valves.intake.open_deg)
        ivc = float(cfg.valves.intake.close_deg)
        evo = float(cfg.valves.exhaust.open_deg)
        evc = float(cfg.valves.exhaust.close_deg)
        p_bar = float(cfg.thermo.intake_pressure_Pa) / 1.0e5

    intake_dur = ivc - ivo
    exhaust_dur = evc - evo

    return [
        DecisionVariable(
            key="spark_timing_deg_aTDC",
            label="Spark timing",
            units="deg aTDC",
            enabled=True,
            lower=-40.0,
            upper=20.0,
            default=spark,
            max_neighbour_delta=5.0,
            config_path="combustion_placeholder.spark_timing_deg_aTDC",
        ),
        DecisionVariable(
            key="ivo_deg",
            label="Intake cam phase (IVO)",
            units="degCA",
            enabled=False,
            lower=300.0,
            upper=380.0,
            default=ivo,
            max_neighbour_delta=8.0,
            config_path="valves.intake.open_deg",
            notes=f"IVC = IVO + {intake_dur:.1f}° (fixed baseline intake duration).",
        ),
        DecisionVariable(
            key="ivc_deg",
            label="Intake valve closing (derived)",
            units="degCA",
            enabled=False,
            ui_hidden=True,
            lower=520.0,
            upper=620.0,
            default=ivc,
            max_neighbour_delta=8.0,
            config_path="valves.intake.close_deg",
            notes=f"Derived only: IVC = IVO + {intake_dur:.1f}°.",
        ),
        DecisionVariable(
            key="evo_deg",
            label="Exhaust cam phase (EVO)",
            units="degCA",
            enabled=False,
            lower=100.0,
            upper=200.0,
            default=evo,
            max_neighbour_delta=8.0,
            config_path="valves.exhaust.open_deg",
            notes=f"EVC = EVO + {exhaust_dur:.1f}° (fixed baseline exhaust duration).",
        ),
        DecisionVariable(
            key="evc_deg",
            label="Exhaust valve closing (derived)",
            units="degCA",
            enabled=False,
            ui_hidden=True,
            lower=350.0,
            upper=430.0,
            default=evc,
            max_neighbour_delta=8.0,
            config_path="valves.exhaust.close_deg",
            notes=f"Derived only: EVC = EVO + {exhaust_dur:.1f}°.",
        ),
        DecisionVariable(
            key="system_pressure_bar",
            label="Loop fill / intake pressure",
            units="bar",
            enabled=False,
            lower=0.2,
            upper=3.0,
            default=p_bar,
            max_neighbour_delta=0.2,
            config_path="thermo.intake_pressure_Pa",
            notes="Maps to system fill pressure via apply_operating_point.",
        ),
        # Phase-2 / not yet independent controls — kept disabled in catalogue
        DecisionVariable(
            key="equivalence_ratio",
            label="Hydrogen equivalence ratio",
            units="–",
            enabled=False,
            lower=0.5,
            upper=1.5,
            default=1.0,
            config_path="combustion_placeholder.equivalence_ratio",
            notes="Not independently controllable in Phase 1 (stoich H₂–O₂).",
        ),
        DecisionVariable(
            key="argon_oxygen_ratio",
            label="Argon-to-oxygen mass ratio",
            units="kg/kg",
            enabled=False,
            lower=1.0,
            upper=20.0,
            default=4.0,
            notes="Requires mixture override extension (Phase 2).",
        ),
        DecisionVariable(
            key="water_oxygen_ratio",
            label="Water-to-oxygen mass ratio",
            units="kg/kg",
            enabled=False,
            lower=0.0,
            upper=2.0,
            default=0.0,
            notes="Requires mixture override extension (Phase 2).",
        ),
    ]


PRESETS: dict[str, list[str]] = {
    "spark_only": ["spark_timing_deg_aTDC"],
    "spark_intake_cam": ["spark_timing_deg_aTDC", "ivo_deg"],
    "spark_valve_strategy": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "evo_deg",
    ],
    "spark_valves_mixture": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "evo_deg",
        "system_pressure_bar",
    ],
    "full_virtual_calibration": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "evo_deg",
        "system_pressure_bar",
    ],
}

PRESET_LABELS = {
    "spark_only": "Spark only",
    "spark_intake_cam": "Spark and intake cam phase (fixed duration)",
    "spark_valve_strategy": "Spark and intake/exhaust cam phase (fixed durations)",
    "spark_valves_mixture": "Spark, cam phases and mixture (pressure)",
    "full_virtual_calibration": "Full virtual calibration (Phase 1)",
}


def apply_preset(variables: list[DecisionVariable], preset: str) -> list[DecisionVariable]:
    keys = set(PRESETS.get(preset, []))
    close_keys = {c for _o, c in VALVE_PHASE_PAIRS}
    out: list[DecisionVariable] = []
    for v in variables:
        if v.key in close_keys:
            out.append(v.model_copy(update={"enabled": False, "ui_hidden": True}))
        else:
            out.append(v.model_copy(update={"enabled": v.key in keys}))
    return out


def enabled_variables(variables: list[DecisionVariable]) -> list[DecisionVariable]:
    return [v for v in variables if v.enabled]


def phase1_supported_keys() -> set[str]:
    return {
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "ivc_deg",
        "evo_deg",
        "evc_deg",
        "system_pressure_bar",
    }


def catalogue_payload(cfg: SimulatorConfig | None = None) -> dict[str, Any]:
    vars_ = default_variables(cfg)
    return {
        "variables": [v.model_dump(mode="json") for v in vars_ if not v.ui_hidden],
        "presets": [
            {"id": k, "label": PRESET_LABELS[k], "keys": PRESETS[k]} for k in PRESETS
        ],
        "phase1_supported": sorted(phase1_supported_keys()),
        "valve_phase_pairs": [
            {
                "open": a,
                "close": b,
                "duration_deg": valve_pair_duration_deg(vars_, a, b),
            }
            for a, b in VALVE_PHASE_PAIRS
        ],
        "map_axes": ["speed_rpm", "m_o2_g_cycle"],
        "fixed_note": (
            "Speed and load are map axes, not decision variables. "
            "Only valve openings (IVO/EVO) are optimised; closing angles use a fixed "
            "baseline open duration from the engine config. "
            "Mixture composition ratios are catalogued but not Phase-1 controls."
        ),
    }
