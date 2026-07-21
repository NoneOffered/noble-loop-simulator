"""Decision-variable catalogue and presets (from existing model parameters)."""

from __future__ import annotations

from typing import Any

from noble_loop.config import SimulatorConfig
from noble_loop.optimisation.schema import DecisionVariable, VariableType


def _spark_default(cfg: SimulatorConfig) -> float:
    cp = cfg.combustion_placeholder
    if cp.spark_timing_deg_aTDC is not None:
        return float(cp.spark_timing_deg_aTDC)
    return float(cp.start_of_combustion_deg)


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
            label="Intake valve opening",
            units="degCA",
            enabled=False,
            lower=300.0,
            upper=380.0,
            default=ivo,
            max_neighbour_delta=8.0,
            config_path="valves.intake.open_deg",
        ),
        DecisionVariable(
            key="ivc_deg",
            label="Intake valve closing",
            units="degCA",
            enabled=False,
            lower=520.0,
            upper=620.0,
            default=ivc,
            max_neighbour_delta=8.0,
            config_path="valves.intake.close_deg",
        ),
        DecisionVariable(
            key="evo_deg",
            label="Exhaust valve opening",
            units="degCA",
            enabled=False,
            lower=100.0,
            upper=200.0,
            default=evo,
            max_neighbour_delta=8.0,
            config_path="valves.exhaust.open_deg",
        ),
        DecisionVariable(
            key="evc_deg",
            label="Exhaust valve closing",
            units="degCA",
            enabled=False,
            lower=350.0,
            upper=430.0,
            default=evc,
            max_neighbour_delta=8.0,
            config_path="valves.exhaust.close_deg",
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
    "spark_intake_cam": ["spark_timing_deg_aTDC", "ivo_deg", "ivc_deg"],
    "spark_valve_strategy": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "ivc_deg",
        "evo_deg",
        "evc_deg",
    ],
    "spark_valves_mixture": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "ivc_deg",
        "evo_deg",
        "evc_deg",
        "system_pressure_bar",
    ],
    "full_virtual_calibration": [
        "spark_timing_deg_aTDC",
        "ivo_deg",
        "ivc_deg",
        "evo_deg",
        "evc_deg",
        "system_pressure_bar",
    ],
}

PRESET_LABELS = {
    "spark_only": "Spark only",
    "spark_intake_cam": "Spark and intake cam",
    "spark_valve_strategy": "Spark and complete valve strategy",
    "spark_valves_mixture": "Spark, valves and mixture (pressure)",
    "full_virtual_calibration": "Full virtual calibration (Phase 1)",
}


def apply_preset(variables: list[DecisionVariable], preset: str) -> list[DecisionVariable]:
    keys = set(PRESETS.get(preset, []))
    out: list[DecisionVariable] = []
    for v in variables:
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
        "variables": [v.model_dump(mode="json") for v in vars_],
        "presets": [
            {"id": k, "label": PRESET_LABELS[k], "keys": PRESETS[k]} for k in PRESETS
        ],
        "phase1_supported": sorted(phase1_supported_keys()),
        "map_axes": ["speed_rpm", "mdot_o2_g_s"],
        "fixed_note": (
            "Speed and load are map axes, not decision variables. "
            "Mixture composition ratios are catalogued but not Phase-1 controls."
        ),
    }
