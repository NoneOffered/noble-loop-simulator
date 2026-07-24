"""Objectives and engineering constraints from engine KPI outputs."""

from __future__ import annotations

from typing import Any

from noble_loop.optimisation.schema import ConstraintDef, ObjectiveDef


OBJECTIVE_CATALOGUE: list[dict[str, Any]] = [
    {
        "key": "max_eta_brake",
        "label": "Maximise brake efficiency",
        "metric": "eta_brake_thermal",
        "sense": "maximise",
    },
    {
        "key": "max_eta_indicated",
        "label": "Maximise indicated efficiency",
        "metric": "eta_indicated_thermal",
        "sense": "maximise",
    },
    {
        "key": "min_bsfc",
        "label": "Minimise hydrogen BSFC",
        "metric": "BSFC_g_per_kWh",
        "sense": "minimise",
    },
    {
        "key": "min_fuel_mass",
        "label": "Minimise hydrogen consumption",
        "metric": "fuel_mass_kg_cycle",
        "sense": "minimise",
    },
    {
        "key": "max_brake_torque",
        "label": "Maximise brake torque",
        "metric": "brake_torque_Nm",
        "sense": "maximise",
    },
    {
        "key": "max_brake_power",
        "label": "Maximise brake power",
        "metric": "brake_power_est_kW",
        "sense": "maximise",
    },
    {
        "key": "min_pumping",
        "label": "Minimise pumping loss",
        "metric": "PMEP_loss_bar_mean",
        "sense": "minimise",
    },
    {
        "key": "min_dP_dtheta",
        "label": "Minimise peak pressure-rise rate",
        "metric": "dP_dtheta_max_bar_per_deg",
        "sense": "minimise",
    },
]


CONSTRAINT_CATALOGUE: list[dict[str, Any]] = [
    {
        "key": "max_p_peak",
        "label": "Maximum cylinder pressure",
        "metric": "P_peak_bar",
        "operator": "<=",
        "limit": 120.0,
        "units": "bar",
        "hard": True,
        "safety_margin": 5.0,
    },
    {
        "key": "max_dP_dtheta",
        "label": "Maximum pressure-rise rate",
        "metric": "dP_dtheta_max_bar_per_deg",
        "operator": "<=",
        "limit": 8.0,
        "units": "bar/deg",
        "hard": True,
        "safety_margin": 0.5,
    },
    {
        "key": "max_I_knock",
        "label": "Maximum Livengood–Wu integral",
        "metric": "I_max",
        "operator": "<=",
        "limit": 1.0,
        "units": "–",
        "hard": True,
        "safety_margin": 0.05,
    },
    {
        "key": "max_burn_duration",
        "label": "Maximum burn duration",
        "metric": "combustion_duration_deg",
        "operator": "<=",
        "limit": 60.0,
        "units": "degCA",
        "hard": False,
        "safety_margin": 0.0,
    },
    {
        "key": "min_converged",
        "label": "Solver convergence required",
        "metric": "converged",
        "operator": ">=",
        "limit": 1.0,
        "units": "–",
        "hard": True,
        "safety_margin": 0.0,
        "notes": "Uses 1.0/0.0 encoding. State convergence or weak KPI convergence both count.",
    },
    {
        "key": "max_system_pressure",
        "label": "Maximum manifold / loop pressure",
        "metric": "P_im_mean_bar",
        "operator": "<=",
        "limit": 3.0,
        "units": "bar",
        "hard": True,
        "safety_margin": 0.1,
    },
]


def default_objectives() -> list[ObjectiveDef]:
    primary = OBJECTIVE_CATALOGUE[0]
    return [
        ObjectiveDef(
            key=primary["key"],
            label=primary["label"],
            metric=primary["metric"],
            sense=primary["sense"],
            primary=True,
            enabled=True,
            weight=1.0,
        )
    ]


def default_constraints() -> list[ConstraintDef]:
    out: list[ConstraintDef] = []
    for c in CONSTRAINT_CATALOGUE:
        out.append(
            ConstraintDef(
                key=c["key"],
                label=c["label"],
                metric=c["metric"],
                operator=c["operator"],  # type: ignore[arg-type]
                limit=float(c["limit"]),
                units=str(c.get("units") or ""),
                hard=bool(c.get("hard", True)),
                safety_margin=float(c.get("safety_margin") or 0.0),
                enabled=c["key"] in {"max_p_peak", "max_dP_dtheta", "max_I_knock", "min_converged"},
                notes=str(c.get("notes") or ""),
            )
        )
    return out


def constraint_margin(operator: str, value: float, limit: float, safety_margin: float = 0.0) -> float:
    """Positive margin ⇒ satisfied (after safety margin on the limit)."""
    op = operator.strip()
    if op in ("<=", "<"):
        effective = limit - abs(safety_margin)
        return float(effective - value)
    if op in (">=", ">"):
        effective = limit + abs(safety_margin)
        return float(value - effective)
    # equality: margin is negative distance
    return float(-abs(value - limit) - abs(safety_margin))


def constraint_satisfied(operator: str, value: float, limit: float, safety_margin: float = 0.0) -> bool:
    return constraint_margin(operator, value, limit, safety_margin) >= -1e-12


def evaluate_constraints(
    outputs: dict[str, Any],
    constraints: list[ConstraintDef],
    *,
    speed_rpm: float | None = None,
    load_value: float | None = None,
) -> tuple[dict[str, float], dict[str, float], str | None, bool]:
    """Return (values, margins, limiting_key, all_hard_ok)."""
    values: dict[str, float] = {}
    margins: dict[str, float] = {}
    limiting: str | None = None
    worst = float("inf")
    hard_ok = True
    for c in constraints:
        if not c.enabled:
            continue
        if speed_rpm is not None:
            if c.speed_rpm_min is not None and speed_rpm < c.speed_rpm_min:
                continue
            if c.speed_rpm_max is not None and speed_rpm > c.speed_rpm_max:
                continue
        if load_value is not None:
            if c.load_min is not None and load_value < c.load_min:
                continue
            if c.load_max is not None and load_value > c.load_max:
                continue
        raw = outputs.get(c.metric)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if c.metric == "converged":
            # Accept full state convergence or weak KPI cycle-mean stability.
            ok = bool(raw) or val >= 0.5 or bool(outputs.get("kpi_converged"))
            val = 1.0 if ok else 0.0
        m = constraint_margin(c.operator, val, c.limit, c.safety_margin)
        values[c.key] = val
        margins[c.key] = m
        if m < worst:
            worst = m
            limiting = c.key
        if c.hard and m < -1e-12:
            hard_ok = False
    return values, margins, limiting, hard_ok


def objectives_catalogue_payload() -> dict[str, Any]:
    return {"objectives": OBJECTIVE_CATALOGUE, "constraints": CONSTRAINT_CATALOGUE}
