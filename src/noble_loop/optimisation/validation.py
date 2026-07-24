"""Physical validation of decision vectors (bounds, valve order, mixture)."""

from __future__ import annotations

from noble_loop.optimisation.schema import DecisionVariable
from noble_loop.optimisation.variables import (
    VALVE_PHASE_PAIRS,
    apply_fixed_valve_durations,
    phase1_supported_keys,
    valve_pair_duration_deg,
)


def validate_bounds(
    decision: dict[str, float],
    variables: list[DecisionVariable],
) -> list[str]:
    errs: list[str] = []
    by_key = {v.key: v for v in variables if v.enabled}
    for key, val in decision.items():
        v = by_key.get(key)
        if v is None:
            continue
        if key not in phase1_supported_keys():
            errs.append(f"{key} is not a Phase-1 control variable")
            continue
        if v.lower is not None and val < v.lower - 1e-9:
            errs.append(f"{key}={val} below lower bound {v.lower}")
        if v.upper is not None and val > v.upper + 1e-9:
            errs.append(f"{key}={val} above upper bound {v.upper}")
    return errs


def validate_valve_events(
    decision: dict[str, float],
    baseline: dict[str, float] | None = None,
    *,
    variables: list[DecisionVariable] | None = None,
) -> list[str]:
    """Enforce valve-event ordering and fixed open durations when both ends are set."""
    base = dict(baseline or {})
    base.update(decision)
    errs: list[str] = []

    def g(k: str) -> float | None:
        if k not in base:
            return None
        return float(base[k])

    ivo, ivc = g("ivo_deg"), g("ivc_deg")
    evo, evc = g("evo_deg"), g("evc_deg")
    if ivo is not None and ivc is not None:
        duration = ivc - ivo
        if duration < 60.0 or duration > 320.0:
            errs.append(f"intake open duration {duration:.1f}° outside [60, 320]")
    if evo is not None and evc is not None:
        duration = evc - evo
        if duration < 60.0 or duration > 320.0:
            errs.append(f"exhaust open duration {duration:.1f}° outside [60, 320]")

    if variables is not None:
        for open_k, close_k in VALVE_PHASE_PAIRS:
            o, c = g(open_k), g(close_k)
            if o is None or c is None:
                continue
            want = valve_pair_duration_deg(variables, open_k, close_k)
            if want is None:
                continue
            got = float(c) - float(o)
            if abs(got - float(want)) > 1e-3:
                errs.append(
                    f"{close_k} must stay {want:.3f}° after {open_k} "
                    f"(got {got:.3f}°; fixed cam duration)"
                )
    return errs


def validate_mixture_composition(mass_fractions: dict[str, float]) -> list[str]:
    """Reject negative or non-normalised compositions."""
    errs: list[str] = []
    if not mass_fractions:
        return ["empty composition"]
    total = 0.0
    for sp, y in mass_fractions.items():
        if y < -1e-12:
            errs.append(f"negative mass fraction for {sp}: {y}")
        total += float(y)
    if abs(total - 1.0) > 1e-3:
        errs.append(f"composition sum {total:.6f} != 1")
    return errs


def validate_decision(
    decision: dict[str, float],
    variables: list[DecisionVariable],
    *,
    baseline: dict[str, float] | None = None,
) -> list[str]:
    locked = apply_fixed_valve_durations(decision, variables)
    return validate_bounds(locked, variables) + validate_valve_events(
        locked, baseline, variables=variables
    )
