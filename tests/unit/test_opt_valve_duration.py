"""Fixed IVO–IVC / EVO–EVC cam durations."""

from __future__ import annotations

from noble_loop.optimisation.sampling import sample_decision_space
from noble_loop.optimisation.schema import SamplingMethod
from noble_loop.optimisation.validation import validate_decision, validate_valve_events
from noble_loop.optimisation.variables import (
    apply_fixed_valve_durations,
    apply_preset,
    default_variables,
    dependent_valve_keys,
    free_decision_variables,
    valve_pair_duration_deg,
)


def test_valve_pair_duration_from_defaults() -> None:
    vars_ = default_variables()
    d_in = valve_pair_duration_deg(vars_, "ivo_deg", "ivc_deg")
    d_ex = valve_pair_duration_deg(vars_, "evo_deg", "evc_deg")
    assert d_in is not None and d_in > 100
    assert d_ex is not None and d_ex > 100


def test_dependent_keys_always_closes() -> None:
    vars_ = apply_preset(default_variables(), "spark_valve_strategy")
    assert dependent_valve_keys(vars_) == {"ivc_deg", "evc_deg"}
    free = {v.key for v in free_decision_variables(vars_)}
    assert free == {"spark_timing_deg_aTDC", "ivo_deg", "evo_deg"}
    assert all(not v.enabled and v.ui_hidden for v in vars_ if v.key in {"ivc_deg", "evc_deg"})


def test_catalogue_hides_close_events() -> None:
    from noble_loop.optimisation.variables import catalogue_payload

    cat = catalogue_payload()
    keys = {v["key"] for v in cat["variables"]}
    assert "ivo_deg" in keys and "evo_deg" in keys
    assert "ivc_deg" not in keys and "evc_deg" not in keys
    assert cat["valve_phase_pairs"]

def test_apply_fixed_valve_durations_locks_close() -> None:
    vars_ = apply_preset(default_variables(), "spark_intake_cam")
    dur = valve_pair_duration_deg(vars_, "ivo_deg", "ivc_deg")
    assert dur is not None
    out = apply_fixed_valve_durations({"ivo_deg": 350.0, "ivc_deg": 999.0}, vars_)
    assert out["ivo_deg"] == 350.0
    assert abs(out["ivc_deg"] - (350.0 + dur)) < 1e-9


def test_sample_decision_space_keeps_fixed_duration() -> None:
    vars_ = apply_preset(default_variables(), "spark_valve_strategy")
    dur_i = valve_pair_duration_deg(vars_, "ivo_deg", "ivc_deg")
    dur_e = valve_pair_duration_deg(vars_, "evo_deg", "evc_deg")
    assert dur_i is not None and dur_e is not None
    rows = sample_decision_space(
        vars_, n_samples=24, method=SamplingMethod.LATIN_HYPERCUBE, seed=3
    )
    assert rows
    for d in rows:
        assert "ivo_deg" in d and "ivc_deg" in d
        assert abs(d["ivc_deg"] - (d["ivo_deg"] + dur_i)) < 1e-6
        assert abs(d["evc_deg"] - (d["evo_deg"] + dur_e)) < 1e-6
        assert not validate_decision(d, vars_)


def test_validate_rejects_broken_duration() -> None:
    vars_ = apply_preset(default_variables(), "spark_intake_cam")
    # validate_decision re-locks; call validate_valve_events directly
    errs = validate_valve_events(
        {"ivo_deg": 340.0, "ivc_deg": 400.0},
        variables=vars_,
    )
    assert any("fixed cam duration" in e for e in errs)
