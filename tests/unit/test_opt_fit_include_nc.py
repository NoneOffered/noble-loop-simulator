"""Surrogate fit usability + lean/maps study views."""

from __future__ import annotations

from noble_loop.optimisation.runner import sample_usable_for_fit
from noble_loop.optimisation.schema import FeasibilityClass, OptimisationStudy, SampleCase
from noble_loop.optimisation.service import study_client_dict


def _sample(*, status: FeasibilityClass, outputs: dict | None = None) -> SampleCase:
    return SampleCase(
        case_id="c1",
        input_hash="abc",
        speed_rpm=2000.0,
        load_value=8.0,
        decision={"spark_timing_deg_aTDC": -10.0},
        status=status,
        outputs=outputs if outputs is not None else {"eta_brake_thermal": 0.35, "P_peak_bar": 40.0},
    )


def test_sample_usable_excludes_nc_by_default() -> None:
    s = _sample(status=FeasibilityClass.NON_CONVERGENCE)
    assert not sample_usable_for_fit(s, include_nonconverged=False)
    assert sample_usable_for_fit(s, include_nonconverged=True)


def test_sample_usable_feasible_always() -> None:
    s = _sample(status=FeasibilityClass.FEASIBLE)
    assert sample_usable_for_fit(s, include_nonconverged=False)
    assert sample_usable_for_fit(s, include_nonconverged=True)


def test_sample_usable_requires_outputs() -> None:
    s = _sample(status=FeasibilityClass.NON_CONVERGENCE, outputs={})
    assert not sample_usable_for_fit(s, include_nonconverged=True)


def test_study_client_dict_lean_and_maps() -> None:
    study = OptimisationStudy(study_id="test-study", name="t")
    study.samples = [
        _sample(status=FeasibilityClass.FEASIBLE),
    ]
    study.samples[0].outputs = {
        "eta_brake_thermal": 0.3,
        "P_peak_bar": 50.0,
        "some_bulky_trace": 999.0,
    }
    lean = study_client_dict(study, view="lean")
    assert lean["_view"] == "lean"
    assert "eta_brake_thermal" in lean["samples"][0]["outputs"]
    assert "some_bulky_trace" not in lean["samples"][0]["outputs"]

    maps = study_client_dict(study, view="maps")
    assert maps["_view"] == "maps"
    assert maps["samples"] == []
