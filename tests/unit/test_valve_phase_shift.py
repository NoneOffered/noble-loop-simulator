"""Fixed-duration valve phase shift helpers."""

from __future__ import annotations

import pytest

from noble_loop.valve import (
    apply_independent_ivc_evo,
    close_from_open_duration,
    open_duration_deg,
    open_from_close_duration,
    shift_events_fixed_duration,
    shift_valve_pair_fixed_duration,
    valve_timing_sweep_points,
    wrap_angle,
)


@pytest.mark.unit
def test_shift_preserves_open_durations() -> None:
    ivo0, ivc0, evo0, evc0 = 350.0, 570.0, 150.0, 370.0
    dur_in0 = open_duration_deg(ivo0, ivc0)
    dur_ex0 = open_duration_deg(evo0, evc0)

    ivo, ivc, evo, evc = shift_events_fixed_duration(
        intake_open_deg=ivo0,
        intake_close_deg=ivc0,
        exhaust_open_deg=evo0,
        exhaust_close_deg=evc0,
        new_ivc_deg=572.0,
        new_evo_deg=148.0,
    )
    assert ivc == pytest.approx(572.0)
    assert evo == pytest.approx(148.0)
    assert ivo == pytest.approx(352.0)
    assert evc == pytest.approx(368.0)
    assert open_duration_deg(ivo, ivc) == pytest.approx(dur_in0)
    assert open_duration_deg(evo, evc) == pytest.approx(dur_ex0)


@pytest.mark.unit
def test_close_from_open_and_wrap() -> None:
    assert close_from_open_duration(350.0, 220.0) == pytest.approx(570.0)
    # Wrap across 720
    assert close_from_open_duration(700.0, 40.0) == pytest.approx(20.0)
    assert open_from_close_duration(20.0, 40.0) == pytest.approx(700.0)
    assert wrap_angle(-10.0) == pytest.approx(710.0)


@pytest.mark.unit
def test_shift_from_open_preserves_duration() -> None:
    ivo, ivc, evo, evc = shift_events_fixed_duration(
        intake_open_deg=350.0,
        intake_close_deg=570.0,
        exhaust_open_deg=150.0,
        exhaust_close_deg=370.0,
        new_ivo_deg=340.0,
        new_evo_deg=160.0,
        intake_duration_deg=220.0,
        exhaust_duration_deg=220.0,
    )
    assert ivo == pytest.approx(340.0)
    assert ivc == pytest.approx(560.0)
    assert evo == pytest.approx(160.0)
    assert evc == pytest.approx(380.0)
    assert open_duration_deg(ivo, ivc) == pytest.approx(220.0)
    assert open_duration_deg(evo, evc) == pytest.approx(220.0)


@pytest.mark.unit
def test_shift_valve_pair_rejects_both_ends() -> None:
    with pytest.raises(ValueError, match="only one"):
        shift_valve_pair_fixed_duration(
            350.0, 570.0, new_open_deg=340.0, new_close_deg=560.0
        )


@pytest.mark.unit
def test_independent_ivc_evo_keeps_open_close_companions() -> None:
    ivo, ivc, evo, evc = apply_independent_ivc_evo(
        intake_open_deg=350.0,
        intake_close_deg=570.0,
        exhaust_open_deg=150.0,
        exhaust_close_deg=370.0,
        new_ivc_deg=580.0,
        new_evo_deg=140.0,
    )
    assert ivo == pytest.approx(350.0)
    assert ivc == pytest.approx(580.0)
    assert evo == pytest.approx(140.0)
    assert evc == pytest.approx(370.0)
    assert open_duration_deg(ivo, ivc) == pytest.approx(230.0)
    assert open_duration_deg(evo, evc) == pytest.approx(230.0)


@pytest.mark.unit
def test_valve_timing_sweep_points_ivo() -> None:
    rows = valve_timing_sweep_points(
        [340.0, 350.0, 360.0],
        axis="ivo",
        intake_open_deg=350.0,
        intake_close_deg=570.0,
        exhaust_open_deg=150.0,
        exhaust_close_deg=370.0,
        intake_duration_deg=220.0,
        exhaust_duration_deg=220.0,
    )
    assert len(rows) == 3
    assert rows[0]["IVO_deg"] == pytest.approx(340.0)
    assert rows[0]["IVC_deg"] == pytest.approx(560.0)
    assert rows[1]["IVO_deg"] == pytest.approx(350.0)
    assert rows[1]["IVC_deg"] == pytest.approx(570.0)
    # Exhaust unchanged when sweeping intake open
    assert rows[0]["EVO_deg"] == pytest.approx(150.0)
    assert rows[0]["EVC_deg"] == pytest.approx(370.0)
    for r in rows:
        assert r["intake_duration_deg"] == pytest.approx(220.0)
        assert r["exhaust_duration_deg"] == pytest.approx(220.0)


@pytest.mark.unit
def test_valve_timing_sweep_points_evc_wrap() -> None:
    rows = valve_timing_sweep_points(
        [20.0],
        axis="evc",
        intake_open_deg=350.0,
        intake_close_deg=570.0,
        exhaust_open_deg=700.0,
        exhaust_close_deg=40.0,
        exhaust_duration_deg=60.0,
    )
    assert rows[0]["EVC_deg"] == pytest.approx(20.0)
    assert rows[0]["EVO_deg"] == pytest.approx(680.0)
    assert rows[0]["exhaust_duration_deg"] == pytest.approx(60.0)
