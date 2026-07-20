"""Fixed-duration valve phase shift helper."""

from __future__ import annotations

import pytest

from noble_loop.valve import open_duration_deg, shift_events_fixed_duration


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
