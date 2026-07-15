"""OHC cycloidal cam lift tests.

Physical properties verified: seating outside the event window, lash, continuous
flank junctions, and peak lift near the nose — against independent formulae.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.valve import Valve, cycloidal_rise, ohc_cycloidal_cam_lift


@pytest.mark.unit
def test_cycloidal_rise_endpoints_hand() -> None:
    """s(0)=0, s(β)=h; at β/2: s=h/2 because sin(π)=0 in the cycloidal formula."""
    h, beta = 0.01, 40.0
    assert cycloidal_rise(0.0, beta, h) == 0.0
    assert cycloidal_rise(beta, beta, h) == pytest.approx(h, abs=1e-15)
    assert cycloidal_rise(0.5 * beta, beta, h) == pytest.approx(0.5 * h, abs=1e-14)


@pytest.mark.unit
def test_ohc_lift_zero_outside_and_peak_in_dwell() -> None:
    """Cam lift is zero outside the event and reaches max_lift in the dwell."""
    v = Valve(
        name="in",
        open_deg=0.0,
        close_deg=100.0,
        max_lift_m=0.008,
        diameter_m=0.03,
        lift_model="ohc_cycloidal",
        lash_m=0.0,
        open_ramp_fraction=0.4,
        dwell_fraction=0.2,
    )
    assert v.lift(-1.0) == 0.0
    assert v.lift(100.0) == 0.0
    assert v.cam_lift(50.0) == pytest.approx(0.008, rel=1e-12)
    assert v.lift(50.0) == pytest.approx(0.008, rel=1e-12)


@pytest.mark.unit
def test_lash_reduces_peak() -> None:
    """Valve lift = max(0, cam − lash)."""
    v = Valve(
        name="in",
        open_deg=0.0,
        close_deg=100.0,
        max_lift_m=0.008,
        diameter_m=0.03,
        lift_model="ohc_cycloidal",
        lash_m=0.001,
        open_ramp_fraction=0.4,
        dwell_fraction=0.2,
    )
    assert v.lift(50.0) == pytest.approx(0.007, abs=1e-12)


@pytest.mark.unit
def test_cycloidal_flank_matches_independent_expression() -> None:
    """Opening flank equals the hand cycloidal formula."""
    duration = 100.0
    open_f, dwell_f = 0.4, 0.2
    open_beta = open_f * duration
    elapsed = 0.25 * open_beta
    h = 0.009
    got = ohc_cycloidal_cam_lift(
        elapsed, duration, h, open_ramp_fraction=open_f, dwell_fraction=dwell_f
    )
    x = elapsed / open_beta
    expected = h * (x - math.sin(2.0 * math.pi * x) / (2.0 * math.pi))
    assert got == pytest.approx(expected, abs=1e-14)


@pytest.mark.unit
def test_ohc_profile_continuous_at_flank_junctions() -> None:
    """Lift continuous across open→dwell and dwell→close (C0)."""
    duration = 200.0
    open_f, dwell_f = 0.42, 0.16
    open_beta = open_f * duration
    dwell_end = open_beta + dwell_f * duration
    h = 0.01
    eps = 1e-6
    for node in (open_beta, dwell_end):
        a = ohc_cycloidal_cam_lift(
            node - eps, duration, h, open_ramp_fraction=open_f, dwell_fraction=dwell_f
        )
        b = ohc_cycloidal_cam_lift(
            node + eps, duration, h, open_ramp_fraction=open_f, dwell_fraction=dwell_f
        )
        assert a == pytest.approx(b, abs=1e-8)


@pytest.mark.unit
def test_default_config_uses_ohc() -> None:
    cfg = load_config(Path(__file__).resolve().parents[2] / "config" / "conventional_engine.yaml")
    assert cfg.valves.intake.lift_model == "ohc_cycloidal"
    iv = Valve.from_config("intake", cfg.valves.intake)
    mid = 0.5 * (cfg.valves.intake.open_deg + cfg.valves.intake.close_deg)
    assert iv.lift(mid) > 0.0
    assert iv.lift(mid) <= cfg.valves.intake.max_lift_m
