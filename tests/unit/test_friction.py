"""Unit tests for empirical FMEP friction models."""

from __future__ import annotations

import pytest

from noble_loop.config import FrictionConfig
from noble_loop.friction import fmep_bar, friction_estimate, mean_piston_speed_m_s


@pytest.mark.unit
def test_mean_piston_speed_hand_calculation() -> None:
    # L=0.086 m, N=2000 rpm → U_p = 2*0.086*2000/60 = 5.733... m/s
    up = mean_piston_speed_m_s(0.086, 2000.0)
    assert up == pytest.approx(2.0 * 0.086 * 2000.0 / 60.0, rel=1e-12)


@pytest.mark.unit
def test_chen_flynn_hand_calculation() -> None:
    """FMEP_bar = c0 + c1·U_p + c2·U_p² (Chen–Flynn quadratic)."""
    cfg = FrictionConfig(
        model="chen_flynn",
        c0_bar=0.97,
        c1_bar_per_m_s=0.015,
        c2_bar_per_m_s2=0.00025,
    )
    stroke = 0.086
    rpm = 2000.0
    up = mean_piston_speed_m_s(stroke, rpm)
    expected = 0.97 + 0.015 * up + 0.00025 * up * up
    assert fmep_bar(cfg, stroke_m=stroke, speed_rpm=rpm) == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
def test_chen_flynn_is_default_model() -> None:
    cfg = FrictionConfig()
    assert cfg.model == "chen_flynn"


@pytest.mark.unit
def test_heywood_power_law_hand_calculation() -> None:
    cfg = FrictionConfig(
        model="heywood_power_law",
        a_bar=0.40,
        b_bar=1.10,
        up_ref_m_s=11.0,
        exponent=0.85,
    )
    stroke = 0.086
    rpm = 2000.0
    up = mean_piston_speed_m_s(stroke, rpm)
    expected = 0.40 + 1.10 * (up / 11.0) ** 0.85
    assert fmep_bar(cfg, stroke_m=stroke, speed_rpm=rpm) == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
def test_linear_up_model() -> None:
    cfg = FrictionConfig(model="linear_up", c0_bar=0.50, c1_bar_per_m_s=0.085, c2_bar_per_m_s2=0.0)
    up = mean_piston_speed_m_s(0.086, 2000.0)
    assert fmep_bar(cfg, stroke_m=0.086, speed_rpm=2000.0) == pytest.approx(
        0.50 + 0.085 * up, rel=1e-12
    )


@pytest.mark.unit
def test_fixed_fraction_uses_positive_imep_only() -> None:
    cfg = FrictionConfig(model="fixed_fraction", imep_fraction=0.12)
    assert fmep_bar(cfg, stroke_m=0.086, speed_rpm=2000.0, imep_bar=10.0) == pytest.approx(
        1.2, rel=1e-12
    )
    assert fmep_bar(cfg, stroke_m=0.086, speed_rpm=2000.0, imep_bar=-2.0) == pytest.approx(
        0.0, abs=1e-12
    )


@pytest.mark.unit
def test_load_sensitive_fmep_adds_above_reference() -> None:
    cfg = FrictionConfig(
        model="chen_flynn",
        c0_bar=0.0,
        c1_bar_per_m_s=0.0,
        c2_bar_per_m_s2=0.0,
        k_imep=0.05,
        imep_ref_bar=5.0,
    )
    base = fmep_bar(cfg, stroke_m=0.086, speed_rpm=2000.0, imep_bar=3.0)
    high = fmep_bar(cfg, stroke_m=0.086, speed_rpm=2000.0, imep_bar=9.0)
    assert base == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(0.05 * (9.0 - 5.0), rel=1e-12)


@pytest.mark.unit
def test_friction_power_scales_with_cycle_rate() -> None:
    cfg = FrictionConfig()
    v_d = 0.0005
    est = friction_estimate(
        cfg,
        stroke_m=0.086,
        speed_rpm=2000.0,
        displacement_m3_per_cyl=v_d,
        cycle_rate_Hz=2000.0 / 120.0,
        imep_bar=10.0,
    )
    assert est.friction_work_J_per_cyl == pytest.approx(est.fmep_Pa * v_d, rel=1e-12)
    assert est.friction_power_W == pytest.approx(
        est.friction_work_J_per_cyl * (2000.0 / 120.0), rel=1e-12
    )
