"""Unit tests for UI sweep_runner intake-flow load scaling."""

from __future__ import annotations

import os
from math import pi
from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from ui.sweep_runner import (
    STANDARD_O2_MDOT_G_S,
    STANDARD_O2_MASS_PCT,
    STOICH_O2_PER_H2_MASS,
    _R_UNIV,
    _MW,
    apply_operating_point,
    argon_reference_mdot,
    build_injection_location_cases,
    composition_from_o2_mass_pct,
    effective_sweep_workers,
    linspace_or_list,
    mdots_from_load,
    mdots_from_o2_ar_ratio,
    mdots_from_o2_mass_pct,
    mdots_from_o2_mdot_g_s,
    o2_ar_ratio_to_o2_mass_pct,
    o2_mass_fraction_in_intake_flow,
    o2_mass_pct_to_o2_ar_ratio,
    parse_float_list,
    reference_o2_mdot_at_standard,
    total_displacement_m3,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.mark.unit
def test_intake_flow_o2_mass_fraction_at_target(cfg) -> None:
    for pct in (5.0, 10.0, 20.0, 35.0):
        mh, mo, mloop = mdots_from_o2_mass_pct(cfg, pct, speed_rpm=2000.0)
        achieved = o2_mass_fraction_in_intake_flow(mh, mo, mloop)
        assert achieved == pytest.approx(pct, rel=1e-12)


@pytest.mark.unit
def test_topup_credits_recycle_o2() -> None:
    """Injected O₂ drops when recycle already carries oxidizer."""
    from ui.sweep_runner import mdots_topup_o2_target

    m_r = 0.05
    y = 0.20
    mh0, mo0 = mdots_topup_o2_target(m_r, 0.0, y)
    mh1, mo1 = mdots_topup_o2_target(m_r, 0.15, y)
    assert mo1 < mo0
    assert mh1 > 0.0
    # Combined stream still hits target O₂ and stoich H₂
    M1 = m_r + mo1 + mh1
    assert (m_r * 0.15 + mo1) / M1 == pytest.approx(y, rel=1e-9)
    assert mh1 / M1 == pytest.approx(y / 8.0, rel=1e-9)


@pytest.mark.unit
def test_topup_credits_recycle_h2_for_stoich() -> None:
    """Injected H₂ drops when recycle already carries fuel (φ→1)."""
    from ui.sweep_runner import mdots_topup_o2_target

    m_r = 0.05
    y = 0.20
    # Recycle already has some H₂ left over from incomplete burn
    mh0, mo0 = mdots_topup_o2_target(m_r, 0.10, y, y_h2_recycle=0.0)
    mh1, mo1 = mdots_topup_o2_target(m_r, 0.10, y, y_h2_recycle=0.02)
    assert mh1 < mh0
    M1 = m_r + mo1 + mh1
    o2_tot = m_r * 0.10 + mo1
    h2_tot = m_r * 0.02 + mh1
    assert o2_tot / M1 == pytest.approx(y, rel=1e-9)
    assert o2_tot / max(h2_tot, 1e-15) == pytest.approx(8.0, rel=1e-9)


@pytest.mark.unit
def test_mdots_from_load_is_o2_g_cycle(cfg) -> None:
    """0.78 g/cycle at 2000 rpm ≡ former full-load 13 g/s."""
    a = mdots_from_load(cfg, 0.78, speed_rpm=2000.0)
    mh, mo = mdots_from_o2_mdot_g_s(13.0)
    assert a[0] == pytest.approx(mh, rel=1e-12)
    assert a[1] == pytest.approx(mo, rel=1e-12)
    assert mo == pytest.approx(0.013, rel=1e-12)
    assert mh == pytest.approx(mo / STOICH_O2_PER_H2_MASS, rel=1e-12)


@pytest.mark.unit
def test_m_o2_g_cycle_mdot_scales_with_rpm(cfg) -> None:
    """Fixed g/cycle dose → ṁ ∝ rpm."""
    from ui.sweep_runner import mdots_from_o2_g_cycle

    mh1, mo1 = mdots_from_o2_g_cycle(0.78, 2000.0)
    mh2, mo2 = mdots_from_o2_g_cycle(0.78, 4000.0)
    assert mo2 == pytest.approx(2.0 * mo1, rel=1e-12)
    assert mh2 == pytest.approx(2.0 * mh1, rel=1e-12)


@pytest.mark.unit
def test_legacy_mdot_o2_g_s_is_absolute_rate(cfg) -> None:
    """Legacy absolute g/s does not scale with rpm."""
    out_slow = apply_operating_point(cfg, speed_rpm=1000.0, mdot_o2_g_s=10.0)
    out_fast = apply_operating_point(cfg, speed_rpm=4000.0, mdot_o2_g_s=10.0)
    mh, mo = mdots_from_o2_mdot_g_s(10.0)
    for out in (out_slow, out_fast):
        o2_inj = next(i for i in out.injections if "o2" in i.id.lower())
        h2_inj = next(i for i in out.injections if "h2" in i.id.lower())
        assert o2_inj.mdot_kg_s == pytest.approx(mo, rel=1e-12)
        assert h2_inj.mdot_kg_s == pytest.approx(mh, rel=1e-12)
        assert out.fixed_injection_mdot is True


@pytest.mark.unit
def test_apply_operating_point_sets_injector_mdots_from_g_s(cfg) -> None:
    out = apply_operating_point(cfg, speed_rpm=2000.0, mdot_o2_g_s=10.0)
    mh, mo = mdots_from_o2_mdot_g_s(10.0)
    o2_inj = next(i for i in out.injections if "o2" in i.id.lower())
    h2_inj = next(i for i in out.injections if "h2" in i.id.lower())
    assert o2_inj.mdot_kg_s == pytest.approx(mo, rel=1e-12)
    assert h2_inj.mdot_kg_s == pytest.approx(mh, rel=1e-12)
    assert out.fixed_injection_mdot is True


@pytest.mark.unit
def test_apply_operating_point_sets_injector_mdots(cfg) -> None:
    out = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=10.0)
    mh, mo, _ = mdots_from_o2_mass_pct(cfg, 10.0, speed_rpm=2000.0)
    o2_inj = next(i for i in out.injections if "o2" in i.id.lower())
    assert o2_inj.mdot_kg_s == pytest.approx(mo, rel=1e-12)
    assert out.fixed_injection_mdot is False


@pytest.mark.unit
def test_o2_pct_ar_ratio_round_trip() -> None:
    for pct in (5.0, 10.0, 20.0, 30.0):
        r = o2_mass_pct_to_o2_ar_ratio(pct)
        y = pct / 100.0
        assert r == pytest.approx(y / (1.0 - y), rel=1e-14)
        assert o2_ar_ratio_to_o2_mass_pct(r) == pytest.approx(pct, rel=1e-14)


@pytest.mark.unit
def test_standard_full_load_is_thirteen_g_s_o2() -> None:
    assert STANDARD_O2_MDOT_G_S == 13.0
    assert reference_o2_mdot_at_standard() == pytest.approx(0.013, rel=1e-12)
    assert STANDARD_O2_MASS_PCT == 20.0  # legacy helper constant


@pytest.mark.unit
def test_composition_mass_fraction_matches_o2_pct() -> None:
    pct = 20.0
    x = composition_from_o2_mass_pct(pct)
    mw = {"AR": 39.948, "O2": 31.9988}
    m_ar = x["AR"] * mw["AR"]
    m_o2 = x["O2"] * mw["O2"]
    o2_mass_frac = m_o2 / (m_o2 + m_ar)
    assert 100.0 * o2_mass_frac == pytest.approx(pct, rel=1e-4)
    assert "H2" not in x


@pytest.mark.unit
def test_composition_with_stoich_h2() -> None:
    x = composition_from_o2_mass_pct(20.0, with_stoich_h2=True)
    mw = {"AR": 39.948, "O2": 31.9988, "H2": 2.01588}
    m_o2 = x["O2"] * mw["O2"]
    m_h2 = x["H2"] * mw["H2"]
    assert m_h2 / m_o2 == pytest.approx(1.0 / STOICH_O2_PER_H2_MASS, rel=1e-6)


@pytest.mark.unit
def test_mdots_scale_with_o2_pct_and_rpm(cfg) -> None:
    rpm_cfg = float(cfg.engine.speed_rpm)
    mloop = argon_reference_mdot(cfg, speed_rpm=rpm_cfg)
    y = STANDARD_O2_MASS_PCT / 100.0
    denom = 1.0 - y * (1.0 + 1.0 / STOICH_O2_PER_H2_MASS)
    mdot_o2_ref = y * mloop / denom

    mh, mo, _ = mdots_from_o2_mass_pct(cfg, 20.0, speed_rpm=rpm_cfg)
    assert mo == pytest.approx(mdot_o2_ref, rel=1e-12)
    assert mh == pytest.approx(mo / STOICH_O2_PER_H2_MASS, rel=1e-12)

    mh_half, mo_half, _ = mdots_from_o2_mass_pct(cfg, 10.0, speed_rpm=rpm_cfg)
    y_half = 0.10
    mdot_o2_half = y_half * mloop / (1.0 - y_half * (1.0 + 1.0 / STOICH_O2_PER_H2_MASS))
    assert mo_half == pytest.approx(mdot_o2_half, rel=1e-12)

    mh_fast, mo_fast, _ = mdots_from_o2_mass_pct(cfg, 20.0, speed_rpm=2.0 * rpm_cfg)
    assert mo_fast == pytest.approx(2.0 * mdot_o2_ref, rel=1e-12)


@pytest.mark.unit
def test_mdots_from_o2_ar_ratio_compat(cfg) -> None:
    r = 0.25
    pct = o2_ar_ratio_to_o2_mass_pct(r)
    mh1, mo1, ma1 = mdots_from_o2_ar_ratio(cfg, r)
    mh2, mo2, ma2 = mdots_from_o2_mass_pct(cfg, pct)
    assert mo1 == pytest.approx(mo2, rel=1e-14)
    assert mh1 == pytest.approx(mh2, rel=1e-14)
    assert ma1 == pytest.approx(ma2, rel=1e-14)


@pytest.mark.unit
def test_apply_operating_point_keeps_pure_ar_loop_fill(cfg) -> None:
    out = apply_operating_point(cfg, speed_rpm=2500.0, o2_mass_pct=15.0)
    assert out.engine.speed_rpm == 2500.0
    mh, mo, _ = mdots_from_o2_mass_pct(cfg, 15.0, speed_rpm=2500.0)
    h2_inj = next(i for i in out.injections if "h2" in i.id.lower())
    o2_inj = next(i for i in out.injections if "o2" in i.id.lower())
    assert h2_inj.mdot_kg_s == pytest.approx(mh, rel=1e-12)
    assert o2_inj.mdot_kg_s == pytest.approx(mo, rel=1e-12)
    assert out.thermo.intake_composition["AR"] == pytest.approx(1.0, rel=1e-12)
    assert out.thermo.intake_composition.get("O2", 0.0) == pytest.approx(0.0, abs=1e-12)
    assert out.thermo.exhaust_composition["AR"] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.unit
def test_total_displacement_hand_calculation(cfg) -> None:
    g = cfg.geometry
    v_one = 0.25 * pi * float(g.bore_m) ** 2 * float(g.stroke_m)
    expected = v_one * int(cfg.engine.n_cylinders)
    assert total_displacement_m3(cfg) == pytest.approx(expected, rel=1e-14)


@pytest.mark.unit
def test_argon_reference_mdot_ideal_gas(cfg) -> None:
    rpm = float(cfg.engine.speed_rpm)
    P = float(cfg.thermo.intake_pressure_Pa)
    T = float(cfg.thermo.intake_temperature_K)
    R_ar = _R_UNIV / _MW["AR"]
    rho = P / (R_ar * T)
    expected = rho * total_displacement_m3(cfg) * (rpm / 120.0)
    assert argon_reference_mdot(cfg) == pytest.approx(expected, rel=1e-12)
    assert argon_reference_mdot(cfg, speed_rpm=2.0 * rpm) == pytest.approx(
        2.0 * expected, rel=1e-12
    )


@pytest.mark.unit
def test_stoichiometry_o2_h2_mass_ratio(cfg) -> None:
    for pct in (0.0, 5.0, 20.0, 35.0):
        mh, mo, _ = mdots_from_o2_mass_pct(cfg, pct, speed_rpm=1800.0)
        if mo > 0.0:
            assert mo / mh == pytest.approx(STOICH_O2_PER_H2_MASS, rel=1e-12)
        else:
            assert mh == 0.0


@pytest.mark.unit
def test_o2_ratio_edge_cases() -> None:
    assert o2_mass_pct_to_o2_ar_ratio(0.0) == 0.0
    assert o2_ar_ratio_to_o2_mass_pct(0.0) == 0.0
    r_pure = o2_mass_pct_to_o2_ar_ratio(100.0)
    assert r_pure == pytest.approx(999.0, rel=1e-12)


@pytest.mark.unit
def test_composition_zero_o2_is_pure_argon() -> None:
    x = composition_from_o2_mass_pct(0.0)
    assert x["AR"] == pytest.approx(1.0)
    assert x.get("O2", 0.0) == pytest.approx(0.0)


@pytest.mark.unit
def test_apply_operating_point_does_not_mutate_input(cfg) -> None:
    orig_speed = cfg.engine.speed_rpm
    orig_o2 = next(i for i in cfg.injections if "o2" in i.id.lower()).mdot_kg_s
    orig_intake = dict(cfg.thermo.intake_composition)
    _ = apply_operating_point(cfg, speed_rpm=3000.0, o2_mass_pct=12.0)
    assert cfg.engine.speed_rpm == orig_speed
    assert next(i for i in cfg.injections if "o2" in i.id.lower()).mdot_kg_s == orig_o2
    assert cfg.thermo.intake_composition == orig_intake


@pytest.mark.unit
def test_apply_operating_point_legacy_o2_ar_ratio(cfg) -> None:
    out = apply_operating_point(cfg, speed_rpm=2000.0, o2_ar_mass_ratio=0.25)
    by_pct = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    o2_out = next(i for i in out.injections if "o2" in i.id.lower()).mdot_kg_s
    o2_ref = next(i for i in by_pct.injections if "o2" in i.id.lower()).mdot_kg_s
    assert o2_out == pytest.approx(o2_ref, rel=1e-12)


@pytest.mark.unit
def test_apply_operating_point_respects_sync_flag(cfg) -> None:
    orig = dict(cfg.thermo.intake_composition)
    out = apply_operating_point(
        cfg, speed_rpm=2000.0, o2_mass_pct=25.0, sync_initial_composition=False
    )
    assert out.thermo.intake_composition == orig


@pytest.mark.unit
def test_apply_operating_point_numerics_override(cfg) -> None:
    out = apply_operating_point(
        cfg, speed_rpm=2000.0, o2_mass_pct=20.0, max_cycles=3, ca_step_deg=4.0
    )
    assert out.numerics.max_cycles == 3
    assert out.numerics.ca_step_deg == pytest.approx(4.0)


@pytest.mark.unit
def test_apply_operating_point_intake_boundary(cfg) -> None:
    out = apply_operating_point(
        cfg,
        speed_rpm=2000.0,
        o2_mass_pct=20.0,
        system_pressure_Pa=210_000.0,
        intake_temperature_K=298.15,
    )
    assert out.thermo.intake_pressure_Pa == pytest.approx(210_000.0)
    assert out.thermo.exhaust_pressure_Pa == pytest.approx(210_000.0)
    assert out.thermo.intake_temperature_K == pytest.approx(298.15)
    assert cfg.thermo.intake_pressure_Pa != pytest.approx(210_000.0)


@pytest.mark.unit
def test_injector_mdot_scales_with_system_pressure(cfg) -> None:
    """O₂/H₂ rates must track loop density so target O₂% is preserved at fill P."""
    rpm = 2000.0
    pct = 20.0
    P1 = float(cfg.thermo.intake_pressure_Pa)
    P2 = 2.0 * P1
    out1 = apply_operating_point(cfg, speed_rpm=rpm, o2_mass_pct=pct, system_pressure_Pa=P1)
    out2 = apply_operating_point(cfg, speed_rpm=rpm, o2_mass_pct=pct, system_pressure_Pa=P2)

    def _inj_mdot(c, key: str) -> float:
        for inj in c.injections:
            if inj.composition.get(key, 0.0) >= 0.5:
                return float(inj.mdot_kg_s)
        raise AssertionError(f"missing {key} injector")

    mo1, mh1 = _inj_mdot(out1, "O2"), _inj_mdot(out1, "H2")
    mo2, mh2 = _inj_mdot(out2, "O2"), _inj_mdot(out2, "H2")
    assert mo2 == pytest.approx(2.0 * mo1, rel=1e-9)
    assert mh2 == pytest.approx(2.0 * mh1, rel=1e-9)

    # Engine reconstructs intake_o2_target from injectors + ρ(P)·V_d·N/120
    mh, mo, mloop = mdots_from_o2_mass_pct(out2, pct, speed_rpm=rpm)
    assert o2_mass_fraction_in_intake_flow(mh, mo, mloop) == pytest.approx(pct, rel=1e-9)
    assert mo == pytest.approx(mo2, rel=1e-9)
    assert mh == pytest.approx(mh2, rel=1e-9)


@pytest.mark.unit
def test_parse_float_list_variants() -> None:
    assert parse_float_list("1000, 1500, 2000") == [1000.0, 1500.0, 2000.0]
    assert parse_float_list("1000 1500 2000") == [1000.0, 1500.0, 2000.0]
    assert parse_float_list("1000;1500|2000") == [1000.0, 1500.0, 2000.0]


@pytest.mark.unit
def test_linspace_or_list_modes() -> None:
    assert linspace_or_list("list", list_text="1, 2, 3", n_min=0, n_max=1, n_points=2) == [
        1.0,
        2.0,
        3.0,
    ]
    vals = linspace_or_list("range", list_text="", n_min=0.0, n_max=10.0, n_points=5)
    assert vals == pytest.approx(list(np.linspace(0.0, 10.0, 5)), rel=1e-14)
    assert linspace_or_list("range", list_text="", n_min=5.0, n_max=5.0, n_points=1) == [
        5.0
    ]


@pytest.mark.unit
def test_linspace_or_list_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        linspace_or_list("list", list_text="", n_min=0, n_max=1, n_points=2)


@pytest.mark.unit
def test_intake_flow_scales_with_rpm(cfg) -> None:
    rpm_cfg = float(cfg.engine.speed_rpm)
    _, mo_target, _ = mdots_from_o2_mass_pct(cfg, 20.0, speed_rpm=1.5 * rpm_cfg)
    _, mo_ref, _ = mdots_from_o2_mass_pct(cfg, 20.0, speed_rpm=rpm_cfg)
    _, mo_half, _ = mdots_from_o2_mass_pct(cfg, 10.0, speed_rpm=rpm_cfg)
    assert mo_target == pytest.approx(1.5 * mo_ref, rel=1e-12)
    assert mo_half < mo_ref
    assert o2_mass_fraction_in_intake_flow(*mdots_from_o2_mass_pct(cfg, 10.0, speed_rpm=rpm_cfg)) == pytest.approx(
        10.0, rel=1e-12
    )


@pytest.mark.unit
def test_effective_sweep_workers() -> None:
    from noble_loop.api.executor import local_cpu_capacity

    avail = local_cpu_capacity(reserve=1)
    assert effective_sweep_workers(10, None) == min(10, avail)
    assert effective_sweep_workers(10, 4) == min(10, 4, avail)
    assert effective_sweep_workers(2, 100) == 2
    assert effective_sweep_workers(1, None) == 1
    assert effective_sweep_workers(0, None) == 1
    if avail >= 4:
        assert effective_sweep_workers(100, 40) == min(40, avail)


@pytest.mark.unit
def test_apply_ui_overrides_maps_tuning_knobs(cfg) -> None:
    from ui.sweep_runner import apply_ui_overrides

    cr0 = float(cfg.geometry.compression_ratio)
    out = apply_ui_overrides(
        cfg,
        {
            "geometry": {"compression_ratio": 11.0},
            "condenser": {
                "Tw_K": 280.0,
                "h_W_m2K": 150.0,
                "wall_area_m2": 0.5,
                "volume_m3": 0.02,
                "efficiency": 0.9,
                "time_constant_s": 0.2,
            },
            "heat_transfer": {"cylinder_Tw_K": 480.0, "cylinder_h_W_m2K": 250.0},
            "combustion_placeholder": {
                "start_of_combustion_deg": -8.0,
                "duration_deg": 35.0,
                "combustion_efficiency": 0.95,
                "wiebe_a": 6.0,
                "wiebe_m": 2.5,
            },
            "valves": {
                "intake": {"open_deg": 340.0, "close_deg": 580.0},
                "exhaust": {"open_deg": 140.0, "close_deg": 380.0},
            },
            "numerics": {"convergence_rel_tol": 1.0e-2},
            "injection_temperature_K": 310.0,
            "exhaust_temperature_K": 550.0,
        },
    )
    assert out.geometry.compression_ratio == pytest.approx(11.0)
    assert out.condenser.Tw_K == pytest.approx(280.0)
    assert out.condenser.h_W_m2K == pytest.approx(150.0)
    assert out.condenser.wall_area_m2 == pytest.approx(0.5)
    assert out.heat_transfer.cylinder_Tw_K == pytest.approx(480.0)
    assert out.combustion_placeholder.start_of_combustion_deg == pytest.approx(-8.0)
    assert out.combustion_placeholder.duration_deg == pytest.approx(35.0)
    assert out.valves.intake.open_deg == pytest.approx(340.0)
    assert out.valves.intake.close_deg == pytest.approx(580.0)
    assert out.valves.exhaust.open_deg == pytest.approx(140.0)
    assert out.numerics.convergence_rel_tol == pytest.approx(1.0e-2)
    assert out.thermo.exhaust_temperature_K == pytest.approx(550.0)
    assert all(inj.temperature_K == pytest.approx(310.0) for inj in out.injections)
    assert cfg.geometry.compression_ratio == pytest.approx(cr0)
    assert out is not cfg


@pytest.mark.unit
def test_build_injection_location_cases_matched_and_grid(cfg) -> None:
    from ui.sweep_runner import _cfg_for_injection_location_case

    matched = build_injection_location_cases(
        h2_targets=["intake_manifold", "intake_runner", "in_cylinder"],
        o2_targets=["intake_manifold", "intake_runner", "in_cylinder"],
        water_enabled_modes=[False],
        matched_h2_o2=True,
    )
    assert len(matched) == 3
    assert {c["h2_target"] for c in matched} == {
        "intake_manifold",
        "intake_runner",
        "in_cylinder",
    }
    assert all(c["h2_target"] == c["o2_target"] for c in matched)
    assert all(c["water_enabled"] is False for c in matched)

    grid = build_injection_location_cases(
        h2_targets=["intake_manifold", "in_cylinder"],
        o2_targets=["intake_runner"],
        water_enabled_modes=[False, True],
        matched_h2_o2=False,
    )
    assert len(grid) == 4  # 2×1×2

    case = next(c for c in grid if c["water_enabled"] and c["h2_target"] == "in_cylinder")
    out = _cfg_for_injection_location_case(cfg, case, water_pulse_mass_kg=5e-6)
    h2 = next(i for i in out.injections if float(i.composition.get("H2", 0)) >= 0.5)
    o2 = next(i for i in out.injections if float(i.composition.get("O2", 0)) >= 0.5)
    assert h2.target == "in_cylinder"
    assert o2.target == "intake_runner"
    assert out.water_injection.enabled is True
    assert out.water_injection.pulse_mass_kg == pytest.approx(5e-6)
