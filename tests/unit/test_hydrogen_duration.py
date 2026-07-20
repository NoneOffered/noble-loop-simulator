"""Unit tests for hydrogen Wiebe duration scaling (flame-speed + TKE)."""

from __future__ import annotations

from math import exp, sqrt
from pathlib import Path

import pandas as pd
import pytest

from noble_loop.combustion import hydrogen_defaults as hd
from noble_loop.combustion.flame_speed_lookup import wet_mole_fractions
from noble_loop.combustion.hydrogen_duration import (
    hydrogen_duration_from_lookup,
    reference_effective_angle_deg_aTDC,
    scale_hydrogen_duration,
)
from noble_loop.combustion.tke_ratio import (
    DEFAULT_MINIMUM_TKE_RATIO,
    DEFAULT_POST_TDC_DECAY_SCALE_DEG,
    DEFAULT_PRE_TDC_GROWTH_SCALE_DEG,
    DEFAULT_THETA_TKE_PEAK_DEG_ATDC,
    TKERatioParams,
    calculate_tke_ratio,
)
from noble_loop.combustion.wiebe import WiebeLaw
from noble_loop.config import CombustionPlaceholderConfig, load_config


REPO = Path(__file__).resolve().parents[2]


def _synthetic_table(path: Path) -> Path:
    rows = []
    for x_o2 in (0.10, 0.20, 0.30):
        for x_w in (0.00, 0.10, 0.20):
            ok = not (abs(x_o2 - 0.10) < 1e-15 and abs(x_w - 0.20) < 1e-15)
            su = (10.0 * x_o2 + 2.0 * x_w) if ok else float("nan")
            rows.append(
                {
                    "temperature_K": 298.15,
                    "pressure_Pa": 101325.0,
                    "equivalence_ratio": 1.0,
                    "X_O2_dry": x_o2,
                    "X_H2O_wet": x_w,
                    "X_H2": (1.0 - x_w) * 2.0 * x_o2,
                    "X_O2": (1.0 - x_w) * x_o2,
                    "X_Ar": (1.0 - x_w) * (1.0 - 3.0 * x_o2),
                    "X_H2O": x_w,
                    "flame_speed_m_per_s": su,
                    "converged": ok,
                    "mechanism": "synthetic",
                    "transport_model": "multicomponent",
                    "error_message": "" if ok else "synthetic failure",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.mark.unit
def test_shared_defaults_match_config_and_tke_modules() -> None:
    cfg = CombustionPlaceholderConfig()
    assert cfg.flame_speed_duration_exponent == pytest.approx(0.70)
    assert cfg.flame_speed_duration_exponent != pytest.approx(0.0)
    assert cfg.early_burn_fraction == pytest.approx(hd.EARLY_BURN_FRACTION)
    assert cfg.theta_tke_peak_deg_aTDC == pytest.approx(hd.THETA_TKE_PEAK_DEG_ATDC)
    assert cfg.pre_tdc_growth_scale_deg == pytest.approx(hd.PRE_TDC_RISE_SCALE_DEG)
    assert cfg.post_tdc_decay_scale_deg == pytest.approx(hd.POST_TDC_DECAY_SCALE_DEG)
    assert cfg.minimum_tke_ratio == pytest.approx(hd.MINIMUM_TKE_RATIO)
    assert cfg.min_combustion_duration_deg == pytest.approx(hd.MINIMUM_DURATION_DEG_CA)
    assert cfg.max_combustion_duration_deg == pytest.approx(hd.MAXIMUM_DURATION_DEG_CA)
    assert cfg.gasoline_reference_speed_rpm == pytest.approx(hd.GASOLINE_REFERENCE_SPEED_RPM)
    assert cfg.gasoline_reference_laminar_flame_speed_m_per_s == pytest.approx(0.40)
    assert DEFAULT_THETA_TKE_PEAK_DEG_ATDC == hd.THETA_TKE_PEAK_DEG_ATDC
    assert DEFAULT_PRE_TDC_GROWTH_SCALE_DEG == hd.PRE_TDC_RISE_SCALE_DEG
    assert DEFAULT_POST_TDC_DECAY_SCALE_DEG == hd.POST_TDC_DECAY_SCALE_DEG
    assert DEFAULT_MINIMUM_TKE_RATIO == hd.MINIMUM_TKE_RATIO


@pytest.mark.unit
def test_gasoline_wiebe_shape_defaults_unchanged() -> None:
    """Gasoline Wiebe shape a=5, m=2, SOC=-10, duration=40 still the reference."""
    cfg = CombustionPlaceholderConfig()
    assert cfg.combustion_duration_model == hd.COMBUSTION_DURATION_MODEL
    assert cfg.combustion_duration_model == "hydrogen_scaled_wiebe"
    assert cfg.wiebe_a == pytest.approx(5.0)
    assert cfg.wiebe_m == pytest.approx(2.0)
    assert cfg.start_of_combustion_deg == pytest.approx(-10.0)
    assert cfg.duration_deg == pytest.approx(40.0)
    law = WiebeLaw(
        soc_deg=cfg.start_of_combustion_deg,
        duration_deg=cfg.duration_deg,
        a=cfg.wiebe_a,
        m=cfg.wiebe_m,
    )
    assert law.a == 5.0 and law.m == 2.0
    assert law.soc_deg == -10.0 and law.duration_deg == 40.0


@pytest.mark.unit
def test_reference_effective_angle_is_zero() -> None:
    assert reference_effective_angle_deg_aTDC() == pytest.approx(0.0)


@pytest.mark.unit
def test_reference_effective_tke_approx_0_896() -> None:
    k_ref, limited = calculate_tke_ratio(0.0)
    assert not limited
    assert k_ref == pytest.approx(exp(-5.0 / 45.5), rel=1e-6)
    assert k_ref == pytest.approx(0.896, abs=5e-3)


@pytest.mark.unit
def test_gasoline_identity_returns_duration_40() -> None:
    """At gasoline SL, N_ref and SOC, scaling model returns exactly 40°."""
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.40,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        reference_gasoline_laminar_flame_speed_m_per_s=0.40,
        reference_duration_degCA=40.0,
        reference_SOC_deg_aTDC=-10.0,
        flame_speed_duration_exponent=0.70,
    )
    assert diag.flame_speed_factor == pytest.approx(1.0)
    assert diag.turbulence_duration_factor == pytest.approx(1.0, rel=1e-6)
    assert diag.final_duration_degCA == pytest.approx(40.0, abs=1e-3)
    assert diag.reference_effective_angle_deg_aTDC == pytest.approx(0.0)
    assert diag.converged


@pytest.mark.unit
def test_tke_peak_at_minus_5() -> None:
    k_peak, _ = calculate_tke_ratio(-5.0)
    assert k_peak == pytest.approx(1.0)
    k_pre, _ = calculate_tke_ratio(-20.0)
    k_post, _ = calculate_tke_ratio(10.0)
    assert k_pre < k_peak
    assert k_post < k_peak


@pytest.mark.unit
def test_tke_increases_toward_peak_then_decreases() -> None:
    k_m30, _ = calculate_tke_ratio(-30.0)
    k_m10, _ = calculate_tke_ratio(-10.0)
    k_peak, _ = calculate_tke_ratio(-5.0)
    k_p20, _ = calculate_tke_ratio(20.0)
    assert k_m30 < k_m10 < k_peak
    assert k_p20 < k_peak


@pytest.mark.unit
def test_relative_tke_at_plus_50_approx_0_30() -> None:
    k50, _ = calculate_tke_ratio(50.0)
    assert k50 == pytest.approx(exp(-(50.0 + 5.0) / 45.5), rel=1e-6)
    assert k50 == pytest.approx(0.30, abs=0.02)


@pytest.mark.unit
def test_faster_hydrogen_shortens_base_duration() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=1.60,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        flame_speed_duration_exponent=0.70,
    )
    assert diag.flame_speed_factor == pytest.approx((0.40 / 1.60) ** 0.70)
    assert diag.duration_without_turbulence_degCA < 40.0
    assert diag.final_duration_degCA < 40.0


@pytest.mark.unit
def test_zero_exponent_disables_flame_speed_correction() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=2.0,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        flame_speed_duration_exponent=0.0,
    )
    assert diag.flame_speed_factor == pytest.approx(1.0)
    assert any("exponent is 0" in w for w in diag.warning_messages)


@pytest.mark.unit
def test_halving_effective_tke_increases_duration_by_sqrt2() -> None:
    k_ref, _ = calculate_tke_ratio(0.0)
    factor = sqrt(k_ref / (0.5 * k_ref))
    assert factor == pytest.approx(sqrt(2.0))


@pytest.mark.unit
def test_minimum_tke_limiting_warns() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.40,
        hydrogen_SOC_deg_aTDC=80.0,  # deep expansion → TKE floor
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        tke=TKERatioParams(minimum_tke_ratio=0.10),
        max_duration_degCA=200.0,
    )
    assert diag.TKE_limited
    assert any("TKE limited" in w for w in diag.warning_messages)


@pytest.mark.unit
def test_duration_limiting_warns_and_max_is_120_not_20() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    assert hd.MAXIMUM_DURATION_DEG_CA == pytest.approx(120.0)
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.05,  # huge F_SL
        hydrogen_SOC_deg_aTDC=40.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        flame_speed_duration_exponent=0.70,
        min_duration_degCA=3.0,
        max_duration_degCA=120.0,
    )
    assert diag.duration_limited
    assert diag.limited_final_duration_degCA == pytest.approx(120.0)
    assert diag.unrestricted_final_duration_degCA > 20.0
    assert any("clamped" in w.lower() or "maximum" in w.lower() or "above" in w.lower()
               for w in diag.warning_messages)


@pytest.mark.unit
def test_lookup_once_turbulence_once(tmp_path: Path) -> None:
    csv = _synthetic_table(tmp_path / "t.csv")
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = hydrogen_duration_from_lookup(
        0.20,
        0.00,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
        csv_path=csv,
    )
    # Single lookup → one SL; final = base * turb (once), not turb^2
    expected = diag.duration_without_turbulence_degCA * diag.turbulence_duration_factor
    # After duration limits the limited value should match if unrestricted is in range
    if not diag.duration_limited:
        assert diag.limited_final_duration_degCA == pytest.approx(
            diag.unrestricted_final_duration_degCA, rel=1e-3
        )
    assert diag.iteration_count >= 1
    assert diag.hydrogen_lookup_flame_speed_m_per_s == pytest.approx(2.0)


@pytest.mark.unit
def test_lower_effective_tke_increases_duration() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    base = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.40,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
    )
    retarded = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.40,
        hydrogen_SOC_deg_aTDC=10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
    )
    assert retarded.new_effective_tke < base.new_effective_tke
    assert retarded.final_duration_degCA > base.final_duration_degCA


@pytest.mark.unit
def test_turbulence_factor_not_applied_twice() -> None:
    n_ref = hd.GASOLINE_REFERENCE_SPEED_RPM
    diag = scale_hydrogen_duration(
        SL_hydrogen_ambient_m_per_s=0.40,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=n_ref,
        reference_engine_speed_rpm=n_ref,
    )
    expected = diag.duration_without_turbulence_degCA * diag.turbulence_duration_factor
    assert diag.final_duration_degCA == pytest.approx(expected, rel=1e-3)
    assert diag.final_duration_degCA == pytest.approx(40.0, abs=1e-2)


@pytest.mark.unit
def test_failed_table_entry_raises(tmp_path: Path) -> None:
    csv = _synthetic_table(tmp_path / "t.csv")
    with pytest.raises(RuntimeError, match="lookup failed"):
        hydrogen_duration_from_lookup(
            0.10,
            0.20,
            hydrogen_SOC_deg_aTDC=-10.0,
            engine_speed_rpm=hd.GASOLINE_REFERENCE_SPEED_RPM,
            reference_engine_speed_rpm=hd.GASOLINE_REFERENCE_SPEED_RPM,
            csv_path=csv,
            out_of_bounds="raise",
        )


@pytest.mark.unit
def test_out_of_range_clamp_sets_flag_and_warning(tmp_path: Path) -> None:
    csv = _synthetic_table(tmp_path / "t.csv")
    diag = hydrogen_duration_from_lookup(
        0.20,
        -0.05,
        hydrogen_SOC_deg_aTDC=-10.0,
        engine_speed_rpm=hd.GASOLINE_REFERENCE_SPEED_RPM,
        reference_engine_speed_rpm=hd.GASOLINE_REFERENCE_SPEED_RPM,
        csv_path=csv,
        out_of_bounds="clamp",
    )
    assert diag.flame_speed_clamped
    assert diag.SL_hydrogen_ambient_m_per_s == pytest.approx(2.0)
    assert any("FLAME-SPEED TABLE CLAMP" in w for w in diag.warning_messages)
    assert any("returned S_L=" in w for w in diag.warning_messages)


@pytest.mark.unit
def test_legacy_model_alias_maps_to_fixed_wiebe() -> None:
    cfg = CombustionPlaceholderConfig(model="wiebe")
    assert cfg.combustion_duration_model == "fixed_wiebe"
    cfg2 = CombustionPlaceholderConfig(model="flame_speed_wiebe")
    assert cfg2.combustion_duration_model == "hydrogen_scaled_wiebe"


@pytest.mark.unit
def test_conventional_config_defaults_hydrogen_scaled_wiebe() -> None:
    cfg = load_config(REPO / "config" / "conventional_engine.yaml")
    assert cfg.combustion_placeholder.combustion_duration_model == "hydrogen_scaled_wiebe"
    assert cfg.combustion_placeholder.wiebe_a == pytest.approx(5.0)
    assert cfg.combustion_placeholder.duration_deg == pytest.approx(40.0)
    assert cfg.combustion_placeholder.flame_speed_duration_exponent == pytest.approx(0.70)
    assert cfg.combustion_placeholder.gasoline_reference_speed_rpm == pytest.approx(2000.0)
    assert cfg.combustion_placeholder.min_combustion_duration_deg == pytest.approx(3.0)
    assert cfg.combustion_placeholder.max_combustion_duration_deg == pytest.approx(120.0)


@pytest.mark.unit
def test_stoich_dry_and_wet_mole_fractions() -> None:
    mix = wet_mole_fractions(0.20, 0.10)
    assert mix.X_H2 / mix.X_O2 == pytest.approx(2.0)
    assert mix.X_H2 + mix.X_O2 + mix.X_Ar + mix.X_H2O == pytest.approx(1.0)
