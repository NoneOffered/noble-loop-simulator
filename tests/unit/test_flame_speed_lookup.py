"""Unit tests for flame-speed mixture helpers, lookup, and Wiebe correction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noble_loop.combustion.flame_speed_lookup import (
    DEFAULT_ALPHA,
    GasolineReferenceConditions,
    OncePerEventFlameSpeedDuration,
    combustion_duration_from_lookup,
    corrected_combustion_duration,
    dry_mole_fractions,
    hydrogen_combustion_duration_from_flame_speed,
    load_flame_speed_table,
    lookup_flame_speed,
    mixture_correction_factor,
    validate_mole_fractions,
    wet_mole_fractions,
)

# Domain used by the offline generator (keep in sync with CONFIG lists)
X_O2_DRY_GRID = [
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.225,
    0.25,
    0.275,
    0.30,
    1.0 / 3.0,
]
X_H2O_WET_GRID = [
    0.00,
    0.025,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
]


@pytest.mark.unit
@pytest.mark.parametrize("x_o2", X_O2_DRY_GRID)
@pytest.mark.parametrize("x_w", X_H2O_WET_GRID)
def test_every_composition_sums_to_one(x_o2: float, x_w: float) -> None:
    mix = wet_mole_fractions(x_o2, x_w)
    total = mix.X_H2 + mix.X_O2 + mix.X_Ar + mix.X_H2O
    assert total == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("x_o2", X_O2_DRY_GRID)
@pytest.mark.parametrize("x_w", X_H2O_WET_GRID)
def test_h2_o2_ratio_is_two_before_and_after_water(x_o2: float, x_w: float) -> None:
    x_h2_dry, x_o2_dry, _ = dry_mole_fractions(x_o2)
    assert x_h2_dry / x_o2_dry == pytest.approx(2.0, abs=1e-12)
    mix = wet_mole_fractions(x_o2, x_w)
    assert mix.X_H2 / mix.X_O2 == pytest.approx(2.0, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("x_o2", X_O2_DRY_GRID)
@pytest.mark.parametrize("x_w", X_H2O_WET_GRID)
def test_no_mole_fraction_negative(x_o2: float, x_w: float) -> None:
    mix = wet_mole_fractions(x_o2, x_w)
    assert mix.X_H2 >= -1e-15
    assert mix.X_O2 >= -1e-15
    assert mix.X_Ar >= -1e-15
    assert mix.X_H2O >= -1e-15
    validate_mole_fractions(mix)


@pytest.mark.unit
def test_xo2_dry_one_third_has_no_argon() -> None:
    x_h2, x_o2, x_ar = dry_mole_fractions(1.0 / 3.0)
    assert x_ar == pytest.approx(0.0, abs=1e-12)
    assert x_h2 == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert x_o2 == pytest.approx(1.0 / 3.0, abs=1e-12)
    mix = wet_mole_fractions(1.0 / 3.0, 0.1)
    assert mix.X_Ar == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_water_rescales_dry_species() -> None:
    x_o2_dry = 0.2
    w = 0.25
    x_h2_dry, x_o2, x_ar_dry = dry_mole_fractions(x_o2_dry)
    mix = wet_mole_fractions(x_o2_dry, w)
    assert mix.X_H2 == pytest.approx((1.0 - w) * x_h2_dry)
    assert mix.X_O2 == pytest.approx((1.0 - w) * x_o2)
    assert mix.X_Ar == pytest.approx((1.0 - w) * x_ar_dry)
    assert mix.X_H2O == pytest.approx(w)


def _write_synthetic_csv(path: Path, *, include_failure: bool = False) -> Path:
    """Linear synthetic table: Su = 10*X_O2_dry + 2*X_H2O_wet (except one failure)."""
    rows = []
    for x_o2 in (0.10, 0.20, 0.30):
        for x_w in (0.00, 0.10, 0.20):
            ok = not (include_failure and abs(x_o2 - 0.20) < 1e-15 and abs(x_w - 0.10) < 1e-15)
            su = 10.0 * x_o2 + 2.0 * x_w if ok else float("nan")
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
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


@pytest.mark.unit
def test_exact_grid_point_lookup(tmp_path: Path) -> None:
    csv_path = _write_synthetic_csv(tmp_path / "table.csv")
    result = lookup_flame_speed(0.20, 0.10, csv_path=csv_path, out_of_bounds="raise")
    assert result.interpolation_successful
    assert result.flame_speed_m_per_s == pytest.approx(10.0 * 0.20 + 2.0 * 0.10)
    assert result.was_clamped is False


@pytest.mark.unit
def test_bilinear_interpolation_on_linear_table(tmp_path: Path) -> None:
    csv_path = _write_synthetic_csv(tmp_path / "table.csv")
    x_o2, x_w = 0.15, 0.05
    result = lookup_flame_speed(x_o2, x_w, csv_path=csv_path, out_of_bounds="raise")
    assert result.interpolation_successful
    expected = 10.0 * x_o2 + 2.0 * x_w
    assert result.flame_speed_m_per_s == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
def test_out_of_range_clamp_or_raise(tmp_path: Path) -> None:
    csv_path = _write_synthetic_csv(tmp_path / "table.csv")
    clamped = lookup_flame_speed(0.50, -0.1, csv_path=csv_path, out_of_bounds="clamp")
    assert clamped.was_clamped
    assert clamped.interpolation_successful
    # Clamped to (0.30, 0.00) -> Su = 3.0
    assert clamped.flame_speed_m_per_s == pytest.approx(3.0)

    with pytest.raises(ValueError, match="outside table domain"):
        lookup_flame_speed(0.50, 0.0, csv_path=csv_path, out_of_bounds="raise")


@pytest.mark.unit
def test_failed_solutions_not_treated_as_zero(tmp_path: Path) -> None:
    csv_path = _write_synthetic_csv(tmp_path / "table.csv", include_failure=True)
    table = load_flame_speed_table(csv_path)
    # Failed node stored as NaN, not 0
    i = list(table.X_H2O_wet).index(0.10)
    j = list(table.X_O2_dry).index(0.20)
    assert not table.converged[i, j]
    assert np.isnan(table.speed[i, j])
    assert table.speed[i, j] != 0.0

    result = lookup_flame_speed(0.20, 0.10, table=table, out_of_bounds="raise")
    assert result.interpolation_successful is False
    assert result.flame_speed_m_per_s is None
    assert "not treated as zero" in result.warning_message.lower() or "failed" in result.warning_message.lower()

    # Neighbour interpolation that needs the failed node is also rejected
    near = lookup_flame_speed(0.19, 0.09, table=table, out_of_bounds="raise")
    assert near.interpolation_successful is False
    assert near.flame_speed_m_per_s is None


@pytest.mark.unit
def test_sl_equal_gasoline_reference_returns_gasoline_duration() -> None:
    """SL = 0.40 m/s at reference speed returns the original gasoline duration."""
    gas = GasolineReferenceConditions(
        reference_laminar_flame_speed_m_per_s=0.40,
        gasoline_reference_combustion_duration_degCA=40.0,
        gasoline_reference_speed_rpm=2000.0,
    )
    result = hydrogen_combustion_duration_from_flame_speed(
        0.40,
        gasoline=gas,
        engine_speed_rpm=2000.0,
        alpha=0.7,
    )
    assert result.F_mixture == pytest.approx(1.0)
    assert result.hydrogen_combustion_duration_degCA == pytest.approx(40.0)
    assert result.gasoline_reference_laminar_flame_speed_m_per_s == pytest.approx(0.40)
    assert result.hydrogen_mixture_flame_speed_m_per_s == pytest.approx(0.40)
    assert result.gasoline_reference_combustion_duration_degCA == pytest.approx(40.0)
    assert result.duration_limited is False


@pytest.mark.unit
def test_faster_h2_mixture_shorter_than_gasoline() -> None:
    """H2 mixture with SL > 0.40 m/s gives a shorter duration than gasoline."""
    # Example from the specification: 0.40 / 1.60 ** 0.7 ≈ 0.379
    result = hydrogen_combustion_duration_from_flame_speed(
        1.60,
        gasoline=GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=0.40,
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        engine_speed_rpm=2000.0,
        alpha=0.7,
    )
    expected_f = (0.40 / 1.60) ** 0.7
    assert result.F_mixture == pytest.approx(expected_f, rel=1e-12)
    assert result.F_mixture == pytest.approx(0.379, rel=1e-2)
    assert result.hydrogen_combustion_duration_degCA == pytest.approx(
        40.0 * expected_f, rel=1e-12
    )
    assert result.hydrogen_combustion_duration_degCA < result.gasoline_reference_combustion_duration_degCA


@pytest.mark.unit
def test_diluted_h2_mixture_longer_than_gasoline() -> None:
    """Highly diluted mixture with SL < 0.40 m/s gives a longer duration."""
    result = hydrogen_combustion_duration_from_flame_speed(
        0.20,
        gasoline=GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=0.40,
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        engine_speed_rpm=2000.0,
        alpha=0.7,
        max_duration_degCA=200.0,  # allow the physical scale-up for this test
    )
    assert result.F_mixture == pytest.approx((0.40 / 0.20) ** 0.7)
    assert result.hydrogen_combustion_duration_degCA > result.gasoline_reference_combustion_duration_degCA
    assert result.duration_limited is False


@pytest.mark.unit
def test_engine_speed_does_not_scale_duration() -> None:
    """N/N_ref scaling removed: duration is independent of engine speed args."""
    d1, f1, lim1, _ = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=40.0,
        gasoline_reference_flame_speed_m_per_s=0.40,
        hydrogen_mixture_flame_speed_m_per_s=0.40,
        engine_speed_rpm=3000.0,
        gasoline_reference_speed_rpm=2000.0,
        alpha=0.7,
        max_duration_degCA=200.0,
    )
    d2, f2, lim2, _ = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=40.0,
        gasoline_reference_flame_speed_m_per_s=0.40,
        hydrogen_mixture_flame_speed_m_per_s=0.40,
        engine_speed_rpm=1000.0,
        gasoline_reference_speed_rpm=2000.0,
        alpha=0.7,
        max_duration_degCA=200.0,
    )
    assert f1 == pytest.approx(1.0)
    assert d1 == pytest.approx(40.0)
    assert d2 == pytest.approx(40.0)
    assert d1 == pytest.approx(d2)
    assert lim1 is False and lim2 is False


@pytest.mark.unit
def test_duration_limits_clamp_and_warn() -> None:
    # Very small SL would make a huge duration → max clamp
    high, f_high, lim_high, warn_high = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=40.0,
        gasoline_reference_flame_speed_m_per_s=0.40,
        hydrogen_mixture_flame_speed_m_per_s=0.01,
        engine_speed_rpm=2000.0,
        gasoline_reference_speed_rpm=2000.0,
        alpha=0.7,
        min_duration_degCA=5.0,
        max_duration_degCA=90.0,
    )
    assert lim_high is True
    assert high == pytest.approx(90.0)
    assert "maximum" in warn_high.lower()
    assert f_high == pytest.approx((0.40 / 0.01) ** 0.7)

    # Very large SL would make a tiny duration → min clamp
    low, f_low, lim_low, warn_low = corrected_combustion_duration(
        gasoline_reference_combustion_duration_degCA=40.0,
        gasoline_reference_flame_speed_m_per_s=0.40,
        hydrogen_mixture_flame_speed_m_per_s=20.0,
        engine_speed_rpm=2000.0,
        gasoline_reference_speed_rpm=2000.0,
        alpha=0.7,
        min_duration_degCA=10.0,
        max_duration_degCA=120.0,
    )
    assert lim_low is True
    assert low == pytest.approx(10.0)
    assert "minimum" in warn_low.lower()
    assert f_low == pytest.approx((0.40 / 20.0) ** 0.7)


@pytest.mark.unit
def test_lookup_uses_gasoline_reference_not_h2_table_point(tmp_path: Path) -> None:
    """Reference SL is gasoline 0.40 m/s, not an H2 table composition."""
    csv_path = _write_synthetic_csv(tmp_path / "table.csv")
    # Synthetic table at (0.20, 0.10) has Su = 2.2 m/s
    result = combustion_duration_from_lookup(
        0.20,
        0.10,
        gasoline=GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=0.40,
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        engine_speed_rpm=2000.0,
        csv_path=csv_path,
        alpha=0.7,
    )
    assert result.gasoline_reference_laminar_flame_speed_m_per_s == pytest.approx(0.40)
    assert result.hydrogen_mixture_flame_speed_m_per_s == pytest.approx(2.2)
    assert result.F_mixture == pytest.approx((0.40 / 2.2) ** 0.7)
    assert result.hydrogen_combustion_duration_degCA < 40.0


@pytest.mark.unit
def test_lookup_once_per_combustion_event_not_per_timestep(tmp_path: Path) -> None:
    csv_path = _write_synthetic_csv(tmp_path / "table.csv")
    cache = OncePerEventFlameSpeedDuration()
    cache.begin_event(
        X_O2_dry=0.20,
        X_H2O_wet=0.10,
        gasoline=GasolineReferenceConditions(
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        engine_speed_rpm=2000.0,
        csv_path=csv_path,
    )
    assert cache.lookup_count == 1
    d0 = cache.duration()
    for _ in range(50):
        assert cache.duration() == d0
    assert cache.lookup_count == 1
