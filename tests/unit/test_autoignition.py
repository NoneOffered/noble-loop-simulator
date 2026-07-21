"""Unit tests for autoignition mixture, table lookup, and Livengood–Wu."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.combustion.autoignition_delay_table import (
    DouaudEyzatDelayModel,
    TableDelayModel,
    load_autoignition_table,
    lookup_autoignition_delay,
    make_synthetic_table,
    save_autoignition_table,
)
from noble_loop.combustion.autoignition_mixture import (
    axes_from_mass_fractions,
    build_mixture,
    mixture_to_mass_fractions,
    validate_dilution,
)
from noble_loop.combustion.douaud_eyzat import douaud_eyzat_tau_s
from noble_loop.combustion.livengood_wu import (
    EndGasState,
    ca_step_to_dt_s,
    integrate_livengood_wu,
    interpolate_threshold_crossing,
)


@pytest.mark.unit
def test_build_mixture_normalised_and_phi() -> None:
    mix = build_mixture(1.0, 0.2, 0.3)
    assert mix.X_H2 + mix.X_O2 + mix.X_Ar + mix.X_H2O == pytest.approx(1.0)
    assert mix.X_H2 / mix.X_O2 == pytest.approx(2.0)
    assert mix.X_H2O == pytest.approx(0.2)
    assert mix.X_Ar == pytest.approx(0.3)


@pytest.mark.unit
def test_invalid_compositions_rejected() -> None:
    with pytest.raises(ValueError):
        validate_dilution(1.0, -0.1, 0.0)
    with pytest.raises(ValueError):
        validate_dilution(1.0, 0.6, 0.5)  # sum >= 1
    with pytest.raises(ValueError):
        build_mixture(0.0, 0.0, 0.0)


@pytest.mark.unit
def test_mass_fraction_round_trip_axes() -> None:
    mix = build_mixture(1.0, 0.15, 0.45)
    Y = mixture_to_mass_fractions(mix)
    back = axes_from_mass_fractions(Y)
    assert back.phi == pytest.approx(1.0, rel=1e-6)
    assert back.X_H2O == pytest.approx(0.15, rel=1e-5)
    assert back.X_Ar == pytest.approx(0.45, rel=1e-5)


@pytest.mark.unit
def test_exact_recovery_at_grid_points(tmp_path: Path) -> None:
    def tau_fn(T, p, phi, w, a):
        del phi, w, a
        return float(np.exp(5000.0 / T) / (p / 1e5) ** 1.1 * 1e-3)

    T = [800.0, 1000.0, 1200.0]
    P = [1e5, 10e5]
    table = make_synthetic_table(T_K=T, p_Pa=P, tau_fn=tau_fn)
    path = tmp_path / "synth.npz"
    save_autoignition_table(
        path,
        T_K=T,
        p_Pa=P,
        phi=[1.0],
        X_H2O=[0.0],
        X_Ar=[0.0],
        tau_s=table.tau_s,
        metadata={"format": "noble_loop_autoignition_delay_v1", "tau_units": "s"},
    )
    loaded = load_autoignition_table(path)
    for i, t in enumerate(T):
        for j, p in enumerate(P):
            res = lookup_autoignition_delay(
                loaded, T_u_K=t, p_Pa=p, phi=1.0, X_H2O=0.0, X_Ar=0.0
            )
            assert res.interpolation_successful
            assert res.tau_s == pytest.approx(table.tau_s[i, j, 0, 0, 0], rel=1e-12)


@pytest.mark.unit
def test_log_space_interpolation_not_linear_tau() -> None:
    # Two-point T grid: tau = 10^(a + b*T) so log10 linear in T
    T = np.array([1000.0, 1200.0])
    # log10(tau) = 0 at 1000 K, -2 at 1200 K → mid T=1100 → log10=-1 → tau=0.1
    tau_lo, tau_hi = 1.0, 0.01

    def tau_fn(T, p, phi, w, a):
        del p, phi, w, a
        return tau_lo if T <= 1000.0 else tau_hi

    table = make_synthetic_table(
        T_K=[1000.0, 1200.0],
        p_Pa=[1e5],
        tau_fn=lambda T, p, phi, w, a: tau_lo if abs(T - 1000) < 1 else tau_hi,
    )
    # Overwrite with exact corner values
    table.tau_s[0, 0, 0, 0, 0] = tau_lo
    table.tau_s[1, 0, 0, 0, 0] = tau_hi
    res = lookup_autoignition_delay(
        table, T_u_K=1100.0, p_Pa=1e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    )
    assert res.tau_s == pytest.approx(0.1, rel=1e-9)
    # Linear-in-tau mid-point would be 0.505 — must not match
    assert res.tau_s != pytest.approx(0.505, rel=0.1)


@pytest.mark.unit
def test_synthetic_known_function_interpolation() -> None:
    def tau_fn(T, p, phi, w, a):
        del phi, w, a
        return float(np.exp(8000.0 / T) / ((p / 1e5) ** 1.2) * 1e-4)

    T = [900.0, 1000.0, 1100.0]
    P = [5e5, 10e5, 20e5]
    table = make_synthetic_table(T_K=T, p_Pa=P, tau_fn=tau_fn)
    # Mid-cell in log-T / log-p is not exact for this fn, but grid-point exact
    for t in T:
        for p in P:
            res = lookup_autoignition_delay(
                table, T_u_K=t, p_Pa=p, phi=1.0, X_H2O=0.0, X_Ar=0.0
            )
            assert res.tau_s == pytest.approx(tau_fn(t, p, 1, 0, 0), rel=1e-12)


@pytest.mark.unit
def test_out_of_range_error_and_clamp() -> None:
    table = make_synthetic_table(T_K=[800.0, 1000.0], p_Pa=[1e5, 10e5])
    with pytest.raises(ValueError, match="out of range"):
        lookup_autoignition_delay(
            table, T_u_K=1500.0, p_Pa=1e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
        )
    res = lookup_autoignition_delay(
        table,
        T_u_K=1500.0,
        p_Pa=1e5,
        phi=1.0,
        X_H2O=0.0,
        X_Ar=0.0,
        out_of_range="clamp",
    )
    assert res.was_clamped
    assert res.interpolation_successful


@pytest.mark.unit
def test_nan_no_ignition_not_interpolated() -> None:
    table = make_synthetic_table(T_K=[800.0, 1000.0], p_Pa=[1e5, 10e5])
    table.tau_s[0, 0, 0, 0, 0] = np.nan
    res = lookup_autoignition_delay(
        table, T_u_K=850.0, p_Pa=2e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    )
    assert res.no_ignition
    assert not res.interpolation_successful
    assert res.tau_s is None


@pytest.mark.unit
def test_exact_node_recovers_beside_nan_neighbour() -> None:
    """Grid-node lookup must not be poisoned by a zero-weight NaN neighbour."""
    table = make_synthetic_table(T_K=[800.0, 1000.0], p_Pa=[1e5, 10e5])
    table.tau_s[0, 0, 0, 0, 0] = np.nan  # cold / low-p cell invalid
    # Exact neighbour node at (1000 K, 1 bar) must still return its stored τ
    expected = float(table.tau_s[1, 0, 0, 0, 0])
    res = lookup_autoignition_delay(
        table, T_u_K=1000.0, p_Pa=1e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    )
    assert res.interpolation_successful
    assert res.tau_s == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
def test_temperature_and_pressure_trends() -> None:
    table = make_synthetic_table(
        T_K=[900.0, 1000.0, 1100.0],
        p_Pa=[5e5, 10e5, 20e5],
    )
    tau_cold = lookup_autoignition_delay(
        table, T_u_K=900.0, p_Pa=10e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    ).tau_s
    tau_hot = lookup_autoignition_delay(
        table, T_u_K=1100.0, p_Pa=10e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    ).tau_s
    assert tau_hot < tau_cold
    tau_lo_p = lookup_autoignition_delay(
        table, T_u_K=1000.0, p_Pa=5e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    ).tau_s
    tau_hi_p = lookup_autoignition_delay(
        table, T_u_K=1000.0, p_Pa=20e5, phi=1.0, X_H2O=0.0, X_Ar=0.0
    ).tau_s
    assert tau_hi_p < tau_lo_p


@pytest.mark.unit
def test_pa_bar_and_ms_s_conversions() -> None:
    # Douaud–Eyzat: internal atm from Pa; returns seconds
    tau_s = douaud_eyzat_tau_s(1000.0, 50e5)  # 50 bar
    assert tau_s > 0.0
    # Same state via 50 bar = 50e5 Pa
    assert douaud_eyzat_tau_s(1000.0, 50 * 1e5) == pytest.approx(tau_s)
    # Millisecond scale for typical gasoline end-gas is order 0.01–10 ms → 1e-5–1e-2 s
    assert 1e-8 < tau_s < 10.0


@pytest.mark.unit
def test_ca_step_to_time() -> None:
    # At 1800 rpm: 6*N = 10800 deg/s → 1 deg = 1/10800 s
    assert ca_step_to_dt_s(1.0, 1800.0) == pytest.approx(1.0 / 10800.0)
    assert ca_step_to_dt_s(0.5, 3000.0) == pytest.approx(0.5 / (6.0 * 3000.0))


@pytest.mark.unit
def test_integral_constant_tau_and_crossing() -> None:
    class ConstDelay:
        name = "const"

        def tau_s(self, T_u_K, p_Pa, mix):
            del T_u_K, p_Pa, mix
            return 0.01  # 10 ms

    # At 1000 rpm: dt for 1 deg = 1/(6000) s
    # Need I=1 → sum dt/tau = 1 → n_steps * (1/6000)/0.01 = 1 → n = 60
    speed = 1000.0
    thetas = np.arange(0.0, 61.0, 1.0)
    states = [
        EndGasState(theta_deg=float(th), T_u_K=1000.0, p_Pa=1e5) for th in thetas
    ]
    mix = build_mixture(1.0, 0.0, 0.0)
    result = integrate_livengood_wu(
        states, delay_model=ConstDelay(), speed_rpm=speed, mix=mix
    )
    assert result.autoignition_detected
    assert result.theta_autoignition_deg == pytest.approx(60.0, abs=0.05)
    # Constant tau → dI constant
    assert result.dI[1] == pytest.approx(ca_step_to_dt_s(1.0, speed) / 0.01)


@pytest.mark.unit
def test_within_step_i_crossing() -> None:
    th = interpolate_threshold_crossing(10.0, 12.0, 0.8, 1.2, threshold=1.0)
    assert th == pytest.approx(11.0)


@pytest.mark.unit
def test_integral_reset_between_cycles() -> None:
    class ConstDelay:
        name = "const"

        def tau_s(self, T_u_K, p_Pa, mix):
            del T_u_K, p_Pa, mix
            return 0.005

    mix = build_mixture(1.0, 0.0, 0.0)
    thetas = np.linspace(-100.0, 20.0, 25)
    states = [
        EndGasState(theta_deg=float(th), T_u_K=1100.0, p_Pa=30e5) for th in thetas
    ]
    r1 = integrate_livengood_wu(
        states, delay_model=ConstDelay(), speed_rpm=1500.0, mix=mix
    )
    r2 = integrate_livengood_wu(
        states, delay_model=ConstDelay(), speed_rpm=1500.0, mix=mix
    )
    assert r1.I[0] == 0.0 and r2.I[0] == 0.0
    assert r1.I[-1] == pytest.approx(r2.I[-1])


@pytest.mark.unit
def test_end_gas_consumed_freezes_integral() -> None:
    class ConstDelay:
        name = "const"

        def tau_s(self, T_u_K, p_Pa, mix):
            del T_u_K, p_Pa, mix
            return 0.002

    mix = build_mixture(1.0, 0.0, 0.0)
    states = [
        EndGasState(theta_deg=float(i), T_u_K=1200.0, p_Pa=40e5, m_u_kg=1e-3)
        for i in range(5)
    ]
    # After step 2, end gas gone
    states[3] = EndGasState(theta_deg=3.0, T_u_K=1200.0, p_Pa=40e5, m_u_kg=0.0)
    states[4] = EndGasState(theta_deg=4.0, T_u_K=1200.0, p_Pa=40e5, m_u_kg=0.0)
    result = integrate_livengood_wu(
        states, delay_model=ConstDelay(), speed_rpm=2000.0, mix=mix
    )
    assert result.I[4] == pytest.approx(result.I[3])
    assert result.dI[4] == 0.0


@pytest.mark.unit
def test_douaud_eyzat_delay_model() -> None:
    model = DouaudEyzatDelayModel(octane_number=95.0)
    mix = build_mixture(1.0, 0.0, 0.5)
    tau = model.tau_s(900.0, 20e5, mix)
    assert tau > 0.0
    assert model.name == "douaud_eyzat"


@pytest.mark.unit
def test_no_ignition_policy_infinite() -> None:
    class NanDelay:
        name = "nan"

        def tau_s(self, T_u_K, p_Pa, mix):
            del T_u_K, p_Pa, mix
            return float("nan")

    mix = build_mixture(1.0, 0.0, 0.0)
    states = [
        EndGasState(theta_deg=float(i), T_u_K=700.0, p_Pa=1e5) for i in range(5)
    ]
    result = integrate_livengood_wu(
        states,
        delay_model=NanDelay(),
        speed_rpm=1500.0,
        mix=mix,
        no_ignition_policy="infinite_delay",
    )
    assert result.I[-1] == pytest.approx(0.0)
    assert not result.autoignition_detected


@pytest.mark.unit
def test_table_delay_model_wrapper() -> None:
    table = make_synthetic_table(T_K=[900.0, 1100.0], p_Pa=[1e5, 50e5])
    model = TableDelayModel(table, out_of_range="error")
    mix = build_mixture(1.0, 0.0, 0.0)
    tau = model.tau_s(1000.0, 10e5, mix)
    assert np.isfinite(tau) and tau > 0.0


@pytest.mark.unit
def test_autoignition_kpis_missing_when_no_delay() -> None:
    from noble_loop.combustion.autoignition_runtime import autoignition_kpis_from_summary

    summary = {
        "autoignition": {
            "enabled": True,
            "histories": {
                "1": {
                    "tau_s": [float("inf"), float("nan")],
                    "I": [0.0, 0.2],
                    "autoignition_detected": False,
                    "theta_autoignition_deg": None,
                }
            },
        }
    }
    kpis = autoignition_kpis_from_summary(summary)
    assert np.isnan(kpis["tau_mean_ms"])
    assert np.isnan(kpis["tau_min_ms"])
    assert np.isnan(kpis["theta_autoignition_deg"])
    assert kpis["autoignition_detected"] == pytest.approx(0.0)
    assert kpis["I_max"] == pytest.approx(0.2)


@pytest.mark.unit
def test_autoignition_kpis_from_summary_mean_tau() -> None:
    from noble_loop.combustion.autoignition_runtime import (
        autoignition_kpis_from_summary,
        result_summary_dict,
    )

    class ConstDelay:
        name = "const"

        def tau_s(self, T_u_K, p_Pa, mix):
            del T_u_K, p_Pa, mix
            return 2.0e-3

    mix = build_mixture(1.0, 0.0, 0.0)
    states = [
        EndGasState(theta_deg=float(i), T_u_K=900.0, p_Pa=2e6) for i in range(6)
    ]
    lw = integrate_livengood_wu(
        states, delay_model=ConstDelay(), speed_rpm=1500.0, mix=mix
    )
    compact = result_summary_dict(lw)
    assert compact["tau_mean_ms"] == pytest.approx(2.0)
    assert compact["tau_min_ms"] == pytest.approx(2.0)

    summary = {
        "autoignition": {
            "enabled": True,
            "histories": {
                "1": lw.as_dict(),
                "2": {
                    **lw.as_dict(),
                    "tau_s": [1.0e-3, 3.0e-3, float("inf")],
                    "I": [0.0, 0.5, 1.2],
                    "autoignition_detected": True,
                    "theta_autoignition_deg": 8.0,
                },
            },
        }
    }
    kpis = autoignition_kpis_from_summary(summary)
    assert kpis["tau_mean_ms"] == pytest.approx(2.0)  # mean of (2.0, 2.0)
    assert kpis["tau_min_ms"] == pytest.approx(1.0)
    assert kpis["I_max"] == pytest.approx(1.2)
    assert kpis["theta_autoignition_deg"] == pytest.approx(8.0)
    assert kpis["autoignition_detected"] == pytest.approx(1.0)
