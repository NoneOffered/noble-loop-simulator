"""Optional Cantera spot-check of table entries (slow; requires Cantera)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cantera")

from noble_loop.combustion.autoignition_mixture import build_mixture

REPO = Path(__file__).resolve().parents[2]
MECH = REPO / "mechanisms" / "wang_h2" / "wang_h2.yaml"


def _cantera_tau_dTdt(T: float, p: float, phi: float, w: float, a: float) -> float:
    import cantera as ct

    mix = build_mixture(phi, w, a)
    gas = ct.Solution(str(MECH))
    gas.TPX = T, p, mix.as_dict()
    try:
        r = ct.IdealGasReactor(gas, energy="on", clone=True)
    except TypeError:
        r = ct.IdealGasReactor(gas, energy="on")
    r.volume = 1.0
    net = ct.ReactorNet([r])
    net.rtol = 1e-10
    net.atol = 1e-16
    T0 = float(r.T)
    times = [0.0]
    temps = [T0]
    t = 0.0
    dt = 1e-8
    t_max = 0.5
    while t < t_max:
        t = min(t + dt, t_max)
        net.advance(t)
        times.append(float(net.time))
        temps.append(float(r.T))
        if temps[-1] - temps[-2] > 5.0:
            dt = max(dt * 0.5, 1e-10)
        else:
            dt = min(dt * 1.5, 1e-3)
        if temps[-1] > T0 + 600.0:
            break
    t_arr = np.asarray(times)
    T_arr = np.asarray(temps)
    if T_arr.max() - T0 < 100.0:
        return float("nan")
    dTdt = np.gradient(T_arr, t_arr)
    return float(t_arr[int(np.nanargmax(dTdt))])


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_cantera_ignition_delay_positive_and_trends() -> None:
    """Direct reactor: hotter / higher-P mixtures ignite faster (spot check)."""
    tau_lo = _cantera_tau_dTdt(1100.0, 10e5, 1.0, 0.0, 0.4)
    tau_hi = _cantera_tau_dTdt(1300.0, 10e5, 1.0, 0.0, 0.4)
    assert np.isfinite(tau_lo) and np.isfinite(tau_hi)
    assert tau_hi < tau_lo
    tau_p = _cantera_tau_dTdt(1200.0, 50e5, 1.0, 0.0, 0.4)
    assert np.isfinite(tau_p)
    assert tau_p < tau_lo


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.skipif(not MECH.is_file(), reason="Wang mechanism missing")
def test_table_entry_matches_cantera_smoke() -> None:
    """Loaded smoke-table τ matches a fresh Cantera max-dT/dt evaluation."""
    from noble_loop.combustion.autoignition_delay_table import (
        load_autoignition_table,
        lookup_autoignition_delay,
    )

    path = REPO / "data" / "autoignition" / "h2_o2_ar_h2o_autoignition_delay_smoke.npz"
    if not path.is_file():
        pytest.skip("smoke table not generated")
    table = load_autoignition_table(path)
    T, p = 1200.0, 50e5
    direct = _cantera_tau_dTdt(T, p, 1.0, 0.0, 0.4)
    res = lookup_autoignition_delay(
        table, T_u_K=T, p_Pa=p, phi=1.0, X_H2O=0.0, X_Ar=0.4
    )
    assert res.tau_s is not None and np.isfinite(direct)
    # Adaptive sampling → allow moderate relative tolerance
    assert res.tau_s == pytest.approx(direct, rel=0.25)
