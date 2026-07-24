"""Livengood–Wu is only non-zero during active Wiebe burn (0 < x_b < 1)."""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.combustion.autoignition_mixture import build_mixture
from noble_loop.combustion.livengood_wu import (
    EndGasState,
    integrate_livengood_wu,
    wiebe_burn_active,
)


class _ConstDelay:
    name = "const"

    def tau_s(self, T_u_K, p_Pa, mix):
        del T_u_K, p_Pa, mix
        return 0.01


@pytest.mark.unit
def test_wiebe_burn_active_requires_open_interval() -> None:
    assert not wiebe_burn_active(0.0)
    assert not wiebe_burn_active(1.0)
    assert wiebe_burn_active(0.5, dxb_dtheta=0.1)
    assert not wiebe_burn_active(0.99, dxb_dtheta=0.0)  # post-EOC plateau
    assert wiebe_burn_active(
        None, theta_deg=0.0, wiebe_soc_deg=-10.0, wiebe_eoc_deg=30.0
    )
    assert wiebe_burn_active(
        None, theta_deg=-10.0, wiebe_soc_deg=-10.0, wiebe_eoc_deg=30.0
    )  # SOC inclusive
    assert not wiebe_burn_active(
        None, theta_deg=30.0, wiebe_soc_deg=-10.0, wiebe_eoc_deg=30.0
    )  # EOC exclusive
    assert not wiebe_burn_active(
        None, theta_deg=-20.0, wiebe_soc_deg=-10.0, wiebe_eoc_deg=30.0
    )


@pytest.mark.unit
def test_integral_zero_outside_wiebe_window() -> None:
    mix = build_mixture(1.0, 0.0, 0.0)
    # Compression (xb=0), burn (0<xb<1, dxb>0), expansion plateau (xb~0.99, dxb=0)
    states = [
        EndGasState(theta_deg=-40.0, T_u_K=900.0, p_Pa=20e5, xb=0.0, dxb_dtheta=0.0),
        EndGasState(theta_deg=-20.0, T_u_K=1000.0, p_Pa=30e5, xb=0.0, dxb_dtheta=0.0),
        EndGasState(theta_deg=-5.0, T_u_K=1200.0, p_Pa=40e5, xb=0.1, dxb_dtheta=0.05),
        EndGasState(theta_deg=5.0, T_u_K=1400.0, p_Pa=45e5, xb=0.5, dxb_dtheta=0.04),
        EndGasState(theta_deg=15.0, T_u_K=1500.0, p_Pa=42e5, xb=0.9, dxb_dtheta=0.02),
        EndGasState(theta_deg=40.0, T_u_K=1600.0, p_Pa=35e5, xb=0.993, dxb_dtheta=0.0),
        EndGasState(theta_deg=60.0, T_u_K=1500.0, p_Pa=25e5, xb=0.993, dxb_dtheta=0.0),
    ]
    result = integrate_livengood_wu(
        states, delay_model=_ConstDelay(), speed_rpm=2000.0, mix=mix
    )
    assert result.I[0] == 0.0
    assert result.I[1] == 0.0
    assert result.I[5] == 0.0
    assert result.I[6] == 0.0
    # During burn the integral must rise above zero
    assert float(np.max(result.I[2:5])) > 0.0
    assert "gated to active Wiebe burn" in " ".join(result.notes)


@pytest.mark.unit
def test_ungated_when_no_xb_legacy() -> None:
    mix = build_mixture(1.0, 0.0, 0.0)
    thetas = np.arange(0.0, 61.0, 1.0)
    states = [
        EndGasState(theta_deg=float(th), T_u_K=1000.0, p_Pa=1e5) for th in thetas
    ]
    result = integrate_livengood_wu(
        states, delay_model=_ConstDelay(), speed_rpm=1000.0, mix=mix
    )
    assert result.autoignition_detected
    assert "ungated" in " ".join(result.notes).lower()


@pytest.mark.unit
def test_soc_eoc_gate_zeros_integral_outside_burn() -> None:
    """SOC→EOC metadata must dominate: I ≡ 0 outside even if xb looks open."""
    mix = build_mixture(1.0, 0.0, 0.0)
    soc, eoc = -10.0, 30.0
    thetas = np.arange(-80.0, 121.0, 2.0)
    states = [
        EndGasState(
            theta_deg=float(th),
            T_u_K=1400.0,
            p_Pa=50e5,
            # Deliberately non-zero xb everywhere to prove CA gate wins.
            xb=0.5,
            dxb_dtheta=0.05,
        )
        for th in thetas
    ]
    result = integrate_livengood_wu(
        states,
        delay_model=_ConstDelay(),
        speed_rpm=2000.0,
        mix=mix,
        wiebe_soc_deg=soc,
        wiebe_eoc_deg=eoc,
        only_during_wiebe=True,
    )
    outside = (thetas < soc) | (thetas >= eoc)
    assert np.all(result.I[outside] == 0.0)
    inside = (thetas >= soc) & (thetas < eoc)
    assert float(np.max(result.I[inside])) > 0.0
    # Peak must occur inside the burn window, not on expansion.
    assert float(thetas[int(np.argmax(result.I))]) < eoc
