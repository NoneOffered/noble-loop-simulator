"""Unit tests for autoignition diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from noble_loop.combustion.autoignition_mixture import build_mixture
from noble_loop.combustion.livengood_wu import EndGasState, integrate_livengood_wu
from noble_loop.diagnostics import plot_autoignition_delay, plot_livengood_wu


class _ConstDelay:
    name = "const"

    def tau_s(self, T_u_K, p_Pa, mix):
        del T_u_K, p_Pa, mix
        return 0.008


@pytest.mark.unit
def test_autoignition_diagnostic_plots_write_pngs(tmp_path: Path) -> None:
    mix = build_mixture(1.0, 0.0, 0.4)
    thetas = np.linspace(-80.0, 20.0, 51)
    states = [
        EndGasState(theta_deg=float(th), T_u_K=1100.0, p_Pa=40e5, m_u_kg=1e-3)
        for th in thetas
    ]
    ai = integrate_livengood_wu(
        states, delay_model=_ConstDelay(), speed_rpm=1500.0, mix=mix
    )
    hist = ai.as_dict()
    hist["cylinder_id"] = 1
    result = SimpleNamespace(
        summary={
            "autoignition": {
                "enabled": True,
                "model": "const",
                "histories": {"1": hist},
            }
        },
        cylinders=[],
    )
    p_tau = tmp_path / "autoignition_delay.png"
    p_I = tmp_path / "livengood_wu.png"
    plot_autoignition_delay(result, p_tau)  # type: ignore[arg-type]
    plot_livengood_wu(result, p_I)  # type: ignore[arg-type]
    assert p_tau.is_file() and p_tau.stat().st_size > 0
    assert p_I.is_file() and p_I.stat().st_size > 0
