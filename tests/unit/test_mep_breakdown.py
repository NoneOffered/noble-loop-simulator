"""MEP breakdown: IMEP = CMEP + PMEP; BMEP = IMEP − FMEP."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.diagnostics import engine_performance
from noble_loop.engine import Engine


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_mep_decomposition_from_fired_run() -> None:
    cfg = load_config(CONFIG)
    result = Engine(cfg, mode="fired").run(max_cycles=3, ca_step_deg=4.0)
    perf = engine_performance(result)

    imep = float(perf["IMEP_Pa_mean"])
    cmep = float(perf["CMEP_Pa_mean"])
    pmep = float(perf["PMEP_Pa_mean"])
    fmep = float(perf["FMEP_Pa_mean"])
    bmep = float(perf["BMEP_Pa_mean"])

    assert imep == pytest.approx(cmep + pmep, rel=1e-6, abs=1e-3)
    assert bmep == pytest.approx(imep - fmep, rel=1e-6, abs=1e-3)

    p_ind = float(perf["indicated_power_kW"])
    p_fric = float(perf["friction_power_kW"])
    p_brake = float(perf["brake_power_est_kW"])
    assert p_brake == pytest.approx(p_ind - p_fric, rel=1e-6, abs=1e-6)

    eta_i = float(perf["eta_indicated_thermal"])
    eta_b = float(perf["eta_brake_thermal"])
    assert "eta_brake_thermal" in perf
    # With positive friction, brake η is below indicated η when both are finite.
    if eta_i > 0.0 and eta_b == eta_b:
        assert eta_b < eta_i + 1e-9
        assert eta_b == pytest.approx(
            eta_i * float(perf["mechanical_efficiency"]), rel=1e-6, abs=1e-6
        )


@pytest.mark.unit
def test_pmep_is_signed_gas_exchange_component() -> None:
    cfg = load_config(CONFIG)
    result = Engine(cfg, mode="motored").run(max_cycles=2, ca_step_deg=4.0)
    perf = engine_performance(result)
    # Motored engines usually show gas-exchange pumping as negative PMEP
    assert "PMEP_bar_mean" in perf
    assert "CMEP_bar_mean" in perf
