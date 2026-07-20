"""Tests for wrap-safe crank ordering and cycle event markers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noble_loop.config import load_config
from noble_loop.cycle_plots import (
    build_cycle_plot_payload,
    cycle_event_markers,
    ordered_crank_xy,
)


@pytest.mark.unit
def test_ordered_crank_removes_wrap_jump() -> None:
    th = np.array([2.0, 4.0, 716.0, 718.0, 0.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    xo, yo = ordered_crank_xy(th, y, period_deg=720.0)
    assert np.all(np.diff(xo) >= -1e-12)
    assert xo[0] == 0.0
    assert xo[-1] == 718.0
    # y follows argsort of theta
    assert yo[0] == 5.0


@pytest.mark.unit
def test_cycle_events_include_tdc_bdc_valves_spark() -> None:
    cfg = load_config("config/conventional_engine.yaml")
    cfg.combustion_placeholder = cfg.combustion_placeholder.model_copy(
        update={"spark_timing_deg_aTDC": -12.0, "ignition_delay_degCA": 0.0}
    )
    ev = cycle_event_markers(cfg, cylinder_id=1)
    labels = {e["label"] for e in ev}
    assert {"TDC", "BDC", "IVO", "IVC", "EVO", "EVC", "Spark"} <= labels
    assert all(0.0 <= float(e["angle_deg"]) < 720.0 for e in ev)


@pytest.mark.unit
def test_cycle_events_include_ai_when_detected() -> None:
    cfg = load_config("config/conventional_engine.yaml")
    ev = cycle_event_markers(cfg, cylinder_id=1, autoignition_theta_aTDC=8.5)
    ai = next(e for e in ev if e["label"] == "AI")
    assert ai["kind"] == "autoignition"
    assert ai["angle_deg"] == pytest.approx(8.5, abs=1e-9)
    assert 0.0 <= float(ai["angle_deg"]) < 720.0


@pytest.mark.unit
def test_build_payload_adds_ai_from_summary() -> None:
    cfg = load_config("config/conventional_engine.yaml")
    n = 20
    th = np.linspace(0.0, 700.0, n)
    df = pd.DataFrame(
        {
            "theta_global_deg": th,
            "P_cyl1_Pa": np.linspace(1e5, 3e5, n),
        }
    )
    summary = {
        "autoignition": {
            "enabled": True,
            "histories": {
                "1": {
                    "autoignition_detected": True,
                    "theta_autoignition_deg": 12.0,
                    "theta_deg": [-20.0, 0.0, 20.0],
                    "tau_s": [1e-3, 1e-4, 1e-3],
                    "I": [0.1, 0.8, 1.2],
                }
            },
        }
    }
    payload = build_cycle_plot_payload(df, cfg, cylinder_id=1, summary=summary)
    labels = {e["label"] for e in payload["events"]}
    assert "AI" in labels
    ai = next(e for e in payload["events"] if e["label"] == "AI")
    assert ai["angle_deg"] == pytest.approx(12.0, abs=1e-9)


@pytest.mark.unit
@pytest.mark.skipif(
    not Path("results/ui_run/cycle.csv").exists(),
    reason="no cycle.csv",
)
def test_cycle_plot_payload_ordered() -> None:
    cfg = load_config("config/conventional_engine.yaml")
    df = pd.read_csv("results/ui_run/cycle.csv")
    payload = build_cycle_plot_payload(df, cfg, cylinder_id=1)
    th = np.array(payload["series"]["P_cyl_bar"]["theta_deg"])
    assert th.size > 10
    assert np.all(np.diff(th) >= -1e-9)
    assert payload["events"]
