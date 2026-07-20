"""Smoke test: parallel sweep path runs on ProcessPoolExecutor (Windows spawn-safe)."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from ui.sweep_runner import SweepSpec, run_sweep

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.mark.unit
@pytest.mark.slow
def test_parallel_sweep_two_points(cfg) -> None:
    """Two motored points on 2 workers — validates pickling + Cantera in child processes."""
    df = run_sweep(
        cfg,
        SweepSpec(
            speeds_rpm=[2000.0, 2500.0],
            mdot_o2_g_s=[13.0],
            mode="motored",
            max_cycles=1,
            ca_step_deg=4.0,
            n_workers=2,
        ),
    )
    assert len(df) == 2
    assert set(df["speed_rpm"]) == {2000.0, 2500.0}
