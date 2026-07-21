"""Regression: engine unchanged when autoignition overlay is disabled."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_autoignition_enabled_by_default() -> None:
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    assert cfg.autoignition.enabled is True
    # Motored has no Wiebe burn — L–W must not be armed.
    eng_m = Engine(cfg, mode="motored")
    assert eng_m.autoignition_runtime is None
    # Fired uses Wiebe — L–W is armed when config.enabled.
    eng_f = Engine(cfg, mode="fired")
    assert eng_f.autoignition_runtime is not None


@pytest.mark.unit
def test_motored_never_computes_livengood_wu() -> None:
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    assert cfg.autoignition.enabled is True
    cfg.numerics.max_cycles = 1
    cfg.numerics.ca_step_deg = 4.0
    result = Engine(cfg, mode="motored").run(max_cycles=1, ca_step_deg=4.0, lite_logging=True)
    assert result.summary["autoignition"]["enabled"] is False
    assert result.summary["autoignition"]["config_enabled"] is True
    assert result.summary["autoignition"]["events"] == []
    assert result.summary["autoignition"]["histories"] == {}


@pytest.mark.unit
def test_motored_summary_has_autoignition_block_when_disabled() -> None:
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.autoignition = cfg.autoignition.model_copy(update={"enabled": False})
    cfg.numerics.max_cycles = 1
    cfg.numerics.ca_step_deg = 4.0
    result = Engine(cfg, mode="motored").run(max_cycles=1, ca_step_deg=4.0, lite_logging=True)
    assert "autoignition" in result.summary
    assert result.summary["autoignition"]["enabled"] is False
    assert result.summary["autoignition"]["events"] == []
