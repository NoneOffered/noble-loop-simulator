"""Configuration loading / validation tests (Gate 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from noble_loop.config import SimulatorConfig, load_config


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
@pytest.mark.gate1
def test_load_default_config() -> None:
    """Default YAML must validate and expose SI geometry / 1-3-4-2 phasing."""
    cfg = load_config(CONFIG)
    assert isinstance(cfg, SimulatorConfig)
    assert cfg.engine.firing_order == [1, 3, 4, 2]
    assert cfg.engine.firing_phases_deg[1] == 0.0
    assert cfg.engine.firing_phases_deg[3] == 180.0
    assert cfg.engine.firing_phases_deg[4] == 360.0
    assert cfg.engine.firing_phases_deg[2] == 540.0
    assert cfg.geometry.compression_ratio > 1.0


@pytest.mark.unit
@pytest.mark.gate1
def test_rejects_duplicate_firing_order() -> None:
    """Pydantic must reject a non-permutation firing order."""
    cfg = load_config(CONFIG)
    data = cfg.model_dump()
    data["engine"]["firing_order"] = [1, 1, 4, 2]
    with pytest.raises(ValidationError):
        SimulatorConfig.model_validate(data)
