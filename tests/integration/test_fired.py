"""Gate 5: Wiebe fired coupling smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
@pytest.mark.gate5
def test_fired_wiebe_runs_finite() -> None:
    """Fired placeholder must produce finite states and consume fuel.

    Not a combustion-validation test — software coupling only.
    """
    cfg = load_config(ROOT / "config" / "conventional_engine.yaml")
    cfg.numerics.max_cycles = 3
    cfg.numerics.ca_step_deg = 2.0
    cfg.numerics.convergence_rel_tol = 5e-2
    result = Engine(cfg, mode="fired").run(max_cycles=3, ca_step_deg=2.0)
    for c in result.cylinders:
        assert np.all(np.isfinite(c.history["P"]))
        assert np.all(np.asarray(c.history["P"]) > 0)
    # Peak pressure should exceed motored ambient scale after heat release overwrite
    pmax = max(max(c.history["P"]) for c in result.cylinders)
    assert pmax > 5e5
