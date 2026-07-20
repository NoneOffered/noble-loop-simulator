"""Hot-start snapshot save / load smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine
from noble_loop.hot_start import (
    HotStartMismatch,
    apply_snapshot_to_engine,
    capture_engine_snapshot,
    load_snapshot,
    save_snapshot,
    try_apply_hot_start,
    validate_snapshot_layout,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


def _short_cfg(*, max_cycles: int = 2, ca_step: float = 4.0):
    cfg = load_config(CONFIG)
    cfg.numerics = cfg.numerics.model_copy(
        update={
            "max_cycles": max_cycles,
            "ca_step_deg": ca_step,
            "stop_on_convergence": False,
            "save_hot_start": True,
        }
    )
    cfg.valve_timing_opt = cfg.valve_timing_opt.model_copy(update={"enabled": False})
    return cfg


@pytest.mark.unit
def test_hot_start_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = _short_cfg(max_cycles=2)
    eng = Engine(cfg, mode="fired")
    result = eng.run(max_cycles=2, ca_step_deg=4.0, lite_logging=True)
    assert result.cycles_run == 2

    snap = capture_engine_snapshot(eng)
    assert snap["version"] == 1
    assert "intake_manifold" in snap
    assert len(snap["cylinders"]) == cfg.engine.n_cylinders
    assert "intake_pressure_Pa" in snap  # valve-timing thermo keys

    path = tmp_path / "hot_start_state.json"
    save_snapshot(path, snap)
    loaded = load_snapshot(path)
    assert loaded["n_cylinders"] == snap["n_cylinders"]

    eng2 = Engine(cfg, mode="fired")
    kind = apply_snapshot_to_engine(eng2, loaded)
    assert kind == "full"
    assert abs(eng2.intake_manifold.mass_kg - eng.intake_manifold.mass_kg) < 1e-9

    result2 = eng2.run(
        max_cycles=2,
        ca_step_deg=4.0,
        lite_logging=True,
        initial_state=loaded,
    )
    assert result2.cycles_run == 2
    assert result2.summary.get("hot_start_snapshot")


@pytest.mark.unit
def test_hot_start_species_mismatch_falls_back(tmp_path: Path) -> None:
    cfg = _short_cfg(max_cycles=1)
    eng = Engine(cfg, mode="motored")
    snap = capture_engine_snapshot(eng)
    snap["tracked_species"] = list(snap["tracked_species"]) + ["FAKE_SPECIES_XYZ"]

    eng2 = Engine(cfg, mode="motored")
    with pytest.raises(HotStartMismatch, match="tracked_species"):
        validate_snapshot_layout(eng2, snap)

    ok, msg = try_apply_hot_start(eng2, initial_state=snap)
    assert ok is False
    assert "rejected" in msg or "mismatch" in msg.lower()

    # Cold start still runs
    r = eng2.run(max_cycles=1, ca_step_deg=4.0, lite_logging=True)
    assert r.cycles_run == 1


@pytest.mark.unit
def test_hot_start_path_via_config(tmp_path: Path) -> None:
    cfg = _short_cfg(max_cycles=2)
    eng = Engine(cfg, mode="fired")
    eng.run(max_cycles=2, ca_step_deg=4.0, lite_logging=True)
    path = tmp_path / "hs.json"
    save_snapshot(path, capture_engine_snapshot(eng))

    cfg2 = _short_cfg(max_cycles=2)
    cfg2.numerics = cfg2.numerics.model_copy(update={"hot_start_path": str(path)})
    eng2 = Engine(cfg2, mode="fired")
    r = eng2.run(max_cycles=2, ca_step_deg=4.0, lite_logging=True)
    assert r.cycles_run == 2
