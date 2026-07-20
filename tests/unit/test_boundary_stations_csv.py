"""Boundary-station CSV export (gas-path P/T/Y)."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.diagnostics import write_boundary_stations_csv
from noble_loop.engine import Engine
from ui.sweep_runner import apply_operating_point

CONFIG = Path(__file__).resolve().parents[2] / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_boundary_stations_csv_columns(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0, max_cycles=2)
    result = Engine(pt, mode="fired").run(max_cycles=2, ca_step_deg=4.0)
    assert result.boundary_history is not None
    assert result.boundary_history.get("theta")

    out = tmp_path / "boundary_stations.csv"
    write_boundary_stations_csv(result, out)
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    for port in ("im_in", "im_out", "int_run_out_cyl1", "cyl_out_cyl1", "exh_run_out_cyl1", "em_out", "cd_out"):
        assert f"P_{port}_Pa" in header
        assert f"T_{port}_K" in header
        assert f"mdot_{port}_kg_s" in header
        assert f"Y_{port}_H2O" in header or "Y_" in header
    assert "theta_global_deg" in header


@pytest.mark.unit
def test_boundary_station_means_table(tmp_path: Path) -> None:
    from noble_loop.diagnostics import boundary_station_means, write_boundary_station_means_csv

    cfg = load_config(CONFIG)
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0, max_cycles=2)
    result = Engine(pt, mode="fired").run(max_cycles=2, ca_step_deg=4.0)
    rows = boundary_station_means(result)
    assert len(rows) >= 7
    labels = {r["label"] for r in rows}
    assert "into IM" in labels
    assert "out of condenser" in labels
    out = tmp_path / "boundary_station_means.csv"
    write_boundary_station_means_csv(rows, out)
    text = out.read_text(encoding="utf-8")
    assert "P_mean_bar" in text
    assert "Y_H2O" in text or "Y_AR" in text
