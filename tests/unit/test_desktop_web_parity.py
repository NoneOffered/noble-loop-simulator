"""Tests for desktop catalog / KPI / sweep helpers aligned with the web UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.desktop.catalog import (
    DEFAULT_CYCLE_PLOT_IDS,
    available_catalog_ids,
    build_catalog_payload,
    build_selected_catalog_charts,
)
from noble_loop.desktop.kpis import dashboard_kpis
from noble_loop.desktop.sweep_view import build_sweep_charts, load_sweep_csv

ROOT = Path(__file__).resolve().parents[2]
UI_RUN = ROOT / "results" / "ui_run"
SWEEP_CSV = ROOT / "results" / "sweeps" / "parameter_sweep.csv"
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
@pytest.mark.skipif(not (UI_RUN / "cycle.csv").is_file(), reason="no ui_run results")
def test_catalog_builds_web_aligned_plots():
    payload = build_catalog_payload(UI_RUN, cylinder_id=1, config_path=CONFIG)
    assert payload is not None
    avail = available_catalog_ids(payload)
    assert "P_cyl" in avail
    assert "T_zones" in avail or "T_cyl" in avail
    charts = build_selected_catalog_charts(
        UI_RUN,
        list(DEFAULT_CYCLE_PLOT_IDS),
        cylinder_id=1,
        config_path=CONFIG,
    )
    assert charts
    # Event markers present when config resolves.
    assert any(c.events for c in charts)


@pytest.mark.unit
@pytest.mark.skipif(not (UI_RUN / "engine_performance.json").is_file(), reason="no performance json")
def test_dashboard_kpis_match_web_set():
    items = dashboard_kpis(UI_RUN)
    labels = [i.label for i in items]
    assert "Indicated power" in labels
    assert "ηᵢ" in labels
    assert "P_max" in labels


@pytest.mark.unit
@pytest.mark.skipif(not SWEEP_CSV.is_file(), reason="no sweep csv")
def test_sweep_charts_from_csv():
    df = load_sweep_csv(SWEEP_CSV)
    assert df is not None and not df.empty
    charts = build_sweep_charts(
        df,
        ["indicated_power_kW", "IMEP_bar_mean", "eta_indicated_thermal"],
    )
    assert len(charts) >= 2
    assert charts[0].series and charts[0].series[0].x.size >= 2
