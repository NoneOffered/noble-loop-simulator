"""Unit tests for Wiebe burn-duration maps on flame-speed axes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.combustion.duration_maps import (
    build_wiebe_duration_map,
    duration_map_to_dataframe,
    export_wiebe_duration_maps,
)
from noble_loop.combustion.flame_speed_lookup import load_flame_speed_table
from noble_loop.plotting import CHARTS


CSV = Path("data/flame_speed/h2_o2_ar_h2o_laminar_flame_speed.csv")


@pytest.mark.unit
@pytest.mark.skipif(not CSV.exists(), reason="flame-speed CSV not present")
def test_duration_map_axes_match_flame_speed_table() -> None:
    table = load_flame_speed_table(CSV)
    m = build_wiebe_duration_map(table, hydrogen_SOC_deg_aTDC=-10.0)
    assert np.allclose(m.X_O2_dry, table.X_O2_dry)
    assert np.allclose(m.X_H2O_wet, table.X_H2O_wet)
    assert m.valid.shape == table.speed.shape
    assert int(m.valid.sum()) == int(table.converged.sum())
    # Faster mixtures → shorter burns (spot-check at dry water=0 row)
    i_w = int(np.argmin(np.abs(m.X_H2O_wet - 0.0)))
    j_lo = int(np.argmin(np.abs(m.X_O2_dry - 0.10)))
    j_hi = int(np.argmin(np.abs(m.X_O2_dry - 0.25)))
    assert m.valid[i_w, j_lo] and m.valid[i_w, j_hi]
    assert m.duration_with_turbulence_deg[i_w, j_hi] < m.duration_with_turbulence_deg[i_w, j_lo]


@pytest.mark.unit
@pytest.mark.skipif(not CSV.exists(), reason="flame-speed CSV not present")
def test_export_writes_png_and_csv(tmp_path: Path) -> None:
    paths = export_wiebe_duration_maps(flame_speed_csv=CSV, out_dir=tmp_path)
    assert paths["contour"].exists()
    assert paths["heatmap"].exists()
    assert paths["compare"].exists()
    assert paths["overlay"].exists()
    assert paths["csv"].exists()
    df = duration_map_to_dataframe(build_wiebe_duration_map(csv_path=CSV))
    assert "burn_duration_deg" in df.columns
    assert "flame_speed_m_per_s" in df.columns


@pytest.mark.unit
def test_nl_ch_23_registered() -> None:
    assert "NL-CH-23" in CHARTS
