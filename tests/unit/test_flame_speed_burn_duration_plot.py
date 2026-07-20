"""Per-cycle laminar flame speed / burn-duration diagnostic export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from noble_loop.diagnostics import (
    plot_flame_speed_burn_duration,
    plot_wiebe_mfb,
    resolve_run_wiebe_params,
    write_combustion_vs_cycle_csv,
)
from noble_loop.plotting import CHART_BY_FILENAME


def _fake_result(hist: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(
        convergence_history=hist,
        summary={"convergence_history": hist},
        cfg=None,
    )


def test_chart_id_registered() -> None:
    assert CHART_BY_FILENAME["flame_speed_burn_duration.png"] == "NL-CH-21"


def test_plot_and_csv(tmp_path: Path) -> None:
    hist = [
        {
            "cycle": 1,
            "combustion_events": 4,
            "laminar_flame_speed_m_per_s": 1.2,
            "burn_duration_deg": 18.0,
            "SL_cyl1_m_per_s": 1.1,
            "SL_cyl2_m_per_s": 1.3,
            "burn_duration_cyl1_deg": 17.0,
            "burn_duration_cyl2_deg": 19.0,
        },
        {
            "cycle": 2,
            "combustion_events": 4,
            "laminar_flame_speed_m_per_s": 1.25,
            "burn_duration_deg": 17.5,
            "SL_cyl1_m_per_s": 1.2,
            "SL_cyl2_m_per_s": 1.3,
            "burn_duration_cyl1_deg": 17.0,
            "burn_duration_cyl2_deg": 18.0,
        },
    ]
    result = _fake_result(hist)
    png = tmp_path / "flame_speed_burn_duration.png"
    plot_flame_speed_burn_duration(result, png)
    assert png.is_file() and png.stat().st_size > 0

    csv_path = write_combustion_vs_cycle_csv(result, tmp_path / "combustion_vs_cycle.csv")
    assert csv_path is not None and csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert list(df["cycle"]) == [1, 2]
    assert "laminar_flame_speed_m_per_s" in df.columns
    assert "burn_duration_deg" in df.columns


def test_plot_duration_only(tmp_path: Path) -> None:
    hist = [
        {"cycle": 1, "burn_duration_deg": 40.0, "laminar_flame_speed_m_per_s": float("nan")},
        {"cycle": 2, "burn_duration_deg": 40.0, "laminar_flame_speed_m_per_s": float("nan")},
    ]
    png = tmp_path / "dur_only.png"
    plot_flame_speed_burn_duration(_fake_result(hist), png)
    assert png.is_file()


def test_resolve_run_wiebe_uses_last_cycle() -> None:
    hist = [
        {"cycle": 1, "soc_deg": -10.0, "burn_duration_deg": 40.0, "combustion_events": 4},
        {
            "cycle": 2,
            "soc_deg": -8.0,
            "burn_duration_deg": 12.5,
            "combustion_events": 4,
            "fuel_consumed_kg": 4.0e-5,
        },
    ]
    cfg = SimpleNamespace(
        combustion_placeholder=SimpleNamespace(
            resolved_soc_deg_aTDC=lambda: -10.0,
            duration_deg=40.0,
            wiebe_a=5.0,
            wiebe_m=2.0,
            combustion_efficiency=0.98,
            LHV_J_per_kg=120e6,
            combustion_duration_model="hydrogen_scaled_wiebe",
            equivalence_ratio=1.0,
            stoichiometric_AFR=8.0,
        ),
        engine=SimpleNamespace(n_cylinders=4),
    )
    wp = resolve_run_wiebe_params(cfg=cfg, summary={"convergence_history": hist})
    assert wp["param_source"] == "last_cycle_mean"
    assert wp["soc_deg"] == -8.0
    assert wp["duration_deg"] == 12.5
    assert wp["combustion_duration_model"] == "hydrogen_scaled_wiebe"
    assert abs(wp["fuel_mass_kg"] - 1.0e-5) < 1e-12


def test_wiebe_plot_as_run(tmp_path: Path) -> None:
    png = tmp_path / "wiebe_mfb.png"
    plot_wiebe_mfb(
        wiebe_a=5.0,
        wiebe_m=2.0,
        soc_deg=-8.0,
        duration_deg=12.5,
        output_path=png,
        param_source="last_cycle_mean",
        combustion_duration_model="hydrogen_scaled_wiebe",
        title_note="cycle 2",
    )
    assert png.is_file()
    meta = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["as_run"] is True
    assert meta["prescribed_duration_deg"] == 12.5
    assert meta["soc_deg"] == -8.0
    assert meta["param_source"] == "last_cycle_mean"
