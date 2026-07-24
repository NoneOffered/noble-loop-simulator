"""Tests for on-demand optimisation sample crank-angle archives."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.optimisation.schema import FeasibilityClass, SampleCase
from noble_loop.optimisation.service import (
    create_study,
    sample_case_dir,
    sample_cycle_status,
    save_study,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.mark.unit
def test_sample_cycle_status_missing_and_cached(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    study = create_study(cfg=cfg, name="CA cache", repo_root=tmp_path)
    case = SampleCase(
        case_id="opt_00001_deadbeef01",
        input_hash="deadbeef01",
        speed_rpm=2000.0,
        load_value=8.0,
        decision={"spark_timing_deg_aTDC": -10.0},
        status=FeasibilityClass.FEASIBLE,
        outputs={"eta_brake_thermal": 0.35, "P_peak_bar": 55.0},
    )
    study.samples = [case]
    save_study(study, tmp_path)

    st = sample_cycle_status(study, case.case_id, repo_root=tmp_path)
    assert st["available"] is False
    assert st["case"]["case_id"] == case.case_id
    assert "cases" in st["out_dir"].replace("\\", "/")

    out = sample_case_dir(study.study_id, case.case_id, tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cycle.csv").write_text("theta_global_deg,P_cyl1_Pa\n0,1e5\n", encoding="utf-8")

    st2 = sample_cycle_status(study, case.case_id, repo_root=tmp_path)
    assert st2["available"] is True
    assert st2["from_cache"] is True
