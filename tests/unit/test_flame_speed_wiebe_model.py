"""Unit tests for flame-speed-corrected Wiebe closed-cycle model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noble_loop.closed_cycle.base import EngineGeometryView, IVCState
from noble_loop.closed_cycle.wiebe import (
    FlameSpeedWiebeClosedCycleModel,
    SimpleWiebeClosedCycleModel,
)
from noble_loop.combustion.flame_speed_lookup import (
    GasolineReferenceConditions,
    charge_lookup_axes_from_mole_fractions,
)
from noble_loop.config import load_config
from noble_loop.engine import Engine
from noble_loop.thermo import ThermoBackend

REPO = Path(__file__).resolve().parents[2]
TABLE_CSV = REPO / "data" / "flame_speed" / "h2_o2_ar_h2o_laminar_flame_speed.csv"
MECH = REPO / "mechanisms" / "burke_h2" / "burke_h2_AR.yaml"


def _synthetic_table(path: Path) -> Path:
    rows = []
    for x_o2 in (0.10, 0.20, 0.30):
        for x_w in (0.00, 0.10, 0.20):
            # Default: fast H2 mixtures (Su > gasoline 0.40 m/s)
            su = 10.0 * x_o2 + 2.0 * x_w
            # Slow diluted corner: SL < gasoline reference
            if abs(x_o2 - 0.10) < 1e-15 and abs(x_w - 0.20) < 1e-15:
                su = 0.20
            rows.append(
                {
                    "temperature_K": 298.15,
                    "pressure_Pa": 101325.0,
                    "equivalence_ratio": 1.0,
                    "X_O2_dry": x_o2,
                    "X_H2O_wet": x_w,
                    "X_H2": (1.0 - x_w) * 2.0 * x_o2,
                    "X_O2": (1.0 - x_w) * x_o2,
                    "X_Ar": (1.0 - x_w) * (1.0 - 3.0 * x_o2),
                    "X_H2O": x_w,
                    "flame_speed_m_per_s": su,
                    "converged": True,
                    "mechanism": "synthetic",
                    "transport_model": "multicomponent",
                    "error_message": "",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _ivc_state(
    *,
    X: dict[str, float],
    engine_speed_rpm: float = 1500.0,
    backend: ThermoBackend,
) -> IVCState:
    st = backend.set_TPX(400.0, 1.5e5, X, basis="mole")
    V = 4.0e-4
    mass = st.density * V
    masses = {sp: mass * y for sp, y in st.Y.items()}
    return IVCState(
        cylinder_id=1,
        mass_kg=mass,
        species_masses_kg=masses,
        volume_m3=V,
        pressure_Pa=st.P,
        temperature_K=st.T,
        total_internal_energy_J=st.u * mass,
        engine_speed_rpm=engine_speed_rpm,
        ivc_deg_local=210.0,
        evo_deg_local=490.0,
        geometry=EngineGeometryView(
            bore_m=0.086,
            stroke_m=0.086,
            conrod_m=0.1435,
            compression_ratio=10.0,
        ),
    )


@pytest.mark.unit
def test_charge_lookup_axes_always_stoich() -> None:
    # Already stoich: X_O2_dry = X_O2 / dry = 0.2
    x_o2_dry, x_w, warn = charge_lookup_axes_from_mole_fractions(
        {"H2": 0.36, "O2": 0.18, "AR": 0.36, "H2O": 0.10}
    )
    assert x_w == pytest.approx(0.10)
    assert x_o2_dry == pytest.approx(0.20)
    assert warn == ""

    # Off-stoich charge: still map via argon dilution at φ=1
    # dry Ar = 0.4/1.0 = 0.4 → X_O2_dry = (1-0.4)/3 = 0.2
    x_o2_dry2, x_w2, warn2 = charge_lookup_axes_from_mole_fractions(
        {"H2": 0.50, "O2": 0.10, "AR": 0.40}
    )
    assert x_w2 == pytest.approx(0.0)
    assert x_o2_dry2 == pytest.approx(0.20)
    assert "phi=" in warn2.lower()


@pytest.mark.unit
def test_flame_speed_wiebe_shorter_than_fixed_for_fast_h2(tmp_path: Path) -> None:
    if not MECH.is_file():
        pytest.skip("mechanism missing")
    csv = _synthetic_table(tmp_path / "table.csv")
    backend = ThermoBackend(str(MECH))
    # Dry X_O2=0.20, w=0 → Su=2.0 m/s > 0.40 → shorter burn
    X = {"H2": 0.4, "O2": 0.2, "AR": 0.4}
    ivc = _ivc_state(X=X, backend=backend)

    fixed = SimpleWiebeClosedCycleModel(
        backend, duration_deg=40.0, fuel_species="H2", ca_step_deg=2.0
    )
    fs = FlameSpeedWiebeClosedCycleModel(
        backend,
        flame_speed_table_csv=csv,
        gasoline=GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=0.40,
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        duration_deg=40.0,
        fuel_species="H2",
        ca_step_deg=2.0,
        alpha=0.7,
    )
    evo_fixed = fixed.integrate(ivc)
    evo_fs = fs.integrate(ivc)

    assert fs.lookup_count == 1
    assert fs.last_duration_correction is not None
    assert fs.last_duration_correction.hydrogen_mixture_flame_speed_m_per_s == pytest.approx(2.0)
    assert evo_fs.diagnostic_limits["duration_deg"] < evo_fixed.diagnostic_limits["duration_deg"]
    assert evo_fs.diagnostic_limits["model"] == "hydrogen_scaled_wiebe_mfb"
    assert evo_fs.diagnostic_limits["flame_speed_factor"] == pytest.approx((0.40 / 2.0) ** 0.7)
    assert "turbulence_duration_factor" in evo_fs.diagnostic_limits


@pytest.mark.unit
def test_flame_speed_wiebe_longer_for_slow_diluted_mixture(tmp_path: Path) -> None:
    if not MECH.is_file():
        pytest.skip("mechanism missing")
    csv = _synthetic_table(tmp_path / "table.csv")
    backend = ThermoBackend(str(MECH))
    # Axes: dry O2=0.10, water=0.20 → Su=0.20 < 0.40
    X = {"H2": 0.16, "O2": 0.08, "AR": 0.56, "H2O": 0.20}
    ivc = _ivc_state(X=X, backend=backend)
    fs = FlameSpeedWiebeClosedCycleModel(
        backend,
        flame_speed_table_csv=csv,
        gasoline=GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=0.40,
            gasoline_reference_combustion_duration_degCA=40.0,
            gasoline_reference_speed_rpm=2000.0,
        ),
        duration_deg=40.0,
        fuel_species="H2",
        ca_step_deg=2.0,
        alpha=0.7,
        max_duration_degCA=200.0,
    )
    evo = fs.integrate(ivc)
    assert evo.diagnostic_limits["duration_deg"] > 40.0
    assert evo.diagnostic_limits["SL_hydrogen_ambient_m_per_s"] == pytest.approx(0.20)


@pytest.mark.unit
def test_flame_speed_lookup_once_per_integrate_not_per_ca_step(tmp_path: Path) -> None:
    if not MECH.is_file():
        pytest.skip("mechanism missing")
    csv = _synthetic_table(tmp_path / "table.csv")
    backend = ThermoBackend(str(MECH))
    X = {"H2": 0.4, "O2": 0.2, "AR": 0.4}
    ivc = _ivc_state(X=X, backend=backend)
    fs = FlameSpeedWiebeClosedCycleModel(
        backend,
        flame_speed_table_csv=csv,
        duration_deg=40.0,
        fuel_species="H2",
        ca_step_deg=1.0,  # many CA steps
    )
    fs.integrate(ivc)
    assert fs.lookup_count == 1
    fs.integrate(ivc)
    assert fs.lookup_count == 2  # one per combustion event


@pytest.mark.unit
def test_engine_builds_flame_speed_wiebe_from_config(tmp_path: Path) -> None:
    if not TABLE_CSV.is_file():
        pytest.skip("full flame-speed table not generated")
    cfg_path = REPO / "config" / "conventional_engine.yaml"
    cfg = load_config(cfg_path)
    # pydantic model may be frozen-ish — use model_copy
    cfg = cfg.model_copy(
        update={
            "combustion_placeholder": cfg.combustion_placeholder.model_copy(
                update={
                    "combustion_duration_model": "hydrogen_scaled_wiebe",
                    "flame_speed_table_csv": str(TABLE_CSV),
                }
            )
        }
    )
    eng = Engine(cfg, mode="fired")
    assert isinstance(eng.closed_cycle, FlameSpeedWiebeClosedCycleModel)
    assert eng.cfg.combustion_placeholder.combustion_duration_model == "hydrogen_scaled_wiebe"
