"""Crank-phasing and valve-event unit tests.

Physical / scheduling properties verified: firing-order uniqueness, 180°
spacing, four strokes per cylinder, crank-pair piston relationship, and that
valve / combustion events are scheduled on *local* cylinder angle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.crankshaft import STROKE_NAMES, Crankshaft
from noble_loop.diagnostics import plot_four_cylinder_event_diagram
from noble_loop.geometry import CylinderGeometry
from noble_loop.valve import Valve, is_angle_in_open_interval


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def crank(cfg) -> Crankshaft:
    c = Crankshaft.from_config(cfg.engine)
    c.validate_firing_order()
    return c


@pytest.mark.unit
@pytest.mark.gate1
def test_firing_order_contains_each_cylinder_once(crank: Crankshaft) -> None:
    """Firing order must be a permutation of {1,2,3,4}."""
    assert sorted(crank.firing_order) == [1, 2, 3, 4]
    assert len(set(crank.firing_order)) == 4


@pytest.mark.unit
@pytest.mark.gate1
def test_four_firing_events_in_720(crank: Crankshaft) -> None:
    """Exactly four firing TDCs occur in one 720° cycle."""
    events = crank.firing_event_globals()
    assert len(events) == 4
    assert [e[0] for e in events] == [1, 3, 4, 2]
    assert [e[1] for e in events] == [0.0, 180.0, 360.0, 540.0]


@pytest.mark.unit
@pytest.mark.gate1
def test_consecutive_firings_180_deg_apart(crank: Crankshaft) -> None:
    """For evenly spaced I4, each consecutive firing interval is exactly 180°."""
    intervals = crank.consecutive_firing_intervals_deg()
    assert intervals == pytest.approx([180.0, 180.0, 180.0, 180.0], abs=1e-12)


@pytest.mark.unit
@pytest.mark.gate1
def test_each_cylinder_has_four_strokes(crank: Crankshaft) -> None:
    """Each cylinder visits intake, compression, expansion and exhaust once per 720°."""
    for cyl in (1, 2, 3, 4):
        strokes = crank.strokes_present_in_cycle(cyl)
        assert strokes == set(STROKE_NAMES)


@pytest.mark.unit
@pytest.mark.gate1
def test_crank_paired_piston_positions(cfg, crank: Crankshaft) -> None:
    """Cylinders 1↔4 and 2↔3: phases differ by 360°, so local angles coincide
    at global θ and θ+360, hence identical piston displacement.

    Independent check: φ_4 − φ_1 = 360, so
    local_1(θ) = θ, local_4(θ) = θ − 360 ≡ θ (mod 720) only when comparing
    local_1(θ) with local_4(θ+360)? Actually:
      local_1(θ) = θ mod 720
      local_4(θ) = (θ − 360) mod 720
    so local_1(θ) == local_4(θ + 360). Same for 2↔3.
    """
    geom = CylinderGeometry.from_config(cfg.geometry)
    for a, b in ((1, 4), (2, 3)):
        assert abs(crank.firing_phases_deg[b] - crank.firing_phases_deg[a]) == pytest.approx(360.0)
        assert crank.crank_pair_of(a) == b
        thetas = np.linspace(0.0, 720.0, 145, endpoint=False)
        for th in thetas:
            loc_a = float(crank.local_angle(a, th))
            loc_b = float(crank.local_angle(b, th + 360.0))
            assert loc_a == pytest.approx(loc_b, abs=1e-12)
            va = float(geom.volume(loc_a))
            vb = float(geom.volume(loc_b))
            assert va == pytest.approx(vb, rel=1e-14)


@pytest.mark.unit
@pytest.mark.gate1
def test_valve_and_combustion_use_local_not_global(cfg, crank: Crankshaft) -> None:
    """IVO occurs at the configured *local* angle; global = (local + phase) mod 720.

    For cylinder 3 (phase 180°), configured IVO=350° local ⇒ global IVO=530°.
    Verified by evaluating is_open on local angle only, not global.
    """
    iv = Valve.from_config("intake", cfg.valves.intake)
    # Cylinder 1 at global 350°: local=350 → IVO boundary, should be open
    assert float(crank.local_angle(1, 350.0)) == pytest.approx(350.0)
    assert iv.is_open(float(crank.local_angle(1, 350.0)))
    # Same global 350° on cylinder 3: local = (350-180)=170 → intake closed
    local_3 = float(crank.local_angle(3, 350.0))
    assert local_3 == pytest.approx(170.0)
    assert not iv.is_open(local_3)
    # Cylinder 3 reaches its local IVO at global 350+180=530
    assert float(crank.local_angle(3, 530.0)) == pytest.approx(350.0)
    assert iv.is_open(float(crank.local_angle(3, 530.0)))

    # Combustion / firing TDC is local 0, not a fixed global angle
    for cyl, phase in crank.firing_phases_deg.items():
        assert float(crank.local_angle(cyl, phase)) == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.gate1
def test_valve_area_zero_outside_open_interval(cfg) -> None:
    """Effective area is identically zero at and outside the closed interval."""
    ex = Valve.from_config("exhaust", cfg.valves.exhaust)
    # Closed just before EVO and at/after EVC
    assert ex.effective_area(cfg.valves.exhaust.open_deg - 1.0) == 0.0
    assert ex.effective_area(cfg.valves.exhaust.close_deg) == 0.0
    assert ex.effective_area(cfg.valves.exhaust.close_deg + 1.0) == 0.0
    assert ex.is_open(cfg.valves.exhaust.open_deg)
    assert ex.effective_area(0.5 * (cfg.valves.exhaust.open_deg + cfg.valves.exhaust.close_deg)) > 0.0


@pytest.mark.unit
@pytest.mark.gate1
def test_valve_event_crossing_720_boundary() -> None:
    """A valve that opens at 700° and closes at 20° must be open across 0°."""
    assert is_angle_in_open_interval(710.0, 700.0, 20.0)
    assert is_angle_in_open_interval(0.0, 700.0, 20.0)
    assert is_angle_in_open_interval(10.0, 700.0, 20.0)
    assert not is_angle_in_open_interval(20.0, 700.0, 20.0)  # closing instant closed
    assert not is_angle_in_open_interval(100.0, 700.0, 20.0)
    v = Valve(
        name="wrap",
        open_deg=700.0,
        close_deg=20.0,
        max_lift_m=0.01,
        diameter_m=0.03,
    )
    assert v.lift(0.0) > 0.0
    assert v.lift(100.0) == 0.0


@pytest.mark.unit
@pytest.mark.gate1
def test_event_diagram_artefact(cfg, tmp_path: Path) -> None:
    """Required Gate 1 artefact: 720° four-cylinder event plot is written."""
    out = tmp_path / "events.png"
    path = plot_four_cylinder_event_diagram(cfg, out)
    assert path.exists()
    assert path.stat().st_size > 1000
