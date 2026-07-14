"""Geometry unit tests — exact slider-crank identities.

Physical property verified: TDC/BDC volumes, displacement, positivity,
720° periodicity of volume relative to crank kinematics, and agreement of
analytical dV/dθ with a centred finite-difference reference that does not
reuse the production derivative formula.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noble_loop.config import load_config
from noble_loop.engine import Engine
from noble_loop.geometry import CylinderGeometry


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.fixture(scope="module")
def geom() -> CylinderGeometry:
    cfg = load_config(CONFIG)
    return CylinderGeometry.from_config(cfg.geometry)


@pytest.mark.unit
@pytest.mark.gate1
def test_tdc_volume_equals_clearance(geom: CylinderGeometry) -> None:
    """At firing TDC (θ=0), V must equal clearance volume V_c = V_d/(r−1)."""
    B, S, r = geom.bore_m, geom.stroke_m, geom.compression_ratio
    # Hand calculation of V_d and V_c (independent of CylinderGeometry.volume)
    V_d = 0.25 * np.pi * B**2 * S
    V_c_expected = V_d / (r - 1.0)
    assert geom.volume_tdc() == pytest.approx(V_c_expected, rel=0.0, abs=1e-16)
    assert geom.clearance_volume_m3 == pytest.approx(V_c_expected, rel=0.0, abs=1e-16)


@pytest.mark.unit
@pytest.mark.gate1
def test_bdc_volume_equals_clearance_plus_swept(geom: CylinderGeometry) -> None:
    """At BDC (θ=180°), V = V_c + V_d exactly for the slider-crank identity."""
    B, S, r = geom.bore_m, geom.stroke_m, geom.compression_ratio
    V_d = 0.25 * np.pi * B**2 * S
    V_c = V_d / (r - 1.0)
    expected = V_c + V_d
    # Analytical check: s(180°) = 2R = S, so V = V_c + A*S = V_c + V_d
    assert geom.volume_bdc() == pytest.approx(expected, rel=1e-15, abs=0.0)


@pytest.mark.unit
@pytest.mark.gate1
def test_total_displacement_four_cylinders() -> None:
    """Engine displacement = 4 × per-cylinder swept volume."""
    cfg = load_config(CONFIG)
    engine = Engine(cfg)
    V_d_one = 0.25 * np.pi * cfg.geometry.bore_m**2 * cfg.geometry.stroke_m
    assert engine.total_displacement_m3 == pytest.approx(4.0 * V_d_one, rel=1e-15)


@pytest.mark.unit
@pytest.mark.gate1
def test_volume_periodic_over_720(geom: CylinderGeometry) -> None:
    """Piston kinematics are 360°-periodic; volumes at θ and θ+720 must match.

    Tolerance: abs 1e-15 m³ — floating-point round-trip of mod/trig only.
    """
    angles = np.array([0.0, 37.5, 90.0, 180.0, 270.0, 405.0, 540.0, 630.0])
    v0 = geom.volume(angles)
    v1 = geom.volume(angles + 720.0)
    np.testing.assert_allclose(v0, v1, rtol=0.0, atol=1e-15)


@pytest.mark.unit
@pytest.mark.gate1
def test_dV_dtheta_matches_centred_finite_difference(geom: CylinderGeometry) -> None:
    """Analytical dV/dθ_deg vs independent centred FD of V(θ).

    FD: (V(θ+h) − V(θ−h)) / (2h), h = 1e-4 deg.
    Expected agreement ~ O(h²) of V's smooth curvature. Tolerance rel=1e-6
    chosen from O(h²)≈1e-8 scaled by a safety margin for trig cancellation
    near TDC where dV/dθ → 0 (absolute tol used near zeros).
    """
    h = 1.0e-4
    thetas = np.array([5.0, 30.0, 60.0, 90.0, 120.0, 150.0, 175.0])
    for th in thetas:
        dV_ana = float(geom.dvolume_dtheta_deg(th))
        dV_fd = (float(geom.volume(th + h)) - float(geom.volume(th - h))) / (2.0 * h)
        # Near zero derivative use absolute; elsewhere relative
        scale = max(abs(dV_fd), 1e-10)
        assert abs(dV_ana - dV_fd) / scale < 1e-6


@pytest.mark.unit
@pytest.mark.gate1
def test_volumes_always_positive(geom: CylinderGeometry) -> None:
    """Cylinder volume must remain strictly positive over a full 720° cycle."""
    th = np.linspace(0.0, 720.0, 2881)
    vols = np.asarray(geom.volume(th), dtype=float)
    assert np.all(vols > 0.0)
    assert float(np.min(vols)) == pytest.approx(geom.clearance_volume_m3, rel=1e-12)
