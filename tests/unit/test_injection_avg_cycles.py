"""Cycle-averaged injection helpers."""

from __future__ import annotations

import pytest

from noble_loop.injection import average_recycle_flow_samples, mdots_topup_o2_target


@pytest.mark.unit
def test_average_recycle_flow_samples_flow_weighted() -> None:
    samples = [
        (0.01, 0.0, 0.0),
        (0.03, 0.10, 0.02),
        (0.02, 0.05, 0.01),
    ]
    m_avg, y_o2, y_h2 = average_recycle_flow_samples(samples)
    assert m_avg == pytest.approx(0.02, rel=1e-12)
    # flow-weighted: (0.01*0 + 0.03*0.10 + 0.02*0.05) / 0.06
    assert y_o2 == pytest.approx(0.004 / 0.06, rel=1e-12)
    assert y_h2 == pytest.approx(0.0008 / 0.06, rel=1e-12)


@pytest.mark.unit
def test_average_recycle_ignores_zero_flow() -> None:
    m_avg, y_o2, y_h2 = average_recycle_flow_samples([(0.0, 0.5, 0.1), (0.02, 0.1, 0.0)])
    assert m_avg == pytest.approx(0.01, rel=1e-12)
    assert y_o2 == pytest.approx(0.1, rel=1e-12)
    assert y_h2 == pytest.approx(0.0, rel=1e-12)


@pytest.mark.unit
def test_cycle_avg_topup_matches_direct_call() -> None:
    samples = [(0.02, 0.05, 0.01)] * 5
    m_avg, y_o2, y_h2 = average_recycle_flow_samples(samples)
    mh, mo = mdots_topup_o2_target(m_avg, y_o2, 0.20, y_h2_recycle=y_h2)
    mh2, mo2 = mdots_topup_o2_target(0.02, 0.05, 0.20, y_h2_recycle=0.01)
    assert mh == pytest.approx(mh2)
    assert mo == pytest.approx(mo2)
