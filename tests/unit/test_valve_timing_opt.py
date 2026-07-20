"""Unit tests for IVC/EVO efficiency seeker."""

from __future__ import annotations

import pytest

from noble_loop.valve_timing_opt import (
    ValveTimingOptimizer,
    eta_window_stats,
    improvement_margin,
    significant_improvement,
)


@pytest.mark.unit
def test_eta_window_stats_scatter() -> None:
    mean, scatter = eta_window_stats([0.30, 0.32, 0.31])
    assert mean == pytest.approx(0.31)
    assert scatter > 0.0
    mean1, scatter1 = eta_window_stats([0.40])
    assert mean1 == pytest.approx(0.40)
    assert scatter1 == pytest.approx(0.0)


@pytest.mark.unit
def test_improvement_margin_uses_max_of_tol_and_scatter() -> None:
    assert improvement_margin(1e-4, 0.0, 1.0) == pytest.approx(1e-4)
    assert improvement_margin(1e-4, 0.01, 1.0) == pytest.approx(0.01)
    assert improvement_margin(1e-4, 0.01, 2.0) == pytest.approx(0.02)


@pytest.mark.unit
def test_significant_improvement_noise_band() -> None:
    # Tiny gain inside scatter band → reject
    assert not significant_improvement(
        0.301, 0.300, accept_tol=1e-4, scatter=0.005, scatter_k=1.0
    )
    # Gain above band → accept
    assert significant_improvement(
        0.310, 0.300, accept_tol=1e-4, scatter=0.005, scatter_k=1.0
    )


@pytest.mark.unit
def test_warmup_ignores_first_n_cycles() -> None:
    opt = ValveTimingOptimizer(
        enabled=True,
        warmup_cycles=2,
        average_cycles=2,
        step_deg=2.0,
        initial_ivc_deg=570.0,
        initial_evo_deg=150.0,
    )
    assert opt.observe(1, 0.30) is None
    assert opt.observe(2, 0.31) is None  # still warmup (≤2)
    assert opt.observe(3, 0.32) is None  # first post-warmup sample
    moved = opt.observe(4, 0.32)  # second sample → baseline + first probe
    assert moved is not None
    assert moved[0] == pytest.approx(572.0)
    assert moved[1] == pytest.approx(150.0)


@pytest.mark.unit
def test_seeker_accepts_improving_ivc() -> None:
    opt = ValveTimingOptimizer(
        enabled=True,
        warmup_cycles=1,
        average_cycles=2,
        step_deg=2.0,
        min_step_deg=0.5,
        accept_tol=1e-4,
        scatter_k=0.0,  # pure tol for deterministic unit test
        initial_ivc_deg=570.0,
        initial_evo_deg=150.0,
        ivc_min_deg=540.0,
        ivc_max_deg=600.0,
    )
    assert opt.observe(1, 0.30) is None  # warmup
    assert opt.observe(2, 0.40) is None
    moved = opt.observe(3, 0.40)
    assert moved is not None
    ivc1, evo1 = moved
    assert evo1 == pytest.approx(150.0)
    assert ivc1 == pytest.approx(572.0)

    assert opt.observe(4, 0.45) is None
    moved2 = opt.observe(5, 0.45)
    assert moved2 is not None
    ivc2, evo2 = moved2
    assert ivc2 == pytest.approx(572.0)
    assert evo2 == pytest.approx(152.0)


@pytest.mark.unit
def test_seeker_rejects_noise_scale_gain() -> None:
    """Probe with Δη << window scatter must revert, not accept."""
    opt = ValveTimingOptimizer(
        enabled=True,
        warmup_cycles=0,
        average_cycles=3,
        step_deg=2.0,
        accept_tol=1e-6,
        scatter_k=1.0,
        initial_ivc_deg=570.0,
        initial_evo_deg=150.0,
    )
    # Baseline window: mean 0.30, non-trivial scatter
    assert opt.observe(1, 0.28) is None
    assert opt.observe(2, 0.30) is None
    moved = opt.observe(3, 0.32)  # baseline → probe IVC+
    assert moved is not None
    assert moved[0] == pytest.approx(572.0)
    # Probe window: mean only slightly above 0.30, well inside scatter
    assert opt.observe(4, 0.301) is None
    assert opt.observe(5, 0.302) is None
    reverted = opt.observe(6, 0.301)
    assert reverted is not None
    # Rejected + opposite direction → IVC-
    assert reverted[0] == pytest.approx(568.0)
    assert reverted[1] == pytest.approx(150.0)


@pytest.mark.unit
def test_seeker_disabled_noop() -> None:
    opt = ValveTimingOptimizer(enabled=False, warmup_cycles=0, average_cycles=1)
    assert opt.observe(1, 0.5) is None


@pytest.mark.unit
def test_seeker_stores_objective_in_history() -> None:
    opt = ValveTimingOptimizer(
        enabled=True,
        objective="brake_efficiency",
        warmup_cycles=0,
        average_cycles=1,
        step_deg=2.0,
        scatter_k=0.0,
        initial_ivc_deg=570.0,
        initial_evo_deg=150.0,
    )
    assert opt.objective == "brake_efficiency"
    moved = opt.observe(1, 0.25)
    assert moved is not None
    assert opt.state.history[0]["objective"] == "brake_efficiency"
    assert opt.state.history[0]["eta"] == pytest.approx(0.25)
