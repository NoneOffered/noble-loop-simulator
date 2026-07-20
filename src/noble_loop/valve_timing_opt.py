"""Cycle-by-cycle valve-phase seeker for thermal efficiency.

After a fixed warmup, coordinate-descent probes adjust IVC then EVO using a
rolling mean of per-cycle objective (η_i or η_b). Each move shifts the whole
valve event (IVO+IVC or EVO+EVC) so open duration stays fixed. Timings apply
on the *next* cycle only.

Acceptance is noise-aware: a probe must beat the baseline by
``max(accept_tol, scatter_k * window_scatter)`` so ODE cycle scatter does not
drive false moves. The same margin is used by the parallel timing map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


def eta_window_stats(etas: Sequence[float]) -> tuple[float, float]:
    """Return (mean, scatter) for a trailing η window.

    Scatter is the sample standard deviation (ddof=1) when n≥2, else 0.
    Non-finite / non-positive values are dropped.
    """
    vals = [float(e) for e in etas if e == e and float(e) > 0.0]
    if not vals:
        return float("nan"), 0.0
    n = len(vals)
    mean = sum(vals) / float(n)
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / float(n - 1)
    return mean, float(var**0.5)


def improvement_margin(
    accept_tol: float,
    scatter: float,
    scatter_k: float = 1.0,
) -> float:
    """Minimum Δη required to accept a timing change."""
    tol = max(0.0, float(accept_tol))
    band = max(0.0, float(scatter_k)) * max(0.0, float(scatter))
    return max(tol, band)


def significant_improvement(
    candidate_mean: float,
    baseline_mean: float,
    *,
    accept_tol: float,
    scatter: float,
    scatter_k: float = 1.0,
) -> bool:
    """True if candidate_mean exceeds baseline by the noise-aware margin."""
    if not (candidate_mean == candidate_mean and baseline_mean == baseline_mean):
        return False
    margin = improvement_margin(accept_tol, scatter, scatter_k)
    return float(candidate_mean) > float(baseline_mean) + margin


@dataclass
class ValveTimingOptState:
    """Mutable seeker state (one engine run)."""

    ivc_deg: float
    evo_deg: float
    eta_hist: list[float] = field(default_factory=list)
    baseline_mean: float | None = None
    baseline_scatter: float = 0.0
    axis: str = "ivc"  # 'ivc' | 'evo'
    direction: float = 1.0
    step_deg: float = 2.0
    phase: str = "baseline"  # baseline | probe | done
    probes_without_gain: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class ValveTimingOptimizer:
    """Greedy ±step coordinate descent on IVC / EVO after warmup."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        warmup_cycles: int = 100,
        average_cycles: int = 3,
        step_deg: float = 2.0,
        min_step_deg: float = 0.5,
        max_probes_without_gain: int = 6,
        ivc_min_deg: float = 540.0,
        ivc_max_deg: float = 600.0,
        evo_min_deg: float = 120.0,
        evo_max_deg: float = 180.0,
        accept_tol: float = 1e-4,
        scatter_k: float = 1.0,
        initial_ivc_deg: float = 570.0,
        initial_evo_deg: float = 150.0,
        objective: str = "brake_efficiency",
    ) -> None:
        self.enabled = bool(enabled)
        self.objective = str(objective)
        self.warmup_cycles = int(max(warmup_cycles, 0))
        self.average_cycles = int(max(average_cycles, 1))
        self.min_step_deg = float(min_step_deg)
        self.max_probes_without_gain = int(max_probes_without_gain)
        self.ivc_min = float(ivc_min_deg)
        self.ivc_max = float(ivc_max_deg)
        self.evo_min = float(evo_min_deg)
        self.evo_max = float(evo_max_deg)
        self.accept_tol = float(accept_tol)
        self.scatter_k = float(max(0.0, scatter_k))
        self.state = ValveTimingOptState(
            ivc_deg=float(initial_ivc_deg),
            evo_deg=float(initial_evo_deg),
            step_deg=float(step_deg),
        )
        self._probe_from: tuple[float, float] | None = None

    @property
    def active(self) -> bool:
        return self.enabled and self.state.phase != "done"

    def should_suppress_state_convergence(self, cycle_1based: int) -> bool:
        """Keep integrating through warmup / search even if state_diff is small."""
        return self.enabled and self.state.phase != "done"

    def observe(
        self, cycle_1based: int, eta: float
    ) -> tuple[float, float] | None:
        """Ingest one cycle objective value. Return new (IVC, EVO) if timings should change."""
        if not self.enabled or self.state.phase == "done":
            return None
        if cycle_1based <= self.warmup_cycles:
            self.state.history.append(
                {
                    "cycle": cycle_1based,
                    "eta": float(eta),
                    "ivc_deg": self.state.ivc_deg,
                    "evo_deg": self.state.evo_deg,
                    "phase": "warmup",
                    "objective": self.objective,
                }
            )
            return None
        if not (eta == eta) or eta <= 0.0:
            return None

        st = self.state
        st.eta_hist.append(float(eta))
        st.history.append(
            {
                "cycle": cycle_1based,
                "eta": float(eta),
                "ivc_deg": st.ivc_deg,
                "evo_deg": st.evo_deg,
                "phase": st.phase,
                "axis": st.axis,
                "step_deg": st.step_deg,
                "objective": self.objective,
            }
        )
        if len(st.eta_hist) < self.average_cycles:
            return None

        window = list(st.eta_hist[-self.average_cycles :])
        mean, scatter = eta_window_stats(window)
        st.eta_hist.clear()
        if not (mean == mean):
            return None

        if st.phase == "baseline" or st.baseline_mean is None:
            st.baseline_mean = mean
            st.baseline_scatter = scatter
            st.phase = "probe"
            return self._start_probe()

        assert st.baseline_mean is not None
        # Use the larger of baseline vs probe scatter so noisy candidates stay put.
        scatter_for_margin = max(float(st.baseline_scatter), float(scatter))
        if significant_improvement(
            mean,
            st.baseline_mean,
            accept_tol=self.accept_tol,
            scatter=scatter_for_margin,
            scatter_k=self.scatter_k,
        ):
            st.baseline_mean = mean
            st.baseline_scatter = scatter
            st.probes_without_gain = 0
            st.axis = "evo" if st.axis == "ivc" else "ivc"
            st.direction = 1.0
            return self._start_probe()

        # Reject probe: revert timing, try opposite or shrink step
        self._revert_last_probe()
        if st.direction > 0.0:
            st.direction = -1.0
            return self._start_probe()

        # Both directions failed on this axis — switch axis or shrink
        st.direction = 1.0
        st.axis = "evo" if st.axis == "ivc" else "ivc"
        st.probes_without_gain += 1
        if st.probes_without_gain >= self.max_probes_without_gain:
            st.step_deg *= 0.5
            st.probes_without_gain = 0
            if st.step_deg < self.min_step_deg:
                st.phase = "done"
                return None
        return self._start_probe()

    def _clamp(self, axis: str, value: float) -> float:
        if axis == "ivc":
            return float(min(self.ivc_max, max(self.ivc_min, value)))
        return float(min(self.evo_max, max(self.evo_min, value)))

    def _start_probe(self) -> tuple[float, float] | None:
        st = self.state
        if st.phase == "done":
            return None
        before_ivc, before_evo = st.ivc_deg, st.evo_deg
        if st.axis == "ivc":
            st.ivc_deg = self._clamp("ivc", st.ivc_deg + st.direction * st.step_deg)
        else:
            st.evo_deg = self._clamp("evo", st.evo_deg + st.direction * st.step_deg)
        if abs(st.ivc_deg - before_ivc) < 1e-12 and abs(st.evo_deg - before_evo) < 1e-12:
            # Hit bound — try other direction/axis
            st.probes_without_gain += 1
            if st.direction > 0.0:
                st.direction = -1.0
            else:
                st.direction = 1.0
                st.axis = "evo" if st.axis == "ivc" else "ivc"
            if st.probes_without_gain >= self.max_probes_without_gain:
                st.step_deg *= 0.5
                st.probes_without_gain = 0
                if st.step_deg < self.min_step_deg:
                    st.phase = "done"
                    return None
            if st.axis == "ivc":
                st.ivc_deg = self._clamp("ivc", st.ivc_deg + st.direction * st.step_deg)
            else:
                st.evo_deg = self._clamp("evo", st.evo_deg + st.direction * st.step_deg)
        self._probe_from = (before_ivc, before_evo)
        st.phase = "probe"
        return st.ivc_deg, st.evo_deg

    def _revert_last_probe(self) -> None:
        if self._probe_from is not None:
            self.state.ivc_deg, self.state.evo_deg = self._probe_from
