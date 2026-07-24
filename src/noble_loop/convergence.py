"""Cycle-to-cycle convergence on the full state vector and key KPIs."""

from __future__ import annotations

from typing import Any

import numpy as np


class ConvergenceMonitor:
    def __init__(self, tol: float = 1e-4) -> None:
        self.tol = tol
        self.prev: np.ndarray | None = None

    def update(self, state: np.ndarray) -> tuple[float, bool]:
        """Return (max_relative_difference, converged)."""
        state = np.asarray(state, dtype=float)
        if self.prev is None:
            self.prev = state.copy()
            return np.inf, False
        denom = np.maximum(np.abs(self.prev), 1e-12)
        rel = np.abs(state - self.prev) / denom
        self.prev = state.copy()
        max_rel = float(np.max(rel))
        return max_rel, max_rel < self.tol


# Default KPI keys used for "weak" cycle convergence (manifold P + brake η).
DEFAULT_KPI_KEYS: tuple[str, ...] = (
    "P_im_mean_bar",
    "P_em_mean_bar",
    "eta_brake_cycle",
)


def _series_rel_span(values: list[float]) -> float:
    """Peak-to-peak relative span: (max-min) / max(|mean|, floor)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("inf")
    span = float(np.max(arr) - np.min(arr))
    scale = max(abs(float(np.mean(arr))), 1e-12)
    return span / scale


def kpi_stability(
    convergence_history: list[dict[str, Any]],
    *,
    tol: float = 1.0e-2,
    window: int = 5,
    keys: tuple[str, ...] = DEFAULT_KPI_KEYS,
) -> dict[str, Any]:
    """Assess whether cycle-mean KPIs are stable over the last ``window`` cycles.

    Used when the full state vector still chatters (e.g. EM–condenser mass)
    but engineering KPIs have settled. Returns a dict with ``converged`` and
    per-key relative spans.
    """
    hist = list(convergence_history or [])
    spans: dict[str, float] = {}
    if len(hist) < max(2, int(window)):
        return {
            "converged": False,
            "tol": float(tol),
            "window": int(window),
            "spans": spans,
            "n_cycles": len(hist),
        }
    tail = hist[-int(window) :]
    ok = True
    for key in keys:
        vals = [float(h[key]) for h in tail if key in h and h[key] is not None]
        # Fallbacks for older / lite histories
        if len(vals) < 2 and key == "eta_brake_cycle":
            vals = [
                float(h["eta_indicated_cycle"])
                for h in tail
                if h.get("eta_indicated_cycle") is not None
            ]
        span = _series_rel_span(vals)
        spans[key] = span
        if not np.isfinite(span) or span > float(tol):
            ok = False
    return {
        "converged": bool(ok and spans),
        "tol": float(tol),
        "window": int(window),
        "spans": spans,
        "n_cycles": len(hist),
    }
