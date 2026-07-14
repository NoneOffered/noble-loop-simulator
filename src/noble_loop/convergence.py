"""Cycle-to-cycle convergence on the full state vector."""

from __future__ import annotations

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
