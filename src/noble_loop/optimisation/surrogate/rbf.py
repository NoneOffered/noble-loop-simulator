"""Radial-basis surrogate (scipy) — Phase 1 default."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator

from noble_loop.optimisation.surrogate import SurrogateModel


class RBFSurrogate(SurrogateModel):
    kind = "rbf"

    def __init__(self, *, kernel: str = "thin_plate_spline", smoothing: float = 1e-4) -> None:
        self.kernel = kernel
        self.smoothing = smoothing
        self._model: RBFInterpolator | None = None
        self._y_mean = 0.0
        self._n_features = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        self._n_features = X.shape[1]
        if len(y) < 2:
            self._y_mean = float(y[0]) if len(y) else 0.0
            self._model = None
            return
        # RBF needs enough points; fall back to constant mean
        if len(y) < max(3, self._n_features + 1):
            self._y_mean = float(np.mean(y))
            self._model = None
            return
        self._y_mean = float(np.mean(y))
        try:
            self._model = RBFInterpolator(
                X, y, kernel=self.kernel, smoothing=max(self.smoothing, 1e-2)
            )
        except Exception:  # noqa: BLE001 — singular / rank-deficient grids
            # Fall back to nearest-neighbour style constant / linear ridge
            try:
                self._model = RBFInterpolator(
                    X, y, kernel="linear", smoothing=1.0
                )
            except Exception:  # noqa: BLE001
                self._model = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self._model is None:
            return np.full(X.shape[0], self._y_mean, dtype=float)
        return np.asarray(self._model(X), dtype=float)

    def to_meta(self) -> dict:
        return {
            "kind": self.kind,
            "kernel": self.kernel,
            "smoothing": self.smoothing,
            "n_features": self._n_features,
        }
