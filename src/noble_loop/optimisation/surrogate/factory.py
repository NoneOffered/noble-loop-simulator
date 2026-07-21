"""Optional sklearn surrogates (GPR / random forest) with RBF fallback."""

from __future__ import annotations

import numpy as np

from noble_loop.optimisation.surrogate import SurrogateModel
from noble_loop.optimisation.surrogate.rbf import RBFSurrogate


def _have_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except ImportError:
        return False


class GPRSurrogate(SurrogateModel):
    kind = "gpr"

    def __init__(self) -> None:
        self._model = None
        self._fallback = RBFSurrogate()
        self._use_fallback = not _have_sklearn()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self._use_fallback or len(y) < 5:
            self._fallback.fit(X, y)
            self._use_fallback = True
            return
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel
        from sklearn.preprocessing import StandardScaler

        self._x_scaler = StandardScaler()
        self._y_scaler = StandardScaler()
        Xs = self._x_scaler.fit_transform(X)
        ys = self._y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        kernel = RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(noise_level=1e-3)
        self._model = GaussianProcessRegressor(
            kernel=kernel, normalize_y=False, n_restarts_optimizer=1, alpha=1e-6
        )
        self._model.fit(Xs, ys)
        self._use_fallback = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self._use_fallback or self._model is None:
            return self._fallback.predict(X)
        Xs = self._x_scaler.transform(X)
        ys = self._model.predict(Xs)
        return self._y_scaler.inverse_transform(ys.reshape(-1, 1)).ravel()

    def predict_std(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self._use_fallback or self._model is None:
            return np.zeros(X.shape[0])
        Xs = self._x_scaler.transform(X)
        _, std = self._model.predict(Xs, return_std=True)
        # Scale std approximately by y scale
        scale = float(self._y_scaler.scale_[0]) if hasattr(self, "_y_scaler") else 1.0
        return np.asarray(std, dtype=float) * scale


class RandomForestSurrogate(SurrogateModel):
    kind = "random_forest"

    def __init__(self, *, n_estimators: int = 80) -> None:
        self.n_estimators = n_estimators
        self._model = None
        self._fallback = RBFSurrogate()
        self._use_fallback = not _have_sklearn()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self._use_fallback or len(y) < 5:
            self._fallback.fit(X, y)
            self._use_fallback = True
            return
        from sklearn.ensemble import RandomForestRegressor

        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=0, min_samples_leaf=2
        )
        self._model.fit(X, y)
        self._use_fallback = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self._use_fallback or self._model is None:
            return self._fallback.predict(X)
        return np.asarray(self._model.predict(X), dtype=float)


def make_surrogate(kind: str) -> SurrogateModel:
    k = (kind or "rbf").lower()
    if k in ("gpr", "gaussian_process"):
        return GPRSurrogate()
    if k in ("random_forest", "rf"):
        return RandomForestSurrogate()
    return RBFSurrogate()
