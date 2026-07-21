"""Common surrogate interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class SurrogateModel(ABC):
    kind: str = "base"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def metrics(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        pred = self.predict(X)
        err = pred - y
        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        max_abs = float(np.max(np.abs(err))) if len(err) else float("nan")
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else float("nan")
        y_range = float(np.ptp(y)) if len(y) else float("nan")
        norm_max = float(max_abs / y_range) if y_range and y_range > 1e-15 else float("nan")
        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "max_abs_error": max_abs,
            "normalised_max_error": norm_max,
        }

    def to_meta(self) -> dict[str, Any]:
        return {"kind": self.kind}
