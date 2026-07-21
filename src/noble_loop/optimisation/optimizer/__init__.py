"""Common optimiser interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class Optimiser(ABC):
    kind: str = "base"

    @abstractmethod
    def minimise(
        self,
        fun: Callable[[list[float]], float],
        bounds: list[tuple[float, float]],
        *,
        seed: int = 42,
        maxiter: int = 80,
        constraints: list[Callable[[list[float]], float]] | None = None,
    ) -> dict[str, Any]:
        """Return dict with x, fun, nfev, success, message, history."""
        ...
