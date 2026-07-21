"""Constrained differential evolution via scipy (Phase 1)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution

from noble_loop.optimisation.optimizer import Optimiser


class DifferentialEvolutionOptimiser(Optimiser):
    kind = "differential_evolution"

    def minimise(
        self,
        fun: Callable[[list[float]], float],
        bounds: list[tuple[float, float]],
        *,
        seed: int = 42,
        maxiter: int = 80,
        constraints: list[Callable[[list[float]], float]] | None = None,
    ) -> dict[str, Any]:
        history: list[dict[str, Any]] = []

        def _cb(xk, convergence):
            history.append(
                {
                    "x": [float(v) for v in xk],
                    "convergence": float(convergence),
                    "fun": float(fun(list(xk))),
                }
            )
            return False

        cons = None
        if constraints:
            from scipy.optimize import NonlinearConstraint

            cons = [
                NonlinearConstraint(lambda x, c=c: float(c(list(x))), 0.0, np.inf)
                for c in constraints
            ]

        result = differential_evolution(
            lambda x: float(fun(list(x))),
            bounds=bounds,
            seed=seed,
            maxiter=maxiter,
            polish=True,
            workers=1,
            constraints=cons if cons else (),
            callback=_cb,
        )
        return {
            "x": [float(v) for v in result.x],
            "fun": float(result.fun),
            "nfev": int(result.nfev),
            "success": bool(result.success),
            "message": str(result.message),
            "history": history,
        }
