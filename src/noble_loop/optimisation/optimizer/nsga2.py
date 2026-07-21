"""Lightweight NSGA-II for Pareto multi-objective search (no pymoo dependency)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from noble_loop.optimisation.optimizer import Optimiser


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if a Pareto-dominates b (minimisation)."""
    return bool(np.all(a <= b) and np.any(a < b))


def _fast_non_dominated_sort(fitness: np.ndarray) -> list[list[int]]:
    n = len(fitness)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(fitness[p], fitness[q]):
                S[p].append(q)
            elif _dominates(fitness[q], fitness[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def _crowding_distance(fitness: np.ndarray, front: list[int]) -> np.ndarray:
    m = fitness.shape[1]
    dist = np.zeros(len(front))
    if len(front) <= 2:
        dist[:] = np.inf
        return dist
    F = fitness[front]
    for k in range(m):
        order = np.argsort(F[:, k])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        lo, hi = F[order[0], k], F[order[-1], k]
        span = hi - lo if hi > lo else 1.0
        for j in range(1, len(front) - 1):
            dist[order[j]] += (F[order[j + 1], k] - F[order[j - 1], k]) / span
    return dist


class NSGA2Optimiser(Optimiser):
    kind = "nsga2"

    def minimise(
        self,
        fun: Callable[[list[float]], float],
        bounds: list[tuple[float, float]],
        *,
        seed: int = 42,
        maxiter: int = 80,
        constraints: list[Callable[[list[float]], float]] | None = None,
    ) -> dict[str, Any]:
        """Single-objective fallback: use first objective only via DE-style GA."""
        # For interface compatibility; prefer minimise_multi
        from noble_loop.optimisation.optimizer.scipy_de import DifferentialEvolutionOptimiser

        return DifferentialEvolutionOptimiser().minimise(
            fun, bounds, seed=seed, maxiter=maxiter, constraints=constraints
        )

    def minimise_multi(
        self,
        funs: list[Callable[[list[float]], float]],
        bounds: list[tuple[float, float]],
        *,
        seed: int = 42,
        maxiter: int = 60,
        pop_size: int = 40,
        constraints: list[Callable[[list[float]], float]] | None = None,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        dim = len(bounds)
        lows = np.array([b[0] for b in bounds])
        ups = np.array([b[1] for b in bounds])
        pop = rng.uniform(lows, ups, size=(pop_size, dim))

        def eval_fit(X: np.ndarray) -> np.ndarray:
            out = np.zeros((len(X), len(funs)))
            for i, x in enumerate(X):
                xl = list(map(float, x))
                if constraints:
                    if any(float(c(xl)) < -1e-9 for c in constraints):
                        out[i] = 1e6
                        continue
                out[i] = [float(f(xl)) for f in funs]
            return out

        history: list[dict[str, Any]] = []
        for gen in range(maxiter):
            fit = eval_fit(pop)
            fronts = _fast_non_dominated_sort(fit)
            # offspring
            offspring = []
            while len(offspring) < pop_size:
                i, j = rng.choice(pop_size, size=2, replace=False)
                p1, p2 = pop[i], pop[j]
                mask = rng.random(dim) < 0.5
                child = np.where(mask, p1, p2)
                # mutation
                mut = rng.random(dim) < (1.0 / max(dim, 1))
                child = np.where(mut, rng.uniform(lows, ups), child)
                child = np.clip(child, lows, ups)
                offspring.append(child)
            offspring = np.asarray(offspring)
            combined = np.vstack([pop, offspring])
            fit_c = eval_fit(combined)
            fronts = _fast_non_dominated_sort(fit_c)
            new_pop: list[np.ndarray] = []
            for front in fronts:
                if len(new_pop) + len(front) <= pop_size:
                    new_pop.extend(combined[front])
                else:
                    crowd = _crowding_distance(fit_c, front)
                    order = np.argsort(-crowd)
                    need = pop_size - len(new_pop)
                    for idx in order[:need]:
                        new_pop.append(combined[front[idx]])
                    break
            pop = np.asarray(new_pop)
            f0 = eval_fit(pop)
            history.append({"generation": gen, "front0_size": len(fronts[0]), "mean_f": float(np.mean(f0))})

        fit = eval_fit(pop)
        fronts = _fast_non_dominated_sort(fit)
        pareto_idx = fronts[0]
        pareto = [
            {
                "x": [float(v) for v in pop[i]],
                "objectives": [float(v) for v in fit[i]],
            }
            for i in pareto_idx
        ]
        best = pareto[0] if pareto else {"x": list(map(float, pop[0])), "objectives": list(map(float, fit[0]))}
        return {
            "x": best["x"],
            "fun": float(np.sum(best["objectives"])),
            "objectives": best["objectives"],
            "pareto_front": pareto,
            "nfev": int(maxiter * pop_size * 2),
            "success": True,
            "message": f"NSGA-II complete, Pareto size={len(pareto)}",
            "history": history,
        }
