"""Four-cylinder crank phasing and local-angle utilities.

Cylinder 1 firing TDC is global crank angle 0°. Local events (piston
position, valve lift, IVC/EVO, combustion) always use the local angle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noble_loop.config import EngineConfig


STROKE_NAMES = ("intake", "compression", "expansion", "exhaust")


@dataclass(frozen=True)
class Crankshaft:
    """Crankshaft / firing-order model for an inline four-stroke engine."""

    n_cylinders: int
    firing_order: tuple[int, ...]
    firing_phases_deg: dict[int, float]
    cycle_degrees: float = 720.0

    @classmethod
    def from_config(cls, cfg: EngineConfig) -> Crankshaft:
        return cls(
            n_cylinders=cfg.n_cylinders,
            firing_order=tuple(cfg.firing_order),
            firing_phases_deg={int(k): float(v) for k, v in cfg.firing_phases_deg.items()},
            cycle_degrees=float(cfg.cycle_degrees),
        )

    def validate_firing_order(self) -> None:
        expected = set(range(1, self.n_cylinders + 1))
        got = set(self.firing_order)
        if got != expected:
            raise ValueError(f"firing_order must contain {expected}, got {got}")
        if len(self.firing_order) != self.n_cylinders:
            raise ValueError("firing_order length mismatch")

    def local_angle(self, cylinder_id: int, global_deg: float | np.ndarray) -> float | np.ndarray:
        """θ_local = (θ_global − φ) mod cycle_degrees."""
        phase = self.firing_phases_deg[cylinder_id]
        g = np.asarray(global_deg, dtype=float)
        return np.mod(g - phase, self.cycle_degrees)

    def firing_event_globals(self) -> list[tuple[int, float]]:
        """Sorted list of (cylinder_id, global_firing_TDC_deg)."""
        events = [(cid, phase) for cid, phase in self.firing_phases_deg.items()]
        events.sort(key=lambda x: x[1])
        return events

    def consecutive_firing_intervals_deg(self) -> list[float]:
        """Intervals between consecutive firing TDCs over one 720° cycle,
        including wrap from last to first+720.
        """
        phases = sorted(self.firing_phases_deg.values())
        intervals = [phases[i + 1] - phases[i] for i in range(len(phases) - 1)]
        intervals.append(phases[0] + self.cycle_degrees - phases[-1])
        return intervals

    def stroke_at_local(self, local_deg: float) -> str:
        """Return the named four-stroke for a local angle in [0, 720).

        Convention (firing TDC at 0):
          expansion   :   0 → 180
          exhaust     : 180 → 360
          intake      : 360 → 540
          compression : 540 → 720/0
        """
        th = float(np.mod(local_deg, self.cycle_degrees))
        if 0.0 <= th < 180.0:
            return "expansion"
        if 180.0 <= th < 360.0:
            return "exhaust"
        if 360.0 <= th < 540.0:
            return "intake"
        return "compression"

    def strokes_present_in_cycle(self, cylinder_id: int, n_samples: int = 7200) -> set[str]:
        """Sample the cycle and return the set of stroke names visited."""
        globals_ = np.linspace(0.0, self.cycle_degrees, n_samples, endpoint=False)
        locals_ = self.local_angle(cylinder_id, globals_)
        return {self.stroke_at_local(float(th)) for th in locals_}

    def crank_pair_of(self, cylinder_id: int) -> int:
        """Flat-crank pair: 1↔4 and 2↔3 for the default I4 layout.

        Pairs share a 360° firing-phase difference, so their piston positions
        match when compared at global angles offset by 360°.
        """
        pairs = {1: 4, 4: 1, 2: 3, 3: 2}
        if cylinder_id not in pairs:
            raise KeyError(f"no default crank pair for cylinder {cylinder_id}")
        return pairs[cylinder_id]
