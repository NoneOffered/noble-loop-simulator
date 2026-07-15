"""Flow ranks and side-panel ids for UI / browser explorer."""

from __future__ import annotations

# Closed loop: recycle condenser → intake (no ambient ports)
FLOW_RANKS: list[list[str]] = [
    ["intake_manifold"],
    ["intake_runners"],
    ["cylinder_1", "cylinder_2", "cylinder_3", "cylinder_4"],
    ["exhaust_runners"],
    ["exhaust_manifold"],
    ["condenser"],
]

SIDE_IDS: list[str] = [
    "intake_valve",
    "exhaust_valve",
    "combustion",
    "thermo",
    "crankshaft",
    "numerics",
]
