"""Closed-cycle adapters package."""

from noble_loop.closed_cycle.base import ClosedCycleModel, EVOState, IVCState
from noble_loop.closed_cycle.fortran_adapter import FortranClosedCycleModel
from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
from noble_loop.closed_cycle.wiebe import (
    FlameSpeedWiebeClosedCycleModel,
    SimpleWiebeClosedCycleModel,
)

__all__ = [
    "ClosedCycleModel",
    "IVCState",
    "EVOState",
    "MotoredClosedCycleModel",
    "SimpleWiebeClosedCycleModel",
    "FlameSpeedWiebeClosedCycleModel",
    "FortranClosedCycleModel",
]
