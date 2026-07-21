"""Virtual constrained optimisation studies for the oxy-hydrogen engine map.

Results are labelled *numerically optimised predictions*, not experimentally
validated calibrations. Simulations reuse ``run_operating_point`` / JobManager.
"""

from __future__ import annotations

from noble_loop.optimisation.schema import (
    OPT_STUDY_FORMAT,
    OPT_STUDY_FORMAT_VERSION,
    OptimisationStudy,
    StudyStage,
)

__all__ = [
    "OPT_STUDY_FORMAT",
    "OPT_STUDY_FORMAT_VERSION",
    "OptimisationStudy",
    "StudyStage",
]
