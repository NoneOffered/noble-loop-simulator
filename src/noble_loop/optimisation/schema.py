"""Versioned optimisation-study schema (JSON on disk)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


OPT_STUDY_FORMAT = "noble-loop-optimisation-study"
OPT_STUDY_FORMAT_VERSION = 2

DISCLAIMER = (
    "These maps are numerically optimised predictions produced by the specified "
    "engine model. They have not been experimentally validated as a complete "
    "engine calibration."
)


class StudyStage(str, Enum):
    SETUP = "setup"
    VARIABLES = "variables"
    OBJECTIVES = "objectives"
    CONSTRAINTS = "constraints"
    SAMPLING = "sampling"
    SURROGATE = "surrogate"
    OPTIMISATION = "optimisation"
    MAP_REVIEW = "map_review"
    CONFIRMATION = "confirmation"
    EXPORT = "export"


class StudyStatus(str, Enum):
    DRAFT = "draft"
    SAMPLING = "sampling"
    FITTING = "fitting"
    OPTIMISING = "optimising"
    CONFIRMING = "confirming"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FeasibilityClass(str, Enum):
    FEASIBLE = "feasible"
    CONSTRAINT_VIOLATION = "engineering_constraint_violation"
    INVALID_INPUT = "invalid_input"
    NON_CONVERGENCE = "numerical_non_convergence"
    HPC_FAILURE = "hpc_infrastructure_failure"
    INCOMPLETE = "incomplete_result"
    PENDING = "pending"


class VariableType(str, Enum):
    CONTINUOUS = "continuous"
    INTEGER = "integer"
    CATEGORICAL = "categorical"


class DecisionVariable(BaseModel):
    key: str
    label: str
    units: str = ""
    var_type: VariableType = VariableType.CONTINUOUS
    enabled: bool = False
    lower: float | None = None
    upper: float | None = None
    default: float | None = None
    max_neighbour_delta: float | None = None
    config_path: str = ""
    notes: str = ""
    # Hidden from the Variables UI (still stored for fixed cam duration metadata).
    ui_hidden: bool = False


class ObjectiveDef(BaseModel):
    key: str
    label: str
    metric: str
    sense: Literal["maximise", "minimise"] = "maximise"
    weight: float = 1.0
    primary: bool = False
    enabled: bool = True
    region: Literal["all", "part_load", "full_load"] = "all"


class ConstraintDef(BaseModel):
    key: str
    label: str
    metric: str
    operator: Literal["<=", ">=", "<", ">", "=="] = "<="
    limit: float
    units: str = ""
    hard: bool = True
    safety_margin: float = 0.0
    enabled: bool = True
    speed_rpm_min: float | None = None
    speed_rpm_max: float | None = None
    load_min: float | None = None
    load_max: float | None = None
    notes: str = ""


class MapAxes(BaseModel):
    speed_rpm_min: float = 1000.0
    speed_rpm_max: float = 4000.0
    speed_rpm_n: int = 5
    load_metric: Literal[
        "m_o2_g_cycle",
        "mdot_o2_g_s",
        "brake_torque_Nm",
        "BMEP_bar_mean",
        "IMEP_bar_mean",
        "brake_power_est_kW",
    ] = "m_o2_g_cycle"
    load_min: float = 0.39
    load_max: float = 0.78
    load_n: int = 5
    # Optional non-rectangular envelope: list of {speed_rpm, load_max}
    load_envelope: list[dict[str, float]] = Field(default_factory=list)


class OperatingMode(str, Enum):
    SINGLE_POINT = "single_operating_point"
    SELECTED_POINTS = "selected_operating_points"
    COMPLETE_MAP = "complete_speed_load_map"


class SamplingMethod(str, Enum):
    FULL_FACTORIAL = "full_factorial"
    LATIN_HYPERCUBE = "latin_hypercube"
    SOBOL = "sobol"
    USER_IMPORT = "user_import"
    # Phase 2
    ADAPTIVE = "adaptive"


class OptimiserKind(str, Enum):
    DIFFERENTIAL_EVOLUTION = "differential_evolution"
    # Phase 2
    BAYESIAN = "bayesian"
    NSGA2 = "nsga2"
    CMA_ES = "cma_es"


class SurrogateKind(str, Enum):
    RBF = "rbf"
    # Phase 2
    GPR = "gpr"
    RANDOM_FOREST = "random_forest"


class SampleCase(BaseModel):
    case_id: str
    input_hash: str
    speed_rpm: float
    load_value: float
    decision: dict[str, float] = Field(default_factory=dict)
    status: FeasibilityClass = FeasibilityClass.PENDING
    status_reason: str = ""
    outputs: dict[str, float] = Field(default_factory=dict)
    constraint_values: dict[str, float] = Field(default_factory=dict)
    constraint_margins: dict[str, float] = Field(default_factory=dict)
    limiting_constraint: str | None = None
    job_id: str | None = None
    hamilton_slurm_id: str | None = None
    model_version: str = ""
    created_at: str = ""
    finished_at: str | None = None
    excluded: bool = False
    exclude_reason: str = ""
    cached: bool = False
    error: str = ""


class SurrogateMetrics(BaseModel):
    metric: str
    model_kind: SurrogateKind = SurrogateKind.RBF
    n_train: int = 0
    n_val: int = 0
    rmse: float = float("nan")
    mae: float = float("nan")
    r2: float = float("nan")
    max_abs_error: float = float("nan")
    normalised_max_error: float = float("nan")
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    train_case_ids: list[str] = Field(default_factory=list)
    software_version: str = ""
    warnings: list[str] = Field(default_factory=list)


class OptimisationRun(BaseModel):
    run_id: str
    optimiser: OptimiserKind = OptimiserKind.DIFFERENTIAL_EVOLUTION
    settings: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    best: dict[str, Any] | None = None
    n_full_model_evals: int = 0
    stopped_reason: str = ""


class MapCell(BaseModel):
    speed_rpm: float
    load_value: float
    decision_raw: dict[str, float] = Field(default_factory=dict)
    decision_smoothed: dict[str, float] = Field(default_factory=dict)
    decision_confirmed: dict[str, float] = Field(default_factory=dict)
    objectives: dict[str, float] = Field(default_factory=dict)
    constraint_margins: dict[str, float] = Field(default_factory=dict)
    limiting_constraint: str | None = None
    status: FeasibilityClass = FeasibilityClass.PENDING
    confirmed: bool = False
    confirmation_error: float | None = None
    surrogate_uncertainty: float | None = None
    case_id: str | None = None


class StoppingCriteria(BaseModel):
    max_full_model_evals: int = 40
    max_iterations: int = 80
    objective_tol: float = 1e-4
    confirmation_tol: float = 0.05
    wall_clock_s: float | None = None


class OptimisationStudy(BaseModel):
    format: Literal["noble-loop-optimisation-study"] = OPT_STUDY_FORMAT
    format_version: int = OPT_STUDY_FORMAT_VERSION
    study_id: str
    name: str = "Untitled optimisation study"
    description: str = ""
    status: StudyStatus = StudyStatus.DRAFT
    stage: StudyStage = StudyStage.SETUP
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    modified_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    model_version: str = ""
    baseline_config: dict[str, Any] = Field(default_factory=dict)
    map_axes: MapAxes = Field(default_factory=MapAxes)
    operating_mode: OperatingMode = OperatingMode.COMPLETE_MAP
    selected_points: list[dict[str, float]] = Field(default_factory=list)
    random_seed: int = 42
    output_dir: str = ""
    variables: list[DecisionVariable] = Field(default_factory=list)
    variable_preset: str | None = None
    objectives: list[ObjectiveDef] = Field(default_factory=list)
    multi_objective_mode: Literal["single", "weighted_sum", "pareto"] = "single"
    constraints: list[ConstraintDef] = Field(default_factory=list)
    sampling_method: SamplingMethod = SamplingMethod.LATIN_HYPERCUBE
    n_samples: int = 32
    cases_per_job: int = 16
    samples: list[SampleCase] = Field(default_factory=list)
    surrogate_kind: SurrogateKind = SurrogateKind.RBF
    surrogate_metrics: list[SurrogateMetrics] = Field(default_factory=list)
    optimiser: OptimiserKind = OptimiserKind.DIFFERENTIAL_EVOLUTION
    stopping: StoppingCriteria = Field(default_factory=StoppingCriteria)
    optimisation_runs: list[OptimisationRun] = Field(default_factory=list)
    map_cells: list[MapCell] = Field(default_factory=list)
    # Phase 2
    smooth_iterations: int = 8
    smooth_relax: float = 0.35
    gradient_violations: list[dict[str, Any]] = Field(default_factory=list)
    robustness_results: dict[str, Any] = Field(default_factory=dict)
    pareto_front: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    notes: str = ""
    # When True, samples tagged numerical_non_convergence with outputs are
    # included in surrogate fit / map search (status stays NC for audit).
    include_nonconverged_in_fit: bool = False

    def touch(self) -> None:
        self.modified_at = datetime.now(timezone.utc).isoformat()

    @property
    def n_map_points(self) -> int:
        if self.operating_mode == OperatingMode.SINGLE_POINT:
            return 1
        if self.operating_mode == OperatingMode.SELECTED_POINTS:
            return max(1, len(self.selected_points))
        return int(self.map_axes.speed_rpm_n) * int(self.map_axes.load_n)

    @property
    def n_completed_samples(self) -> int:
        return sum(
            1
            for s in self.samples
            if s.status
            not in (FeasibilityClass.PENDING, FeasibilityClass.INCOMPLETE)
            and not s.error.startswith("queued")
        )

    @property
    def n_feasible_samples(self) -> int:
        return sum(1 for s in self.samples if s.status == FeasibilityClass.FEASIBLE)

    def summary_header(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "name": self.name,
            "status": self.status.value,
            "stage": self.stage.value,
            "model_version": self.model_version,
            "completed_samples": self.n_completed_samples,
            "total_samples": len(self.samples) or self.n_samples,
            "feasible_count": self.n_feasible_samples,
            "n_map_points": self.n_map_points,
            "modified_at": self.modified_at,
            "disclaimer": self.disclaimer,
        }
