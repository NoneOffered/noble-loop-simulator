"""Noble Power Loop project document (.npl.json).

A project wraps a full ``SimulatorConfig`` plus UI/case metadata. Simulation
physics remain in ``SimulatorConfig``; this layer is file I/O and workflow only.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from noble_loop.config import SimulatorConfig, load_config

PROJECT_FORMAT_VERSION = 1
PROJECT_FILE_EXTENSION = ".npl.json"


class LayoutState(BaseModel):
    """Persisted shell layout (panel sizes / collapse)."""

    model_collapsed: bool = False
    properties_collapsed: bool = False
    diagnostics_collapsed: bool = False
    model_width_px: int = 260
    properties_width_px: int = 320
    diagnostics_height_px: int = 180
    theme: Literal["light", "dark", "g100", "white"] = "white"
    open_tabs: list[str] = Field(default_factory=lambda: ["dashboard"])
    active_tab: str = "dashboard"


class SimulationCase(BaseModel):
    """Named operating point / sweep definition inside a project."""

    id: str
    name: str
    kind: Literal["single", "full_load", "speed_load_map", "spark_timing"] = "single"
    mode: Literal["motored", "fired"] = "fired"
    speed_rpm: float | None = None
    # Prefer per-cycle O₂ dose [g/cycle]; legacy absolute rate [g/s] still accepted.
    m_o2_g_cycle: float | None = None
    mdot_o2_g_s: float | None = None
    # Sweep grids (optional)
    speeds_rpm: list[float] | None = None
    m_o2_g_cycle_list: list[float] | None = None
    mdot_o2_g_s_list: list[float] | None = None
    spark_timings_deg_aTDC: list[float] | None = None
    max_cycles: int | None = None
    ca_step_deg: float | None = None
    notes: str = ""


class ProjectDocument(BaseModel):
    """On-disk project JSON schema."""

    format: Literal["noble-power-loop-project"] = "noble-power-loop-project"
    format_version: int = PROJECT_FORMAT_VERSION
    name: str = "Untitled project"
    description: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    modified_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    units: Literal["SI"] = "SI"
    config: SimulatorConfig
    cases: list[SimulationCase] = Field(default_factory=list)
    active_case_id: str | None = None
    layout: LayoutState = Field(default_factory=LayoutState)
    # Last successful single-point results folder (relative to repo or absolute)
    last_results_dir: str | None = None

    def touch(self) -> None:
        self.modified_at = datetime.now(timezone.utc).isoformat()


def project_from_yaml(
    yaml_path: str | Path,
    *,
    name: str | None = None,
) -> ProjectDocument:
    """Create a project document from a conventional engine YAML."""
    from ui.sweep_runner import STANDARD_O2_G_CYCLE

    cfg = load_config(yaml_path)
    project_name = name or cfg.meta.name or Path(yaml_path).stem
    case = SimulationCase(
        id="case_default",
        name="Default single point",
        kind="single",
        mode="fired",
        speed_rpm=float(cfg.engine.speed_rpm),
        m_o2_g_cycle=float(STANDARD_O2_G_CYCLE),
        max_cycles=int(cfg.numerics.max_cycles),
        ca_step_deg=float(cfg.numerics.ca_step_deg),
    )
    return ProjectDocument(
        name=project_name,
        description=cfg.meta.description or "",
        config=cfg,
        cases=[case],
        active_case_id=case.id,
    )


def load_project(path: str | Path) -> ProjectDocument:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return ProjectDocument.model_validate(raw)


def save_project(project: ProjectDocument, path: str | Path) -> Path:
    path = Path(path)
    project.touch()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = project.model_dump(mode="json")
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path


def default_project_path() -> Path:
    return Path(__file__).resolve().parents[2] / "projects" / "default.npl.json"


def ensure_default_project() -> Path:
    """Write ``projects/default.npl.json`` from YAML if missing."""
    out = default_project_path()
    if out.exists():
        return out
    yaml_path = Path(__file__).resolve().parents[2] / "config" / "conventional_engine.yaml"
    doc = project_from_yaml(yaml_path, name="Noble Loop I4 - default")
    return save_project(doc, out)


def model_tree() -> list[dict[str, Any]]:
    """Static model-explorer tree for the CAE shell."""
    return [
        {
            "id": "system",
            "label": "System configuration",
            "children": [
                {"id": "meta", "label": "Project meta"},
                {"id": "closed_loop", "label": "Loop topology"},
            ],
        },
        {
            "id": "working_fluid",
            "label": "Working fluid",
            "children": [
                {"id": "thermo", "label": "Thermo / composition"},
                {"id": "injections", "label": "Injectors"},
            ],
        },
        {
            "id": "geometry",
            "label": "Engine geometry",
            "children": [
                {"id": "engine", "label": "Engine"},
                {"id": "geometry_dims", "label": "Bore / stroke / CR"},
            ],
        },
        {
            "id": "cylinders",
            "label": "Cylinders",
            "children": [
                {"id": "cylinder_1", "label": "Cylinder 1"},
                {"id": "cylinder_2", "label": "Cylinder 2"},
                {"id": "cylinder_3", "label": "Cylinder 3"},
                {"id": "cylinder_4", "label": "Cylinder 4"},
            ],
        },
        {
            "id": "gas_path",
            "label": "Intake and exhaust",
            "children": [
                {"id": "pipes", "label": "Manifolds / runners"},
                {"id": "valves", "label": "Valves"},
                {"id": "condenser", "label": "Condenser"},
            ],
        },
        {"id": "combustion", "label": "Combustion"},
        {"id": "heat_transfer", "label": "Heat transfer"},
        {
            "id": "operating",
            "label": "Operating conditions",
            "children": [
                {"id": "operating_point", "label": "Speed / load"},
                {"id": "friction", "label": "Friction"},
                {"id": "valve_timing_opt", "label": "Valve-timing seeker"},
            ],
        },
        {"id": "numerics", "label": "Solver settings"},
        {
            "id": "cases",
            "label": "Simulation cases",
            "children": [
                {"id": "single_case", "label": "Single-case run"},
            ],
        },
        {
            "id": "sweeps",
            "label": "Parameter sweeps",
            "children": [
                {"id": "sweep_parameter", "label": "Parameter sweep"},
                {"id": "sweep_inj_locations", "label": "Injection-location full load"},
                {"id": "sweep_duration_map", "label": "S_L / burn duration map"},
            ],
        },
        {"id": "optimisation", "label": "Optimisation"},
        {"id": "results", "label": "Results"},
        {
            "id": "balances",
            "label": "Mass & energy balances",
            "children": [
                {"id": "mass_energy_balance", "label": "Sankey diagrams"},
            ],
        },
    ]
