"""Project open / save / new endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from noble_loop.project import (
    ProjectDocument,
    default_project_path,
    ensure_default_project,
    load_project,
    model_tree,
    project_from_yaml,
    save_project,
)

router = APIRouter()

# In-memory working copy (single-user desktop session)
_session: dict[str, Any] = {
    "path": None,
    "project": None,
    "dirty": False,
}


def _get_project() -> ProjectDocument:
    if _session["project"] is None:
        path = ensure_default_project()
        _session["path"] = str(path)
        _session["project"] = load_project(path)
        _session["dirty"] = False
    return _session["project"]


class ProjectResponse(BaseModel):
    path: str | None
    dirty: bool
    project: ProjectDocument


class SaveRequest(BaseModel):
    path: str | None = None
    project: ProjectDocument | None = None


class NewFromYamlRequest(BaseModel):
    yaml_path: str = "config/conventional_engine.yaml"
    name: str | None = None


class PatchProjectRequest(BaseModel):
    """Partial project update from the UI."""

    name: str | None = None
    description: str | None = None
    config: dict[str, Any] | None = None
    active_case_id: str | None = None
    cases: list[dict[str, Any]] | None = None
    layout: dict[str, Any] | None = None
    last_results_dir: str | None = None


@router.get("/current", response_model=ProjectResponse)
def get_current() -> ProjectResponse:
    proj = _get_project()
    return ProjectResponse(
        path=_session["path"],
        dirty=bool(_session["dirty"]),
        project=proj,
    )


@router.get("/tree")
def get_tree() -> list[dict[str, Any]]:
    return model_tree()


@router.post("/new", response_model=ProjectResponse)
def new_project(body: NewFromYamlRequest, request: Request) -> ProjectResponse:
    root: Path = request.app.state.repo_root
    yaml_path = Path(body.yaml_path)
    if not yaml_path.is_absolute():
        yaml_path = root / yaml_path
    if not yaml_path.exists():
        raise HTTPException(404, f"YAML not found: {yaml_path}")
    proj = project_from_yaml(yaml_path, name=body.name)
    _session["project"] = proj
    _session["path"] = None
    _session["dirty"] = True
    return ProjectResponse(path=None, dirty=True, project=proj)


@router.post("/open", response_model=ProjectResponse)
def open_project(body: dict[str, str], request: Request) -> ProjectResponse:
    root: Path = request.app.state.repo_root
    path = Path(body.get("path", ""))
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise HTTPException(404, f"Project not found: {path}")
    proj = load_project(path)
    _session["project"] = proj
    _session["path"] = str(path)
    _session["dirty"] = False
    return ProjectResponse(path=str(path), dirty=False, project=proj)


@router.post("/save", response_model=ProjectResponse)
def save_current(body: SaveRequest, request: Request) -> ProjectResponse:
    root: Path = request.app.state.repo_root
    if body.project is not None:
        _session["project"] = body.project
    proj = _get_project()
    path_str = body.path or _session["path"]
    if not path_str:
        path_str = str(default_project_path())
    path = Path(path_str)
    if not path.is_absolute():
        path = root / path
    save_project(proj, path)
    _session["path"] = str(path)
    _session["dirty"] = False
    return ProjectResponse(path=str(path), dirty=False, project=proj)


@router.patch("/current", response_model=ProjectResponse)
def patch_current(body: PatchProjectRequest) -> ProjectResponse:
    proj = _get_project()
    data = proj.model_dump(mode="python")
    if body.name is not None:
        data["name"] = body.name
    if body.description is not None:
        data["description"] = body.description
    if body.config is not None:
        data["config"] = _deep_merge(data["config"], body.config)
    if body.active_case_id is not None:
        data["active_case_id"] = body.active_case_id
    if body.cases is not None:
        data["cases"] = body.cases
    if body.layout is not None:
        data["layout"] = {**data.get("layout", {}), **body.layout}
    if body.last_results_dir is not None:
        data["last_results_dir"] = body.last_results_dir
    _session["project"] = ProjectDocument.model_validate(data)
    _session["dirty"] = True
    return ProjectResponse(
        path=_session["path"],
        dirty=True,
        project=_session["project"],
    )


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@router.get("/default-path")
def get_default_path() -> dict[str, str]:
    return {"path": str(ensure_default_project())}
