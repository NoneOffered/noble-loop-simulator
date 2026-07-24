"""ASGI entry: ``uvicorn noble_loop.api.app:app``.

Application factory lives here so ``noble_loop.api`` package import stays
lightweight (Hamilton workers import ``noble_loop.api.jobs`` without FastAPI).
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from noble_loop.api.jobs import JobManager
from noble_loop.api.routes import jobs, model, optimisation, project, results, notify
from noble_loop.project import ensure_default_project


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_default_project()
    app.state.jobs = JobManager()
    app.state.repo_root = _REPO_ROOT
    yield
    app.state.jobs.shutdown(wait=False)


def create_app() -> FastAPI:
    application = FastAPI(
        title="Noble Power Loop Simulator API",
        version="0.2.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(project.router, prefix="/api/project", tags=["project"])
    application.include_router(model.router, prefix="/api/model", tags=["model"])
    application.include_router(jobs.router, prefix="/api/jobs", tags=["jobs"])
    application.include_router(results.router, prefix="/api/results", tags=["results"])
    application.include_router(
        optimisation.router, prefix="/api/optimisation", tags=["optimisation"]
    )
    application.include_router(notify.router, prefix="/api/notify", tags=["notify"])

    @application.get("/api/health")
    def health():
        return {"status": "ok", "version": application.version}

    mount_frontend(application)
    return application


def mount_frontend(application: FastAPI) -> None:
    """Serve ``frontend/dist`` from the API process (desktop CAE + optional prod).

    Idempotent: safe to call more than once. API routes under ``/api`` take
    precedence; everything else falls through to the SPA.
    """
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    dist = _REPO_ROOT / "frontend" / "dist"
    index = dist / "index.html"
    if not index.is_file():
        return
    if getattr(application.state, "_frontend_mounted", False):
        return

    assets = dist / "assets"
    if assets.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets)), name="frontend_assets")

    @application.get("/")
    def _spa_index():
        return FileResponse(index)

    # Favicon / static files at dist root (not under /assets).
    @application.get("/favicon.svg")
    def _favicon():
        p = dist / "favicon.svg"
        return FileResponse(p) if p.is_file() else FileResponse(index)

    @application.get("/icons.svg")
    def _icons():
        p = dist / "icons.svg"
        return FileResponse(p) if p.is_file() else FileResponse(index)

    application.state._frontend_mounted = True


app = create_app()
