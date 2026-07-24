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

    return application


app = create_app()
