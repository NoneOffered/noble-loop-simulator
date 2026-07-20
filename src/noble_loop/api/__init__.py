"""Noble Power Loop CAE API package.

Keep this module free of FastAPI imports so Hamilton compute jobs can
``import noble_loop.api.jobs`` without the UI dependency stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI


def create_app() -> "FastAPI":
    from noble_loop.api.app import create_app as _create_app

    return _create_app()


def __getattr__(name: str) -> Any:
    if name == "app":
        from noble_loop.api.app import app as _app

        return _app
    raise AttributeError(name)


__all__ = ["create_app", "app"]
