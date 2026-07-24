"""REST API for ntfy phone-alert setup."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from noble_loop.notify import ntfy as ntfy_mod

router = APIRouter()


class NtfySaveBody(BaseModel):
    url: str = Field(..., description="Full ntfy URL or bare topic name")
    token: str | None = None
    enable: bool = True
    send_test: bool = False


class NtfyEnabledBody(BaseModel):
    enabled: bool = True


@router.get("/status")
def ntfy_status() -> dict[str, Any]:
    return ntfy_mod.ntfy_status()


@router.post("/save")
def ntfy_save(body: NtfySaveBody) -> dict[str, Any]:
    try:
        cfg = ntfy_mod.save_ntfy_config(
            body.url, token=body.token, enable=body.enable
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"Could not write ntfy config: {exc}") from exc

    test: dict[str, Any] | None = None
    if body.send_test and body.enable:
        test = ntfy_mod.send_test_notification(cfg)
    status = ntfy_mod.ntfy_status()
    return {"status": status, "test": test}


@router.put("/enabled")
def ntfy_set_enabled(body: NtfyEnabledBody) -> dict[str, Any]:
    try:
        return ntfy_mod.set_ntfy_enabled(body.enabled)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/test")
def ntfy_test() -> dict[str, Any]:
    result = ntfy_mod.send_test_notification()
    if not result.get("ok"):
        raise HTTPException(400, result.get("error") or "ntfy test failed")
    return result


@router.delete("/config")
def ntfy_clear() -> dict[str, Any]:
    return ntfy_mod.clear_ntfy_config()
