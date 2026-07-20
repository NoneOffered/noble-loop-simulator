"""Tests for .npl.json project documents and CAE API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from noble_loop.api import create_app
from noble_loop.project import (
    load_project,
    project_from_yaml,
    save_project,
)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # Isolate default project under tmp
    default = tmp_path / "default.npl.json"
    yaml_path = Path("config/conventional_engine.yaml")
    doc = project_from_yaml(yaml_path, name="test")
    save_project(doc, default)

    import noble_loop.api.routes.project as proj_routes
    import noble_loop.project as project_mod

    monkeypatch.setattr(project_mod, "default_project_path", lambda: default)
    monkeypatch.setattr(project_mod, "ensure_default_project", lambda: default)
    proj_routes._session["path"] = str(default)
    proj_routes._session["project"] = load_project(default)
    proj_routes._session["dirty"] = False

    app = create_app()
    with TestClient(app) as c:
        yield c


def test_project_roundtrip(tmp_path: Path) -> None:
    yaml_path = Path("config/conventional_engine.yaml")
    doc = project_from_yaml(yaml_path, name="Roundtrip")
    path = tmp_path / "p.npl.json"
    save_project(doc, path)
    loaded = load_project(path)
    assert loaded.name == "Roundtrip"
    assert loaded.format == "noble-power-loop-project"
    assert loaded.config.engine.n_cylinders == 4
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["format_version"] == 1


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_get_project_and_tree(client: TestClient) -> None:
    r = client.get("/api/project/current")
    assert r.status_code == 200
    body = r.json()
    assert body["project"]["name"]
    tree = client.get("/api/project/tree").json()
    assert any(n["id"] == "operating" for n in tree)


def test_patch_operating_point_and_validate(client: TestClient) -> None:
    r = client.patch(
        "/api/project/current",
        json={"config": {"engine": {"speed_rpm": 2500.0}}},
    )
    assert r.status_code == 200
    assert r.json()["dirty"] is True
    assert r.json()["project"]["config"]["engine"]["speed_rpm"] == 2500.0
    # nested merge must preserve sibling keys
    assert r.json()["project"]["config"]["engine"]["n_cylinders"] == 4

    v = client.post("/api/model/validate", json={})
    assert v.status_code == 200
    assert v.json()["valid"] is True


def test_properties_operating(client: TestClient) -> None:
    r = client.get("/api/model/properties/operating_point")
    assert r.status_code == 200
    sections = r.json()["sections"]
    assert sections
    assert any(f["key"] == "speed_rpm" for f in sections[0]["fields"])


def test_properties_alias_operating(client: TestClient) -> None:
    r = client.get("/api/model/properties/operating")
    assert r.status_code == 200
    assert r.json()["resolved_id"] == "operating_point"
    assert r.json()["sections"][0]["fields"]


def test_jobs_status_ready(client: TestClient) -> None:
    r = client.get("/api/jobs/status")
    assert r.status_code == 200
    assert r.json()["state"] in {"Ready", "Complete", "Warning", "Failed", "Running"}


def test_duration_map_endpoint(client: TestClient) -> None:
    r = client.get("/api/results/duration-map")
    if r.status_code == 404:
        pytest.skip("flame-speed CSV not present")
    assert r.status_code == 200
    body = r.json()
    assert len(body["X_O2_dry"]) > 3
    assert len(body["burn_duration_deg"]) == len(body["X_H2O_wet"])


def test_balances_endpoint_if_present(client: TestClient) -> None:
    """Mass/energy Sankey payloads from ui_run (rebuild or on-disk)."""
    from pathlib import Path

    ui = Path("results/ui_run")
    if not ui.exists() or not (ui / "engine_performance.json").exists():
        pytest.skip("no results/ui_run yet")
    r = client.get("/api/results/balances", params={"out_dir": "results/ui_run"})
    assert r.status_code == 200, r.text
    body = r.json()
    energy = body.get("energy") or {}
    mass = body.get("mass") or {}
    assert energy.get("sankey", {}).get("links")
    assert mass.get("sankey", {}).get("links")
    # Indicated node conservation
    links = energy["sankey"]["links"]
    from_ind = [L for L in links if L["source"] == 3]
    to_ind = [L for L in links if L["target"] == 3]
    assert abs(sum(L["value"] for L in from_ind) - sum(L["value"] for L in to_ind)) < 1e-6

    summary = client.get("/api/results/summary", params={"out_dir": "results/ui_run"})
    assert summary.status_code == 200
    assert "balances" in summary.json()
    assert summary.json()["balances"]["energy"]["sankey"]["links"]


def test_cycle_csv_plot_columns_if_present(client: TestClient) -> None:
    """Crank-angle plot columns used by the UI (when a prior run exists)."""
    from pathlib import Path

    if not Path("results/ui_run/cycle.csv").exists():
        pytest.skip("no results/ui_run/cycle.csv yet")
    cyc = client.get(
        "/api/results/cycle.csv",
        params={"columns": "theta_global_deg,P_cyl1_Pa,T_cyl1_K,P_im_Pa"},
    )
    assert cyc.status_code == 200, cyc.text
    data = cyc.json()
    assert data["n_rows"] > 50
    assert len(data["data"]["theta_global_deg"]) == data["n_rows"]


@pytest.mark.slow
def test_run_single_and_cycle_columns(client: TestClient) -> None:
    """Patch → run short case → crank-angle columns available for plots."""
    import time

    st = client.get("/api/jobs/status").json()
    if st["any_running"]:
        pytest.skip("another job running")
    client.patch(
        "/api/project/current",
        json={
            "config": {
                "engine": {"speed_rpm": 2000.0},
                "numerics": {"max_cycles": 2, "ca_step_deg": 2.0},
            },
            "cases": [
                {
                    "id": "case_default",
                    "name": "Default single point",
                    "kind": "single",
                    "mode": "fired",
                    "speed_rpm": 2000.0,
                    "mdot_o2_g_s": 10.0,
                    "max_cycles": 2,
                    "ca_step_deg": 2.0,
                }
            ],
        },
    )
    job = client.post(
        "/api/jobs/run-single",
        json={
            "mode": "fired",
            "speed_rpm": 2000.0,
            "mdot_o2_g_s": 10.0,
            "max_cycles": 2,
            "ca_step_deg": 2.0,
            "out_dir": "results/ui_run",
        },
    ).json()
    j = job
    for _ in range(120):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["state"] not in ("queued", "running"):
            break
        time.sleep(1)
    assert j["state"] in ("complete", "warning"), j
    cyc = client.get(
        "/api/results/cycle.csv",
        params={"columns": "theta_global_deg,P_cyl1_Pa,T_cyl1_K"},
    )
    assert cyc.status_code == 200, cyc.text
    data = cyc.json()
    assert data["n_rows"] > 50
    assert len(data["data"]["theta_global_deg"]) == data["n_rows"]
    assert len(data["data"]["P_cyl1_Pa"]) == data["n_rows"]
