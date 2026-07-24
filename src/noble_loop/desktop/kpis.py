"""KPI extraction matching the web dashboard / single-case cards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KpiItem:
    label: str
    value: float | None
    unit: str
    digits: int = 2


def _f(d: dict[str, Any], key: str) -> float | None:
    v = d.get(key)
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x:  # NaN
        return None
    return x


def load_performance(out_dir: Path) -> dict[str, Any]:
    path = Path(out_dir) / "engine_performance.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_summary(out_dir: Path) -> dict[str, Any]:
    path = Path(out_dir) / "cycle_summary.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def dashboard_kpis(out_dir: Path) -> list[KpiItem]:
    """Same primary KPI set as ``DashboardTab`` in the React UI."""
    perf = load_performance(out_dir)
    eta = _f(perf, "eta_indicated_thermal")
    return [
        KpiItem("Indicated power", _f(perf, "indicated_power_kW"), "kW"),
        KpiItem("Brake power", _f(perf, "brake_power_est_kW"), "kW"),
        KpiItem("MBT (brake torque)", _f(perf, "brake_torque_Nm"), "N·m"),
        KpiItem("Total system mass", _f(perf, "system_total_mass_kg"), "kg", digits=4),
        KpiItem("IMEP", _f(perf, "IMEP_bar_mean"), "bar"),
        KpiItem("BMEP", _f(perf, "BMEP_bar_mean"), "bar"),
        KpiItem("ηᵢ", None if eta is None else eta * 100.0, "%"),
        KpiItem("P_max", _f(perf, "P_peak_bar"), "bar"),
        KpiItem("O₂ ṁ", _f(perf, "mdot_o2_inj_g_s"), "g/s", digits=3),
        KpiItem("H₂ ṁ", _f(perf, "mdot_h2_inj_g_s"), "g/s", digits=3),
    ]


def format_kpi(item: KpiItem) -> str:
    if item.value is None:
        return f"{item.label}: —"
    return f"{item.label}: {item.value:.{item.digits}f} {item.unit}"


def meta_line(out_dir: Path) -> str:
    summary = load_summary(out_dir)
    cycles = summary.get("cycles_run", "—")
    conv = summary.get("converged", "—")
    speed = summary.get("speed_rpm", "—")
    o2 = summary.get("m_o2_g_cycle", "—")
    return f"Cycles: {cycles} · Converged: {conv} · {speed} rpm · O₂ {o2} g/cycle"
