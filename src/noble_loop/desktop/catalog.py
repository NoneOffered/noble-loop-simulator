"""Web-aligned crank-angle plot catalogue (mirrors frontend plotCatalog.ts)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from noble_loop.config import SimulatorConfig, load_config
from noble_loop.cycle_plots import build_cycle_plot_payload
from noble_loop.desktop.charts import ChartSpec, SeriesSpec, _safe_read_csv, _safe_read_json
from noble_loop.desktop.style import series_color


@dataclass(frozen=True)
class CyclePlotDef:
    id: str
    label: str
    chart_id: str
    series_keys: tuple[str, ...]
    y_title: str
    colors: tuple[str, ...] = ()
    per_cylinder: bool = True


# Keep ids / labels in sync with frontend/src/charts/plotCatalog.ts
CYCLE_PLOT_DEFS: tuple[CyclePlotDef, ...] = (
    CyclePlotDef("P_cyl", "Cylinder pressure", "NL-CH-04", ("P_cyl_bar",), "Cylinder pressure, P [bar]", ("#111111",)),
    CyclePlotDef(
        "P_manifolds",
        "Manifold pressures",
        "NL-CH-04",
        ("P_im_bar", "P_em_bar", "P_cd_bar"),
        "Pressure, P [bar]",
        ("#2471a3", "#c0392b", "#1e8449"),
        per_cylinder=False,
    ),
    CyclePlotDef("T_cyl", "Cylinder temperature (bulk)", "NL-CH-07", ("T_cyl_K",), "Cylinder temperature, T [K]", ("#c0392b",)),
    CyclePlotDef(
        "T_zones",
        "Unburned / burned temperatures",
        "NL-CH-07b",
        ("T_u_K", "T_b_K", "T_cyl_K"),
        "Temperature, T [K]",
        ("#2471a3", "#c0392b", "#7f8c8d"),
    ),
    CyclePlotDef("V_cyl", "Cylinder volume", "NL-CH-09", ("V_cyl_m3",), "Cylinder volume, V [m³]", ("#111111",)),
    CyclePlotDef("m_cyl", "Cylinder mass", "NL-CH-07", ("m_cyl_kg",), "Cylinder mass, m [kg]", ("#117a65",)),
    CyclePlotDef(
        "mdot_valves",
        "Valve mass flow",
        "NL-CH-08",
        ("mdot_int_kg_s", "mdot_exh_kg_s"),
        r"Mass flow rate, $\dot{m}$ [kg/s]",
        ("#2471a3", "#c0392b"),
    ),
    CyclePlotDef(
        "mdot_injection",
        "Injector mass flow",
        "NL-CH-13",
        ("mdot_h2_inj_kg_s", "mdot_o2_inj_kg_s"),
        r"Injection rate, $\dot{m}$ [kg/s]",
        ("#7d3c98", "#2471a3"),
        per_cylinder=False,
    ),
    CyclePlotDef(
        "Y_species",
        "Species mass fractions",
        "NL-CH-10",
        ("Y_O2", "Y_H2", "Y_H2O", "Y_AR"),
        "Mass fraction, Y [–]",
        ("#2471a3", "#7d3c98", "#1192e8", "#525252"),
    ),
    CyclePlotDef("tau_ignition", "Ignition delay τ", "NL-CH-25", ("tau_s",), "Ignition delay, τ [s]", ("#b45309",)),
    CyclePlotDef(
        "I_knock",
        "Livengood–Wu integral",
        "NL-CH-26",
        ("I_knock",),
        "Livengood–Wu integral, I [–]",
        ("#7d3c98",),
    ),
    CyclePlotDef(
        "Q_wall",
        "Cylinder wall heat rate",
        "NL-CH-27",
        ("Q_wall_kW",),
        "Heat from gas → wall [kW]",
        ("#c0392b",),
    ),
    CyclePlotDef(
        "Q_wall_cum",
        "Cylinder wall heat (cumulative)",
        "NL-CH-27",
        ("Q_wall_cum_kJ",),
        "Cumulative heat from gas → wall [kJ]",
        ("#922b21",),
    ),
)

DEFAULT_CYCLE_PLOT_IDS: tuple[str, ...] = (
    "P_cyl",
    "P_manifolds",
    "T_zones",
    "mdot_valves",
    "I_knock",
)

_SERIES_LABELS = {
    "P_cyl_bar": "P_cyl",
    "P_im_bar": "IM",
    "P_em_bar": "EM",
    "P_cd_bar": "CD",
    "T_cyl_K": "T_bulk",
    "T_u_K": "T_u",
    "T_b_K": "T_b",
    "V_cyl_m3": "V",
    "m_cyl_kg": "m",
    "mdot_int_kg_s": "Intake",
    "mdot_exh_kg_s": "Exhaust",
    "mdot_h2_inj_kg_s": "H₂ inj",
    "mdot_o2_inj_kg_s": "O₂ inj",
    "Y_O2": "O₂",
    "Y_H2": "H₂",
    "Y_H2O": "H₂O",
    "Y_AR": "Ar",
    "tau_s": "τ",
    "I_knock": "I",
    "Q_wall_kW": "Q̇_wall",
    "Q_wall_cum_kJ": "Q_wall",
}


def _resolve_config(out_dir: Path, config_path: Path | None) -> SimulatorConfig | None:
    if config_path is not None and config_path.is_file():
        try:
            return load_config(config_path)
        except Exception:
            pass
    # Prefer a project snapshot next to results if present.
    for name in ("config_used.yaml", "engine.yaml"):
        p = out_dir / name
        if p.is_file():
            try:
                return load_config(p)
            except Exception:
                pass
    return None


def available_catalog_ids(payload: dict[str, Any]) -> list[str]:
    avail = set(payload.get("available") or [])
    out: list[str] = []
    for d in CYCLE_PLOT_DEFS:
        if any(k in avail for k in d.series_keys):
            out.append(d.id)
    return out


def build_catalog_payload(
    out_dir: Path,
    *,
    cylinder_id: int = 1,
    config_path: Path | None = None,
    cfg: SimulatorConfig | None = None,
) -> dict[str, Any] | None:
    """Return the same payload shape the web CAE uses for cycle plots."""
    out_dir = Path(out_dir)
    df = _safe_read_csv(out_dir / "cycle.csv")
    if df is None or df.empty:
        return None
    summary = _safe_read_json(out_dir / "cycle_summary.json") or {}
    resolved = cfg or _resolve_config(out_dir, config_path)
    if resolved is None:
        # Minimal stub so ordered series still work without valve event markers.
        from noble_loop.config import load_config as _lc
        from pathlib import Path as _P

        root = _P(__file__).resolve().parents[3]
        default = root / "config" / "conventional_engine.yaml"
        if not default.is_file():
            return None
        resolved = _lc(default)
    return build_cycle_plot_payload(df, resolved, cylinder_id=cylinder_id, summary=summary)


def catalog_chart_from_payload(
    payload: dict[str, Any],
    plot_def: CyclePlotDef,
) -> ChartSpec | None:
    series_map = payload.get("series") or {}
    series: list[SeriesSpec] = []
    for i, key in enumerate(plot_def.series_keys):
        raw = series_map.get(key)
        if not raw:
            continue
        x = np.asarray(raw["theta_deg"], dtype=float)
        y = np.asarray(raw["values"], dtype=float)
        color = (
            plot_def.colors[i]
            if i < len(plot_def.colors)
            else series_color(i)
        )
        series.append(
            SeriesSpec(
                label=_SERIES_LABELS.get(key, key),
                x=x,
                y=y,
                color=color,
            )
        )
    if not series:
        return None
    events = list(payload.get("events") or [])
    title = plot_def.label
    if plot_def.per_cylinder:
        title = f"{plot_def.label} — cyl {payload.get('cylinder_id', 1)}"
    return ChartSpec(
        chart_id=plot_def.chart_id,
        title=title,
        kind="lines",
        xlabel="Crank angle [deg]",
        ylabel=plot_def.y_title,
        series=series,
        period_deg=float(payload.get("period_deg") or 720.0),
        events=events,
    )


def build_selected_catalog_charts(
    out_dir: Path,
    selected_ids: list[str],
    *,
    cylinder_id: int = 1,
    config_path: Path | None = None,
) -> list[ChartSpec]:
    payload = build_catalog_payload(out_dir, cylinder_id=cylinder_id, config_path=config_path)
    if payload is None:
        return []
    by_id = {d.id: d for d in CYCLE_PLOT_DEFS}
    out: list[ChartSpec] = []
    for pid in selected_ids:
        d = by_id.get(pid)
        if d is None:
            continue
        spec = catalog_chart_from_payload(payload, d)
        if spec is not None:
            out.append(spec)
    return out
