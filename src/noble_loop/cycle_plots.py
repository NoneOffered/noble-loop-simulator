"""Crank-angle plot helpers: wrap-safe ordering + cycle event markers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from noble_loop.config import SimulatorConfig


def ordered_crank_xy(
    th: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    *,
    period_deg: float = 720.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Order samples by crank angle so plots do not stroke across a cycle wrap.

    Last-cycle CSV exports are often ``…, 716, 718, 0``, which draws a diagonal
    wrap-around line from the end of the cycle back to TDC.
    """
    th_a = np.asarray(th, dtype=float)
    y_a = np.asarray(y, dtype=float)
    if th_a.size < 2:
        return th_a, y_a
    # Drop NaN pairs
    mask = np.isfinite(th_a) & np.isfinite(y_a)
    th_a = th_a[mask]
    y_a = y_a[mask]
    if th_a.size < 2:
        return th_a, y_a
    # Detect wrap (large negative step) or out-of-order end sample
    if np.any(np.diff(th_a) < -0.25 * float(period_deg)):
        order = np.argsort(th_a, kind="mergesort")
        return th_a[order], y_a[order]
    return th_a, y_a


def cycle_event_markers(
    cfg: SimulatorConfig,
    *,
    cylinder_id: int = 1,
    autoignition_theta_aTDC: float | None = None,
    wiebe_soc_deg_aTDC: float | None = None,
    wiebe_eoc_deg_aTDC: float | None = None,
) -> list[dict[str, Any]]:
    """TDC / BDC / IVO / IVC / EVO / EVC / Spark / SOC / EOC / AI on the global CA axis.

    ``autoignition_theta_aTDC`` is deg aTDC (same convention as spark / SOC).
    When set, an **AI** marker is added at the Livengood–Wu I=1 crossing.
    Optional ``wiebe_*`` override the config SOC and mark end-of-combustion from
    the last closed-cycle event (flame-speed duration may differ from YAML).
    """
    period = float(cfg.engine.cycle_degrees)
    phases = cfg.engine.firing_phases_deg or {}
    phase = float(phases.get(cylinder_id, phases.get(str(cylinder_id), 0.0)))  # type: ignore[arg-type]

    def _g(local_deg: float) -> float:
        return float(np.mod(float(local_deg) + phase, period))

    events: list[dict[str, Any]] = [
        {"angle_deg": _g(0.0), "label": "TDC", "kind": "dead_centre", "color": "#525252"},
        {"angle_deg": _g(180.0), "label": "BDC", "kind": "dead_centre", "color": "#8d8d8d"},
        {"angle_deg": _g(360.0), "label": "TDC", "kind": "dead_centre", "color": "#525252"},
        {"angle_deg": _g(540.0), "label": "BDC", "kind": "dead_centre", "color": "#8d8d8d"},
        {
            "angle_deg": _g(float(cfg.valves.intake.open_deg)),
            "label": "IVO",
            "kind": "valve",
            "color": "#0f62fe",
        },
        {
            "angle_deg": _g(float(cfg.valves.intake.close_deg)),
            "label": "IVC",
            "kind": "valve",
            "color": "#0f62fe",
        },
        {
            "angle_deg": _g(float(cfg.valves.exhaust.open_deg)),
            "label": "EVO",
            "kind": "valve",
            "color": "#da1e28",
        },
        {
            "angle_deg": _g(float(cfg.valves.exhaust.close_deg)),
            "label": "EVC",
            "kind": "valve",
            "color": "#da1e28",
        },
    ]
    cp = cfg.combustion_placeholder
    spark = getattr(cp, "spark_timing_deg_aTDC", None)
    if spark is not None:
        events.append(
            {
                "angle_deg": _g(float(spark)),
                "label": "Spark",
                "kind": "spark",
                "color": "#f1c21b",
            }
        )
    soc = (
        float(wiebe_soc_deg_aTDC)
        if wiebe_soc_deg_aTDC is not None
        else float(cp.resolved_soc_deg_aTDC())
    )
    events.append(
        {
            "angle_deg": _g(soc),
            "label": "SOC",
            "kind": "combustion",
            "color": "#ff832b",
        }
    )
    if wiebe_eoc_deg_aTDC is not None and np.isfinite(float(wiebe_eoc_deg_aTDC)):
        events.append(
            {
                "angle_deg": _g(float(wiebe_eoc_deg_aTDC)),
                "label": "EOC",
                "kind": "combustion",
                "color": "#ff832b",
            }
        )
    if autoignition_theta_aTDC is not None and np.isfinite(autoignition_theta_aTDC):
        events.append(
            {
                "angle_deg": _g(float(autoignition_theta_aTDC)),
                "label": "AI",
                "kind": "autoignition",
                "color": "#9f1853",
            }
        )
    return events


def _autoignition_theta_from_summary(
    summary: dict[str, Any] | None,
    cylinder_id: int,
) -> float | None:
    """Return deg-aTDC AI angle for ``cylinder_id`` if knock was detected."""
    if not summary:
        return None
    ai = summary.get("autoignition") or {}
    hist = (ai.get("histories") or {}).get(str(int(cylinder_id)))
    if isinstance(hist, dict) and hist.get("autoignition_detected"):
        th = hist.get("theta_autoignition_deg")
        if th is not None and np.isfinite(float(th)):
            return float(th)
    for ev in ai.get("events") or []:
        if int(ev.get("cylinder_id", -1)) != int(cylinder_id):
            continue
        if not ev.get("autoignition_detected"):
            continue
        th = ev.get("theta_autoignition_deg")
        if th is not None and np.isfinite(float(th)):
            return float(th)
    return None


def _wiebe_window_from_summary(
    summary: dict[str, Any] | None,
    cylinder_id: int,
) -> tuple[float | None, float | None]:
    """Return (SOC, EOC) deg aTDC from the last L–W / closed-cycle history."""
    if not summary:
        return None, None
    hist = ((summary.get("autoignition") or {}).get("histories") or {}).get(
        str(int(cylinder_id))
    )
    if not isinstance(hist, dict):
        return None, None
    soc = hist.get("wiebe_soc_deg")
    eoc = hist.get("wiebe_eoc_deg")
    soc_f = float(soc) if soc is not None and np.isfinite(float(soc)) else None
    eoc_f = float(eoc) if eoc is not None and np.isfinite(float(eoc)) else None
    return soc_f, eoc_f


def build_cycle_plot_payload(
    df: pd.DataFrame,
    cfg: SimulatorConfig,
    *,
    cylinder_id: int = 1,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ordered last-cycle series + event markers for the CAE plots tab.

    When ``summary`` includes autoignition / cylinder heat histories for this
    cylinder, those closed-cycle traces are mapped onto the global CA axis and
    exposed as extra series.
    """
    period = float(cfg.engine.cycle_degrees)
    if "theta_global_deg" not in df.columns:
        raise ValueError("cycle.csv missing theta_global_deg")

    th = df["theta_global_deg"].to_numpy(dtype=float)
    # Prefer last cycle window if multi-cycle continuous export ever appears
    if th.size and (float(np.nanmax(th)) - float(np.nanmin(th))) > period * 1.5:
        th_mod = np.mod(th, period)
        cut = float(np.nanmax(th)) - period
        mask = th >= cut
        th = th_mod[mask]
        df = df.loc[mask].copy()
        df["theta_global_deg"] = th

    def _series(col: str, *, scale: float = 1.0) -> dict[str, list[float]] | None:
        if col not in df.columns:
            return None
        x, y = ordered_crank_xy(df["theta_global_deg"], df[col] * scale, period_deg=period)
        return {"theta_deg": [float(v) for v in x], "values": [float(v) for v in y]}

    cid = int(cylinder_id)

    def _history_series(
        hist: dict[str, Any],
        value_key: str,
        *,
        scale: float = 1.0,
        negate: bool = False,
    ) -> dict[str, list[float]] | None:
        th_a = np.asarray(hist.get("theta_deg") or [], dtype=float)
        y_a = np.asarray(hist.get(value_key) or [], dtype=float)
        if th_a.size == 0 or y_a.size != th_a.size:
            return None
        phases = cfg.engine.firing_phases_deg or {}
        phase = float(phases.get(cid, phases.get(str(cid), 0.0)))  # type: ignore[arg-type]
        # Closed-cycle histories use deg aTDC → local (0 = firing TDC) → global
        local = np.mod(th_a, period)
        th_g = np.mod(local + phase, period)
        y_scaled = y_a * scale
        if negate:
            y_scaled = -y_scaled
        x, y = ordered_crank_xy(th_g, y_scaled, period_deg=period)
        return {"theta_deg": [float(v) for v in x], "values": [float(v) for v in y]}

    series: dict[str, dict[str, list[float]] | None] = {
        "P_cyl_bar": _series(f"P_cyl{cid}_Pa", scale=1.0e-5),
        "T_cyl_K": _series(f"T_cyl{cid}_K"),
        "T_u_K": _series(f"T_u_cyl{cid}_K"),
        "T_b_K": _series(f"T_b_cyl{cid}_K"),
        "V_cyl_m3": _series(f"V_cyl{cid}_m3"),
        "m_cyl_kg": _series(f"m_cyl{cid}_kg"),
        "mdot_int_kg_s": _series(f"mdot_int{cid}"),
        "mdot_exh_kg_s": _series(f"mdot_exh{cid}"),
        "Y_O2": _series(f"Y_cyl{cid}_O2"),
        "Y_H2": _series(f"Y_cyl{cid}_H2"),
        "Y_H2O": _series(f"Y_cyl{cid}_H2O"),
        "Y_AR": _series(f"Y_cyl{cid}_AR"),
        "P_im_bar": _series("P_im_Pa", scale=1.0e-5),
        "P_em_bar": _series("P_em_Pa", scale=1.0e-5),
        "P_cd_bar": _series("P_cd_Pa", scale=1.0e-5),
    }

    # Aggregate injector columns into H₂ / O₂ totals when present in cycle.csv.
    def _sum_inj(substr: str) -> dict[str, list[float]] | None:
        cols = [
            c
            for c in df.columns
            if c.startswith("mdot_inj_")
            and c.endswith("_kg_s")
            and substr in c.lower()
        ]
        if not cols:
            return None
        y = np.zeros(len(df), dtype=float)
        for c in cols:
            y += df[c].to_numpy(dtype=float)
        x, yy = ordered_crank_xy(df["theta_global_deg"], y, period_deg=period)
        return {"theta_deg": [float(v) for v in x], "values": [float(v) for v in yy]}

    series["mdot_h2_inj_kg_s"] = _sum_inj("h2")
    series["mdot_o2_inj_kg_s"] = _sum_inj("o2")

    if summary:
        ai_hist = ((summary.get("autoignition") or {}).get("histories") or {}).get(str(cid))
        if isinstance(ai_hist, dict):
            series["tau_s"] = _history_series(ai_hist, "tau_s")
            series["I_knock"] = _history_series(ai_hist, "I")
        ht_hist = (
            (summary.get("cylinder_heat_transfer") or {}).get("histories") or {}
        ).get(str(cid))
        if isinstance(ht_hist, dict):
            series["Q_wall_kW"] = _history_series(
                ht_hist, "Q_dot_wall_W", scale=1.0e-3, negate=True
            )
            series["Q_wall_cum_kJ"] = _history_series(
                ht_hist, "Q_wall_J", scale=1.0e-3, negate=True
            )

    wiebe_soc, wiebe_eoc = _wiebe_window_from_summary(summary, cid)
    events = cycle_event_markers(
        cfg,
        cylinder_id=cid,
        autoignition_theta_aTDC=_autoignition_theta_from_summary(summary, cid),
        wiebe_soc_deg_aTDC=wiebe_soc,
        wiebe_eoc_deg_aTDC=wiebe_eoc,
    )
    return {
        "period_deg": period,
        "cylinder_id": cid,
        "series": {k: v for k, v in series.items() if v is not None},
        "events": events,
        "available": [k for k, v in series.items() if v is not None],
    }
