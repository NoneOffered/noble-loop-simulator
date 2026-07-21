"""Cantera reference solver for autoignition-delay benchmarking.

Matches the offline table generator (``generate_autoignition_delay_table._solve_one``):
adiabatic constant-volume ``IdealGasReactor``, ignition delay = time of max dT/dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MECHANISM = REPO_ROOT / "mechanisms" / "wang_h2" / "wang_h2.yaml"

DEFAULT_RTOL = 1.0e-10
DEFAULT_ATOL = 1.0e-16
DEFAULT_MAX_TIME_S = 1.0
DEFAULT_TEMPERATURE_RISE_K = 400.0


@dataclass(frozen=True)
class AutoignitionReferenceResult:
    """Ignition-delay metrics from a single CV reactor integration."""

    T_K: float
    p_Pa: float
    phi: float
    X_H2O: float
    X_Ar: float
    tau_dTdt_max_s: float
    tau_dT_s: float
    tau_OH_max_s: float
    tau_dOH_dt_max_s: float
    ignited: bool
    error_message: str

    @property
    def tau_s(self) -> float:
        """Primary delay used by the lookup table (max dT/dt time)."""
        return self.tau_dTdt_max_s


def solve_autoignition_delay_cantera(
    T_K: float,
    p_Pa: float,
    phi: float,
    X_H2O: float,
    X_Ar: float,
    *,
    mechanism_path: str | Path | None = None,
    max_time_s: float = DEFAULT_MAX_TIME_S,
    temperature_rise_K: float = DEFAULT_TEMPERATURE_RISE_K,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    record_oh_criteria: bool = True,
) -> AutoignitionReferenceResult:
    """Integrate one CV adiabatic reactor case and return delay metrics."""
    import cantera as ct

    from noble_loop.combustion.autoignition_mixture import build_mixture

    mech = Path(mechanism_path) if mechanism_path is not None else DEFAULT_MECHANISM
    mix = build_mixture(phi, X_H2O, X_Ar)
    X = mix.as_dict()

    nan = float("nan")
    base = dict(
        T_K=float(T_K),
        p_Pa=float(p_Pa),
        phi=float(phi),
        X_H2O=float(X_H2O),
        X_Ar=float(X_Ar),
        tau_dTdt_max_s=nan,
        tau_dT_s=nan,
        tau_OH_max_s=nan,
        tau_dOH_dt_max_s=nan,
        ignited=False,
        error_message="",
    )
    try:
        gas = ct.Solution(str(mech))
        gas.TPX = T_K, p_Pa, X
        try:
            r = ct.IdealGasReactor(gas, name="ign", energy="on", clone=True)
        except TypeError:
            r = ct.IdealGasReactor(gas, name="ign", energy="on")
        r.volume = 1.0
        net = ct.ReactorNet([r])
        net.rtol = float(rtol)
        net.atol = float(atol)

        t_max = float(max_time_s)
        dT_thresh = float(temperature_rise_K)
        T0 = float(r.T)
        oh_idx = gas.species_index("OH") if "OH" in gas.species_names else None

        times: list[float] = [0.0]
        temps: list[float] = [T0]
        ohs: list[float] = [float(gas.X[oh_idx]) if oh_idx is not None else 0.0]

        dt = 1e-8
        t = 0.0
        while t < t_max:
            t_target = min(t + dt, t_max)
            net.advance(t_target)
            t = float(net.time)
            times.append(t)
            temps.append(float(r.T))
            if oh_idx is not None:
                ohs.append(float(gas.X[oh_idx]))
            if len(temps) >= 2 and temps[-1] - temps[-2] > 5.0:
                dt = max(dt * 0.5, 1e-10)
            else:
                dt = min(dt * 1.5, 1e-3)
            if temps[-1] > T0 + 0.9 * dT_thresh and t > 10 * times[1]:
                if temps[-1] > T0 + 1.5 * dT_thresh:
                    break

        t_arr = np.asarray(times, dtype=float)
        T_arr = np.asarray(temps, dtype=float)
        if t_arr.size < 3:
            base["error_message"] = "Insufficient samples"
            return AutoignitionReferenceResult(**base)

        dTdt = np.gradient(T_arr, t_arr)
        i_peak = int(np.nanargmax(dTdt))
        if T_arr.max() - T0 < 0.25 * dT_thresh:
            base["error_message"] = "No ignition before max_time"
            return AutoignitionReferenceResult(**base)

        base["tau_dTdt_max_s"] = float(t_arr[i_peak])
        base["ignited"] = True

        T_target = T0 + dT_thresh
        above = np.where(T_arr >= T_target)[0]
        if above.size:
            i = int(above[0])
            if i == 0:
                base["tau_dT_s"] = float(t_arr[0])
            else:
                frac = (T_target - T_arr[i - 1]) / max(T_arr[i] - T_arr[i - 1], 1e-30)
                base["tau_dT_s"] = float(t_arr[i - 1] + frac * (t_arr[i] - t_arr[i - 1]))

        if oh_idx is not None and record_oh_criteria:
            oh_arr = np.asarray(ohs, dtype=float)
            base["tau_OH_max_s"] = float(t_arr[int(np.nanargmax(oh_arr))])
            doh = np.gradient(oh_arr, t_arr)
            base["tau_dOH_dt_max_s"] = float(t_arr[int(np.nanargmax(doh))])

        return AutoignitionReferenceResult(**base)
    except Exception as exc:
        base["error_message"] = f"{type(exc).__name__}: {exc}"
        return AutoignitionReferenceResult(**base)


def iter_valid_table_nodes(table: Any) -> list[dict[str, float]]:
    """Enumerate valid (T, p, φ, X_H2O, X_Ar) nodes with stored τ from a table."""
    nodes: list[dict[str, float]] = []
    for i, T in enumerate(table.T_K):
        for j, p in enumerate(table.p_Pa):
            for k, phi in enumerate(table.phi):
                for m, w in enumerate(table.X_H2O):
                    for n, a in enumerate(table.X_Ar):
                        if float(w) + float(a) >= 1.0 - 1e-15:
                            continue
                        tau = float(table.tau_s[i, j, k, m, n])
                        nodes.append(
                            {
                                "T_K": float(T),
                                "p_Pa": float(p),
                                "phi": float(phi),
                                "X_H2O": float(w),
                                "X_Ar": float(a),
                                "tau_stored_s": tau,
                            }
                        )
    return nodes


def table_is_chemistry_generated(table: Any) -> bool:
    """True when metadata indicates a Cantera-built table (not synthetic)."""
    meta = getattr(table, "metadata", None) or {}
    if meta.get("synthetic"):
        return False
    if meta.get("mechanism_path") or meta.get("ignition_criterion"):
        return True
    return False
