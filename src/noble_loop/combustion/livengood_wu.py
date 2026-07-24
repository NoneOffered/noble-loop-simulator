"""Livengood–Wu knock integral over an end-gas trajectory.

Governing discrete update (constant τ within a crank-angle step)::

    I_{k+1} = I_k + Δt_k / τ_k

with crank-angle time step::

    Δt [s] = Δθ [deg] / (6 N)     ,  N = engine speed [rpm]

Autoignition is identified when I crosses 1. The crossing crank angle is
linearly interpolated within the step that straddles I = 1.

The integral is meaningful only while the Wiebe burned-mass fraction is
strictly between 0 and 1 (active combustion). Outside that window I is held
at 0 — compression / expansion end-gas has no Livengood–Wu interpretation
in this model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np

from noble_loop.combustion.autoignition_mixture import (
    AutoignitionMixture,
    axes_from_mass_fractions,
    quaternary_from_mole_fractions,
)

IntegralStart = Literal["intake_valve_closure", "spark_timing"]
NoIgnitionPolicy = Literal["infinite_delay", "error"]
OutOfRangePolicy = Literal["error", "clamp"]


def ca_step_to_dt_s(dtheta_deg: float, speed_rpm: float) -> float:
    """Convert a crank-angle step to seconds: Δt = Δθ / (6 N)."""
    n = float(speed_rpm)
    if n <= 0.0:
        raise ValueError(f"engine speed must be > 0 rpm, got {speed_rpm}")
    return float(dtheta_deg) / (6.0 * n)


def interpolate_threshold_crossing(
    theta0: float,
    theta1: float,
    i0: float,
    i1: float,
    *,
    threshold: float = 1.0,
) -> float | None:
    """Return θ where I crosses ``threshold``, or None if no crossing."""
    if i0 >= threshold:
        return float(theta0)
    if i1 < threshold:
        return None
    di = i1 - i0
    if abs(di) < 1e-30:
        return float(theta1)
    frac = (threshold - i0) / di
    frac = min(1.0, max(0.0, float(frac)))
    return float(theta0 + frac * (theta1 - theta0))


def wiebe_burn_active(
    xb: float | None,
    *,
    dxb_dtheta: float | None = None,
    theta_deg: float | None = None,
    wiebe_soc_deg: float | None = None,
    wiebe_eoc_deg: float | None = None,
    xb_eps: float = 1e-12,
) -> bool:
    """True only during the open Wiebe interval (progress between 0 and 1).

    Prefer crank-angle SOC→EOC when provided (same aTDC basis as ``theta_tdc``).
    Otherwise require ``0 < x_b < 1`` and, when burn rate is available,
    ``dx_b/dθ > 0`` so the post-EOC plateau (x_b ≈ 1−e^{−a} < 1) is excluded.
    """
    if (
        wiebe_soc_deg is not None
        and wiebe_eoc_deg is not None
        and theta_deg is not None
    ):
        # Half-open [SOC, EOC): include the first burning sample, exclude EOC+.
        return float(wiebe_soc_deg) <= float(theta_deg) < float(wiebe_eoc_deg)
    if xb is None:
        return False
    x = float(xb)
    if not (xb_eps < x < 1.0 - xb_eps):
        return False
    if dxb_dtheta is not None and float(dxb_dtheta) <= 1e-14:
        return False
    return True


@dataclass
class LivengoodWuResult:
    """Time histories and knock prediction for one closed-cycle event."""

    theta_deg: np.ndarray
    tau_s: np.ndarray
    dI: np.ndarray
    I: np.ndarray
    autoignition_detected: bool
    theta_autoignition_deg: float | None
    integral_start: str
    model: str
    notes: list[str] = field(default_factory=list)
    composition: AutoignitionMixture | None = None

    def as_dict(self) -> dict:
        return {
            "theta_deg": self.theta_deg.tolist(),
            "tau_s": self.tau_s.tolist(),
            "dI": self.dI.tolist(),
            "I": self.I.tolist(),
            "autoignition_detected": self.autoignition_detected,
            "theta_autoignition_deg": self.theta_autoignition_deg,
            "integral_start": self.integral_start,
            "model": self.model,
            "notes": list(self.notes),
            "composition": None if self.composition is None else self.composition.as_dict(),
            "phi": None if self.composition is None else self.composition.phi,
            "X_H2O": None if self.composition is None else self.composition.X_H2O,
            "X_Ar": None if self.composition is None else self.composition.X_Ar,
        }


@dataclass
class EndGasState:
    """One sample of unburned end-gas conditions."""

    theta_deg: float
    T_u_K: float
    p_Pa: float
    m_u_kg: float | None = None
    xb: float | None = None
    dxb_dtheta: float | None = None
    Y_u: Mapping[str, float] | None = None
    X_u: Mapping[str, float] | None = None


class DelayModel:
    """Protocol-like base for τ(T_u, p, composition) providers."""

    name: str = "base"

    def tau_s(
        self,
        T_u_K: float,
        p_Pa: float,
        mix: AutoignitionMixture,
    ) -> float:
        raise NotImplementedError


def integrate_livengood_wu(
    states: Sequence[EndGasState],
    *,
    delay_model: DelayModel,
    speed_rpm: float,
    mix: AutoignitionMixture | None = None,
    integral_start: IntegralStart = "intake_valve_closure",
    spark_timing_deg_aTDC: float | None = None,
    no_ignition_policy: NoIgnitionPolicy = "infinite_delay",
    m_u_cutoff_kg: float = 1e-10,
    xb_cutoff: float = 0.999,
    wiebe_soc_deg: float | None = None,
    wiebe_eoc_deg: float | None = None,
    only_during_wiebe: bool = True,
) -> LivengoodWuResult:
    """Accumulate the Livengood–Wu integral along an end-gas trajectory.

    Parameters
    ----------
    states:
        Ordered end-gas samples (typically closed-cycle trajectory points).
        Composition may be supplied once via ``mix`` or per-sample ``Y_u``/``X_u``.
    delay_model:
        Object with ``tau_s(T_u, p, mix)`` returning delay in seconds (may be
        ``inf`` / NaN for no-ignition).
    integral_start:
        ``intake_valve_closure`` — accumulate from the first sample (legacy),
        still subject to the Wiebe-window gate when ``only_during_wiebe``.
        ``spark_timing`` — hold I = 0 until θ ≥ spark.
    only_during_wiebe:
        If True (default), I is identically 0 outside the active Wiebe burn
        (0 < x_b < 1). When no ``xb`` / SOC–EOC is present, the legacy
        ungated integral is used and a note is recorded.
    """
    if len(states) < 2:
        raise ValueError("Need at least two end-gas states for Livengood–Wu")

    notes: list[str] = []
    resolved_mix = mix
    if resolved_mix is None:
        for st in states:
            if st.X_u is not None:
                resolved_mix = quaternary_from_mole_fractions(st.X_u)
                break
            if st.Y_u is not None:
                resolved_mix = axes_from_mass_fractions(st.Y_u)
                break
    if resolved_mix is None:
        raise ValueError(
            "Composition required: pass mix= or provide Y_u/X_u on end-gas states"
        )

    n = len(states)
    theta = np.array([float(s.theta_deg) for s in states], dtype=float)
    tau = np.full(n, np.nan, dtype=float)
    dI = np.zeros(n, dtype=float)
    I = np.zeros(n, dtype=float)

    has_xb = any(s.xb is not None for s in states)
    gate_wiebe = bool(only_during_wiebe) and (
        has_xb or (wiebe_soc_deg is not None and wiebe_eoc_deg is not None)
    )
    if only_during_wiebe and gate_wiebe:
        notes.append(
            "Livengood–Wu integral gated to active Wiebe burn "
            "(0 < x_b < 1); I = 0 outside that window"
        )
    elif only_during_wiebe and not gate_wiebe:
        notes.append(
            "No Wiebe x_b / SOC–EOC on trajectory — using ungated integral "
            "(legacy). Prefer recording x_b for burn-window gating."
        )

    accumulating = integral_start == "intake_valve_closure"
    if integral_start == "spark_timing":
        if spark_timing_deg_aTDC is None:
            raise ValueError("spark_timing_deg_aTDC required when integral_start=spark_timing")
        notes.append(f"Integral held at 0 until spark at {spark_timing_deg_aTDC} deg aTDC")

    autoignition = False
    theta_ai: float | None = None
    end_gas_gone = False
    I_run = 0.0

    for k in range(n):
        st = states[k]
        if not accumulating and integral_start == "spark_timing":
            if float(st.theta_deg) + 1e-12 >= float(spark_timing_deg_aTDC):
                accumulating = True

        if st.m_u_kg is not None and float(st.m_u_kg) <= m_u_cutoff_kg:
            end_gas_gone = True
        if st.xb is not None and float(st.xb) >= xb_cutoff:
            if st.m_u_kg is None or float(st.m_u_kg) <= m_u_cutoff_kg:
                end_gas_gone = True

        in_wiebe = True
        if gate_wiebe:
            in_wiebe = wiebe_burn_active(
                st.xb,
                dxb_dtheta=st.dxb_dtheta,
                theta_deg=float(st.theta_deg),
                wiebe_soc_deg=wiebe_soc_deg,
                wiebe_eoc_deg=wiebe_eoc_deg,
            )

        if end_gas_gone or (gate_wiebe and not in_wiebe):
            if gate_wiebe and not in_wiebe:
                I_run = 0.0
                I[k] = 0.0
                dI[k] = 0.0
                tau[k] = np.nan
            else:
                tau[k] = np.inf
                I[k] = I[k - 1] if k > 0 else 0.0
            continue

        sample_mix = resolved_mix
        if st.X_u is not None:
            sample_mix = quaternary_from_mole_fractions(st.X_u)
        elif st.Y_u is not None:
            sample_mix = axes_from_mass_fractions(st.Y_u)

        try:
            tau_k = float(delay_model.tau_s(st.T_u_K, st.p_Pa, sample_mix))
        except Exception as exc:
            raise RuntimeError(
                f"Delay model failed at θ={st.theta_deg} deg, "
                f"T_u={st.T_u_K} K, p={st.p_Pa} Pa, mix={sample_mix}: {exc}"
            ) from exc

        if not np.isfinite(tau_k) or tau_k <= 0.0:
            if no_ignition_policy == "error":
                raise ValueError(
                    f"No-ignition / non-finite τ at θ={st.theta_deg} deg "
                    f"(T_u={st.T_u_K} K, p={st.p_Pa} Pa, mix={sample_mix})"
                )
            tau_k = float("inf")
            notes.append(
                f"No-ignition τ at θ={st.theta_deg:.2f} deg "
                f"(T_u={st.T_u_K:.1f} K, p={st.p_Pa/1e5:.2f} bar) → infinite delay"
            )

        tau[k] = tau_k

        if k == 0 or not accumulating:
            I[k] = 0.0
            I_run = 0.0
            continue

        dtheta = float(theta[k] - theta[k - 1])
        if dtheta <= 0.0:
            I[k] = I_run
            continue

        prev_in = True
        if gate_wiebe:
            prev = states[k - 1]
            prev_in = wiebe_burn_active(
                prev.xb,
                dxb_dtheta=prev.dxb_dtheta,
                theta_deg=float(prev.theta_deg),
                wiebe_soc_deg=wiebe_soc_deg,
                wiebe_eoc_deg=wiebe_eoc_deg,
            )
        if not prev_in:
            I_run = 0.0
            dI[k] = 0.0
            I[k] = 0.0
            continue

        dt = ca_step_to_dt_s(dtheta, speed_rpm)
        tau_step = float(tau[k - 1]) if np.isfinite(tau[k - 1]) else tau_k
        if not np.isfinite(tau_step) or tau_step <= 0.0:
            dI[k] = 0.0
        else:
            dI[k] = dt / tau_step
        I_prev = I_run
        I_run = I_prev + dI[k]
        I[k] = I_run

        if not autoignition and I_prev < 1.0 <= I_run:
            theta_ai = interpolate_threshold_crossing(
                float(theta[k - 1]), float(theta[k]), float(I_prev), float(I_run)
            )
            autoignition = True

    if end_gas_gone:
        notes.append("Knock integral frozen after unburned end gas depleted")

    return LivengoodWuResult(
        theta_deg=theta,
        tau_s=tau,
        dI=dI,
        I=I,
        autoignition_detected=autoignition,
        theta_autoignition_deg=theta_ai,
        integral_start=integral_start,
        model=getattr(delay_model, "name", type(delay_model).__name__),
        notes=notes,
        composition=resolved_mix,
    )


def trajectory_to_end_gas_states(
    traj: Mapping[str, Sequence],
    *,
    theta_key: str = "theta_tdc",
    prefer_unburned: bool = True,
) -> list[EndGasState]:
    """Build end-gas samples from a closed-cycle trajectory dict.

    Prefers ``T_u`` when present. Shared zone pressure ``P`` is used (equal-P
    two-zone model). Falls back to bulk ``T`` only when ``T_u`` is absent —
    callers should treat that as a one-zone limitation.
    """
    if "P" not in traj:
        raise KeyError("Trajectory missing pressure key 'P'")
    n = len(traj["P"])
    if theta_key not in traj or not traj[theta_key]:
        theta_key = "theta_local" if "theta_local" in traj else "theta_path"
    thetas = traj[theta_key]

    has_Tu = prefer_unburned and "T_u" in traj and len(traj["T_u"]) == n
    T_key = "T_u" if has_Tu else "T"
    if T_key not in traj:
        raise KeyError(f"Trajectory missing temperature key '{T_key}'")

    Y_u_list = traj.get("Y_u")
    m_u_list = traj.get("m_u")
    xb_list = traj.get("xb")
    dxb_list = traj.get("dxb_dtheta")

    states: list[EndGasState] = []
    for i in range(n):
        Y_u = None
        if Y_u_list is not None and i < len(Y_u_list):
            Y_u = dict(Y_u_list[i]) if Y_u_list[i] is not None else None
        states.append(
            EndGasState(
                theta_deg=float(thetas[i]),
                T_u_K=float(traj[T_key][i]),
                p_Pa=float(traj["P"][i]),
                m_u_kg=None if m_u_list is None else float(m_u_list[i]),
                xb=None if xb_list is None else float(xb_list[i]),
                dxb_dtheta=(
                    None if dxb_list is None or i >= len(dxb_list) else float(dxb_list[i])
                ),
                Y_u=Y_u,
            )
        )
    return states
