"""Coupled gas-exchange ODE + fixed-step / SciPy adaptive integration.

Default path is fixed RK4 over each CA sample (no adaptive solve_ivp overhead).
Optional RK23/RK45 use SciPy with looser tolerances. Cantera anchors sync once
per CA sample; frozen-cp updates inside the RHS. Orifice direction is smoothed
to remove Euler hunting. Valve areas come from precomputed LUTs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from noble_loop.condenser import CondenserModel, approx_h2o_vapor_enthalpy_J_per_kg, fold_condensation
from noble_loop.flow import isentropic_orifice_mdot
from noble_loop.injection import (
    InjectorRuntime,
    WaterInjectorRuntime,
    fold_liquid_evaporation,
    instantaneous_mdot,
    instantaneous_water_mdot,
    liquid_water_evaporation_rate,
    mdots_topup_o2_target,
    water_h_fg_J_per_kg,
)
from noble_loop.kernels_numba import numba_enabled, soft_orifice_mdot_jit
from noble_loop.manifold import ControlVolume
from noble_loop.runner import LumpedRunner
from noble_loop.thermo import ThermoState


DEFAULT_TRACKED = ("O2", "N2")


@dataclass
class OdeNumerics:
    method: str = "fixed_rk4"
    rtol: float = 1e-3
    atol: float = 1e-6
    max_step_s: float | None = None
    fixed_substeps: int = 1


@dataclass
class FastState:
    """Frozen-cp intensive state for RHS evaluations between Cantera syncs."""

    T: float
    P: float
    density: float
    u: float
    h: float
    cp: float
    cv: float
    gamma: float
    R: float
    Y: np.ndarray  # mass fractions aligned with GasExchangeODE.sp


def species_pack(Y: dict[str, float], names: tuple[str, ...], mass: float = 1.0) -> np.ndarray:
    """Pack per-species masses ``m·Y_i`` for every tracked species (incl. ballast)."""
    m = float(mass)
    return np.array([m * float(Y.get(sp, 0.0)) for sp in names], dtype=float)


def species_unpack(
    m_sp: np.ndarray, names: tuple[str, ...], mass: float = 1.0
) -> dict[str, float]:
    """Rebuild Y from per-species masses.

    Species masses are the conserved representation (including AR). Fractions
    are ``m_i / Σm_j`` so ballast cannot be invented or destroyed by a
    remainder formula.
    """
    del mass  # total mass follows Σ m_i
    mi = np.maximum(np.asarray(m_sp, dtype=float), 0.0)
    s = float(mi.sum())
    if s <= 1e-30:
        n = len(names)
        return {names[i]: (1.0 if i == n - 1 else 0.0) for i in range(n)}
    return {names[i]: float(mi[i] / s) for i in range(len(names))}


def species_unpack_arr(m_sp: np.ndarray, n_sp: int, mass: float = 1.0) -> np.ndarray:
    """Unpack per-species masses → mass-fraction vector."""
    del mass
    Y = np.maximum(np.asarray(m_sp, dtype=float), 0.0)
    if Y.shape[0] != n_sp:
        out = np.zeros(n_sp, dtype=float)
        n = min(n_sp, Y.shape[0])
        out[:n] = Y[:n]
        Y = out
    s = float(Y.sum())
    if s <= 1e-30:
        Y = np.zeros(n_sp, dtype=float)
        Y[-1] = 1.0
        return Y
    return Y / s


def species_dict_to_arr(Y: dict[str, float], names: tuple[str, ...]) -> np.ndarray:
    arr = np.array([float(Y.get(sp, 0.0)) for sp in names], dtype=float)
    s = float(arr.sum())
    if s > 0.0:
        arr /= s
    return arr


def species_arr_to_dict(Y: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    return {names[i]: float(Y[i]) for i in range(len(names))}


def strip_water_y(Y: np.ndarray, sp: tuple[str, ...], water: str = "H2O") -> np.ndarray:
    """Return mass fractions with ``water`` removed and renormalized."""
    Yd = np.asarray(Y, dtype=float).copy()
    try:
        wi = sp.index(water)
    except ValueError:
        return Yd
    Yd[wi] = 0.0
    s = float(Yd.sum())
    if s > 1e-15:
        Yd /= s
    return Yd


def dry_recycle_stream_enthalpy(
    mdot_wet: float,
    h_wet: float,
    mdot_dry: float,
    h_strip: float,
) -> float:
    """Specific enthalpy of the dry CD→IM gas after perfect-dryer knockout.

    Energy split of the wet orifice stream:
    ``ṁ_wet·h_wet = ṁ_dry·h_dry + ṁ_strip·h_strip`` with
    ``ṁ_strip = ṁ_wet − ṁ_dry``. Using wet ``h`` on dry ``ṁ`` understates
    inflow by ~y_H2O·|h_H2O| (~MJ/kg) and collapses IM temperature to the floor.
    """
    m_w = float(mdot_wet)
    m_d = float(mdot_dry)
    if m_d <= 1e-15:
        return float(h_wet)
    m_s = m_w - m_d
    if m_s <= 1e-15:
        return float(h_wet)
    return (m_w * float(h_wet) - m_s * float(h_strip)) / m_d


def soft_bidirectional_mdot(A_eff: float, a: FastState, b: FastState) -> float:
    """Mass flow a→b (positive). Smooth in ΔP to remove sign-flicker at closing."""
    if A_eff <= 0.0:
        return 0.0
    if numba_enabled():
        return float(
            soft_orifice_mdot_jit(
                A_eff, a.P, a.T, a.gamma, a.R, b.P, b.T, b.gamma, b.R
            )
        )
    dP = a.P - b.P
    P_ref = max(0.01 * max(a.P, b.P), 50.0)
    w = float(np.tanh(dP / P_ref))  # ∈ (−1, 1)
    if abs(w) < 1e-10:
        return 0.0
    if w > 0.0:
        mag = isentropic_orifice_mdot(A_eff, a.P, a.T, b.P, a.gamma, a.R)
        return float(w * mag)
    mag = isentropic_orifice_mdot(A_eff, b.P, b.T, a.P, b.gamma, b.R)
    return float(w * mag)


def _cv_to_fast(cv: ControlVolume, sp: tuple[str, ...]) -> FastState:
    st = cv.state
    R = st.cp - st.cv
    # Conserved cv.Y (not Cantera snapshot) so FastState matches pack().
    return FastState(
        T=st.T,
        P=st.P,
        density=st.density,
        u=st.u,
        h=st.h,
        cp=st.cp,
        cv=st.cv,
        gamma=st.gamma,
        R=R,
        Y=species_dict_to_arr(cv.Y, sp),
    )


_T_FLOOR_K = 150.0
_T_CEIL_K = 4000.0


def _update_fast(
    fast: FastState, mass: float, U: float, volume: float, Y: np.ndarray
) -> FastState:
    """Advance frozen-cp state from conserved (m, U, V, Y) without Cantera.

    Temperature is clipped to ``[_T_FLOOR_K, _T_CEIL_K]``. When the clip fires,
    ``u`` / ``h`` are projected onto the clipped T (same frozen-cp linearization)
    so orifice and wall rates are not evaluated with T≠u. Conserved ``U`` is
    corrected at CA sample boundaries via :func:`_project_cv_temperature`.
    """
    mass = max(mass, 1e-12)
    volume = max(volume, 1e-12)
    cv = max(fast.cv, 1.0)
    u_cons = U / mass
    T_raw = fast.T + (u_cons - fast.u) / cv
    T = min(max(T_raw, _T_FLOOR_K), _T_CEIL_K)
    if T != T_raw:
        u = fast.u + cv * (T - fast.T)
    else:
        u = u_cons
    rho = mass / volume
    P = rho * fast.R * T
    h = u + P / rho
    return FastState(
        T=T,
        P=P,
        density=rho,
        u=u,
        h=h,
        cp=fast.cp,
        cv=fast.cv,
        gamma=fast.gamma,
        R=fast.R,
        Y=np.asarray(Y, dtype=float).copy(),
    )


def _project_cv_temperature(cv: ControlVolume, fst: FastState) -> None:
    """Align conserved ``U`` with FastState after a temperature clip.

    Without this, ``T`` can sit on the 150 K floor while ``U/m`` stays colder,
    so Cantera refresh and energy rates never recover (mass grows, T stuck).
    """
    m = max(float(cv.mass_kg), 1e-12)
    u_cons = float(cv.U_J) / m
    if abs(u_cons - float(fst.u)) > 1e-6:
        cv.U_J = float(fst.u) * m


class GasExchangeODE:
    def __init__(
        self,
        *,
        cylinders: list,
        intake_manifold: ControlVolume,
        exhaust_manifold: ControlVolume,
        condenser: ControlVolume,
        A_em_to_condenser: float,
        A_recycle: float,
        crank,
        omega_deg_s: float,
        ivc_deg: float,
        evo_deg: float,
        species_names: tuple[str, ...] = DEFAULT_TRACKED,
        injectors: list[InjectorRuntime] | None = None,
        water_injector: WaterInjectorRuntime | None = None,
        intake_runners: dict[int, LumpedRunner] | None = None,
        exhaust_runners: dict[int, LumpedRunner] | None = None,
        condenser_model: CondenserModel | None = None,
        intake_o2_target_frac: float | None = None,
        intake_ref_mdot: float | None = None,
        mass_balanced_injection: bool = False,
        mass_balance_mdot_kg_s: float = 0.0,
        em_to_condenser_check_valve: bool = False,
        em_to_condenser_reverse_factor: float = 1.0,
    ) -> None:
        self.cylinders = cylinders
        self.im = intake_manifold
        self.em = exhaust_manifold
        self.condenser = condenser
        self.A_em_cd = A_em_to_condenser
        self.A_recycle = A_recycle  # condenser ↔ intake
        self.condenser_model = condenser_model
        self.em_to_condenser_check_valve = bool(em_to_condenser_check_valve)
        self.em_to_condenser_reverse_factor = float(
            min(max(em_to_condenser_reverse_factor, 0.0), 1.0)
        )
        self.crank = crank
        self.omega = omega_deg_s
        self.ivc = ivc_deg
        self.evo = evo_deg
        self.sp = species_names
        self.n_sp = len(species_names)
        # All tracked species masses are state (incl. AR) — no ballast remainder.
        self.n_sp_indep = self.n_sp
        self.stride = 2 + self.n_sp_indep
        self.n_cyl = len(cylinders)
        self.n_extra = 3  # IM + EM + condenser
        self.injectors = list(injectors or [])
        self._inj_Y = {
            inj.id: species_dict_to_arr(inj.Y, self.sp) for inj in self.injectors
        }
        self.water_injector = water_injector
        self._i_h2o = next((i for i, s in enumerate(self.sp) if s == "H2O"), -1)
        self._Y_h2o_unit = np.zeros(self.n_sp, dtype=float)
        if self._i_h2o >= 0:
            self._Y_h2o_unit[self._i_h2o] = 1.0
        self._i_o2 = next((i for i, s in enumerate(self.sp) if s == "O2"), -1)
        self._i_h2 = next((i for i, s in enumerate(self.sp) if s == "H2"), -1)
        self.intake_runners = intake_runners or {}
        self.exhaust_runners = exhaust_runners or {}
        # Target O₂ mass fraction in combined intake stream (recycle + injectors).
        # None → use configured injector baselines only (no top-up).
        self.intake_o2_target_frac = (
            float(intake_o2_target_frac) if intake_o2_target_frac is not None else None
        )
        self._intake_ref_mdot = float(intake_ref_mdot) if intake_ref_mdot is not None else 0.0
        self.mass_balanced_injection = bool(mass_balanced_injection)
        self.mass_balance_mdot_kg_s = float(max(mass_balance_mdot_kg_s, 0.0))
        self.last_mdot: dict[int, tuple[float, float]] = {
            c.cylinder_id: (0.0, 0.0) for c in cylinders
        }
        self.last_injection_mdot: dict[str, float] = {}
        self.last_water_inj_mdot: dict[int, float] = {c.cylinder_id: 0.0 for c in cylinders}
        self.last_water_evap_mdot: dict[int, float] = {c.cylinder_id: 0.0 for c in cylinders}
        self.last_liquid_dmdt: dict[int, float] = {c.cylinder_id: 0.0 for c in cylinders}
        # (mdot condenser→IM, unused for open ambient) 
        self.last_boundary = (0.0, 0.0)
        self.last_condensate_mdot = 0.0
        # Condensate mass removed over the last advance() call [kg] (RK4-consistent).
        self.last_condensate_kg_step = 0.0
        self.last_recycle_mdot = 0.0
        self.last_em_condenser_mdot = 0.0
        self._theta0 = 0.0
        self._t0 = 0.0
        # Substep size for condensate inventory ceiling (set by advance / march).
        self._dt_limit_s: float | None = None
        self._fast: dict[str, FastState] = {}

    @property
    def _idx_im(self) -> int:
        return self.n_cyl

    @property
    def _idx_em(self) -> int:
        return self.n_cyl + 1

    @property
    def _idx_cd(self) -> int:
        return self.n_cyl + 2

    def n_states(self) -> int:
        return (self.n_cyl + self.n_extra) * self.stride

    def set_mass_balance_mdot(self, mdot_water_kg_s: float) -> None:
        """Target total stoich reactant injection rate [kg/s] (= liquid H₂O removal)."""
        self.mass_balance_mdot_kg_s = float(max(mdot_water_kg_s, 0.0))

    def _intake_h2_o2_topup_rates(
        self, mdot_cd_im: float, cd_Y: np.ndarray, im_Y: np.ndarray
    ) -> dict[str, float]:
        """Map injector id → ṁ for IM H₂/O₂.

        Mass-balanced closed loop: inject stoich reactants at the condensate rate.
        Otherwise: O₂ top-up to the load target with stoich H₂.
        """
        h2_ids = [
            inj.id
            for inj in self.injectors
            if inj.enabled
            and inj.target in ("intake_manifold", "intake_ambient")
            and float(inj.Y.get("H2", 0.0)) > 0.9
        ]
        o2_ids = [
            inj.id
            for inj in self.injectors
            if inj.enabled
            and inj.target in ("intake_manifold", "intake_ambient")
            and float(inj.Y.get("O2", 0.0)) > 0.9
        ]
        if not h2_ids and not o2_ids:
            return {}

        if self.mass_balanced_injection:
            from noble_loop.injection import mdots_from_condensate_rate

            m_total = float(self.mass_balance_mdot_kg_s)
            if m_total <= 0.0:
                return {}
            m_h2, m_o2 = mdots_from_condensate_rate(m_total)
            out: dict[str, float] = {}
            if h2_ids:
                share = m_h2 / len(h2_ids)
                for iid in h2_ids:
                    out[iid] = share
            if o2_ids:
                share = m_o2 / len(o2_ids)
                for iid in o2_ids:
                    out[iid] = share
            return out

        y_tgt = self.intake_o2_target_frac
        if y_tgt is None or y_tgt <= 0.0:
            return {}
        m_rec = max(float(mdot_cd_im), 0.0)
        i_o2, i_h2 = self._i_o2, self._i_h2
        if m_rec > 1e-9:
            y_o2_r = float(cd_Y[i_o2]) if i_o2 >= 0 else 0.0
            y_h2_r = float(cd_Y[i_h2]) if i_h2 >= 0 else 0.0
        else:
            # No recycle this instant — hold IM composition with a soft reference flow
            # so H₂ still tracks oxygen already in the manifold (avoids φ drift).
            m_rec = float(getattr(self, "_intake_ref_mdot", 0.0) or 0.0)
            if m_rec <= 1e-9:
                return {}
            y_o2_r = float(im_Y[i_o2]) if i_o2 >= 0 else 0.0
            y_h2_r = float(im_Y[i_h2]) if i_h2 >= 0 else 0.0
        m_h2, m_o2 = mdots_topup_o2_target(
            m_rec,
            y_o2_r,
            float(y_tgt),
            y_h2_recycle=y_h2_r,
        )
        out: dict[str, float] = {}
        if h2_ids:
            share = m_h2 / len(h2_ids)
            for iid in h2_ids:
                out[iid] = share
        if o2_ids:
            share = m_o2 / len(o2_ids)
            for iid in o2_ids:
                out[iid] = share
        return out

    def sync_cantera_anchors(self, *, skip_closed: bool = False) -> None:
        """Full Cantera refresh; call at each CA sample boundary.

        If ``skip_closed``, latched (IVC→EVO) cylinders keep prior FastState
        anchors — their ODE state is frozen and EVO will overwrite anyway.
        """
        for cyl in self.cylinders:
            if skip_closed and getattr(cyl, "ivc_latched", False):
                continue
            cyl.cv.refresh_state()
            self._fast[f"cyl{cyl.cylinder_id}"] = _cv_to_fast(cyl.cv, self.sp)
        self.im.refresh_state()
        self.em.refresh_state()
        self.condenser.refresh_state()
        self._fast["im"] = _cv_to_fast(self.im, self.sp)
        self._fast["em"] = _cv_to_fast(self.em, self.sp)
        self._fast["cd"] = _cv_to_fast(self.condenser, self.sp)

    def rebuild_fast_from_cvs(self) -> None:
        """Rebuild frozen-cp anchors from already-synced CV ThermoState (no Cantera)."""
        for cyl in self.cylinders:
            self._fast[f"cyl{cyl.cylinder_id}"] = _cv_to_fast(cyl.cv, self.sp)
        self._fast["im"] = _cv_to_fast(self.im, self.sp)
        self._fast["em"] = _cv_to_fast(self.em, self.sp)
        self._fast["cd"] = _cv_to_fast(self.condenser, self.sp)

    def pack(self) -> np.ndarray:
        y = np.zeros(self.n_states(), dtype=float)
        for i, cyl in enumerate(self.cylinders):
            self._write_cv(y, i, cyl.cv)
        self._write_cv(y, self._idx_im, self.im)
        self._write_cv(y, self._idx_em, self.em)
        self._write_cv(y, self._idx_cd, self.condenser)
        return y

    def unpack_to_cvs(self, y: np.ndarray, *, sync_cantera: bool) -> None:
        for i, cyl in enumerate(self.cylinders):
            self._read_cv(y, i, cyl.cv)
        self._read_cv(y, self._idx_im, self.im)
        self._read_cv(y, self._idx_em, self.em)
        self._read_cv(y, self._idx_cd, self.condenser)
        if sync_cantera:
            self.sync_cantera_anchors()

    def _write_cv(self, y: np.ndarray, index: int, cv: ControlVolume) -> None:
        o = index * self.stride
        y[o] = cv.mass_kg
        y[o + 1] = cv.U_J
        y[o + 2 : o + 2 + self.n_sp_indep] = species_pack(cv.Y, self.sp, cv.mass_kg)

    def _read_cv(self, y: np.ndarray, index: int, cv: ControlVolume) -> None:
        o = index * self.stride
        m_sp = np.maximum(y[o + 2 : o + 2 + self.n_sp_indep], 0.0)
        s = float(m_sp.sum())
        # Species masses are conserved; total mass follows Σ m_i.
        cv.mass_kg = float(max(s, 1e-12))
        cv.U_J = float(y[o + 1])
        cv.Y = species_unpack(m_sp, self.sp, cv.mass_kg)

    def set_segment_origin(self, t0: float, theta0_deg: float) -> None:
        self._t0 = t0
        self._theta0 = theta0_deg

    def theta_at(self, t: float) -> float:
        return self._theta0 + self.omega * (t - self._t0)

    def _fast_from_y(
        self, y: np.ndarray, index: int, key: str, volume: float
    ) -> tuple[float, float, np.ndarray, FastState]:
        o = index * self.stride
        m_sp = np.maximum(y[o + 2 : o + 2 + self.n_sp_indep], 0.0)
        m = float(max(m_sp.sum(), 1e-12))
        U = float(y[o + 1])
        Y = species_unpack_arr(m_sp, self.n_sp, m)
        anchor = self._fast[key]
        return m, U, Y, _update_fast(anchor, m, U, volume, Y)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        theta_g = self.theta_at(t) % 720.0
        dydt = np.zeros_like(y)
        self.last_injection_mdot = {inj.id: 0.0 for inj in self.injectors}
        n_indep = self.n_sp_indep

        # Build fast states
        cyl_states: list[tuple[object, FastState, float, float]] = []
        for i, cyl in enumerate(self.cylinders):
            local = float(self.crank.local_angle(cyl.cylinder_id, theta_g))
            V = cyl.volume_at_local(local)
            dV_dt = cyl.dV_dtheta_deg(local) * self.omega
            m, U, Y, fst = self._fast_from_y(y, i, f"cyl{cyl.cylinder_id}", V)
            cyl_states.append((cyl, fst, local, dV_dt))
            cyl._ode_m = m  # type: ignore[attr-defined]
            cyl._ode_U = U  # type: ignore[attr-defined]
            cyl._ode_Y = Y  # type: ignore[attr-defined]

        _, _, im_Y, im_fast = self._fast_from_y(y, self._idx_im, "im", self.im.volume_m3)
        _, _, em_Y, em_fast = self._fast_from_y(y, self._idx_em, "em", self.em.volume_m3)
        # Prefer Σ species for mass (matches pack/unpack); fall back to mass slot.
        im_m = float(max(np.sum(np.maximum(y[self._idx_im * self.stride + 2 : self._idx_im * self.stride + 2 + n_indep], 0.0)), 1e-12))
        em_m = float(max(np.sum(np.maximum(y[self._idx_em * self.stride + 2 : self._idx_em * self.stride + 2 + n_indep], 0.0)), 1e-12))
        im_U = float(y[self._idx_im * self.stride + 1])
        em_U = float(y[self._idx_em * self.stride + 1])

        _, _, cd_Y, cd_fast = self._fast_from_y(y, self._idx_cd, "cd", self.condenser.volume_m3)
        cd_m = float(max(np.sum(np.maximum(y[self._idx_cd * self.stride + 2 : self._idx_cd * self.stride + 2 + n_indep], 0.0)), 1e-12))
        cd_U = float(y[self._idx_cd * self.stride + 1])

        cyl_fluxes: list[tuple[object, float, float, FastState, np.ndarray]] = []
        runner_to_im: list[tuple[float, InjectorRuntime]] = []
        self.last_water_inj_mdot = {c.cylinder_id: 0.0 for c in self.cylinders}
        self.last_water_evap_mdot = {c.cylinder_id: 0.0 for c in self.cylinders}
        self.last_liquid_dmdt = {c.cylinder_id: 0.0 for c in self.cylinders}
        for i, (cyl, fst, local, dV_dt) in enumerate(cyl_states):
            closed = _in_closed(local, self.ivc, self.evo) or getattr(cyl, "ivc_latched", False)
            if closed:
                # Freeze latched / closed-period cylinders: Wiebe/motored owns
                # the IVC→EVO path and overwrites at EVO. Avoid wasted PdV ODE.
                self.last_mdot[cyl.cylinder_id] = (0.0, 0.0)
                cyl_fluxes.append((cyl, 0.0, 0.0, fst, cyl._ode_Y))  # type: ignore[attr-defined]
                o = i * self.stride
                dydt[o : o + 2 + n_indep] = 0.0
                continue
            A_i = cyl.valves.intake.effective_area(local)
            A_e = cyl.valves.exhaust.effective_area(local)
            mdot_i = soft_bidirectional_mdot(A_i, im_fast, fst)
            mdot_e = soft_bidirectional_mdot(A_e, fst, em_fast)
            self.last_mdot[cyl.cylinder_id] = (mdot_i, mdot_e)
            cyl_fluxes.append((cyl, mdot_i, mdot_e, fst, cyl._ode_Y))  # type: ignore[attr-defined]

            dm, dU, ds = _rates_open(
                mass=cyl._ode_m,  # type: ignore[attr-defined]
                U=cyl._ode_U,  # type: ignore[attr-defined]
                fst=fst,
                Y=cyl._ode_Y,  # type: ignore[attr-defined]
                mdot_im_to_cyl=mdot_i,
                mdot_cyl_to_em=mdot_e,
                im_fast=im_fast,
                em_fast=em_fast,
                dV_dt=dV_dt,
                wall_Q=_wall_Q_from_fast(cyl.cv, fst),
                n_indep=n_indep,
                intake_runner=self.intake_runners.get(cyl.cylinder_id),
                exhaust_runner=self.exhaust_runners.get(cyl.cylinder_id),
            )
            for inj in self.injectors:
                tgt = inj.target
                is_cyl = tgt == f"cylinder_{cyl.cylinder_id}"
                is_runner = tgt == "intake_runner"
                if not is_cyl and not is_runner:
                    continue
                ang = local if inj.angle_basis == "local" else theta_g
                mdot_full = instantaneous_mdot(inj, ang, self.omega)
                if is_runner:
                    mdot_j = mdot_full / max(self.n_cyl, 1)
                    self.last_injection_mdot[inj.id] = (
                        float(self.last_injection_mdot.get(inj.id, 0.0)) + mdot_j
                    )
                    if A_i <= 1e-10:
                        if mdot_j > 0.0:
                            runner_to_im.append((mdot_j, inj))
                        continue
                else:
                    mdot_j = mdot_full
                    self.last_injection_mdot[inj.id] = mdot_j
                dm, dU, ds = fold_injection(
                    dm,
                    dU,
                    ds,
                    cyl._ode_m,  # type: ignore[attr-defined]
                    cyl._ode_Y,  # type: ignore[attr-defined]
                    mdot_j,
                    inj.h_J_per_kg,
                    self._inj_Y[inj.id],
                )

            # Optional liquid water film: inject + evaporate into the open CV.
            if self.water_injector is not None and self.water_injector.enabled:
                w = self.water_injector
                ang_w = local if w.angle_basis == "local" else theta_g
                mdot_w = instantaneous_water_mdot(w, ang_w, self.omega)
                m_liq = float(getattr(cyl, "m_liquid_h2o_kg", 0.0) or 0.0)
                Y_dict = species_arr_to_dict(cyl._ode_Y, self.sp)  # type: ignore[attr-defined]
                mdot_ev = liquid_water_evaporation_rate(
                    m_liq,
                    T_K=float(fst.T),
                    P_Pa=float(fst.P),
                    Y=Y_dict,
                    time_constant_s=w.evaporation_time_constant_s,
                    max_rate_1_per_s=w.max_evaporation_rate_1_per_s,
                )
                if self._i_h2o >= 0 and mdot_ev > 0.0:
                    h_vap = approx_h2o_vapor_enthalpy_J_per_kg(float(fst.T))
                    h_fg = water_h_fg_J_per_kg(float(fst.T))
                    dm, dU, ds = fold_liquid_evaporation(
                        dm,
                        dU,
                        ds,
                        mdot_evap=mdot_ev,
                        h_vap_J_per_kg=h_vap,
                        h_fg_J_per_kg=h_fg,
                        Y_h2o_unit=self._Y_h2o_unit,
                        n_indep=n_indep,
                    )
                self.last_water_inj_mdot[cyl.cylinder_id] = mdot_w
                self.last_water_evap_mdot[cyl.cylinder_id] = mdot_ev
                self.last_liquid_dmdt[cyl.cylinder_id] = mdot_w - mdot_ev

            o = i * self.stride
            dydt[o] = dm
            dydt[o + 1] = dU
            dydt[o + 2 : o + 2 + n_indep] = ds

        # Closed loop: EM → condenser → IM (recycle), no ambients.
        # Soft reverse throttle (or hard check valve) limits cold CD→EM backflow
        # that collapses cycle-mean exhaust temperature when condenser UA is large.
        mdot_em_cd = float(soft_bidirectional_mdot(self.A_em_cd, em_fast, cd_fast))
        if self.em_to_condenser_check_valve:
            mdot_em_cd = max(mdot_em_cd, 0.0)
        elif mdot_em_cd < 0.0:
            mdot_em_cd *= self.em_to_condenser_reverse_factor
        mdot_cd_im = soft_bidirectional_mdot(self.A_recycle, cd_fast, im_fast)
        self.last_recycle_mdot = mdot_cd_im
        self.last_em_condenser_mdot = mdot_em_cd
        self.last_boundary = (mdot_cd_im, 0.0)

        # Perfect dryer on CD→IM: only when condensate is active (η>0).
        # Split wet orifice ṁ into dry gas + liquid strip:
        #   ṁ_gas = ṁ · (1 − η·y_H2O) with water depleted in Y_out → IM
        #   ṁ_strip = η · ṁ · y_H2O via condensate_mdot(mdot_out=ṁ)
        # Dry-gas enthalpy must match the strip:
        #   ṁ_wet·h_wet = ṁ_dry·h_dry + ṁ_strip·h_H2O(g)
        # If η=0 / no condenser model, pass wet gas unchanged (no phantom strip).
        # IM→CD reverse keeps wet CD composition (no strip on reverse).
        water = (
            self.condenser_model.water_species
            if self.condenser_model is not None
            else "H2O"
        )
        eta_dry = 0.0
        if self.condenser_model is not None:
            eta_dry = max(0.0, min(1.0, float(self.condenser_model.efficiency)))
        mdot_recycle_gas = float(mdot_cd_im)
        Y_dry = None
        h_recycle: float | None = None
        if mdot_cd_im > 0.0 and eta_dry > 0.0:
            try:
                y_w = float(cd_Y[self.sp.index(water)])
            except ValueError:
                y_w = 0.0
            y_w = min(max(y_w, 0.0), 0.999999)
            # Gas mass after knocking out η·y_w of the wet stream as liquid.
            mdot_recycle_gas = float(mdot_cd_im) * (1.0 - eta_dry * y_w)
            if eta_dry >= 1.0 - 1e-15:
                Y_dry = strip_water_y(cd_Y, self.sp, water=water)
            else:
                # Partial dryer: remove only the stripped water fraction, renorm.
                Y_partial = np.asarray(cd_Y, dtype=float).copy()
                try:
                    wi = self.sp.index(water)
                    y_gas_w = y_w * (1.0 - eta_dry)
                    # Rescale so gas stream fractions sum to 1 with reduced water.
                    Y_partial[wi] = 0.0
                    dry_sum = float(Y_partial.sum())
                    gas_frac = 1.0 - eta_dry * y_w
                    if gas_frac > 1e-15 and dry_sum > 1e-15:
                        Y_partial *= (gas_frac - y_gas_w) / dry_sum
                        Y_partial[wi] = y_gas_w
                        Y_partial /= max(float(Y_partial.sum()), 1e-15)
                    Y_dry = Y_partial
                except ValueError:
                    Y_dry = strip_water_y(cd_Y, self.sp, water=water)
            h_strip = float(cd_fast.h)
            if self.condenser_model is not None:
                h_strip = float(
                    self.condenser_model.enthalpy_removed_J_per_kg(float(cd_fast.T))
                )
            h_recycle = dry_recycle_stream_enthalpy(
                float(mdot_cd_im), float(cd_fast.h), float(mdot_recycle_gas), h_strip
            )

        dm_im, dU_im, dY_im = _rates_im(
            im_m, im_U, im_fast, im_Y, mdot_recycle_gas, cd_fast, cyl_fluxes, n_indep,
            wall_Q=_wall_Q_from_fast(self.im, im_fast),
            amb_Y_in=Y_dry,
            amb_h_in=h_recycle,
        )
        dm_em, dU_em, dY_em = _rates_em(
            em_m, em_U, em_fast, em_Y, mdot_em_cd, cd_fast, cyl_fluxes, n_indep,
            wall_Q=_wall_Q_from_fast(self.em, em_fast),
            exhaust_runners=self.exhaust_runners,
        )
        dm_cd, dU_cd, dY_cd = _rates_condenser(
            cd_m, cd_U, cd_fast, cd_Y, mdot_em_cd, em_fast, em_Y,
            mdot_recycle_gas, im_fast, n_indep,
            wall_Q=_wall_Q_from_fast(self.condenser, cd_fast),
            Y_out_recycle=Y_dry,
            h_out_recycle=h_recycle,
        )
        mdot_c = 0.0
        if self.condenser_model is not None:
            mdot_in_cd = max(float(mdot_em_cd), 0.0)
            # Condenser helpers still take dict Y (infrequent vs species_unpack).
            cd_Y_d = species_arr_to_dict(cd_Y, self.sp)
            em_Y_d = species_arr_to_dict(em_Y, self.sp) if mdot_in_cd > 0.0 else None
            dt_lim = self._dt_limit_s
            max_rate = float(getattr(self.condenser_model, "max_rate_1_per_s", 50.0))
            mdot_req, h_rm = self.condenser_model.condensate_mdot(
                mass=cd_m,
                Y=cd_Y_d,
                T=cd_fast.T,
                P=cd_fast.P,
                mdot_in=mdot_in_cd,
                Y_in=em_Y_d,
                mdot_out=max(float(mdot_cd_im), 0.0),
                dt_s=dt_lim,
            )
            dm_cd, dU_cd, dY_cd, mdot_c = fold_condensation(
                dm_cd,
                dU_cd,
                dY_cd,
                cd_m,
                cd_Y,
                mdot_req,
                h_rm,
                self.sp,
                water=self.condenser_model.water_species,
                dt_s=dt_lim,
                max_rate_1_per_s=max_rate,
            )
        self.last_condensate_mdot = float(mdot_c)

        # Intake H₂/O₂: top up against dry recycle O₂ so stream Y_O₂ hits target
        topup_Y = Y_dry if Y_dry is not None else cd_Y
        topup_rates = self._intake_h2_o2_topup_rates(mdot_recycle_gas, topup_Y, im_Y)
        for inj in self.injectors:
            tgt = inj.target
            if tgt in ("intake_manifold", "intake_ambient"):
                ang = theta_g
                if inj.id in topup_rates:
                    mdot_j = topup_rates[inj.id]
                else:
                    mdot_j = instantaneous_mdot(inj, ang, self.omega)
                self.last_injection_mdot[inj.id] = mdot_j
                dm_im, dU_im, dY_im = fold_injection(
                    dm_im, dU_im, dY_im, im_m, im_Y, mdot_j, inj.h_J_per_kg, self._inj_Y[inj.id]
                )
            elif tgt in ("exhaust_manifold", "exhaust_ambient"):
                ang = theta_g
                mdot_j = instantaneous_mdot(inj, ang, self.omega)
                self.last_injection_mdot[inj.id] = mdot_j
                dm_em, dU_em, dY_em = fold_injection(
                    dm_em, dU_em, dY_em, em_m, em_Y, mdot_j, inj.h_J_per_kg, self._inj_Y[inj.id]
                )
        # Port-injection share that landed on closed intake valves → IM
        for mdot_j, inj in runner_to_im:
            dm_im, dU_im, dY_im = fold_injection(
                dm_im, dU_im, dY_im, im_m, im_Y, mdot_j, inj.h_J_per_kg, self._inj_Y[inj.id]
            )

        o_im = self._idx_im * self.stride
        o_em = self._idx_em * self.stride
        o_cd = self._idx_cd * self.stride
        dydt[o_im] = dm_im
        dydt[o_im + 1] = dU_im
        dydt[o_im + 2 : o_im + 2 + n_indep] = dY_im
        dydt[o_em] = dm_em
        dydt[o_em + 1] = dU_em
        dydt[o_em + 2 : o_em + 2 + n_indep] = dY_em
        dydt[o_cd] = dm_cd
        dydt[o_cd + 1] = dU_cd
        dydt[o_cd + 2 : o_cd + 2 + n_indep] = dY_cd
        # Enforce mass-slot consistency with species rates (molecule conservation).
        for o in (o_im, o_em, o_cd):
            dydt[o] = float(np.sum(dydt[o + 2 : o + 2 + n_indep]))
        for i, cyl in enumerate(self.cylinders):
            o = i * self.stride
            dydt[o] = float(np.sum(dydt[o + 2 : o + 2 + n_indep]))
        return dydt

    def advance(self, t0: float, t1: float, theta0_deg: float, numerics: OdeNumerics) -> None:
        self.set_segment_origin(t0, theta0_deg)
        # One Cantera sync after volumes match the segment start
        theta_g = theta0_deg % 720.0
        for cyl in self.cylinders:
            local = float(self.crank.local_angle(cyl.cylinder_id, theta_g))
            cyl.cv.volume_m3 = cyl.volume_at_local(local)
        self.sync_cantera_anchors(skip_closed=True)

        y0 = self.pack()
        dt = t1 - t0
        method = (numerics.method or "fixed_rk4").strip()
        method_l = method.lower()
        self.last_condensate_kg_step = 0.0

        if method_l in ("fixed_rk4", "rk4", "fixed_euler", "euler"):
            y_end = self._march_fixed(y0, t0, t1, method_l, max(1, int(numerics.fixed_substeps)))
        else:
            # SciPy adaptive (RK23 / RK45 / …). Prefer RK23 + looser rtol.
            max_step = numerics.max_step_s if numerics.max_step_s is not None else dt
            # Condensate inventory ceiling: use max_step as the largest explicit bump.
            prev_dt = self._dt_limit_s
            self._dt_limit_s = float(max(max_step, 1e-12))
            m_c0 = float(self.last_condensate_mdot)
            try:
                sol = solve_ivp(
                    self.rhs,
                    (t0, t1),
                    y0,
                    method=method,
                    rtol=numerics.rtol,
                    atol=numerics.atol,
                    max_step=max_step,
                    first_step=min(max_step, dt) if dt > 0.0 else None,
                    dense_output=False,
                )
            finally:
                self._dt_limit_s = prev_dt
            if not sol.success:
                raise RuntimeError(f"ODE integration failed: {sol.message}")
            y_end = sol.y[:, -1]
            y_end = self._project_species_mass(y_end)
            # Trapezoid fallback for adaptive methods (no stage weights available).
            m_c1 = float(self.last_condensate_mdot)
            self.last_condensate_kg_step = 0.5 * (m_c0 + m_c1) * float(dt)

        # Unpack conserved state; rebuild FastState from new (m,U,Y) + prior cp/R
        # without a second full Cantera pass (properties stay frozen-cp this sample).
        self.unpack_to_cvs(y_end, sync_cantera=False)
        # Operator-split liquid film update (open cylinders only; closed owned by Wiebe).
        if self.water_injector is not None and self.water_injector.enabled and dt > 0.0:
            for cyl in self.cylinders:
                if getattr(cyl, "ivc_latched", False):
                    continue
                cid = cyl.cylinder_id
                dmdt = float(self.last_liquid_dmdt.get(cid, 0.0))
                m_liq = float(getattr(cyl, "m_liquid_h2o_kg", 0.0) or 0.0)
                cyl.m_liquid_h2o_kg = max(0.0, m_liq + dmdt * float(dt))
        theta_end = self.theta_at(t1) % 720.0
        for cyl in self.cylinders:
            local = float(self.crank.local_angle(cyl.cylinder_id, theta_end))
            cyl.cv.volume_m3 = cyl.volume_at_local(local)
        # Fast anchors from frozen-cp update (no UV Newton).
        # Project U when T was clipped so the next Cantera sync cannot re-enter
        # a colder-than-floor state while displayed T sits on the floor.
        for i, cyl in enumerate(self.cylinders):
            if getattr(cyl, "ivc_latched", False):
                continue
            key = f"cyl{cyl.cylinder_id}"
            _m, _U, Y, fst = self._fast_from_y(y_end, i, key, cyl.cv.volume_m3)
            self._fast[key] = fst
            _apply_fast_to_cv(cyl.cv, fst, Y, self.sp)
            _project_cv_temperature(cyl.cv, fst)
        for key, idx, cv in (
            ("im", self._idx_im, self.im),
            ("em", self._idx_em, self.em),
            ("cd", self._idx_cd, self.condenser),
        ):
            _m, _U, Y, fst = self._fast_from_y(y_end, idx, key, cv.volume_m3)
            self._fast[key] = fst
            _apply_fast_to_cv(cv, fst, Y, self.sp)
            _project_cv_temperature(cv, fst)
        # last_mdot / injection / condensate come from the final integrator RHS
        # (RK4 stage k4 or last Euler eval) — no extra logging RHS.

    def _project_species_mass(self, y: np.ndarray) -> np.ndarray:
        """Clip species masses ≥ 0 and set total mass = Σ m_i (no ballast theft)."""
        out = np.asarray(y, dtype=float).copy()
        n = self.n_cyl + self.n_extra
        for i in range(n):
            o = i * self.stride
            m_sp = np.maximum(out[o + 2 : o + 2 + self.n_sp_indep], 0.0)
            out[o + 2 : o + 2 + self.n_sp_indep] = m_sp
            out[o] = float(max(float(m_sp.sum()), 1e-12))
        return out

    def _march_fixed(
        self,
        y0: np.ndarray,
        t0: float,
        t1: float,
        method: str,
        n_sub: int,
    ) -> np.ndarray:
        """Classic RK4 or forward Euler over [t0, t1] with n_sub equal steps."""
        dt = t1 - t0
        if dt <= 0.0:
            self.last_condensate_kg_step = 0.0
            return np.asarray(y0, dtype=float).copy()
        h = dt / float(n_sub)
        y = np.asarray(y0, dtype=float).copy()
        t = t0
        use_euler = method in ("fixed_euler", "euler")
        prev_dt = self._dt_limit_s
        self._dt_limit_s = float(h)
        cond_kg = 0.0
        try:
            for _ in range(n_sub):
                if use_euler:
                    k1 = self.rhs(t, y)
                    cond_kg += h * float(self.last_condensate_mdot)
                    y = y + h * k1
                else:
                    k1 = self.rhs(t, y)
                    c1 = float(self.last_condensate_mdot)
                    k2 = self.rhs(t + 0.5 * h, y + 0.5 * h * k1)
                    c2 = float(self.last_condensate_mdot)
                    k3 = self.rhs(t + 0.5 * h, y + 0.5 * h * k2)
                    c3 = float(self.last_condensate_mdot)
                    k4 = self.rhs(t + h, y + h * k3)
                    c4 = float(self.last_condensate_mdot)
                    y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    cond_kg += (h / 6.0) * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
                y = self._project_species_mass(y)
                t += h
        finally:
            self._dt_limit_s = prev_dt
        self.last_condensate_kg_step = float(cond_kg)
        if dt > 0.0:
            self.last_condensate_mdot = float(cond_kg) / float(dt)
        return y


def _apply_fast_to_cv(
    cv: ControlVolume, fst: FastState, Y: np.ndarray, sp: tuple[str, ...]
) -> None:
    """Push frozen-cp FastState into CV ThermoState without a Cantera UV solve."""
    prev = cv.state
    Y_dict = species_arr_to_dict(Y, sp)
    cv.Y = Y_dict
    cv._state = ThermoState(
        T=fst.T,
        P=fst.P,
        density=fst.density,
        u=fst.u,
        h=fst.h,
        cp=fst.cp,
        cv=fst.cv,
        gamma=fst.gamma,
        speed_of_sound=prev.speed_of_sound if prev is not None else 0.0,
        mean_molecular_weight=prev.mean_molecular_weight if prev is not None else 28.0,
        X=prev.X if prev is not None else {},
        Y=Y_dict,
    )


def _in_closed(local: float, ivc: float, evo: float) -> bool:
    local = local % 720.0
    if ivc <= evo:
        return ivc <= local < evo
    return local >= ivc or local < evo


def _wall_Q_from_fast(cv: ControlVolume, fst: FastState) -> float:
    """Wall heat into gas [W] from frozen-cp state (constant-h or Woschni)."""
    if cv.ht_model == "woschni" and cv.ht_bore_m > 0.0 and cv.ht_stroke_m > 0.0:
        from noble_loop.heat_transfer import (
            mean_piston_speed_m_s,
            motored_pressure_Pa,
            woschni_characteristic_velocity_m_s,
            woschni_heat_transfer_coeff_W_m2K,
        )

        A_w = cv.wall_area_m2
        if A_w <= 0.0:
            return 0.0
        # Instantaneous liner area if volume known
        if cv.ht_bore_m > 0.0 and cv.volume_m3 > 0.0:
            Ap = 0.25 * np.pi * cv.ht_bore_m**2
            A_w = 2.0 * Ap + np.pi * cv.ht_bore_m * (cv.volume_m3 / max(Ap, 1e-12))
        Cm = mean_piston_speed_m_s(cv.ht_stroke_m, cv.ht_speed_rpm)
        Pref = cv.ht_ref_P_Pa if cv.ht_ref_P_Pa > 0.0 else fst.P
        Tref = cv.ht_ref_T_K if cv.ht_ref_T_K > 0.0 else fst.T
        Vref = cv.ht_ref_V_m3 if cv.ht_ref_V_m3 > 0.0 else cv.volume_m3
        P_m = motored_pressure_Pa(
            P_ref_Pa=Pref,
            V_ref_m3=Vref,
            V_m3=cv.volume_m3,
            gamma=cv.ht_woschni_gamma,
        )
        w = woschni_characteristic_velocity_m_s(
            mean_piston_speed_m_s=Cm,
            C1=cv.ht_woschni_C1_ge,
            C2=0.0,
            P_Pa=fst.P,
            P_motored_Pa=P_m,
            T_ref_K=Tref,
            V_d_m3=cv.ht_displacement_m3 or cv.volume_m3,
            V_ref_m3=Vref,
            P_ref_Pa=Pref,
        )
        h = woschni_heat_transfer_coeff_W_m2K(
            bore_m=cv.ht_bore_m,
            P_Pa=fst.P,
            T_K=fst.T,
            velocity_m_s=w,
        )
        return h * A_w * (cv.wall_temperature_K - fst.T)
    if cv.heat_transfer_coeff_W_m2K <= 0.0 or cv.wall_area_m2 <= 0.0:
        return 0.0
    return cv.heat_transfer_coeff_W_m2K * cv.wall_area_m2 * (cv.wall_temperature_K - fst.T)


def _rates_open(
    *,
    mass: float,
    U: float,
    fst: FastState,
    Y: np.ndarray,
    mdot_im_to_cyl: float,
    mdot_cyl_to_em: float,
    im_fast: FastState,
    em_fast: FastState,
    dV_dt: float,
    wall_Q: float,
    n_indep: int,
    intake_runner: LumpedRunner | None = None,
    exhaust_runner: LumpedRunner | None = None,
) -> tuple[float, float, np.ndarray]:
    del mass, U
    mdot_in = 0.0
    mdot_out = 0.0
    h_in = fst.h
    Y_in = Y

    def _duct(h: float, T: float, mdot: float, up: FastState, runner: LumpedRunner | None) -> float:
        if runner is None:
            return h
        return runner.correct_stream_enthalpy(h, T, mdot, up.cp)

    if mdot_im_to_cyl > 0.0:
        mdot_in += mdot_im_to_cyl
        h_in = _duct(im_fast.h, im_fast.T, mdot_im_to_cyl, im_fast, intake_runner)
        Y_in = im_fast.Y
    else:
        mdot_out += -mdot_im_to_cyl
    if mdot_cyl_to_em > 0.0:
        mdot_out += mdot_cyl_to_em
    else:
        mdot_in += -mdot_cyl_to_em
        if mdot_im_to_cyl <= 0.0:
            h_in = _duct(em_fast.h, em_fast.T, -mdot_cyl_to_em, em_fast, exhaust_runner)
            Y_in = em_fast.Y
    if mdot_im_to_cyl > 0.0 and mdot_cyl_to_em < 0.0:
        mi = mdot_im_to_cyl
        me = -mdot_cyl_to_em
        tot = mi + me
        hi = _duct(im_fast.h, im_fast.T, mi, im_fast, intake_runner)
        he = _duct(em_fast.h, em_fast.T, me, em_fast, exhaust_runner)
        h_in = (mi * hi + me * he) / tot
        Y_in = (mi * im_fast.Y + me * em_fast.Y) / tot

    dm = mdot_in - mdot_out
    dU = -fst.P * dV_dt + mdot_in * h_in - mdot_out * fst.h + wall_Q
    ds = mdot_in * Y_in[:n_indep] - mdot_out * Y[:n_indep]
    return dm, dU, ds


def _accumulate_inflow(
    m_acc: float,
    h_acc: float,
    Y_acc: np.ndarray | None,
    mdot: float,
    h: float,
    Y: np.ndarray,
) -> tuple[float, float, np.ndarray | None]:
    """Mass-weighted inflow accumulator for (h, Y). No-op if ``mdot`` ≤ 0."""
    if mdot <= 0.0:
        return m_acc, h_acc, Y_acc
    Y = np.asarray(Y, dtype=float)
    if Y_acc is None:
        Y_acc = mdot * Y
    else:
        Y_acc = Y_acc + mdot * Y
    return m_acc + mdot, h_acc + mdot * h, Y_acc


def _rates_im(
    im_m,
    im_U,
    im_fast,
    im_Y,
    mdot_amb,
    amb_fast,
    cyl_fluxes,
    n_indep,
    wall_Q,
    amb_Y_in=None,
    amb_h_in: float | None = None,
):
    """IM rates with mass-weighted mix of all simultaneous inflows.

    Last-writer-wins for ``Y_in`` (recycle overwriting cylinder reverse) attributed
    reverse mass the recycle composition and converted H₂/O₂ into AR ballast.

    ``amb_h_in`` / ``amb_Y_in`` override the ambient/recycle stream properties when
    the perfect dryer sends dry gas (must not use wet ``amb_fast.h`` with dry ṁ).
    """
    del im_U
    mdot_in = 0.0
    mdot_out = 0.0
    m_acc = 0.0
    h_acc = 0.0
    Y_acc: np.ndarray | None = None
    for cyl, m_i, _m_e, fst, Yc in cyl_fluxes:
        del cyl
        if m_i > 0.0:
            mdot_out += m_i
        elif m_i < 0.0:
            mi = -m_i
            mdot_in += mi
            m_acc, h_acc, Y_acc = _accumulate_inflow(m_acc, h_acc, Y_acc, mi, fst.h, Yc)
    if mdot_amb > 0.0:
        mdot_in += mdot_amb
        Y_amb = amb_Y_in if amb_Y_in is not None else amb_fast.Y
        h_amb = float(amb_fast.h if amb_h_in is None else amb_h_in)
        m_acc, h_acc, Y_acc = _accumulate_inflow(
            m_acc, h_acc, Y_acc, mdot_amb, h_amb, Y_amb
        )
    elif mdot_amb < 0.0:
        mdot_out += -mdot_amb
    if m_acc > 0.0 and Y_acc is not None:
        h_in = h_acc / m_acc
        Y_in = Y_acc / m_acc
    else:
        h_in = im_fast.h
        Y_in = im_Y
    return _fixed_v(im_m, im_fast, im_Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, n_indep)


def _rates_em(em_m, em_U, em_fast, em_Y, mdot_em_down, down_fast, cyl_fluxes, n_indep, wall_Q, exhaust_runners=None):
    """EM rates; mdot_em_down > 0 is EM → downstream (ambient or condenser)."""
    del em_U
    exhaust_runners = exhaust_runners or {}
    mdot_in = 0.0
    mdot_out = 0.0
    h_acc = 0.0
    m_acc = 0.0
    Y_acc: np.ndarray | None = None
    for cyl, _m_i, m_e, fst, Yc in cyl_fluxes:
        if m_e > 0.0:
            runner = exhaust_runners.get(getattr(cyl, "cylinder_id", None))
            h_stream = fst.h
            if runner is not None:
                h_stream = runner.correct_stream_enthalpy(fst.h, fst.T, m_e, fst.cp)
            mdot_in += m_e
            m_acc, h_acc, Y_acc = _accumulate_inflow(m_acc, h_acc, Y_acc, m_e, h_stream, Yc)
        elif m_e < 0.0:
            mdot_out += -m_e
    if mdot_em_down > 0.0:
        mdot_out += mdot_em_down
    elif mdot_em_down < 0.0:
        m_rev = -mdot_em_down
        mdot_in += m_rev
        m_acc, h_acc, Y_acc = _accumulate_inflow(
            m_acc, h_acc, Y_acc, m_rev, down_fast.h, down_fast.Y
        )
    if m_acc > 0.0 and Y_acc is not None:
        h_in = h_acc / m_acc
        Y_in = Y_acc / m_acc
    else:
        h_in = em_fast.h
        Y_in = em_Y
    return _fixed_v(em_m, em_fast, em_Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, n_indep)


def _rates_condenser(
    cd_m, cd_U, cd_fast, cd_Y, mdot_em_cd, em_fast, em_Y, mdot_cd_amb, amb_fast, n_indep, wall_Q,
    Y_out_recycle=None,
    h_out_recycle: float | None = None,
):
    """Condenser CV: EM ↔ condenser ↔ IM recycle (before liquid knockout).

    ``Y_out_recycle`` / ``h_out_recycle`` are the *CD→IM recycle gas* stream
    (dried for the perfect dryer). CD→EM reverse must use wet ``cd_Y`` so
    species fluxes stay antisymmetric with the EM inflow (otherwise AR is
    destroyed and H₂O is invented on reverse flow).
    """
    del cd_U, cd_m
    mdot_in = 0.0
    mdot_out = 0.0
    h_acc = 0.0
    m_acc = 0.0
    Y_acc: np.ndarray | None = None
    # Species outflow accumulator (allows different Y on EM vs IM ports).
    ds_out = np.zeros(n_indep, dtype=float)
    dU = 0.0

    if mdot_em_cd > 0.0:
        mdot_in += mdot_em_cd
        m_acc, h_acc, Y_acc = _accumulate_inflow(
            m_acc, h_acc, Y_acc, mdot_em_cd, em_fast.h, em_Y
        )
    elif mdot_em_cd < 0.0:
        m_rev = -mdot_em_cd
        mdot_out += m_rev
        # Wet CD composition toward EM (match EM's down_fast.Y = cd_Y).
        ds_out += m_rev * cd_Y[:n_indep]
        dU -= m_rev * cd_fast.h

    if mdot_cd_amb > 0.0:
        mdot_out += mdot_cd_amb
        Y_rec = Y_out_recycle if Y_out_recycle is not None else cd_Y
        h_rec = float(cd_fast.h if h_out_recycle is None else h_out_recycle)
        ds_out += mdot_cd_amb * Y_rec[:n_indep]
        dU -= mdot_cd_amb * h_rec
    elif mdot_cd_amb < 0.0:
        m_rev = -mdot_cd_amb
        mdot_in += m_rev
        m_acc, h_acc, Y_acc = _accumulate_inflow(
            m_acc, h_acc, Y_acc, m_rev, amb_fast.h, amb_fast.Y
        )

    if m_acc > 0.0 and Y_acc is not None:
        h_in = h_acc / m_acc
        Y_in = Y_acc / m_acc
    else:
        h_in = cd_fast.h
        Y_in = cd_Y

    dm = mdot_in - mdot_out
    dU += mdot_in * h_in + wall_Q
    ds = mdot_in * Y_in[:n_indep] - ds_out
    return dm, dU, ds


def _fixed_v(mass, fst, Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, n_indep):
    return _fixed_v_out(mass, fst, Y, mdot_in, mdot_out, h_in, Y_in, Y, wall_Q, n_indep)


def _fixed_v_out(mass, fst, Y, mdot_in, mdot_out, h_in, Y_in, Y_out, wall_Q, n_indep):
    del mass, Y  # composition rates use stream Y only; ballast from total m
    dm = mdot_in - mdot_out
    dU = mdot_in * h_in - mdot_out * fst.h + wall_Q
    ds = mdot_in * Y_in[:n_indep] - mdot_out * Y_out[:n_indep]
    return dm, dU, ds


def fold_injection(
    dm: float,
    dU: float,
    ds: np.ndarray,
    mass: float,
    Y: np.ndarray,
    mdot_inj: float,
    h_inj: float,
    Y_inj: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Add a pure injectant inflow into already-computed CV rates."""
    del mass, Y
    if mdot_inj <= 0.0:
        return dm, dU, ds
    n = ds.shape[0]
    return dm + mdot_inj, dU + mdot_inj * h_inj, ds + mdot_inj * Y_inj[:n]


def _mix_inflows(
    streams: list[tuple[float, float, float, dict[str, float]]],
) -> tuple[float, float, float, dict[str, float]]:
    """Mass-weighted mix of (mdot, P, T, Y) inlet streams."""
    active = [(m, P, T, Y) for m, P, T, Y in streams if m > 1e-12]
    if not active:
        return 0.0, float("nan"), float("nan"), {}
    mtot = sum(m for m, _, _, _ in active)
    P = sum(m * P for m, P, _, _ in active) / mtot
    T = sum(m * T for m, _, T, _ in active) / mtot
    keys: set[str] = set()
    for _, _, _, Y in active:
        keys.update(Y.keys())
    Y_mix = {k: sum(m * Y.get(k, 0.0) for m, _, _, Y in active) / mtot for k in keys}
    s = sum(Y_mix.values())
    if s > 0.0:
        Y_mix = {k: v / s for k, v in Y_mix.items()}
    return mtot, P, T, Y_mix


def _empty_port() -> dict[str, Any]:
    return {"mdot": 0.0, "P": float("nan"), "T": float("nan"), "Y": {}}


def sample_boundary_ports(ode: GasExchangeODE) -> dict[str, dict[str, Any]]:
    """P, T, Y and mdot at gas-path boundaries after the latest ODE advance."""
    im = ode._fast["im"]
    em = ode._fast["em"]
    cd = ode._fast["cd"]
    sp = ode.sp
    mdot_em_cd = float(ode.last_em_condenser_mdot)
    mdot_cd_im = float(ode.last_recycle_mdot)

    ports: dict[str, dict[str, Any]] = {}

    in_streams: list[tuple[float, float, float, dict[str, float]]] = []
    if mdot_cd_im > 0.0:
        in_streams.append((mdot_cd_im, cd.P, cd.T, species_arr_to_dict(cd.Y, sp)))
    for inj in ode.injectors:
        mj = float(ode.last_injection_mdot.get(inj.id, 0.0))
        if mj > 0.0 and inj.target in ("intake_manifold", "intake_ambient"):
            T_inj = float(getattr(inj, "temperature_K", 300.0) or 300.0)
            in_streams.append((mj, im.P, T_inj, dict(inj.Y)))
    for cyl in ode.cylinders:
        cid = cyl.cylinder_id
        mi, _me = ode.last_mdot.get(cid, (0.0, 0.0))
        if mi < -1e-12:
            fst = ode._fast[f"cyl{cid}"]
            in_streams.append((-mi, fst.P, fst.T, species_arr_to_dict(fst.Y, sp)))
    md, P, T, Y = _mix_inflows(in_streams)
    ports["im_in"] = {"mdot": md, "P": P, "T": T, "Y": Y}

    mdot_im_out = sum(max(mi, 0.0) for mi, _ in ode.last_mdot.values())
    ports["im_out"] = {
        "mdot": mdot_im_out,
        "P": im.P,
        "T": im.T,
        "Y": species_arr_to_dict(im.Y, sp),
    }

    for cyl in ode.cylinders:
        cid = cyl.cylinder_id
        fst = ode._fast[f"cyl{cid}"]
        mi, me = ode.last_mdot.get(cid, (0.0, 0.0))
        ir = ode.intake_runners.get(cid)
        er = ode.exhaust_runners.get(cid)

        if mi > 1e-12 and ir is not None:
            h_out = ir.correct_stream_enthalpy(im.h, im.T, mi, im.cp)
            T_out = im.T + (h_out - im.h) / max(im.cp, 100.0)
            ports[f"int_run_out_cyl{cid}"] = {
                "mdot": mi,
                "P": fst.P,
                "T": T_out,
                "Y": species_arr_to_dict(im.Y, sp),
            }
        else:
            ports[f"int_run_out_cyl{cid}"] = _empty_port()

        if me > 1e-12:
            ports[f"cyl_out_cyl{cid}"] = {
                "mdot": me,
                "P": fst.P,
                "T": fst.T,
                "Y": species_arr_to_dict(fst.Y, sp),
            }
        else:
            ports[f"cyl_out_cyl{cid}"] = _empty_port()

        if me > 1e-12 and er is not None:
            h_out = er.correct_stream_enthalpy(fst.h, fst.T, me, fst.cp)
            T_out = fst.T + (h_out - fst.h) / max(fst.cp, 100.0)
            ports[f"exh_run_out_cyl{cid}"] = {
                "mdot": me,
                "P": em.P,
                "T": T_out,
                "Y": species_arr_to_dict(fst.Y, sp),
            }
        else:
            ports[f"exh_run_out_cyl{cid}"] = _empty_port()

    if mdot_em_cd > 1e-12:
        ports["em_out"] = {
            "mdot": mdot_em_cd,
            "P": em.P,
            "T": em.T,
            "Y": species_arr_to_dict(em.Y, sp),
        }
    else:
        ports["em_out"] = _empty_port()

    if mdot_cd_im > 1e-12:
        ports["cd_out"] = {
            "mdot": mdot_cd_im,
            "P": cd.P,
            "T": cd.T,
            "Y": species_arr_to_dict(cd.Y, sp),
        }
    else:
        ports["cd_out"] = _empty_port()

    return ports
