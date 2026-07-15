"""Coupled gas-exchange ODE + fixed-step / SciPy adaptive integration.

Default path is fixed RK4 over each CA sample (no adaptive solve_ivp overhead).
Optional RK23/RK45 use SciPy with looser tolerances. Cantera anchors sync once
per CA sample; frozen-cp updates inside the RHS. Orifice direction is smoothed
to remove Euler hunting. Valve areas come from precomputed LUTs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from noble_loop.condenser import CondenserModel, fold_condensation
from noble_loop.flow import isentropic_orifice_mdot
from noble_loop.injection import InjectorRuntime, instantaneous_mdot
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
    Y: dict[str, float]


def species_pack(Y: dict[str, float], names: tuple[str, ...]) -> np.ndarray:
    return np.array([float(Y.get(sp, 0.0)) for sp in names[:-1]], dtype=float)


def species_unpack(y_indep: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    y = {sp: float(max(v, 0.0)) for sp, v in zip(names[:-1], y_indep)}
    s = sum(y.values())
    y[names[-1]] = float(max(1.0 - s, 0.0))
    tot = sum(y.values())
    if tot > 0.0:
        y = {k: v / tot for k, v in y.items()}
    return y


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


def _cv_to_fast(cv: ControlVolume) -> FastState:
    st = cv.state
    R = st.cp - st.cv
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
        Y=dict(st.Y),
    )


def _update_fast(fast: FastState, mass: float, U: float, volume: float, Y: dict[str, float]) -> FastState:
    """Advance frozen-cp state from conserved (m, U, V, Y) without Cantera."""
    mass = max(mass, 1e-12)
    volume = max(volume, 1e-12)
    u = U / mass
    T = fast.T + (u - fast.u) / max(fast.cv, 1.0)
    if T < 150.0:
        T = 150.0
    elif T > 4000.0:
        T = 4000.0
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
        Y=Y,
    )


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
        intake_runners: dict[int, LumpedRunner] | None = None,
        exhaust_runners: dict[int, LumpedRunner] | None = None,
        condenser_model: CondenserModel | None = None,
    ) -> None:
        self.cylinders = cylinders
        self.im = intake_manifold
        self.em = exhaust_manifold
        self.condenser = condenser
        self.A_em_cd = A_em_to_condenser
        self.A_recycle = A_recycle  # condenser ↔ intake
        self.condenser_model = condenser_model
        self.crank = crank
        self.omega = omega_deg_s
        self.ivc = ivc_deg
        self.evo = evo_deg
        self.sp = species_names
        self.n_sp_indep = len(species_names) - 1
        self.stride = 2 + self.n_sp_indep
        self.n_cyl = len(cylinders)
        self.n_extra = 3  # IM + EM + condenser
        self.injectors = list(injectors or [])
        self.intake_runners = intake_runners or {}
        self.exhaust_runners = exhaust_runners or {}
        self.last_mdot: dict[int, tuple[float, float]] = {
            c.cylinder_id: (0.0, 0.0) for c in cylinders
        }
        self.last_injection_mdot: dict[str, float] = {}
        # (mdot condenser→IM, unused for open ambient) 
        self.last_boundary = (0.0, 0.0)
        self.last_condensate_mdot = 0.0
        self.last_recycle_mdot = 0.0
        self._theta0 = 0.0
        self._t0 = 0.0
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

    def sync_cantera_anchors(self, *, skip_closed: bool = False) -> None:
        """Full Cantera refresh; call at each CA sample boundary.

        If ``skip_closed``, latched (IVC→EVO) cylinders keep prior FastState
        anchors — their ODE state is frozen and EVO will overwrite anyway.
        """
        for cyl in self.cylinders:
            if skip_closed and getattr(cyl, "ivc_latched", False):
                continue
            cyl.cv.refresh_state()
            self._fast[f"cyl{cyl.cylinder_id}"] = _cv_to_fast(cyl.cv)
        self.im.refresh_state()
        self.em.refresh_state()
        self.condenser.refresh_state()
        self._fast["im"] = _cv_to_fast(self.im)
        self._fast["em"] = _cv_to_fast(self.em)
        self._fast["cd"] = _cv_to_fast(self.condenser)

    def rebuild_fast_from_cvs(self) -> None:
        """Rebuild frozen-cp anchors from already-synced CV ThermoState (no Cantera)."""
        for cyl in self.cylinders:
            self._fast[f"cyl{cyl.cylinder_id}"] = _cv_to_fast(cyl.cv)
        self._fast["im"] = _cv_to_fast(self.im)
        self._fast["em"] = _cv_to_fast(self.em)
        self._fast["cd"] = _cv_to_fast(self.condenser)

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
        y[o + 2 : o + 2 + self.n_sp_indep] = species_pack(cv.Y, self.sp)

    def _read_cv(self, y: np.ndarray, index: int, cv: ControlVolume) -> None:
        o = index * self.stride
        cv.mass_kg = float(max(y[o], 1e-12))
        cv.U_J = float(y[o + 1])
        cv.Y = species_unpack(y[o + 2 : o + 2 + self.n_sp_indep], self.sp)

    def set_segment_origin(self, t0: float, theta0_deg: float) -> None:
        self._t0 = t0
        self._theta0 = theta0_deg

    def theta_at(self, t: float) -> float:
        return self._theta0 + self.omega * (t - self._t0)

    def _fast_from_y(
        self, y: np.ndarray, index: int, key: str, volume: float
    ) -> tuple[float, float, dict[str, float], FastState]:
        o = index * self.stride
        m = float(max(y[o], 1e-12))
        U = float(y[o + 1])
        Y = species_unpack(y[o + 2 : o + 2 + self.n_sp_indep], self.sp)
        anchor = self._fast[key]
        return m, U, Y, _update_fast(anchor, m, U, volume, Y)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        theta_g = self.theta_at(t) % 720.0
        dydt = np.zeros_like(y)
        self.last_injection_mdot = {inj.id: 0.0 for inj in self.injectors}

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
        im_m = float(max(y[self._idx_im * self.stride], 1e-12))
        em_m = float(max(y[self._idx_em * self.stride], 1e-12))
        im_U = float(y[self._idx_im * self.stride + 1])
        em_U = float(y[self._idx_em * self.stride + 1])

        _, _, cd_Y, cd_fast = self._fast_from_y(y, self._idx_cd, "cd", self.condenser.volume_m3)
        cd_m = float(max(y[self._idx_cd * self.stride], 1e-12))
        cd_U = float(y[self._idx_cd * self.stride + 1])

        cyl_fluxes: list[tuple[object, float, float, FastState, dict]] = []
        for i, (cyl, fst, local, dV_dt) in enumerate(cyl_states):
            closed = _in_closed(local, self.ivc, self.evo) or getattr(cyl, "ivc_latched", False)
            if closed:
                # Freeze latched / closed-period cylinders: Wiebe/motored owns
                # the IVC→EVO path and overwrites at EVO. Avoid wasted PdV ODE.
                mdot_i = mdot_e = 0.0
                self.last_mdot[cyl.cylinder_id] = (0.0, 0.0)
                cyl_fluxes.append((cyl, 0.0, 0.0, fst, cyl._ode_Y))  # type: ignore[attr-defined]
                o = i * self.stride
                dydt[o : o + 2 + self.n_sp_indep] = 0.0
                continue
            A_i = cyl.valves.intake.effective_area(local)
            A_e = cyl.valves.exhaust.effective_area(local)
            mdot_i = soft_bidirectional_mdot(A_i, im_fast, fst)
            mdot_e = soft_bidirectional_mdot(A_e, fst, em_fast)
            self.last_mdot[cyl.cylinder_id] = (mdot_i, mdot_e)
            cyl_fluxes.append((cyl, mdot_i, mdot_e, fst, cyl._ode_Y))  # type: ignore[attr-defined]

            dm, dU, dY = _rates_open(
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
                sp=self.sp,
                intake_runner=self.intake_runners.get(cyl.cylinder_id),
                exhaust_runner=self.exhaust_runners.get(cyl.cylinder_id),
            )
            for inj in self.injectors:
                if inj.target != f"cylinder_{cyl.cylinder_id}":
                    continue
                ang = local if inj.angle_basis == "local" else theta_g
                mdot_j = instantaneous_mdot(inj, ang, self.omega)
                self.last_injection_mdot[inj.id] = mdot_j
                dm, dU, dY = fold_injection(
                    dm, dU, dY, cyl._ode_m, cyl._ode_Y, mdot_j, inj.h_J_per_kg, inj.Y, self.sp  # type: ignore[attr-defined]
                )
            o = i * self.stride
            dydt[o] = dm
            dydt[o + 1] = dU
            dydt[o + 2 : o + 2 + self.n_sp_indep] = dY

        # Closed loop: EM → condenser → IM (recycle), no ambients
        mdot_em_cd = soft_bidirectional_mdot(self.A_em_cd, em_fast, cd_fast)
        mdot_cd_im = soft_bidirectional_mdot(self.A_recycle, cd_fast, im_fast)
        self.last_recycle_mdot = mdot_cd_im
        self.last_boundary = (mdot_cd_im, 0.0)

        dm_im, dU_im, dY_im = _rates_im(
            im_m, im_U, im_fast, im_Y, mdot_cd_im, cd_fast, cyl_fluxes, self.sp,
            wall_Q=_wall_Q_from_fast(self.im, im_fast),
        )
        dm_em, dU_em, dY_em = _rates_em(
            em_m, em_U, em_fast, em_Y, mdot_em_cd, cd_fast, cyl_fluxes, self.sp,
            wall_Q=_wall_Q_from_fast(self.em, em_fast),
            exhaust_runners=self.exhaust_runners,
        )
        dm_cd, dU_cd, dY_cd = _rates_condenser(
            cd_m, cd_U, cd_fast, cd_Y, mdot_em_cd, em_fast, em_Y,
            mdot_cd_im, im_fast, self.sp,
            wall_Q=_wall_Q_from_fast(self.condenser, cd_fast),
        )
        mdot_c = 0.0
        if self.condenser_model is not None:
            mdot_c, h_rm = self.condenser_model.condensate_mdot(
                mass=cd_m, Y=cd_Y, T=cd_fast.T, P=cd_fast.P
            )
            dm_cd, dU_cd, dY_cd = fold_condensation(
                dm_cd, dU_cd, dY_cd, cd_m, cd_Y, mdot_c, h_rm, self.sp,
                water=self.condenser_model.water_species,
            )
        self.last_condensate_mdot = mdot_c

        for inj in self.injectors:
            tgt = inj.target
            if tgt in ("intake_manifold", "intake_ambient"):
                ang = theta_g
                mdot_j = instantaneous_mdot(inj, ang, self.omega)
                self.last_injection_mdot[inj.id] = mdot_j
                dm_im, dU_im, dY_im = fold_injection(
                    dm_im, dU_im, dY_im, im_m, im_Y, mdot_j, inj.h_J_per_kg, inj.Y, self.sp
                )
            elif tgt in ("exhaust_manifold", "exhaust_ambient"):
                ang = theta_g
                mdot_j = instantaneous_mdot(inj, ang, self.omega)
                self.last_injection_mdot[inj.id] = mdot_j
                dm_em, dU_em, dY_em = fold_injection(
                    dm_em, dU_em, dY_em, em_m, em_Y, mdot_j, inj.h_J_per_kg, inj.Y, self.sp
                )

        o_im = self._idx_im * self.stride
        o_em = self._idx_em * self.stride
        o_cd = self._idx_cd * self.stride
        dydt[o_im] = dm_im
        dydt[o_im + 1] = dU_im
        dydt[o_im + 2 : o_im + 2 + self.n_sp_indep] = dY_im
        dydt[o_em] = dm_em
        dydt[o_em + 1] = dU_em
        dydt[o_em + 2 : o_em + 2 + self.n_sp_indep] = dY_em
        dydt[o_cd] = dm_cd
        dydt[o_cd + 1] = dU_cd
        dydt[o_cd + 2 : o_cd + 2 + self.n_sp_indep] = dY_cd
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

        if method_l in ("fixed_rk4", "rk4", "fixed_euler", "euler"):
            y_end = self._march_fixed(y0, t0, t1, method_l, max(1, int(numerics.fixed_substeps)))
        else:
            # SciPy adaptive (RK23 / RK45 / …). Prefer RK23 + looser rtol.
            max_step = numerics.max_step_s if numerics.max_step_s is not None else dt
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
            if not sol.success:
                raise RuntimeError(f"ODE integration failed: {sol.message}")
            y_end = sol.y[:, -1]

        # Unpack conserved state; rebuild FastState from new (m,U,Y) + prior cp/R
        # without a second full Cantera pass (properties stay frozen-cp this sample).
        self.unpack_to_cvs(y_end, sync_cantera=False)
        theta_end = self.theta_at(t1) % 720.0
        for cyl in self.cylinders:
            local = float(self.crank.local_angle(cyl.cylinder_id, theta_end))
            cyl.cv.volume_m3 = cyl.volume_at_local(local)
        # Fast anchors from frozen-cp update (no UV Newton)
        for i, cyl in enumerate(self.cylinders):
            if getattr(cyl, "ivc_latched", False):
                continue
            key = f"cyl{cyl.cylinder_id}"
            _m, _U, Y, fst = self._fast_from_y(y_end, i, key, cyl.cv.volume_m3)
            self._fast[key] = fst
            _apply_fast_to_cv(cyl.cv, fst, Y)
        for key, idx, cv in (
            ("im", self._idx_im, self.im),
            ("em", self._idx_em, self.em),
            ("cd", self._idx_cd, self.condenser),
        ):
            _m, _U, Y, fst = self._fast_from_y(y_end, idx, key, cv.volume_m3)
            self._fast[key] = fst
            _apply_fast_to_cv(cv, fst, Y)
        # Final mdot for logging (uses FastState, no Cantera)
        self.rhs(t1, y_end)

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
            return np.asarray(y0, dtype=float).copy()
        h = dt / float(n_sub)
        y = np.asarray(y0, dtype=float).copy()
        t = t0
        use_euler = method in ("fixed_euler", "euler")
        for _ in range(n_sub):
            if use_euler:
                y = y + h * self.rhs(t, y)
            else:
                k1 = self.rhs(t, y)
                k2 = self.rhs(t + 0.5 * h, y + 0.5 * h * k1)
                k3 = self.rhs(t + 0.5 * h, y + 0.5 * h * k2)
                k4 = self.rhs(t + h, y + h * k3)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += h
        return y


def _apply_fast_to_cv(cv: ControlVolume, fst: FastState, Y: dict[str, float]) -> None:
    """Push frozen-cp FastState into CV ThermoState without a Cantera UV solve."""
    prev = cv.state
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
        Y=dict(Y),
    )


def _in_closed(local: float, ivc: float, evo: float) -> bool:
    local = local % 720.0
    if ivc <= evo:
        return ivc <= local < evo
    return local >= ivc or local < evo


def _wall_Q_from_fast(cv: ControlVolume, fst: FastState) -> float:
    if cv.heat_transfer_coeff_W_m2K <= 0.0 or cv.wall_area_m2 <= 0.0:
        return 0.0
    return cv.heat_transfer_coeff_W_m2K * cv.wall_area_m2 * (cv.wall_temperature_K - fst.T)


def _rates_open(
    *,
    mass: float,
    U: float,
    fst: FastState,
    Y: dict[str, float],
    mdot_im_to_cyl: float,
    mdot_cyl_to_em: float,
    im_fast: FastState,
    em_fast: FastState,
    dV_dt: float,
    wall_Q: float,
    sp: tuple[str, ...],
    intake_runner: LumpedRunner | None = None,
    exhaust_runner: LumpedRunner | None = None,
) -> tuple[float, float, np.ndarray]:
    mdot_in = 0.0
    mdot_out = 0.0
    h_in = fst.h
    Y_in = dict(Y)

    def _duct(h: float, T: float, mdot: float, up: FastState, runner: LumpedRunner | None) -> float:
        if runner is None:
            return h
        return runner.correct_stream_enthalpy(h, T, mdot, up.cp)

    if mdot_im_to_cyl > 0.0:
        mdot_in += mdot_im_to_cyl
        h_in = _duct(im_fast.h, im_fast.T, mdot_im_to_cyl, im_fast, intake_runner)
        Y_in = dict(im_fast.Y)
    else:
        mdot_out += -mdot_im_to_cyl
    if mdot_cyl_to_em > 0.0:
        mdot_out += mdot_cyl_to_em
    else:
        mdot_in += -mdot_cyl_to_em
        if mdot_im_to_cyl <= 0.0:
            h_in = _duct(em_fast.h, em_fast.T, -mdot_cyl_to_em, em_fast, exhaust_runner)
            Y_in = dict(em_fast.Y)
    if mdot_im_to_cyl > 0.0 and mdot_cyl_to_em < 0.0:
        mi = mdot_im_to_cyl
        me = -mdot_cyl_to_em
        tot = mi + me
        hi = _duct(im_fast.h, im_fast.T, mi, im_fast, intake_runner)
        he = _duct(em_fast.h, em_fast.T, me, em_fast, exhaust_runner)
        h_in = (mi * hi + me * he) / tot
        keys = set(im_fast.Y) | set(em_fast.Y)
        Y_in = {
            s: (mi * im_fast.Y.get(s, 0.0) + me * em_fast.Y.get(s, 0.0)) / tot for s in keys
        }

    # Exhaust outflow: enthalpy leaving cyl is cooled/heated in exhaust runner
    # before reaching EM — energy leaves the cylinder at fst.h; runner HT is
    # applied on the EM inflow side in _rates_em. Here we only duct-correct
    # inflows into the cylinder.
    dm = mdot_in - mdot_out
    dU = -fst.P * dV_dt + mdot_in * h_in - mdot_out * fst.h + wall_Q
    m = max(mass, 1e-12)
    dY = np.zeros(len(sp) - 1)
    for k, name in enumerate(sp[:-1]):
        d_mY = mdot_in * Y_in.get(name, 0.0) - mdot_out * Y.get(name, 0.0)
        dY[k] = (d_mY * m - Y.get(name, 0.0) * m * dm) / (m * m)
    return dm, dU, dY


def _rates_im(im_m, im_U, im_fast, im_Y, mdot_amb, amb_fast, cyl_fluxes, sp, wall_Q):
    mdot_in = 0.0
    mdot_out = 0.0
    h_in = im_fast.h
    Y_in = dict(im_Y)
    for cyl, m_i, _m_e, fst, Yc in cyl_fluxes:
        if m_i > 0:
            mdot_out += m_i
        else:
            mdot_in += -m_i
            h_in = fst.h
            Y_in = dict(Yc)
    if mdot_amb > 0:
        mdot_in += mdot_amb
        h_in = amb_fast.h
        Y_in = dict(amb_fast.Y)
    else:
        mdot_out += -mdot_amb
    return _fixed_v(im_m, im_fast, im_Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, sp)


def _rates_em(em_m, em_U, em_fast, em_Y, mdot_em_down, down_fast, cyl_fluxes, sp, wall_Q, exhaust_runners=None):
    """EM rates; mdot_em_down > 0 is EM → downstream (ambient or condenser)."""
    exhaust_runners = exhaust_runners or {}
    mdot_in = 0.0
    mdot_out = 0.0
    h_in = em_fast.h
    Y_in = dict(em_Y)
    h_acc = 0.0
    m_acc = 0.0
    for cyl, _m_i, m_e, fst, Yc in cyl_fluxes:
        if m_e > 0:
            runner = exhaust_runners.get(getattr(cyl, "cylinder_id", None))
            h_stream = fst.h
            if runner is not None:
                h_stream = runner.correct_stream_enthalpy(fst.h, fst.T, m_e, fst.cp)
            mdot_in += m_e
            h_acc += m_e * h_stream
            m_acc += m_e
            Y_in = dict(Yc)
        else:
            mdot_out += -m_e
    if mdot_em_down > 0:
        mdot_out += mdot_em_down
    else:
        mdot_in += -mdot_em_down
        h_acc += (-mdot_em_down) * down_fast.h
        m_acc += -mdot_em_down
        Y_in = dict(down_fast.Y)
    if m_acc > 0.0:
        h_in = h_acc / m_acc
    return _fixed_v(em_m, em_fast, em_Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, sp)


def _rates_condenser(
    cd_m, cd_U, cd_fast, cd_Y, mdot_em_cd, em_fast, em_Y, mdot_cd_amb, amb_fast, sp, wall_Q,
):
    """Condenser CV: EM ↔ condenser ↔ IM recycle (before liquid knockout)."""
    mdot_in = 0.0
    mdot_out = 0.0
    h_acc = 0.0
    m_acc = 0.0
    Y_in = dict(cd_Y)
    # EM ↔ condenser
    if mdot_em_cd > 0:
        mdot_in += mdot_em_cd
        h_acc += mdot_em_cd * em_fast.h
        m_acc += mdot_em_cd
        Y_in = dict(em_Y)
    else:
        mdot_out += -mdot_em_cd
    # condenser ↔ IM (recycle); amb_fast is the IM stream state
    if mdot_cd_amb > 0:
        mdot_out += mdot_cd_amb
    else:
        mdot_in += -mdot_cd_amb
        h_acc += (-mdot_cd_amb) * amb_fast.h
        m_acc += -mdot_cd_amb
        Y_in = dict(amb_fast.Y)
    h_in = h_acc / m_acc if m_acc > 0.0 else cd_fast.h
    return _fixed_v(cd_m, cd_fast, cd_Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, sp)


def _fixed_v(mass, fst, Y, mdot_in, mdot_out, h_in, Y_in, wall_Q, sp):
    dm = mdot_in - mdot_out
    dU = mdot_in * h_in - mdot_out * fst.h + wall_Q
    m = max(mass, 1e-12)
    dY = np.zeros(len(sp) - 1)
    for k, name in enumerate(sp[:-1]):
        d_mY = mdot_in * Y_in.get(name, 0.0) - mdot_out * Y.get(name, 0.0)
        dY[k] = (d_mY * m - Y.get(name, 0.0) * m * dm) / (m * m)
    return dm, dU, dY


def fold_injection(
    dm: float,
    dU: float,
    dY: np.ndarray,
    mass: float,
    Y: dict[str, float],
    mdot_inj: float,
    h_inj: float,
    Y_inj: dict[str, float],
    sp: tuple[str, ...],
) -> tuple[float, float, np.ndarray]:
    """Add a pure injectant inflow into already-computed CV rates."""
    if mdot_inj <= 0.0:
        return dm, dU, dY
    m = max(mass, 1e-12)
    d_mY = {
        name: float(dY[k]) * m + Y.get(name, 0.0) * dm for k, name in enumerate(sp[:-1])
    }
    dm2 = dm + mdot_inj
    dU2 = dU + mdot_inj * h_inj
    dY2 = np.zeros_like(dY)
    for k, name in enumerate(sp[:-1]):
        d_mY2 = d_mY[name] + mdot_inj * Y_inj.get(name, 0.0)
        dY2[k] = (d_mY2 - Y.get(name, 0.0) * dm2) / m
    return dm2, dU2, dY2
