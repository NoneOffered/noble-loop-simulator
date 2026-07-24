"""Wiebe mass-fraction-burned closed-cycle model (IVC → EVO).

Uses :class:`noble_loop.combustion.wiebe.WiebeLaw` for prescribed burned-mass
fraction. Default thermodynamics are **two-zone** (unburned + burned at equal
pressure). A legacy one-zone path remains for regression.

Chemistry is not kinetically integrated — burning converts a parcel of
unburned mixture to products; chemical energy appears via Cantera
``u(Y)`` at fixed zone internal energy (same bookkeeping as the one-zone path).

Wall heat uses constant ``h`` or a Woschni correlation
(:class:`noble_loop.heat_transfer.CylinderWallHeatTransfer`).

Two duration treatments:

- :class:`SimpleWiebeClosedCycleModel` — fixed ``duration_deg``
- :class:`FlameSpeedWiebeClosedCycleModel` — once-per-event H2 flame-speed + TKE
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from noble_loop.closed_cycle.base import ClosedCycleModel, EVOState, IVCState
from noble_loop.combustion.flame_speed_lookup import (
    DEFAULT_ALPHA,
    DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S,
    DEFAULT_MAX_COMBUSTION_DURATION_DEG,
    DEFAULT_MIN_COMBUSTION_DURATION_DEG,
    FlameSpeedTable,
    GasolineReferenceConditions,
    OutOfBoundsMode,
    WiebeDurationCorrectionResult,
    charge_lookup_axes_from_mole_fractions,
    load_flame_speed_table,
)
from noble_loop.combustion.hydrogen_defaults import GASOLINE_REFERENCE_SPEED_RPM
from noble_loop.combustion.stoich_burn import apply_burn_masses, masses_to_Y, stoich_table
from noble_loop.combustion.tke_ratio import TKERatioParams
from noble_loop.combustion.wiebe import WiebeLaw
from noble_loop.condenser import approx_h2o_vapor_enthalpy_J_per_kg
from noble_loop.geometry import CylinderGeometry
from noble_loop.heat_transfer import CylinderWallHeatTransfer
from noble_loop.injection import (
    apply_direct_gas_injection_step,
    apply_liquid_evaporation_step,
)
from noble_loop.thermo import ThermoBackend, ThermoState


def _angle_relative_to_firing_tdc(theta_local_deg: float) -> float:
    """Map local 0–720° angle to (−360, 360] with firing TDC at 0."""
    return ((theta_local_deg % 720.0) + 360.0) % 720.0 - 360.0


def estimate_fuel_mass_kg(
    *,
    trapped_mass_kg: float,
    Y: dict[str, float],
    species_masses_kg: dict[str, float] | None = None,
    equivalence_ratio: float = 1.0,
    stoichiometric_AFR: float = 17.23,
    fuel_species: str = "H2",
    max_fuel_fraction: float = 0.0,
) -> float:
    """Fuel mass available to burn from the trapped charge at IVC.

    Limited by species actually present in the cylinder — never inferred from
    equivalence ratio / AFR when fuel is absent (that would invent reactants).
    For H₂/O₂, also capped by available oxidizer (8 kg O₂ per kg H₂).

    ``max_fuel_fraction`` is an optional safety clamp (fraction of trapped mass).
    Default 0 disables it: a positive default (e.g. 0.08) permanently under-burns
    vs fixed H₂/O₂ injection on the noble loop and drives unbounded mass growth.
    """
    del equivalence_ratio, stoichiometric_AFR  # legacy args; charge-limited only
    masses = species_masses_kg
    if masses is None:
        masses = {sp: trapped_mass_kg * float(y) for sp, y in Y.items()}

    o2_per_fuel, _ = stoich_table(fuel_species)
    m_fuel = float(masses.get(fuel_species, 0.0))
    if m_fuel <= 1e-12:
        for cand in ("H2", "CH4", "C3H8", "C8H18"):
            if cand != fuel_species and float(masses.get(cand, 0.0)) > 1e-12:
                m_fuel = float(masses[cand])
                fuel_species = cand
                o2_per_fuel, _ = stoich_table(fuel_species)
                break
    if m_fuel <= 1e-12:
        return 0.0

    cap = m_fuel
    m_o2 = float(masses.get("O2", 0.0))
    if o2_per_fuel > 0.0:
        cap = min(cap, m_o2 / o2_per_fuel)
    if max_fuel_fraction > 0.0:
        cap = min(cap, max_fuel_fraction * trapped_mass_kg)
    return float(max(0.0, cap))


def _merge_masses(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    out = {sp: float(m) for sp, m in a.items() if m > 0.0}
    for sp, m in b.items():
        if m > 0.0:
            out[sp] = out.get(sp, 0.0) + float(m)
    return {sp: m for sp, m in out.items() if m > 1e-16}


def _equal_pressure_volumes(
    backend: ThermoBackend,
    *,
    m_u: float,
    U_u: float,
    Y_u: dict[str, float],
    m_b: float,
    U_b: float,
    Y_b: dict[str, float],
    V_cyl: float,
    P_guess: float,
    T_u_guess: float,
    T_b_guess: float,
) -> tuple[float, float, float, ThermoState, ThermoState | None]:
    """Find common ``P`` so ``V_u + V_b = V_cyl``. Returns ``(P, V_u, V_b, st_u, st_b)``."""
    if m_u <= 1e-14:
        st_b = backend.set_density_u_X(m_b / V_cyl, U_b / m_b, Y_b, basis="mass")
        return st_b.P, 0.0, V_cyl, st_b, st_b
    if m_b <= 1e-14:
        st_u = backend.set_density_u_X(m_u / V_cyl, U_u / m_u, Y_u, basis="mass")
        return st_u.P, V_cyl, 0.0, st_u, None

    u_u = U_u / m_u
    u_b = U_b / m_b
    P_lo = max(1.0e4, 0.2 * P_guess)
    P_hi = max(P_lo * 1.5, min(5.0e7, 5.0 * P_guess))
    st_u = backend.set_uP_X(u_u, P_guess, Y_u, basis="mass", T_guess_K=T_u_guess)
    st_b = backend.set_uP_X(u_b, P_guess, Y_b, basis="mass", T_guess_K=T_b_guess)
    P = float(P_guess)
    for _ in range(45):
        P = float(np.sqrt(P_lo * P_hi))
        st_u = backend.set_uP_X(u_u, P, Y_u, basis="mass", T_guess_K=st_u.T)
        st_b = backend.set_uP_X(u_b, P, Y_b, basis="mass", T_guess_K=st_b.T)
        V_sum = m_u / max(st_u.density, 1e-12) + m_b / max(st_b.density, 1e-12)
        if V_sum > V_cyl:
            P_lo = P
        else:
            P_hi = P
        if abs(V_sum - V_cyl) / V_cyl < 1e-5:
            break
    V_u = m_u / max(st_u.density, 1e-12)
    V_b = max(V_cyl - V_u, 0.0)
    if V_b > 1e-12:
        st_b = backend.set_density_u_X(m_b / V_b, u_b, Y_b, basis="mass")
        P = 0.5 * (st_u.P + st_b.P)
    return P, V_u, V_b, st_u, st_b


class SimpleWiebeClosedCycleModel(ClosedCycleModel):
    """Closed-cycle compression / Wiebe burn / expansion (fixed burn duration)."""

    def __init__(
        self,
        backend: ThermoBackend,
        *,
        wiebe: WiebeLaw | None = None,
        wiebe_a: float = 5.0,
        wiebe_m: float = 2.0,
        start_of_combustion_deg: float = -10.0,
        duration_deg: float = 40.0,
        combustion_efficiency: float = 0.98,
        fuel_species: str = "H2",
        fuel_mass_kg: float | None = None,
        equivalence_ratio: float = 1.0,
        LHV_J_per_kg: float = 120.0e6,
        stoichiometric_AFR: float = 34.3,
        ca_step_deg: float = 0.25,
        heat_transfer_coeff_W_m2K: float = 300.0,
        wall_temperature_K: float = 450.0,
        wall_heat: CylinderWallHeatTransfer | None = None,
        combustion_zones: Literal[1, 2] = 2,
        record_trajectory: bool = True,
        record_composition: bool = True,
    ) -> None:
        self.backend = backend
        self.wiebe = wiebe or WiebeLaw(
            soc_deg=start_of_combustion_deg,
            duration_deg=duration_deg,
            a=wiebe_a,
            m=wiebe_m,
            combustion_efficiency=combustion_efficiency,
        )
        self.fuel_species = fuel_species
        self.fuel_mass_kg = fuel_mass_kg
        self.equivalence_ratio = equivalence_ratio
        self.LHV = LHV_J_per_kg
        self.stoichiometric_AFR = stoichiometric_AFR
        self.ca_step_deg = ca_step_deg
        self.h_ht = heat_transfer_coeff_W_m2K
        self.Tw = wall_temperature_K
        self.combustion_zones = int(combustion_zones)
        self.wall_heat = wall_heat or CylinderWallHeatTransfer(
            model="constant",
            wall_temperature_K=wall_temperature_K,
            constant_h_W_m2K=heat_transfer_coeff_W_m2K,
        )
        self.record_trajectory = record_trajectory
        self.record_composition = record_composition
        self.last_trajectory: dict[str, list[float]] = {}
        self.last_duration_correction: WiebeDurationCorrectionResult | None = None
        self.autoignition_runtime: object | None = None
        self.autoignition_triggered: bool = False
        self.autoignition_theta_deg: float | None = None
        self.water_injector = None
        self.direct_injectors: dict[int, list] = {}

    def _resolve_wiebe_law(
        self,
        ivc: IVCState,
        *,
        masses: dict[str, float],
        Y: dict[str, float],
    ) -> WiebeLaw:
        """Return the Wiebe law for this combustion event (fixed by default)."""
        del ivc, masses, Y
        self.last_duration_correction = None
        return self.wiebe

    def _ht_phase(
        self, th_tdc: float, wiebe: WiebeLaw
    ) -> Literal["gas_exchange", "compression", "combustion"]:
        soc = float(wiebe.soc_deg)
        eoc = soc + float(wiebe.duration_deg)
        if soc <= th_tdc <= eoc:
            return "combustion"
        return "compression"

    def _event_diagnostics(self, wiebe: WiebeLaw) -> dict:
        diag: dict = {
            "model": "wiebe_mfb",
            "zones": int(self.combustion_zones),
            "two_zone": bool(self.combustion_zones == 2),
            "wiebe_a": wiebe.a,
            "wiebe_m": wiebe.m,
            "soc_deg": wiebe.soc_deg,
            "duration_deg": wiebe.duration_deg,
            "combustion_efficiency": wiebe.combustion_efficiency,
            "xb_final": float(wiebe.xb_at_eoc()),
            "heat_transfer_model": self.wall_heat.model,
        }
        corr = self.last_duration_correction
        if corr is not None:
            diag.update(
                {
                    "model": "flame_speed_wiebe_mfb",
                    "gasoline_reference_laminar_flame_speed_m_per_s": (
                        corr.gasoline_reference_laminar_flame_speed_m_per_s
                    ),
                    "hydrogen_mixture_flame_speed_m_per_s": (
                        corr.hydrogen_mixture_flame_speed_m_per_s
                    ),
                    "gasoline_reference_combustion_duration_degCA": (
                        corr.gasoline_reference_combustion_duration_degCA
                    ),
                    "hydrogen_combustion_duration_degCA": (
                        corr.hydrogen_combustion_duration_degCA
                    ),
                    "F_mixture": corr.F_mixture,
                    "flame_speed_alpha": corr.alpha,
                    "duration_limited": corr.duration_limited,
                    "flame_speed_warning": corr.warning_message,
                }
            )
        return diag

    def integrate(self, ivc: IVCState) -> EVOState:
        if self.combustion_zones == 1:
            return self._integrate_one_zone(ivc)
        return self._integrate_two_zone(ivc)

    def _integrate_two_zone(self, ivc: IVCState) -> EVOState:
        geom = CylinderGeometry(
            bore_m=ivc.geometry.bore_m,
            stroke_m=ivc.geometry.stroke_m,
            conrod_m=ivc.geometry.conrod_m,
            compression_ratio=ivc.geometry.compression_ratio,
        )
        mass = float(ivc.mass_kg)
        masses_u = {sp: float(m) for sp, m in ivc.species_masses_kg.items() if m > 0.0}
        Y_u = masses_to_Y(masses_u)
        U_u = float(ivc.total_internal_energy_J)
        m_u = mass
        masses_b: dict[str, float] = {}
        Y_b: dict[str, float] = {}
        U_b = 0.0
        m_b = 0.0
        V = float(ivc.volume_m3)

        wiebe = self._resolve_wiebe_law(ivc, masses=masses_u, Y=Y_u)
        fuel_mass = self.fuel_mass_kg
        if fuel_mass is None:
            fuel_mass = estimate_fuel_mass_kg(
                trapped_mass_kg=mass,
                Y=Y_u,
                species_masses_kg=masses_u,
                equivalence_ratio=self.equivalence_ratio,
                stoichiometric_AFR=self.stoichiometric_AFR,
                fuel_species=self.fuel_species,
            )

        self.wall_heat.set_reference(
            P_Pa=float(ivc.pressure_Pa),
            T_K=float(ivc.temperature_K),
            V_m3=float(ivc.volume_m3),
        )

        omega_deg_s = ivc.engine_speed_rpm * 360.0 / 60.0
        start = ivc.ivc_deg_local
        end = ivc.evo_deg_local
        if end <= start:
            end += 720.0

        theta = start
        W_fluid = 0.0
        Q_wall = 0.0
        Q_comb = 0.0
        xb_prev = 0.0
        fuel_burned = 0.0
        dtheta = self.ca_step_deg
        p_max = 0.0
        t_max = 0.0
        t_u_max = 0.0
        t_b_max = 0.0
        P = float(ivc.pressure_Pa)
        T_u = float(ivc.temperature_K)
        T_b = float(ivc.temperature_K)
        V_u = V
        V_b = 0.0
        h_last = float(self.wall_heat.constant_h_W_m2K)
        m_liq = float(getattr(ivc, "liquid_h2o_kg", 0.0) or 0.0)
        di = list((getattr(self, "direct_injectors", {}) or {}).get(ivc.cylinder_id, []))
        water = getattr(self, "water_injector", None)

        # Inline autoignition tracking
        self.autoignition_triggered = False
        self.autoignition_theta_deg = None
        _ai_runtime = self.autoignition_runtime
        _ai_I = 0.0
        _ai_mix = None
        _ai_forced_full_burn = False
        if _ai_runtime is not None:
            from noble_loop.combustion.autoignition_mixture import axes_from_mass_fractions
            _ai_mix = axes_from_mass_fractions(Y_u) if Y_u else None

        traj: dict[str, list[float]] = {
            "theta_local": [],
            "theta_path": [],
            "theta_tdc": [],
            "P": [],
            "T": [],
            "T_u": [],
            "T_b": [],
            "V": [],
            "V_u": [],
            "V_b": [],
            "mass": [],
            "m_u": [],
            "m_b": [],
            "xb": [],
            "dxb_dtheta": [],
            "dQ_comb_J": [],
            "dQ_dtheta_J_per_deg": [],
            "h_W_m2K": [],
            "Q_dot_wall_W": [],
            "Q_wall_J": [],
            "Y": [],
            "Y_u": [],
            "Y_b": [],
        }

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            V_old = float(geom.volume(theta % 720.0)) if abs(theta - start) > 1e-12 else V
            V_new = float(geom.volume((theta + step) % 720.0))
            dt = step / omega_deg_s
            th_mid = _angle_relative_to_firing_tdc(theta + 0.5 * step)

            # Direct gas injectors + liquid water film (into unburned zone).
            if di and m_u > 1e-14:
                m_u, U_u, masses_u = apply_direct_gas_injection_step(
                    mass_kg=m_u,
                    U_J=U_u,
                    species_masses=masses_u,
                    injectors=di,
                    angle_deg=(theta + 0.5 * step) % 720.0,
                    omega_deg_s=omega_deg_s,
                    dt_s=dt,
                )
                Y_u = masses_to_Y(masses_u) if m_u > 1e-14 else {}
                mass = m_u + m_b
            if water is not None and getattr(water, "enabled", False) and m_u > 1e-14:
                # Use previous-step T/P estimates; refined after thermo solve.
                h_vap = approx_h2o_vapor_enthalpy_J_per_kg(T_u)
                m_u, U_u, masses_u, m_liq, _wi, _we = apply_liquid_evaporation_step(
                    mass_kg=m_u,
                    U_J=U_u,
                    species_masses=masses_u,
                    m_liquid_kg=m_liq,
                    T_K=T_u,
                    P_Pa=P,
                    dt_s=dt,
                    water=water,
                    h_vap_J_per_kg=h_vap,
                    angle_deg=(theta + 0.5 * step) % 720.0,
                    omega_deg_s=omega_deg_s,
                )
                Y_u = masses_to_Y(masses_u) if m_u > 1e-14 else {}
                mass = m_u + m_b

            if m_b <= 1e-14:
                st_u = self.backend.set_density_u_X(m_u / V_old, U_u / m_u, Y_u, basis="mass")
                P, T_u, T_b = st_u.P, st_u.T, st_u.T
                V_u, V_b = V_old, 0.0
            elif m_u <= 1e-14:
                st_b = self.backend.set_density_u_X(m_b / V_old, U_b / m_b, Y_b, basis="mass")
                P, T_u, T_b = st_b.P, st_b.T, st_b.T
                V_u, V_b = 0.0, V_old
            else:
                P, V_u, V_b, st_u, st_b = _equal_pressure_volumes(
                    self.backend,
                    m_u=m_u,
                    U_u=U_u,
                    Y_u=Y_u,
                    m_b=m_b,
                    U_b=U_b,
                    Y_b=Y_b,
                    V_cyl=V_old,
                    P_guess=P,
                    T_u_guess=T_u,
                    T_b_guess=T_b,
                )
                T_u = st_u.T
                T_b = st_b.T if st_b is not None else T_u

            p_max = max(p_max, P)
            t_u_max = max(t_u_max, T_u)
            t_b_max = max(t_b_max, T_b)
            T_bulk = (m_u * T_u + m_b * T_b) / max(m_u + m_b, 1e-15)
            t_max = max(t_max, T_bulk, T_b)

            th_mid = _angle_relative_to_firing_tdc(theta + 0.5 * step)
            phase = self._ht_phase(th_mid, wiebe)
            Q_dot_tot, h_last, A_w = self.wall_heat.wall_heat_rate_W(
                geom=geom,
                speed_rpm=ivc.engine_speed_rpm,
                P_Pa=P,
                T_K=T_bulk,
                V_m3=V_old,
                phase=phase,
            )
            Tw = self.wall_heat.wall_temperature_K
            if V_old > 1e-15:
                Q_dot_u = h_last * A_w * (V_u / V_old) * (Tw - T_u)
                Q_dot_b = h_last * A_w * (V_b / V_old) * (Tw - T_b)
            else:
                Q_dot_u = Q_dot_tot
                Q_dot_b = 0.0

            # Wiebe progress first — Livengood–Wu is only meaningful while
            # 0 < x_b < 1 (active burn). Outside that window I ≡ 0.
            if _ai_forced_full_burn:
                xb = float(wiebe.combustion_efficiency)
                dxb_dtheta = 0.0
            else:
                xb = float(wiebe.mass_fraction_burned(th_mid))
                dxb_dtheta = float(wiebe.burn_rate_per_deg(th_mid))

            # Autoignition: Livengood–Wu on unburned zone during Wiebe burn only.
            # When I≥1 at/after SOC, jump Wiebe to η_c (end-gas knock).
            if _ai_runtime is not None and not _ai_forced_full_burn and m_u > 1e-14:
                from noble_loop.combustion.livengood_wu import wiebe_burn_active

                in_burn = wiebe_burn_active(
                    xb,
                    dxb_dtheta=dxb_dtheta,
                    theta_deg=float(th_mid),
                    wiebe_soc_deg=float(wiebe.soc_deg),
                    wiebe_eoc_deg=float(wiebe.soc_deg) + float(wiebe.duration_deg),
                )
                if in_burn:
                    _ai_dt = step / omega_deg_s
                    try:
                        _ai_tau = float(_ai_runtime.delay_model.tau_s(T_u, P, _ai_mix))
                    except Exception:
                        _ai_tau = float("inf")
                    if np.isfinite(_ai_tau) and _ai_tau > 0.0:
                        _ai_I += _ai_dt / _ai_tau
                    if (
                        _ai_I >= 1.0
                        and th_mid >= float(wiebe.soc_deg) - 1e-9
                        and not self.autoignition_triggered
                    ):
                        self.autoignition_triggered = True
                        self.autoignition_theta_deg = float(th_mid)
                        _ai_forced_full_burn = True
                        xb = float(wiebe.combustion_efficiency)
                        dxb_dtheta = 0.0
                else:
                    _ai_I = 0.0

            dxb = max(0.0, xb - xb_prev)
            xb_prev = xb

            dm_fuel_target = float(fuel_mass) * dxb
            dm_fuel_actual = 0.0
            dQ_book = 0.0
            if dm_fuel_target > 1e-16 and m_u > 1e-14:
                y_fuel = float(Y_u.get(self.fuel_species, 0.0))
                if y_fuel > 1e-15:
                    dm_parcel = min(dm_fuel_target / y_fuel, 0.999 * m_u)
                    u_u = U_u / m_u
                    parcel = {
                        sp: float(masses_u.get(sp, 0.0)) / m_u * dm_parcel for sp in masses_u
                    }
                    fuel_in_parcel = float(parcel.get(self.fuel_species, 0.0))
                    parcel_before = dict(parcel)
                    parcel = apply_burn_masses(
                        parcel,
                        fuel_species=self.fuel_species,
                        fuel_burned_kg=fuel_in_parcel,
                    )
                    dm_fuel_actual = max(
                        0.0,
                        parcel_before.get(self.fuel_species, 0.0)
                        - parcel.get(self.fuel_species, 0.0),
                    )
                    for sp, m_sp in parcel_before.items():
                        masses_u[sp] = max(0.0, float(masses_u.get(sp, 0.0)) - m_sp)
                    masses_u = {sp: m for sp, m in masses_u.items() if m > 1e-16}
                    m_u = max(0.0, m_u - dm_parcel)
                    U_u = u_u * m_u
                    Y_u = masses_to_Y(masses_u) if m_u > 1e-14 else {}
                    for sp, m_sp in parcel.items():
                        masses_b[sp] = float(masses_b.get(sp, 0.0)) + float(m_sp)
                    masses_b = {sp: m for sp, m in masses_b.items() if m > 1e-16}
                    m_b += dm_parcel
                    U_b += u_u * dm_parcel
                    Y_b = masses_to_Y(masses_b)
                    fuel_burned += dm_fuel_actual
                    dQ_book = wiebe.combustion_efficiency * dm_fuel_actual * self.LHV
                    Q_comb += dQ_book

            dV = V_new - V_old
            frac_u = V_u / V_old if V_old > 1e-15 else 1.0
            frac_b = V_b / V_old if V_old > 1e-15 else 0.0
            if m_u > 1e-14:
                U_u += -P * frac_u * dV + Q_dot_u * dt
            if m_b > 1e-14:
                U_b += -P * frac_b * dV + Q_dot_b * dt
            elif m_u > 1e-14:
                U_u += -P * (1.0 - frac_u) * dV + Q_dot_b * dt

            V = V_new
            W_fluid += -P * dV
            Q_wall += (Q_dot_u + Q_dot_b) * dt
            Q_dot_wall = float(Q_dot_u + Q_dot_b)

            if self.record_trajectory:
                traj["theta_local"].append(theta % 720.0)
                traj["theta_path"].append(theta)
                traj["theta_tdc"].append(th_mid)
                traj["P"].append(P)
                traj["T"].append(T_bulk)
                traj["T_u"].append(T_u)
                traj["T_b"].append(T_b)
                traj["V"].append(V_old)
                traj["V_u"].append(V_u)
                traj["V_b"].append(V_b)
                traj["mass"].append(mass)
                traj["m_u"].append(m_u)
                traj["m_b"].append(m_b)
                traj["xb"].append(xb)
                traj["dxb_dtheta"].append(dxb_dtheta)
                traj["dQ_comb_J"].append(dQ_book)
                traj["dQ_dtheta_J_per_deg"].append(
                    (dQ_book / step) if step > 0.0 else 0.0
                )
                traj["h_W_m2K"].append(h_last)
                traj["Q_dot_wall_W"].append(Q_dot_wall)
                traj["Q_wall_J"].append(Q_wall)
                if self.record_composition:
                    traj["Y"].append(masses_to_Y(_merge_masses(masses_u, masses_b)))
                    traj["Y_u"].append(dict(Y_u))
                    traj["Y_b"].append(dict(Y_b))

            theta += step

        masses = _merge_masses(masses_u, masses_b)
        U = U_u + U_b
        Y = masses_to_Y(masses)
        fuel_burned = min(fuel_burned, float(fuel_mass) + 1e-15)
        st = self.backend.set_density_u_X(mass / V, U / mass, Y, basis="mass")
        # Scalars for Livengood–Wu burn-window gating on the post-pass.
        traj["soc_deg"] = float(wiebe.soc_deg)
        traj["duration_deg"] = float(wiebe.duration_deg)
        self.last_trajectory = traj

        diag = self._event_diagnostics(wiebe)
        diag.update(
            {
                "Q_comb_J": Q_comb,
                "fuel_mass_kg": fuel_mass,
                "fuel_species": self.fuel_species,
                "P_max_Pa": p_max,
                "T_max_K": t_max,
                "T_u_max_K": t_u_max,
                "T_b_max_K": t_b_max,
                "autoignition_triggered": self.autoignition_triggered,
                "autoignition_theta_deg": self.autoignition_theta_deg,
                "note": (
                    "Two-zone Wiebe: unburned/burned equal-P; stoich parcel burn; "
                    "Q_comb is eta_c*m_fuel*LHV bookkeeping only (not double-added to U)"
                    + ("; AUTOIGNITION forced full burn at "
                       f"{self.autoignition_theta_deg:.2f} deg aTDC"
                       if self.autoignition_triggered else "")
                ),
            }
        )

        return EVOState(
            mass_kg=mass,
            species_masses_kg={sp: float(m) for sp, m in masses.items() if m > 0.0},
            pressure_Pa=st.P,
            temperature_K=st.T,
            total_internal_energy_J=U,
            indicated_work_J=-W_fluid,
            wall_heat_transfer_J=Q_wall,
            fuel_consumed_kg=fuel_burned,
            diagnostic_limits=diag,
            liquid_h2o_kg=float(m_liq),
        )

    def _integrate_one_zone(self, ivc: IVCState) -> EVOState:
        geom = CylinderGeometry(
            bore_m=ivc.geometry.bore_m,
            stroke_m=ivc.geometry.stroke_m,
            conrod_m=ivc.geometry.conrod_m,
            compression_ratio=ivc.geometry.compression_ratio,
        )
        mass = ivc.mass_kg
        masses = {sp: float(m) for sp, m in ivc.species_masses_kg.items()}
        Y = masses_to_Y(masses)
        U = ivc.total_internal_energy_J
        V = ivc.volume_m3
        m_liq = float(getattr(ivc, "liquid_h2o_kg", 0.0) or 0.0)
        di = list((getattr(self, "direct_injectors", {}) or {}).get(ivc.cylinder_id, []))
        water = getattr(self, "water_injector", None)

        wiebe = self._resolve_wiebe_law(ivc, masses=masses, Y=Y)
        fuel_mass = self.fuel_mass_kg
        if fuel_mass is None:
            fuel_mass = estimate_fuel_mass_kg(
                trapped_mass_kg=mass,
                Y=Y,
                species_masses_kg=masses,
                equivalence_ratio=self.equivalence_ratio,
                stoichiometric_AFR=self.stoichiometric_AFR,
                fuel_species=self.fuel_species,
            )

        self.wall_heat.set_reference(
            P_Pa=float(ivc.pressure_Pa),
            T_K=float(ivc.temperature_K),
            V_m3=float(ivc.volume_m3),
        )

        omega_deg_s = ivc.engine_speed_rpm * 360.0 / 60.0
        start = ivc.ivc_deg_local
        end = ivc.evo_deg_local
        if end <= start:
            end += 720.0

        theta = start
        W_fluid = 0.0
        Q_wall = 0.0
        Q_comb = 0.0
        xb_prev = 0.0
        fuel_burned = 0.0
        dtheta = self.ca_step_deg
        p_max = 0.0
        t_max = 0.0

        traj: dict[str, list[float]] = {
            "theta_local": [],
            "theta_path": [],
            "theta_tdc": [],
            "P": [],
            "T": [],
            "V": [],
            "mass": [],
            "xb": [],
            "dxb_dtheta": [],
            "dQ_comb_J": [],
            "dQ_dtheta_J_per_deg": [],
            "h_W_m2K": [],
            "Q_dot_wall_W": [],
            "Q_wall_J": [],
            "Y": [],
        }

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            V_old = float(geom.volume(theta % 720.0)) if abs(theta - start) > 1e-12 else V
            V_new = float(geom.volume((theta + step) % 720.0))
            dt = step / omega_deg_s
            dV_dt = (V_new - V_old) / dt

            if di:
                mass, U, masses = apply_direct_gas_injection_step(
                    mass_kg=mass,
                    U_J=U,
                    species_masses=masses,
                    injectors=di,
                    angle_deg=(theta + 0.5 * step) % 720.0,
                    omega_deg_s=omega_deg_s,
                    dt_s=dt,
                )
                Y = masses_to_Y(masses)

            rho = mass / V_old
            st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
            P, T = st.P, st.T
            p_max = max(p_max, P)
            t_max = max(t_max, T)

            if water is not None and getattr(water, "enabled", False):
                h_vap = approx_h2o_vapor_enthalpy_J_per_kg(T)
                mass, U, masses, m_liq, _wi, _we = apply_liquid_evaporation_step(
                    mass_kg=mass,
                    U_J=U,
                    species_masses=masses,
                    m_liquid_kg=m_liq,
                    T_K=T,
                    P_Pa=P,
                    dt_s=dt,
                    water=water,
                    h_vap_J_per_kg=h_vap,
                    angle_deg=(theta + 0.5 * step) % 720.0,
                    omega_deg_s=omega_deg_s,
                )
                Y = masses_to_Y(masses)

            th_mid = _angle_relative_to_firing_tdc(theta + 0.5 * step)
            phase = self._ht_phase(th_mid, wiebe)
            Q_dot_w, h_now, _A = self.wall_heat.wall_heat_rate_W(
                geom=geom,
                speed_rpm=ivc.engine_speed_rpm,
                P_Pa=P,
                T_K=T,
                V_m3=V_old,
                phase=phase,
            )

            xb = float(wiebe.mass_fraction_burned(th_mid))
            dxb_dtheta = float(wiebe.burn_rate_per_deg(th_mid))
            dxb = max(0.0, xb - xb_prev)
            xb_prev = xb

            dm_fuel_target = fuel_mass * dxb
            masses_before = dict(masses)
            masses = apply_burn_masses(
                masses,
                fuel_species=self.fuel_species,
                fuel_burned_kg=dm_fuel_target,
            )
            dm_fuel_actual = max(
                0.0,
                masses_before.get(self.fuel_species, 0.0) - masses.get(self.fuel_species, 0.0),
            )
            fuel_burned += dm_fuel_actual
            dQ_book = wiebe.combustion_efficiency * dm_fuel_actual * self.LHV
            Q_comb += dQ_book
            if dm_fuel_actual > 1e-16:
                Y = masses_to_Y(masses)

            dU = -P * dV_dt * dt + Q_dot_w * dt
            U += dU
            V = V_new
            W_fluid += -P * (V_new - V_old)
            Q_wall += Q_dot_w * dt

            if self.record_trajectory:
                traj["theta_local"].append(theta % 720.0)
                traj["theta_path"].append(theta)
                traj["theta_tdc"].append(th_mid)
                traj["P"].append(P)
                traj["T"].append(T)
                traj["V"].append(V_old)
                traj["mass"].append(mass)
                traj["xb"].append(xb)
                traj["dxb_dtheta"].append(dxb_dtheta)
                traj["dQ_comb_J"].append(dQ_book)
                traj["dQ_dtheta_J_per_deg"].append(
                    (dQ_book / step) if step > 0.0 else 0.0
                )
                traj["h_W_m2K"].append(h_now)
                traj["Q_dot_wall_W"].append(float(Q_dot_w))
                traj["Q_wall_J"].append(Q_wall)
                if self.record_composition:
                    traj["Y"].append(dict(Y))

            theta += step

        fuel_burned = min(fuel_burned, float(fuel_mass) + 1e-15)
        rho = mass / V
        Y = masses_to_Y(masses)
        st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
        traj["soc_deg"] = float(wiebe.soc_deg)
        traj["duration_deg"] = float(wiebe.duration_deg)
        self.last_trajectory = traj

        diag = self._event_diagnostics(wiebe)
        diag.update(
            {
                "Q_comb_J": Q_comb,
                "fuel_mass_kg": fuel_mass,
                "fuel_species": self.fuel_species,
                "P_max_Pa": p_max,
                "T_max_K": t_max,
                "note": (
                    "One-zone stoich composition update releases chem energy via Cantera; "
                    "Q_comb is eta_c*m_fuel*LHV bookkeeping only (not double-added to U)"
                ),
            }
        )

        return EVOState(
            mass_kg=mass,
            species_masses_kg={sp: float(m) for sp, m in masses.items() if m > 0.0},
            pressure_Pa=st.P,
            temperature_K=st.T,
            total_internal_energy_J=U,
            indicated_work_J=-W_fluid,
            wall_heat_transfer_J=Q_wall,
            fuel_consumed_kg=fuel_burned,
            diagnostic_limits=diag,
            liquid_h2o_kg=float(m_liq),
        )


class FlameSpeedWiebeClosedCycleModel(SimpleWiebeClosedCycleModel):
    """Wiebe MFB with once-per-event hydrogen flame-speed + TKE duration scaling."""

    def __init__(
        self,
        backend: ThermoBackend,
        *,
        flame_speed_table: FlameSpeedTable | None = None,
        flame_speed_table_csv: str | Path | None = None,
        gasoline: GasolineReferenceConditions | None = None,
        alpha: float = DEFAULT_ALPHA,
        flame_speed_duration_exponent: float | None = None,
        min_duration_degCA: float = DEFAULT_MIN_COMBUSTION_DURATION_DEG,
        max_duration_degCA: float = DEFAULT_MAX_COMBUSTION_DURATION_DEG,
        out_of_bounds: OutOfBoundsMode = "clamp",
        fallback_to_fixed_duration: bool = True,
        gasoline_reference_laminar_flame_speed_m_per_s: float = (
            DEFAULT_GASOLINE_FLAME_SPEED_M_PER_S
        ),
        gasoline_reference_speed_rpm: float = GASOLINE_REFERENCE_SPEED_RPM,
        gasoline_reference_SOC_deg_aTDC: float = -10.0,
        hydrogen_SOC_deg_aTDC: float | None = None,
        early_burn_fraction: float = 0.25,
        tke_params: TKERatioParams | None = None,
        relaxation_factor: float = 0.5,
        maximum_iterations: int = 20,
        convergence_tolerance_degCA: float = 0.01,
        **kwargs,
    ) -> None:
        from noble_loop.combustion.hydrogen_duration import HydrogenDurationDiagnostics

        super().__init__(backend, **kwargs)
        if flame_speed_table is not None:
            self.flame_speed_table = flame_speed_table
        elif flame_speed_table_csv is not None:
            self.flame_speed_table = load_flame_speed_table(flame_speed_table_csv)
        else:
            raise ValueError(
                "FlameSpeedWiebeClosedCycleModel requires flame_speed_table "
                "or flame_speed_table_csv"
            )
        self.gasoline = gasoline or GasolineReferenceConditions(
            reference_laminar_flame_speed_m_per_s=gasoline_reference_laminar_flame_speed_m_per_s,
            gasoline_reference_combustion_duration_degCA=self.wiebe.duration_deg,
            gasoline_reference_speed_rpm=gasoline_reference_speed_rpm,
        )
        self.alpha = float(
            flame_speed_duration_exponent
            if flame_speed_duration_exponent is not None
            else alpha
        )
        self.min_duration_degCA = float(min_duration_degCA)
        self.max_duration_degCA = float(max_duration_degCA)
        self.out_of_bounds: OutOfBoundsMode = out_of_bounds
        self.fallback_to_fixed_duration = bool(fallback_to_fixed_duration)
        self.gasoline_reference_SOC_deg_aTDC = float(gasoline_reference_SOC_deg_aTDC)
        self.hydrogen_SOC_deg_aTDC = (
            float(hydrogen_SOC_deg_aTDC)
            if hydrogen_SOC_deg_aTDC is not None
            else float(self.wiebe.soc_deg)
        )
        self.early_burn_fraction = float(early_burn_fraction)
        self.tke_params = tke_params or TKERatioParams()
        self.relaxation_factor = float(relaxation_factor)
        self.maximum_iterations = int(maximum_iterations)
        self.convergence_tolerance_degCA = float(convergence_tolerance_degCA)
        self._lookup_count = 0
        self.last_hydrogen_duration: HydrogenDurationDiagnostics | None = None
        self.last_gasoline_fallback = False

    @property
    def lookup_count(self) -> int:
        """Number of flame-speed/duration solves (one per combustion event)."""
        return self._lookup_count

    def _resolve_wiebe_law(
        self,
        ivc: IVCState,
        *,
        masses: dict[str, float],
        Y: dict[str, float],
    ) -> WiebeLaw:
        del masses
        from noble_loop.combustion.hydrogen_duration import hydrogen_duration_from_lookup

        st = self.backend.set_TPX(
            ivc.temperature_K,
            ivc.pressure_Pa,
            Y,
            basis="mass",
        )
        try:
            x_o2_dry, x_h2o_wet, stoich_warn = charge_lookup_axes_from_mole_fractions(
                st.X
            )
            diag = hydrogen_duration_from_lookup(
                x_o2_dry,
                x_h2o_wet,
                hydrogen_SOC_deg_aTDC=self.hydrogen_SOC_deg_aTDC,
                table=self.flame_speed_table,
                out_of_bounds=self.out_of_bounds,
                reference_gasoline_laminar_flame_speed_m_per_s=(
                    self.gasoline.reference_laminar_flame_speed_m_per_s
                ),
                reference_duration_degCA=self.wiebe.duration_deg,
                reference_SOC_deg_aTDC=self.gasoline_reference_SOC_deg_aTDC,
                flame_speed_duration_exponent=self.alpha,
                early_burn_fraction=self.early_burn_fraction,
                tke=self.tke_params,
                relaxation_factor=self.relaxation_factor,
                maximum_iterations=self.maximum_iterations,
                convergence_tolerance_degCA=self.convergence_tolerance_degCA,
                min_duration_degCA=self.min_duration_degCA,
                max_duration_degCA=self.max_duration_degCA,
            )
        except (RuntimeError, ValueError) as exc:
            self._lookup_count += 1
            self.last_hydrogen_duration = None
            self.last_duration_correction = None
            if self.fallback_to_fixed_duration:
                self.last_gasoline_fallback = True
                self._fallback_warning = (
                    "GASOLINE FALLBACK ACTIVATED: hydrogen duration lookup/solve "
                    f"failed ({exc}). Using fixed gasoline reference Wiebe duration "
                    f"{self.wiebe.duration_deg:g}° CA — not a silent substitution."
                )
                return self.wiebe
            raise RuntimeError(
                "Hydrogen duration lookup/solve failed and fallback is disabled"
            ) from exc

        self.last_gasoline_fallback = False
        self._fallback_warning = ""
        if stoich_warn:
            from dataclasses import replace

            msgs = list(diag.warning_messages) + [stoich_warn]
            diag = replace(diag, warning_messages=msgs)

        self._lookup_count += 1
        self.last_hydrogen_duration = diag
        self.last_duration_correction = WiebeDurationCorrectionResult(
            gasoline_reference_laminar_flame_speed_m_per_s=(
                diag.gasoline_reference_laminar_flame_speed_m_per_s
            ),
            hydrogen_mixture_flame_speed_m_per_s=diag.SL_hydrogen_ambient_m_per_s,
            gasoline_reference_combustion_duration_degCA=(
                diag.gasoline_reference_duration_degCA
            ),
            hydrogen_combustion_duration_degCA=diag.final_duration_degCA,
            F_mixture=diag.flame_speed_factor,
            alpha=diag.flame_speed_duration_exponent,
            engine_speed_rpm=ivc.engine_speed_rpm,
            gasoline_reference_speed_rpm=self.gasoline.gasoline_reference_speed_rpm,
            engine_speed_scale=1.0,
            duration_limited=diag.was_duration_limited,
            lookup=None,
            warning_message="; ".join(diag.warning_messages),
        )

        return WiebeLaw(
            soc_deg=self.hydrogen_SOC_deg_aTDC,
            duration_deg=float(diag.final_duration_degCA),
            a=self.wiebe.a,
            m=self.wiebe.m,
            combustion_efficiency=self.wiebe.combustion_efficiency,
        )

    def _event_diagnostics(self, wiebe: WiebeLaw) -> dict:
        diag = super()._event_diagnostics(wiebe)
        h = self.last_hydrogen_duration
        if h is not None:
            diag.update(
                {
                    "model": "hydrogen_scaled_wiebe_mfb",
                    "hydrogen_lookup_flame_speed": h.hydrogen_lookup_flame_speed_m_per_s,
                    "SL_hydrogen_ambient_m_per_s": h.hydrogen_lookup_flame_speed_m_per_s,
                    "flame_speed_factor": h.flame_speed_factor,
                    "duration_without_turbulence": h.duration_without_turbulence_degCA,
                    "duration_without_turbulence_degCA": (
                        h.duration_without_turbulence_degCA
                    ),
                    "SOC": h.SOC_deg_aTDC,
                    "effective_angle": h.effective_angle_deg_aTDC,
                    "reference_effective_angle_deg_aTDC": (
                        h.reference_effective_angle_deg_aTDC
                    ),
                    "hydrogen_effective_angle_deg_aTDC": h.effective_angle_deg_aTDC,
                    "reference_effective_tke": h.reference_effective_tke,
                    "new_effective_tke": h.new_effective_tke,
                    "reference_k_ratio": h.reference_effective_tke,
                    "hydrogen_k_ratio": h.new_effective_tke,
                    "turbulence_duration_factor": h.turbulence_duration_factor,
                    "unrestricted_final_duration": h.unrestricted_final_duration_degCA,
                    "limited_final_duration": h.limited_final_duration_degCA,
                    "final_duration_degCA": h.limited_final_duration_degCA,
                    "iteration_count": h.iteration_count,
                    "convergence_status": h.convergence_status,
                    "duration_iteration_converged": h.convergence_status,
                    "flame_speed_clamped": h.flame_speed_clamped,
                    "was_flame_speed_clamped": h.flame_speed_clamped,
                    "TKE_limited": h.TKE_limited,
                    "was_tke_limited": h.TKE_limited,
                    "duration_limited": h.duration_limited,
                    "was_duration_limited": h.duration_limited,
                    "gasoline_fallback_used": False,
                    "warning_messages": list(h.warning_messages),
                }
            )
        elif getattr(self, "last_gasoline_fallback", False):
            warn = getattr(self, "_fallback_warning", "") or (
                "GASOLINE FALLBACK ACTIVATED: using fixed gasoline Wiebe duration."
            )
            diag.update(
                {
                    "model": "hydrogen_scaled_wiebe_mfb_gasoline_fallback",
                    "gasoline_fallback_used": True,
                    "limited_final_duration": wiebe.duration_deg,
                    "final_duration_degCA": wiebe.duration_deg,
                    "warning_messages": [warn],
                }
            )
        return diag
