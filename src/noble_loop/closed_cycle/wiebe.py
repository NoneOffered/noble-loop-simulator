"""Wiebe mass-fraction-burned closed-cycle model (IVC → EVO).

Uses :class:`noble_loop.combustion.wiebe.WiebeLaw` for prescribed burned-mass
fraction and heat release. Chemistry is not integrated — heat is deposited
as an energy source with Cantera properties for the cylinder state.

Two duration treatments are available:

- :class:`SimpleWiebeClosedCycleModel` — fixed ``duration_deg``
- :class:`FlameSpeedWiebeClosedCycleModel` — once-per-event duration from the
  offline H2/O2/Ar/H2O laminar flame-speed table, scaled against a gasoline–air
  reference flame speed

This is an engineering MFB model, not experimental combustion validation.
"""

from __future__ import annotations

from pathlib import Path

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
from noble_loop.geometry import CylinderGeometry
from noble_loop.thermo import ThermoBackend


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
        self.record_trajectory = record_trajectory
        self.record_composition = record_composition
        self.last_trajectory: dict[str, list[float]] = {}
        self.last_duration_correction: WiebeDurationCorrectionResult | None = None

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

    def _event_diagnostics(self, wiebe: WiebeLaw) -> dict:
        diag: dict = {
            "model": "wiebe_mfb",
            "wiebe_a": wiebe.a,
            "wiebe_m": wiebe.m,
            "soc_deg": wiebe.soc_deg,
            "duration_deg": wiebe.duration_deg,
            "combustion_efficiency": wiebe.combustion_efficiency,
            "xb_final": float(wiebe.xb_at_eoc()),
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

        # Once per combustion event: resolve duration (fixed or flame-speed).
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
            "Y": [],
        }

        while theta < end - 1e-12:
            step = min(dtheta, end - theta)
            V_old = float(geom.volume(theta % 720.0)) if abs(theta - start) > 1e-12 else V
            V_new = float(geom.volume((theta + step) % 720.0))
            dt = step / omega_deg_s
            dV_dt = (V_new - V_old) / dt

            rho = mass / V_old
            st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
            P, T = st.P, st.T
            p_max = max(p_max, P)
            t_max = max(t_max, T)

            wall_area = np.pi * geom.bore_m * geom.stroke_m + 2.0 * geom.piston_area_m2
            Q_dot_w = self.h_ht * wall_area * (self.Tw - T)

            th_mid = _angle_relative_to_firing_tdc(theta + 0.5 * step)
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
                if self.record_composition:
                    traj["Y"].append(dict(Y))

            theta += step

        fuel_burned = min(fuel_burned, float(fuel_mass) + 1e-15)
        rho = mass / V
        Y = masses_to_Y(masses)
        st = self.backend.set_density_u_X(rho, U / mass, Y, basis="mass")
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
                    "Stoich composition update releases chem energy via Cantera; "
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
        )


class FlameSpeedWiebeClosedCycleModel(SimpleWiebeClosedCycleModel):
    """Wiebe MFB with once-per-event hydrogen flame-speed + TKE duration scaling.

    At IVC the trapped-charge mole fractions are mapped to table axes
    ``(X_O2_dry, X_H2O_wet)``. Ambient H2 flame speed is looked up (not solved
    online). Duration is then::

        Δθ = Δθ_gas · (S_L,gas / S_L,H2)^α · √(k_ref / k_H2)

    with fixed-point iteration because ``k_H2`` depends on the early-burn
    effective angle. Wiebe ``a`` and ``m`` are not rescaled.

    The ambient table flame speed is a composition scaling property, not the
    in-cylinder flame speed.
    """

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
                # Prominent diagnostic on the fixed Wiebe event that follows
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
            # Preserve immutability of diagnostics dataclass via replace-like copy
            from dataclasses import replace

            msgs = list(diag.warning_messages) + [stoich_warn]
            diag = replace(diag, warning_messages=msgs)

        self._lookup_count += 1
        self.last_hydrogen_duration = diag
        # Populate legacy correction field for older diagnostics readers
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
