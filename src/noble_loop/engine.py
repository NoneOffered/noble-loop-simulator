"""Four-cylinder gas-exchange engine assembly and time marcher."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from noble_loop.closed_cycle.base import (
    ClosedCycleModel,
    EngineGeometryView,
    EVOState,
    IVCState,
)
from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
from noble_loop.closed_cycle.wiebe import (
    FlameSpeedWiebeClosedCycleModel,
    SimpleWiebeClosedCycleModel,
)
from noble_loop.condenser import CondenserModel
from noble_loop.config import SimulatorConfig, load_config
from noble_loop.convergence import ConvergenceMonitor
from noble_loop.crankshaft import Crankshaft
from noble_loop.cylinder import Cylinder, make_cylinder
from noble_loop.flow import bidirectional_valve_mdot
from noble_loop.geometry import CylinderGeometry
from noble_loop.injection import (
    InjectorRuntime,
    STOICH_O2_PER_H2_MASS,
    WaterInjectorRuntime,
    apply_timed_injection_to_config_list,
    average_recycle_flow_samples,
    build_tracked_species,
    ensure_timed_cylinder_injection,
    injectant_enthalpy,
    is_cylinder_connected_target,
    mdot_h2_from_o2,
    mdots_from_condensate_rate,
    mdots_topup_o2_target,
    reactant_mdot_from_fuel_burn_rate,
    resolve_mechanism_path,
)
from noble_loop.manifold import ControlVolume
from noble_loop.ode_system import GasExchangeODE, OdeNumerics, sample_boundary_ports
from noble_loop.runner import LumpedRunner
from noble_loop.thermo import ThermoBackend
from noble_loop.valve import (
    CylinderValves,
    Valve,
    apply_independent_ivc_evo,
    shift_events_fixed_duration,
)
from noble_loop.valve_timing_map import (
    run_parallel_timing_map,
    snapshot_hot_start_thermo,
)
from noble_loop.valve_timing_opt import ValveTimingOptimizer

# Alias kept for call sites / tests that import from engine.
_O2_PER_H2_MASS = STOICH_O2_PER_H2_MASS
# Product mass closes exactly: m_H2O = m_H2 + m_O2
_H2O_PER_H2_MASS = 1.0 + _O2_PER_H2_MASS


def _charge_metrics_at_angle(
    cylinders: list[Cylinder],
    angle_deg: float,
    species_names: list[str],
    *,
    key_prefix: str,
) -> dict[str, float]:
    """Bank-pooled cylinder charge metrics at a local crank angle."""
    p_bars: list[float] = []
    sp_kg = {sp: 0.0 for sp in species_names}
    o2_kg = h2_kg = ar_kg = total_kg = 0.0
    target = float(angle_deg) % 720.0
    for cyl in cylinders:
        loc = cyl.history.get("theta_local")
        pres = cyl.history.get("P")
        masses = cyl.history.get("mass")
        if not loc or not pres or not masses:
            continue
        idx = int(np.argmin(np.abs(np.asarray(loc, dtype=float) - target)))
        if idx >= len(pres):
            continue
        p_bars.append(float(pres[idx]) / 1e5)
        m_cyl = float(masses[idx])
        for sp in species_names:
            ys = cyl.species_history.get(sp, [])
            if idx >= len(ys):
                continue
            m_sp = float(ys[idx]) * m_cyl
            total_kg += m_sp
            sp_kg[sp] = sp_kg.get(sp, 0.0) + m_sp
            if sp == "O2":
                o2_kg += m_sp
            elif sp == "H2":
                h2_kg += m_sp
            elif sp == "AR":
                ar_kg += m_sp
    oxidizer = o2_kg + ar_kg
    phi = (
        h2_kg * STOICH_O2_PER_H2_MASS / o2_kg
        if o2_kg > 1e-15
        else float("nan")
    )
    out: dict[str, float] = {
        f"P_{key_prefix}_mean_bar": float(np.mean(p_bars)) if p_bars else float("nan"),
        f"ar_mass_pct_{key_prefix}": 100.0 * ar_kg / total_kg if total_kg > 1e-15 else float("nan"),
        f"o2_mass_pct_{key_prefix}": 100.0 * o2_kg / total_kg if total_kg > 1e-15 else float("nan"),
        f"o2_mass_pct_{key_prefix}_ox": 100.0 * o2_kg / oxidizer if oxidizer > 1e-15 else float("nan"),
        f"phi_{key_prefix}": float(phi),
        f"stoich_o2_h2_mass_ratio_{key_prefix}": o2_kg / h2_kg if h2_kg > 1e-15 else float("nan"),
        f"trapped_mass_kg_{key_prefix}": total_kg,
    }
    if total_kg > 1e-15:
        for sp, m_sp in sp_kg.items():
            out[f"{sp}_mass_pct_{key_prefix}"] = 100.0 * m_sp / total_kg
    else:
        for sp in species_names:
            out[f"{sp}_mass_pct_{key_prefix}"] = float("nan")
    return out


def _ivc_cycle_metrics(
    cylinders: list[Cylinder],
    ivc_deg: float,
    species_names: list[str],
) -> dict[str, float]:
    """Bank-pooled IVC pressure and trapped-charge composition after one cycle."""
    m = _charge_metrics_at_angle(cylinders, ivc_deg, species_names, key_prefix="ivc")
    out: dict[str, float] = {
        "P_ivc_mean_bar": m["P_ivc_mean_bar"],
        "o2_mass_pct_ivc": m["o2_mass_pct_ivc_ox"],
        "o2_total_mass_pct_ivc": m["o2_mass_pct_ivc"],
        "stoich_o2_h2_mass_ratio": m["stoich_o2_h2_mass_ratio_ivc"],
        "ar_mass_pct_ivc": m["ar_mass_pct_ivc"],
        "phi_ivc": m["phi_ivc"],
        "trapped_mass_kg_ivc": m["trapped_mass_kg_ivc"],
    }
    for sp in species_names:
        out[f"{sp}_mass_pct_ivc"] = m[f"{sp}_mass_pct_ivc"]
    return out


def _breathing_metrics_at_ivc(
    cylinders: list[Cylinder],
    ivc_deg: float,
    *,
    rho_ref_kg_m3: float,
    displacement_m3: float,
) -> dict[str, float]:
    """Volumetric efficiency proxy from trapped mass at IVC vs reference charge."""
    target = float(ivc_deg) % 720.0
    ve_vals: list[float] = []
    trapped: list[float] = []
    denom = max(float(rho_ref_kg_m3) * float(displacement_m3), 1e-15)
    for cyl in cylinders:
        loc = cyl.history.get("theta_local")
        masses = cyl.history.get("mass")
        if not loc or not masses:
            continue
        idx = int(np.argmin(np.abs(np.asarray(loc, dtype=float) - target)))
        if idx >= len(masses):
            continue
        m_cyl = float(masses[idx])
        trapped.append(m_cyl)
        ve_vals.append(m_cyl / denom)
    if not ve_vals:
        return {
            "ve_mean": float("nan"),
            "ve_min": float("nan"),
            "ve_max": float("nan"),
            "trapped_mass_kg_mean": float("nan"),
        }
    return {
        "ve_mean": float(np.mean(ve_vals)),
        "ve_min": float(np.min(ve_vals)),
        "ve_max": float(np.max(ve_vals)),
        "trapped_mass_kg_mean": float(np.mean(trapped)),
    }


@dataclass
class CycleResiduals:
    mass_residual_kg: float
    energy_residual_J: float
    mass_throughput_kg: float
    energy_scale_J: float

    @property
    def mass_rel(self) -> float:
        return abs(self.mass_residual_kg) / max(self.mass_throughput_kg, 1e-12)

    @property
    def energy_rel(self) -> float:
        return abs(self.energy_residual_J) / max(abs(self.energy_scale_J), 1e-12)


@dataclass
class SimulationResult:
    cfg: SimulatorConfig
    cycles_run: int
    converged: bool
    max_rel_state_diff: float
    residuals: list[CycleResiduals]
    cylinders: list[Cylinder]
    intake_manifold_history: dict[str, Any]
    exhaust_manifold_history: dict[str, Any]
    condenser_history: dict[str, Any] | None = None
    injection_history: dict[str, Any] | None = None
    boundary_history: dict[str, Any] | None = None
    convergence_history: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _in_closed_period(local: float, ivc: float, evo: float) -> bool:
    local = local % 720.0
    if ivc <= evo:
        return ivc <= local < evo
    return local >= ivc or local < evo


def _crossed(prev: float, curr: float, event: float, period: float = 720.0) -> bool:
    """True if event was crossed advancing from prev→curr (short forward step)."""
    prev = prev % period
    curr = curr % period
    event = event % period
    if curr >= prev:
        return prev <= event < curr
    # wrap
    return prev <= event or event < curr


class Engine:
    """Naturally aspirated I4 gas-exchange model with closed-cycle handover."""

    def __init__(
        self,
        cfg: SimulatorConfig,
        closed_cycle: ClosedCycleModel | None = None,
        *,
        mode: str = "motored",
    ) -> None:
        self.cfg = cfg
        mech = cfg.thermo.mechanism_path or cfg.thermo.mechanism
        # Resolve relative to CWD, config/, and repo mechanisms/
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        raw_mech = cfg.thermo.mechanism_path or cfg.thermo.mechanism
        mech = resolve_mechanism_path(raw_mech, config_dir=str(repo_root / "config"))
        if not Path(mech).is_file():
            mech = resolve_mechanism_path(raw_mech, config_dir=str(repo_root))
        if not Path(mech).is_file() and not Path(raw_mech).is_file():
            # Still allow bare Cantera names (e.g. gri30.yaml)
            mech = raw_mech
        self.backend = ThermoBackend(mech)
        self.geometry = CylinderGeometry.from_config(cfg.geometry)
        self.crank = Crankshaft.from_config(cfg.engine)
        self.crank.validate_firing_order()
        period = cfg.engine.cycle_degrees

        # Normalize compositions to mechanism species names
        self.intake_X = self._normalize_comp(cfg.thermo.intake_composition)
        exh_raw = cfg.thermo.exhaust_composition or cfg.thermo.intake_composition
        self.exhaust_X = self._normalize_comp(exh_raw)

        comps_for_track = [self.intake_X, self.exhaust_X]
        self.injector_runtime: list[InjectorRuntime] = []
        cyl_ids = list(cfg.engine.firing_order)
        n_cyl = max(len(cyl_ids), 1)
        # Cylinder / port injection must be timed (local CA pulse).
        timed_injections = apply_timed_injection_to_config_list(
            list(cfg.injections),
            speed_rpm=float(cfg.engine.speed_rpm),
        )
        for inj in timed_injections:
            comp = self._normalize_comp(inj.composition)
            comps_for_track.append(comp)
            Y, h = injectant_enthalpy(
                self.backend,
                comp,
                temperature_K=inj.temperature_K,
                pressure_Pa=cfg.thermo.intake_pressure_Pa,
                basis=inj.basis,
            )
            if inj.target == "in_cylinder":
                share_m = float(inj.mdot_kg_s) / n_cyl
                share_p = float(inj.pulse_mass_kg) / n_cyl
                for cid in cyl_ids:
                    self.injector_runtime.append(
                        InjectorRuntime(
                            id=f"{inj.id}_cyl{cid}",
                            target=f"cylinder_{cid}",
                            enabled=inj.enabled,
                            Y=Y,
                            h_J_per_kg=h,
                            temperature_K=float(inj.temperature_K),
                            mdot_kg_s=share_m,
                            pulse_mass_kg=share_p,
                            pulse_start_deg=inj.pulse_start_deg,
                            pulse_duration_deg=inj.pulse_duration_deg,
                            angle_basis=inj.angle_basis,
                        )
                    )
            else:
                # intake_runner keeps one injector; ODE splits ṁ/pulse across cylinders.
                self.injector_runtime.append(
                    InjectorRuntime(
                        id=inj.id,
                        target=inj.target,
                        enabled=inj.enabled,
                        Y=Y,
                        h_J_per_kg=h,
                        temperature_K=float(inj.temperature_K),
                        mdot_kg_s=inj.mdot_kg_s,
                        pulse_mass_kg=inj.pulse_mass_kg,
                        pulse_start_deg=inj.pulse_start_deg,
                        pulse_duration_deg=inj.pulse_duration_deg,
                        angle_basis=inj.angle_basis,
                    )
                )
        if cfg.stoich_injection:
            self._enforce_stoich_h2_o2()
        self._ensure_runtime_timed_injection()

        wcfg = getattr(cfg, "water_injection", None)
        if wcfg is not None and bool(getattr(wcfg, "enabled", False)):
            self.water_injector_runtime: WaterInjectorRuntime | None = WaterInjectorRuntime(
                enabled=True,
                temperature_K=float(wcfg.temperature_K),
                mdot_kg_s=float(wcfg.mdot_kg_s),
                pulse_mass_kg=float(wcfg.pulse_mass_kg),
                pulse_start_deg=float(wcfg.pulse_start_deg),
                pulse_duration_deg=float(wcfg.pulse_duration_deg),
                angle_basis=str(wcfg.angle_basis),
                evaporation_time_constant_s=float(wcfg.evaporation_time_constant_s),
                max_evaporation_rate_1_per_s=float(wcfg.max_evaporation_rate_1_per_s),
            )
        else:
            self.water_injector_runtime = None

        self._mass_balance_mdot_kg_s = self._bootstrap_mass_balance_mdot_kg_s(cfg)
        self._injection_o2_target_frac: float | None = None
        self._recycle_flow_window: deque[tuple[float, float, float]] = deque(
            maxlen=max(int(getattr(cfg, "injection_avg_cycles", 5) or 0), 1)
        )
        self._cycle_recycle_kg = 0.0
        self._cycle_recycle_o2_kg = 0.0
        self._cycle_recycle_h2_kg = 0.0

        if cfg.thermo.tracked_species:
            tracked = tuple(cfg.thermo.tracked_species)
            missing = [s for s in tracked if s not in self.backend.species_names]
            if missing:
                raise ValueError(f"tracked_species not in mechanism: {missing}")
            self.tracked_species = tracked
        else:
            self.tracked_species = build_tracked_species(self.backend, *comps_for_track)

        pipes = cfg.pipes
        ht = cfg.heat_transfer
        im_vol = pipes.intake_manifold_volume_m3
        em_vol = pipes.exhaust_manifold_volume_m3
        runner_L = pipes.runner_length_m
        runner_D = pipes.runner_diameter_m
        exh_comp = self.exhaust_X

        # Closed loop: no ambient reservoirs — thermo fields are ICs only.
        self.intake_ambient = None
        self.exhaust_ambient = None

        self.intake_manifold = ControlVolume.from_TPY(
            "intake_manifold",
            volume_m3=im_vol,
            T=cfg.thermo.intake_temperature_K,
            P=cfg.thermo.intake_pressure_Pa,
            Y_or_X=self.intake_X,
            backend=self.backend,
            basis="mole",
            wall_area_m2=0.2,
            wall_temperature_K=ht.intake_manifold_Tw_K,
            heat_transfer_coeff_W_m2K=ht.intake_manifold_h_W_m2K,
        )
        self.exhaust_manifold = ControlVolume.from_TPY(
            "exhaust_manifold",
            volume_m3=em_vol,
            T=cfg.thermo.exhaust_temperature_K,
            P=cfg.thermo.exhaust_pressure_Pa,
            Y_or_X=exh_comp,
            backend=self.backend,
            basis="mole",
            wall_area_m2=0.25,
            wall_temperature_K=ht.exhaust_manifold_Tw_K,
            heat_transfer_coeff_W_m2K=ht.exhaust_manifold_h_W_m2K,
        )

        cd = cfg.condenser
        if not cd.enabled:
            raise ValueError("Closed-loop noble engine requires condenser.enabled=true")
        d_rec = pipes.recycle_diameter_m
        if pipes.exhaust_boundary_diameter_m:
            d_em_fallback = pipes.exhaust_boundary_diameter_m
        else:
            d_em_fallback = d_rec
        d_em_cd = cd.em_to_condenser_diameter_m or d_em_fallback
        self.A_recycle = 0.25 * np.pi * d_rec**2 * 0.7
        self.A_em_to_condenser = 0.25 * np.pi * d_em_cd**2 * 0.7
        # Legacy aliases kept for any leftover references
        self.A_intake_boundary = self.A_recycle
        self.A_exhaust_boundary = self.A_em_to_condenser

        self.condenser = ControlVolume.from_TPY(
            "condenser",
            volume_m3=cd.volume_m3,
            T=cd.Tw_K,
            P=cfg.thermo.exhaust_pressure_Pa,
            Y_or_X=exh_comp,
            backend=self.backend,
            basis="mole",
            wall_area_m2=cd.wall_area_m2,
            wall_temperature_K=cd.Tw_K,
            heat_transfer_coeff_W_m2K=cd.h_W_m2K,
        )
        water = cd.water_species
        try:
            st_h2o = self.backend.set_TPX(
                float(cd.Tw_K),
                float(cfg.thermo.intake_pressure_Pa),
                {water: 1.0},
                basis="mole",
            )
            h_h2o_vap = float(st_h2o.h)
        except Exception:
            from noble_loop.condenser import approx_h2o_vapor_enthalpy_J_per_kg

            h_h2o_vap = approx_h2o_vapor_enthalpy_J_per_kg(float(cd.Tw_K))
        self.condenser_model = CondenserModel(
            water_species=water,
            time_constant_s=cd.time_constant_s,
            efficiency=cd.efficiency,
            wall_temperature_K=cd.Tw_K,
            h_vapor_at_wall_J_per_kg=h_h2o_vap,
        )

        self.cylinders: list[Cylinder] = []
        self.intake_runners: dict[int, LumpedRunner] = {}
        self.exhaust_runners: dict[int, LumpedRunner] = {}
        for cid, phase in self.crank.firing_phases_deg.items():
            valves = CylinderValves(
                intake=Valve.from_config("intake", cfg.valves.intake, period_deg=period),
                exhaust=Valve.from_config("exhaust", cfg.valves.exhaust, period_deg=period),
            )
            cyl = make_cylinder(
                cid,
                phase,
                self.geometry,
                valves,
                self.backend,
                T=cfg.thermo.intake_temperature_K,
                P=cfg.thermo.intake_pressure_Pa,
                composition=self.intake_X,
                wall_temperature_K=ht.cylinder_Tw_K,
                heat_transfer_coeff_W_m2K=ht.cylinder_h_W_m2K,
                ht_model=ht.cylinder_model,
                ht_speed_rpm=float(cfg.engine.speed_rpm),
                ht_woschni_C1_ge=ht.woschni_C1_gas_exchange,
                ht_woschni_gamma=ht.woschni_polytropic_gamma,
            )
            # Start at correct volume for global 0
            local0 = float(self.crank.local_angle(cid, 0.0))
            cyl.set_volume(local0)
            self.cylinders.append(cyl)
            self.intake_runners[cid] = LumpedRunner(
                f"intake_runner_{cid}",
                length_m=runner_L,
                diameter_m=runner_D,
                roughness_m=pipes.roughness_m,
                minor_loss_K=pipes.minor_loss_K,
                wall_temperature_K=ht.intake_runner_Tw_K,
                heat_transfer_coeff_W_m2K=ht.intake_runner_h_W_m2K,
            )
            self.exhaust_runners[cid] = LumpedRunner(
                f"exhaust_runner_{cid}",
                length_m=runner_L * 0.8,
                diameter_m=runner_D * 0.9,
                roughness_m=pipes.roughness_m,
                minor_loss_K=pipes.minor_loss_K,
                wall_temperature_K=ht.exhaust_runner_Tw_K,
                heat_transfer_coeff_W_m2K=ht.exhaust_runner_h_W_m2K,
            )

        self.cylinders.sort(key=lambda c: c.cylinder_id)

        if closed_cycle is not None:
            self.closed_cycle = closed_cycle
        elif mode == "fired":
            from noble_loop.heat_transfer import CylinderWallHeatTransfer, WoschniCoefficients

            cp = cfg.combustion_placeholder
            ht = cfg.heat_transfer
            wall_heat = CylinderWallHeatTransfer(
                model=ht.cylinder_model,
                wall_temperature_K=ht.cylinder_Tw_K,
                constant_h_W_m2K=ht.cylinder_h_W_m2K,
                coeffs=WoschniCoefficients(
                    C1_gas_exchange=ht.woschni_C1_gas_exchange,
                    C1_compression=ht.woschni_C1_compression,
                    C1_combustion=ht.woschni_C1_combustion,
                    C2_combustion=ht.woschni_C2_combustion,
                ),
                polytropic_gamma=ht.woschni_polytropic_gamma,
            )
            common = dict(
                wiebe_a=cp.wiebe_a,
                wiebe_m=cp.wiebe_m,
                start_of_combustion_deg=cp.start_of_combustion_deg,
                duration_deg=cp.duration_deg,
                combustion_efficiency=cp.combustion_efficiency,
                fuel_species=cp.fuel_species,
                equivalence_ratio=cp.equivalence_ratio,
                LHV_J_per_kg=cp.LHV_J_per_kg,
                stoichiometric_AFR=cp.stoichiometric_AFR,
                ca_step_deg=float(cfg.numerics.ca_step_deg),
                heat_transfer_coeff_W_m2K=ht.cylinder_h_W_m2K,
                wall_temperature_K=ht.cylinder_Tw_K,
                wall_heat=wall_heat,
                combustion_zones=cp.combustion_zones,
            )
            if cp.combustion_duration_model == "hydrogen_scaled_wiebe":
                from noble_loop.combustion.flame_speed_lookup import (
                    GasolineReferenceConditions,
                )
                from noble_loop.combustion.tke_ratio import TKERatioParams

                table_path = Path(cp.flame_speed_table_csv)
                if not table_path.is_absolute():
                    candidates = [Path.cwd() / table_path, table_path]
                    candidates.append(Path(__file__).resolve().parents[2] / table_path)
                    resolved = next((p for p in candidates if p.is_file()), None)
                    if resolved is None:
                        raise FileNotFoundError(
                            "hydrogen_scaled_wiebe table not found. Tried: "
                            + ", ".join(str(p) for p in candidates)
                        )
                    table_path = resolved
                gasoline = GasolineReferenceConditions(
                    reference_fuel=cp.gasoline_reference_fuel,
                    reference_equivalence_ratio=cp.gasoline_reference_equivalence_ratio,
                    reference_temperature_K=cp.gasoline_reference_temperature_K,
                    reference_pressure_Pa=cp.gasoline_reference_pressure_Pa,
                    reference_laminar_flame_speed_m_per_s=(
                        cp.gasoline_reference_laminar_flame_speed_m_per_s
                    ),
                    gasoline_reference_combustion_duration_degCA=cp.duration_deg,
                    gasoline_reference_speed_rpm=cp.gasoline_reference_speed_rpm,
                )
                soc = cp.resolved_soc_deg_aTDC()
                common["start_of_combustion_deg"] = soc
                self.closed_cycle = FlameSpeedWiebeClosedCycleModel(
                    self.backend,
                    flame_speed_table_csv=table_path,
                    gasoline=gasoline,
                    flame_speed_duration_exponent=cp.flame_speed_duration_exponent,
                    min_duration_degCA=cp.min_combustion_duration_deg,
                    max_duration_degCA=cp.max_combustion_duration_deg,
                    out_of_bounds=cp.flame_speed_out_of_bounds,
                    fallback_to_fixed_duration=cp.flame_speed_fallback_to_fixed_duration,
                    gasoline_reference_SOC_deg_aTDC=-10.0,
                    hydrogen_SOC_deg_aTDC=soc,
                    early_burn_fraction=cp.early_burn_fraction,
                    tke_params=TKERatioParams(
                        theta_tke_peak_deg_aTDC=cp.theta_tke_peak_deg_aTDC,
                        pre_tdc_growth_scale_deg=cp.pre_tdc_growth_scale_deg,
                        post_tdc_decay_scale_deg=cp.post_tdc_decay_scale_deg,
                        minimum_tke_ratio=cp.minimum_tke_ratio,
                    ),
                    relaxation_factor=cp.turbulence_relaxation_factor,
                    maximum_iterations=cp.turbulence_max_iterations,
                    convergence_tolerance_degCA=cp.turbulence_convergence_tol_degCA,
                    **common,
                )
            else:
                self.closed_cycle = SimpleWiebeClosedCycleModel(
                    self.backend,
                    **common,
                )
        else:
            self.closed_cycle = MotoredClosedCycleModel(
                self.backend,
                ca_step_deg=float(cfg.numerics.ca_step_deg),
                adiabatic=True,
            )

        # Optional liquid water + direct gas injectors during IVC→EVO.
        setattr(self.closed_cycle, "water_injector", self.water_injector_runtime)
        di_map: dict[int, list[InjectorRuntime]] = {cid: [] for cid in cfg.engine.firing_order}
        for inj in self.injector_runtime:
            if not inj.enabled or not str(inj.target).startswith("cylinder_"):
                continue
            try:
                cid = int(str(inj.target).split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if cid in di_map:
                di_map[cid].append(inj)
        setattr(self.closed_cycle, "direct_injectors", di_map)

        self.mode = mode
        self._im_hist = self._empty_manifold_hist()
        self._em_hist = self._empty_manifold_hist()
        self._cd_hist = self._empty_manifold_hist()
        self._cd_hist["mdot_condensate"] = []
        self._inj_hist = self._empty_injection_hist()
        self._boundary_hist = self._empty_boundary_hist()
        self._cycle_mass_in = 0.0
        self._cycle_mass_out = 0.0
        self._cycle_condensate_kg = 0.0
        self._cycle_h2_in_kg = 0.0
        self._cycle_o2_in_kg = 0.0
        self._cycle_recycle_kg = 0.0
        self._cycle_recycle_o2_kg = 0.0
        self._cycle_recycle_h2_kg = 0.0
        self._cycle_H_inject_J = 0.0
        self._cycle_H_condensate_J = 0.0
        self._cycle_combustion_events: list[dict[str, Any]] = []
        self._cycle_energy_res_parts: dict[str, float] = {}
        # Last closed-cycle wall-heat time series per cylinder (for plots)
        self._cylinder_heat_histories: dict[int, dict[str, Any]] = {}
        self._autoignition_events: list[dict[str, Any]] = []
        # Last closed-cycle autoignition time series per cylinder (for plots)
        self._autoignition_histories: dict[int, dict[str, Any]] = {}

        # Livengood–Wu only applies during Wiebe closed-cycle combustion (not motored).
        from noble_loop.combustion.autoignition_runtime import AutoignitionRuntime

        self.autoignition_runtime = None
        if isinstance(self.closed_cycle, SimpleWiebeClosedCycleModel):
            self.autoignition_runtime = AutoignitionRuntime.from_config(
                cfg.autoignition,
                repo_root=Path(__file__).resolve().parents[2],
            )
            if self.autoignition_runtime is not None:
                self.closed_cycle.autoignition_runtime = self.autoignition_runtime

    def _ensure_runtime_timed_injection(self) -> None:
        """Force cylinder-connected runtime injectors onto local-CA pulses."""
        rpm = float(self.cfg.engine.speed_rpm)
        for i, inj in enumerate(self.injector_runtime):
            if not inj.enabled or not is_cylinder_connected_target(inj.target):
                continue
            upd = ensure_timed_cylinder_injection(
                target=inj.target,
                mdot_kg_s=float(inj.mdot_kg_s),
                pulse_mass_kg=float(inj.pulse_mass_kg),
                pulse_start_deg=float(inj.pulse_start_deg),
                pulse_duration_deg=float(inj.pulse_duration_deg),
                angle_basis=str(inj.angle_basis),
                speed_rpm=rpm,
            )
            if not upd:
                continue
            self.injector_runtime[i] = replace(
                inj,
                mdot_kg_s=float(upd["mdot_kg_s"]),
                pulse_mass_kg=float(upd["pulse_mass_kg"]),
                pulse_start_deg=float(upd["pulse_start_deg"]),
                pulse_duration_deg=float(upd["pulse_duration_deg"]),
                angle_basis=str(upd["angle_basis"]),
            )

    def _empty_injection_hist(self) -> dict[str, Any]:
        hist: dict[str, Any] = {"theta": []}
        for inj in self.injector_runtime:
            if inj.enabled:
                hist[inj.id] = []
        return hist

    def _empty_manifold_hist(self) -> dict[str, Any]:
        return {
            "theta": [],
            "P": [],
            "T": [],
            "mass": [],
            "Y": {sp: [] for sp in self.tracked_species},
        }

    def _empty_boundary_hist(self) -> dict[str, Any]:
        port_ids = ["im_in", "im_out", "em_out", "cd_out"]
        for cyl in self.cylinders:
            cid = cyl.cylinder_id
            port_ids.extend(
                [
                    f"int_run_out_cyl{cid}",
                    f"cyl_out_cyl{cid}",
                    f"exh_run_out_cyl{cid}",
                ]
            )
        hist: dict[str, Any] = {"theta": [], "ports": port_ids}
        for pid in port_ids:
            hist[pid] = {
                "P": [],
                "T": [],
                "mdot": [],
                "Y": {sp: [] for sp in self.tracked_species},
            }
        return hist

    def _append_boundary_hist(self, theta: float, ports: dict[str, dict[str, Any]]) -> None:
        self._boundary_hist["theta"].append(theta)
        for pid in self._boundary_hist["ports"]:
            port = ports.get(pid, {})
            Y = port.get("Y") or {}
            self._boundary_hist[pid]["P"].append(float(port.get("P", float("nan"))))
            self._boundary_hist[pid]["T"].append(float(port.get("T", float("nan"))))
            self._boundary_hist[pid]["mdot"].append(float(port.get("mdot", 0.0)))
            for sp in self.tracked_species:
                self._boundary_hist[pid]["Y"][sp].append(float(Y.get(sp, 0.0)))

    def _enforce_stoich_h2_o2(self) -> None:
        """Force H₂ injector ṁ = Σ O₂ ṁ / stoich ratio. O₂ is the load input."""
        h2_list = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled and float(inj.Y.get("H2", 0.0)) > 0.9
        ]
        o2_list = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled and float(inj.Y.get("O2", 0.0)) > 0.9
        ]
        if not o2_list:
            return
        m_o2 = sum(self.injector_runtime[i].mdot_kg_s for i in o2_list)
        p_o2 = sum(self.injector_runtime[i].pulse_mass_kg for i in o2_list)
        m_h2 = mdot_h2_from_o2(m_o2)
        p_h2 = mdot_h2_from_o2(p_o2)
        if not h2_list:
            ref = self.injector_runtime[o2_list[0]]
            Y, h = injectant_enthalpy(
                self.backend,
                {"H2": 1.0},
                temperature_K=float(ref.temperature_K),
                pressure_Pa=self.cfg.thermo.intake_pressure_Pa,
                basis="mole",
            )
            self.injector_runtime.append(
                InjectorRuntime(
                    id="h2_stoich_auto",
                    target=ref.target if not ref.target.startswith("cylinder_") else "intake_manifold",
                    enabled=True,
                    Y=Y,
                    h_J_per_kg=h,
                    temperature_K=float(ref.temperature_K),
                    mdot_kg_s=m_h2,
                    pulse_mass_kg=p_h2,
                    pulse_start_deg=ref.pulse_start_deg,
                    pulse_duration_deg=ref.pulse_duration_deg,
                    angle_basis=ref.angle_basis,
                )
            )
            return
        # Put stoich H₂ across all H₂ injectors (equal share).
        n_h2 = len(h2_list)
        share_m = m_h2 / n_h2
        share_p = p_h2 / n_h2
        for i in h2_list:
            self.injector_runtime[i] = replace(
                self.injector_runtime[i],
                mdot_kg_s=share_m,
                pulse_mass_kg=share_p,
                enabled=True,
            )

    def _uses_mass_balanced_injection(self) -> bool:
        return bool(
            self.cfg.closed_loop and getattr(self.cfg, "mass_balanced_injection", False)
        )

    def _uses_fixed_injection_mdot(self) -> bool:
        return bool(getattr(self.cfg, "fixed_injection_mdot", False))

    def _uses_cycle_averaged_injection(self) -> bool:
        """Hold injector rates within a cycle; retarget from N-cycle recycle average."""
        n = int(getattr(self.cfg, "injection_avg_cycles", 5) or 0)
        return bool(
            self.cfg.closed_loop
            and n >= 1
            and not self._uses_mass_balanced_injection()
            and not self._uses_fixed_injection_mdot()
        )

    def _injection_avg_window(self) -> int:
        return max(int(getattr(self.cfg, "injection_avg_cycles", 5) or 0), 1)

    def _cycle_period_s(self) -> float:
        return 120.0 / float(max(self.cfg.engine.speed_rpm, 1e-9))

    def _intake_reactant_mdot_kg_s(self) -> float:
        return float(
            sum(
                inj.mdot_kg_s
                for inj in self.injector_runtime
                if inj.enabled
                and (
                    float(inj.Y.get("H2", 0.0)) > 0.9 or float(inj.Y.get("O2", 0.0)) > 0.9
                )
            )
        )

    def _bootstrap_mass_balance_mdot_kg_s(self, cfg: SimulatorConfig) -> float:
        if not (cfg.closed_loop and getattr(cfg, "mass_balanced_injection", False)):
            return 0.0
        return max(self._intake_reactant_mdot_kg_s(), 0.0)

    def _set_intake_injector_mdots(self, mdot_h2: float, mdot_o2: float) -> None:
        """Set total H₂/O₂ injector rates (any location), split equally per species.

        Cylinder-connected injectors store the dose as a local-CA ``pulse_mass``
        (continuous ṁ cleared). Manifold injectors keep continuous ṁ.
        """
        h2_idx = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled and float(inj.Y.get("H2", 0.0)) > 0.9
        ]
        o2_idx = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled and float(inj.Y.get("O2", 0.0)) > 0.9
        ]

        def _apply(indices: list[int], mdot_total: float) -> None:
            if not indices:
                return
            share = float(max(mdot_total, 0.0)) / len(indices)
            rpm = float(self.cfg.engine.speed_rpm)
            for i in indices:
                inj = self.injector_runtime[i]
                if is_cylinder_connected_target(inj.target):
                    upd = ensure_timed_cylinder_injection(
                        target=inj.target,
                        mdot_kg_s=share,
                        pulse_mass_kg=0.0,
                        pulse_start_deg=inj.pulse_start_deg,
                        pulse_duration_deg=inj.pulse_duration_deg,
                        angle_basis=inj.angle_basis,
                        speed_rpm=rpm,
                    )
                    self.injector_runtime[i] = replace(
                        inj,
                        mdot_kg_s=0.0,
                        pulse_mass_kg=float(upd["pulse_mass_kg"]),
                        pulse_start_deg=float(upd["pulse_start_deg"]),
                        pulse_duration_deg=float(upd["pulse_duration_deg"]),
                        angle_basis="local",
                    )
                else:
                    self.injector_runtime[i] = replace(inj, mdot_kg_s=share)

        _apply(h2_idx, mdot_h2)
        _apply(o2_idx, mdot_o2)

    def _update_mass_balanced_injection(
        self,
        ode: GasExchangeODE,
        *,
        condensate_kg: float,
        fuel_burned_kg: float,
    ) -> None:
        """Feedback: match stoich H₂/O₂ injection to measured condensate rate."""
        t_cyc = self._cycle_period_s()
        mdot_meas = float(max(condensate_kg, 0.0)) / t_cyc
        if mdot_meas <= 1e-15 and fuel_burned_kg > 0.0:
            mdot_meas = reactant_mdot_from_fuel_burn_rate(fuel_burned_kg / t_cyc)
        if mdot_meas <= 0.0:
            return
        alpha = 0.4
        prev = float(self._mass_balance_mdot_kg_s)
        self._mass_balance_mdot_kg_s = (
            mdot_meas if prev <= 0.0 else alpha * mdot_meas + (1.0 - alpha) * prev
        )
        ode.set_mass_balance_mdot(self._mass_balance_mdot_kg_s)
        mdot_h2, mdot_o2 = mdots_from_condensate_rate(self._mass_balance_mdot_kg_s)
        self._set_intake_injector_mdots(mdot_h2, mdot_o2)

    def _update_cycle_averaged_injection(self) -> None:
        """Retarget H₂/O₂ from recycle ṁ / composition averaged over the last N cycles."""
        y_tgt = self._injection_o2_target_frac
        if y_tgt is None or y_tgt <= 0.0:
            return
        t_cyc = self._cycle_period_s()
        m_rec = float(max(self._cycle_recycle_kg, 0.0)) / t_cyc
        if self._cycle_recycle_kg > 1e-15:
            y_o2 = float(self._cycle_recycle_o2_kg) / float(self._cycle_recycle_kg)
            y_h2 = float(self._cycle_recycle_h2_kg) / float(self._cycle_recycle_kg)
        else:
            # No recycle this cycle — hold IM composition against the reference loop ṁ.
            Y_im = self.intake_manifold.state.Y
            y_o2 = float(Y_im.get("O2", 0.0))
            y_h2 = float(Y_im.get("H2", 0.0))
            R_ar = 8314.462618 / 39.948
            rho_ar = float(self.cfg.thermo.intake_pressure_Pa) / (
                R_ar * float(self.cfg.thermo.intake_temperature_K)
            )
            g = self.cfg.geometry
            v_one = 0.25 * float(np.pi) * float(g.bore_m) ** 2 * float(g.stroke_m)
            m_rec = rho_ar * v_one * int(self.cfg.engine.n_cylinders) * (
                float(self.cfg.engine.speed_rpm) / 120.0
            )
        n = self._injection_avg_window()
        if self._recycle_flow_window.maxlen != n:
            self._recycle_flow_window = deque(self._recycle_flow_window, maxlen=n)
        self._recycle_flow_window.append((m_rec, y_o2, y_h2))
        m_avg, y_o2_avg, y_h2_avg = average_recycle_flow_samples(
            list(self._recycle_flow_window)
        )
        if m_avg <= 1e-15:
            return
        mdot_h2, mdot_o2 = mdots_topup_o2_target(
            m_avg, y_o2_avg, float(y_tgt), y_h2_recycle=y_h2_avg
        )
        self._set_intake_injector_mdots(mdot_h2, mdot_o2)

    def _normalize_comp(self, composition: dict[str, float]) -> dict[str, float]:
        """Map composition keys onto mechanism species names (e.g. Ar→AR)."""
        available = {s.upper(): s for s in self.backend.species_names}
        available.update({s: s for s in self.backend.species_names})
        out: dict[str, float] = {}
        for sp, val in composition.items():
            key = available.get(sp) or available.get(sp.upper())
            if key is None:
                raise ValueError(
                    f"Species '{sp}' not in mechanism {self.backend.mechanism}. "
                    f"Available examples: {self.backend.species_names[:12]}…"
                )
            out[key] = out.get(key, 0.0) + float(val)
        return out

    @property
    def total_displacement_m3(self) -> float:
        return self.geometry.displacement_m3 * self.crank.n_cylinders

    def _geometry_view(self) -> EngineGeometryView:
        g = self.geometry
        return EngineGeometryView(
            bore_m=g.bore_m,
            stroke_m=g.stroke_m,
            conrod_m=g.conrod_m,
            compression_ratio=g.compression_ratio,
        )

    def _ivc_state(self, cyl: Cylinder) -> IVCState:
        cv = cyl.cv
        return IVCState(
            cylinder_id=cyl.cylinder_id,
            mass_kg=cv.mass_kg,
            species_masses_kg=cv.species_masses(),
            volume_m3=cv.volume_m3,
            pressure_Pa=cv.state.P,
            temperature_K=cv.state.T,
            total_internal_energy_J=cv.U_J,
            engine_speed_rpm=self.cfg.engine.speed_rpm,
            ivc_deg_local=self.cfg.valves.intake.close_deg,
            evo_deg_local=self.cfg.valves.exhaust.open_deg,
            geometry=self._geometry_view(),
            fuel_parameters={
                "equivalence_ratio": self.cfg.combustion_placeholder.equivalence_ratio,
                "fuel_species": self.cfg.combustion_placeholder.fuel_species,
            },
            liquid_h2o_kg=float(getattr(cyl, "m_liquid_h2o_kg", 0.0) or 0.0),
        )

    def _cycle_pdv_work_and_heat(
        self, *, n_steps: int | None = None
    ) -> tuple[float, float]:
        """Return (W_indicated_J, Q_comb_J) for the cycle just recorded."""
        W = 0.0
        for cyl in self.cylinders:
            P = np.asarray(cyl.history.get("P") or [], dtype=float)
            V = np.asarray(cyl.history.get("V") or [], dtype=float)
            if n_steps is not None and P.size >= int(n_steps) and V.size >= int(n_steps):
                P = P[-int(n_steps) :]
                V = V[-int(n_steps) :]
            if P.size > 1 and V.size == P.size:
                W += float(np.trapezoid(P, V))
        if W < 0.0:
            W = -W
        Q = float(sum(float(c.heat_release_J) for c in self.cylinders))
        if Q < 1e-6:
            m_fuel = float(sum(float(c.fuel_consumed_kg) for c in self.cylinders))
            cp = self.cfg.combustion_placeholder
            Q = m_fuel * float(cp.LHV_J_per_kg) * float(cp.combustion_efficiency)
        return float(W), float(Q)

    def _cycle_indicated_efficiency(self, *, n_steps: int | None = None) -> float:
        """η_i ≈ ∮P dV / Q_comb for the cycle just recorded on cylinder histories."""
        W, Q = self._cycle_pdv_work_and_heat(n_steps=n_steps)
        if Q < 1e-9 or W <= 0.0:
            return float("nan")
        return float(W / Q)

    def _cycle_brake_efficiency(self, *, n_steps: int | None = None) -> float:
        """η_b ≈ (∮P dV − FMEP·V_d·n_cyl) / Q_comb for the recorded cycle."""
        from noble_loop.friction import friction_estimate

        W, Q = self._cycle_pdv_work_and_heat(n_steps=n_steps)
        if Q < 1e-9 or W <= 0.0:
            return float("nan")
        n_cyl = len(self.cylinders)
        V_d = float(self.geometry.displacement_m3)
        imep_bar = (W / max(V_d * n_cyl, 1e-15)) / 1.0e5
        fric = friction_estimate(
            self.cfg.friction,
            stroke_m=float(self.cfg.geometry.stroke_m),
            speed_rpm=float(self.cfg.engine.speed_rpm),
            displacement_m3_per_cyl=V_d,
            cycle_rate_Hz=float(self.cfg.engine.speed_rpm) / 120.0,
            imep_bar=imep_bar,
        )
        W_brake = W - float(fric.friction_work_J_per_cyl) * n_cyl
        if W_brake <= 0.0:
            return float("nan")
        return float(W_brake / Q)

    def _cycle_objective_efficiency(
        self, *, n_steps: int | None = None, objective: str | None = None
    ) -> float:
        """Per-cycle objective for valve-timing seek (η_i or η_b)."""
        obj = objective or getattr(
            getattr(self.cfg, "valve_timing_opt", None),
            "objective",
            "indicated_efficiency",
        )
        if obj == "brake_efficiency":
            return self._cycle_brake_efficiency(n_steps=n_steps)
        return self._cycle_indicated_efficiency(n_steps=n_steps)

    def _apply_valve_timing(self, ivc_deg: float, evo_deg: float, ode: GasExchangeODE | None = None) -> None:
        """Apply IVC/EVO and refresh LUTs/ODE.

        ``valve_timing_opt.mode``:
        - ``fixed_duration``: shift whole events (IVO/EVC follow; duration fixed).
        - ``independent_events``: change only IVC and EVO (duration may change).
        """
        opt = getattr(self.cfg, "valve_timing_opt", None)
        mode = str(getattr(opt, "mode", "fixed_duration") or "fixed_duration")
        if mode == "independent_events":
            ivo, ivc, evo, evc = apply_independent_ivc_evo(
                intake_open_deg=self.cfg.valves.intake.open_deg,
                intake_close_deg=self.cfg.valves.intake.close_deg,
                exhaust_open_deg=self.cfg.valves.exhaust.open_deg,
                exhaust_close_deg=self.cfg.valves.exhaust.close_deg,
                new_ivc_deg=ivc_deg,
                new_evo_deg=evo_deg,
            )
        else:
            ivo, ivc, evo, evc = shift_events_fixed_duration(
                intake_open_deg=self.cfg.valves.intake.open_deg,
                intake_close_deg=self.cfg.valves.intake.close_deg,
                exhaust_open_deg=self.cfg.valves.exhaust.open_deg,
                exhaust_close_deg=self.cfg.valves.exhaust.close_deg,
                new_ivc_deg=ivc_deg,
                new_evo_deg=evo_deg,
            )
        self.cfg.valves.intake.open_deg = ivo
        self.cfg.valves.intake.close_deg = ivc
        self.cfg.valves.exhaust.open_deg = evo
        self.cfg.valves.exhaust.close_deg = evc
        for cyl in self.cylinders:
            cyl.valves.intake.open_deg = ivo
            cyl.valves.intake.close_deg = ivc
            cyl.valves.exhaust.open_deg = evo
            cyl.valves.exhaust.close_deg = evc
            cyl.valves.intake.build_area_lut()
            cyl.valves.exhaust.build_area_lut()
        if ode is not None:
            ode.ivc = ivc
            ode.evo = evo

    def _make_valve_timing_optimizer(self) -> ValveTimingOptimizer | None:
        opt_cfg = getattr(self.cfg, "valve_timing_opt", None)
        if opt_cfg is None or not opt_cfg.enabled:
            return None
        # Serial polish / seeker uses the fine step when maps ran first.
        polish_step = float(
            getattr(opt_cfg, "fine_step_deg", None) or opt_cfg.step_deg
        )
        return ValveTimingOptimizer(
            enabled=True,
            warmup_cycles=opt_cfg.warmup_cycles,
            average_cycles=opt_cfg.average_cycles,
            step_deg=polish_step if getattr(opt_cfg, "parallel_map", False) else opt_cfg.step_deg,
            min_step_deg=opt_cfg.min_step_deg,
            max_probes_without_gain=opt_cfg.max_probes_without_gain,
            ivc_min_deg=opt_cfg.ivc_min_deg,
            ivc_max_deg=opt_cfg.ivc_max_deg,
            evo_min_deg=opt_cfg.evo_min_deg,
            evo_max_deg=opt_cfg.evo_max_deg,
            accept_tol=opt_cfg.accept_tol,
            scatter_k=float(getattr(opt_cfg, "scatter_k", 1.0)),
            initial_ivc_deg=self.cfg.valves.intake.close_deg,
            initial_evo_deg=self.cfg.valves.exhaust.open_deg,
            objective=str(getattr(opt_cfg, "objective", "brake_efficiency")),
        )

    def _apply_evo(self, cyl: Cylinder, evo: EVOState) -> None:
        """Apply closed-cycle EVO state; reject conservation-breaking responses."""
        if evo.mass_kg <= 0.0:
            raise ValueError(
                f"Cylinder {cyl.cylinder_id}: closed-cycle returned non-positive mass"
            )
        # Species sum must match mass
        sp_sum = sum(evo.species_masses_kg.values())
        if abs(sp_sum - evo.mass_kg) > 1e-8 * max(evo.mass_kg, 1e-12):
            raise ValueError(
                f"Cylinder {cyl.cylinder_id}: species mass sum {sp_sum} != total mass "
                f"{evo.mass_kg} (conservation error from closed-cycle adapter)"
            )
        cyl.cv.mass_kg = evo.mass_kg
        cyl.cv.U_J = evo.total_internal_energy_J
        cyl.cv.Y = {sp: m / evo.mass_kg for sp, m in evo.species_masses_kg.items()}
        cyl.cv.refresh_state()
        cyl.m_liquid_h2o_kg = float(getattr(evo, "liquid_h2o_kg", 0.0) or 0.0)
        # Soft check: recovered P should be near reported
        if abs(cyl.cv.state.P - evo.pressure_Pa) / max(evo.pressure_Pa, 1.0) > 0.05:
            # Prefer conserved (ρ,u,Y); log via diagnostic field
            evo.diagnostic_limits["P_mismatch"] = float(cyl.cv.state.P - evo.pressure_Pa)
        cyl.indicated_work_closed_J += evo.indicated_work_J
        cyl.fuel_consumed_kg += evo.fuel_consumed_kg
        cyl.wall_heat_into_gas_J += float(evo.wall_heat_transfer_J)
        q = float((evo.diagnostic_limits or {}).get("Q_comb_J", 0.0) or 0.0)
        cyl.heat_release_J += q
        diag = evo.diagnostic_limits or {}
        sl = diag.get("SL_hydrogen_ambient_m_per_s")
        if sl is None:
            sl = diag.get("hydrogen_mixture_flame_speed_m_per_s")
        dur = diag.get("final_duration_degCA")
        if dur is None:
            dur = diag.get("hydrogen_combustion_duration_degCA")
        if dur is None:
            dur = diag.get("duration_deg")
        soc = diag.get("soc_deg")
        self._cycle_combustion_events.append(
            {
                "cylinder_id": int(cyl.cylinder_id),
                "soc_deg": float(soc) if soc is not None else float("nan"),
                "burn_duration_deg": float(dur) if dur is not None else float("nan"),
                "laminar_flame_speed_m_per_s": (
                    float(sl) if sl is not None else float("nan")
                ),
            }
        )
        cyl.closed_pending = None

    def _step_cylinder_open(
        self,
        cyl: Cylinder,
        local: float,
        dt: float,
        dtheta_deg: float,
    ) -> tuple[float, float]:
        """Open-system step when not in closed period. Returns (mdot_int, mdot_exh)
        with sign + into cylinder.
        """
        # Update volume for this step
        V_old = cyl.cv.volume_m3
        V_new = cyl.volume_at_local(local)
        # Use end-of-step local for volume; dV from geometry derivative
        dV_dtheta = cyl.dV_dtheta_deg(local)
        dV_dt = dV_dtheta * (dtheta_deg / dt) if dt > 0 else 0.0

        A_i = cyl.valves.intake.effective_area(local)
        A_e = cyl.valves.exhaust.effective_area(local)

        # Intake: manifold ↔ cylinder (quasi-steady through valve; runner inertia optional)
        mdot_im_to_cyl, _ = bidirectional_valve_mdot(
            A_i, self.intake_manifold.state, cyl.cv.state
        )
        # Exhaust: cylinder ↔ exhaust manifold
        mdot_cyl_to_em, _ = bidirectional_valve_mdot(
            A_e, cyl.cv.state, self.exhaust_manifold.state
        )

        # Positive into cylinder on intake side: −mdot_im_to_cyl if mdot defined im→cyl...
        # bidirectional_valve_mdot(A, a, b) positive a→b
        # So mdot_im_to_cyl > 0 means manifold → cylinder (into cyl)
        mdot_int_into_cyl = mdot_im_to_cyl
        # mdot_cyl_to_em > 0 means cylinder → EM (out of cyl)
        mdot_exh_out_cyl = mdot_cyl_to_em

        # Runner momentum update (diagnostic coupling); scale valve flow lightly
        self.intake_runners[cyl.cylinder_id].step_momentum(
            dt, self.intake_manifold.state, cyl.cv.state
        )
        self.exhaust_runners[cyl.cylinder_id].step_momentum(
            dt, cyl.cv.state, self.exhaust_manifold.state
        )

        # Build fluxes for cylinder
        # Inflows / outflows for cylinder CV
        mdot_in = 0.0
        mdot_out = 0.0
        h_in = cyl.cv.state.h
        Y_in = dict(cyl.cv.state.Y)

        # Intake contribution
        if mdot_int_into_cyl > 0:
            mdot_in += mdot_int_into_cyl
            h_in = self.intake_manifold.state.h
            Y_in = dict(self.intake_manifold.state.Y)
        else:
            mdot_out += -mdot_int_into_cyl

        # Exhaust contribution
        if mdot_exh_out_cyl > 0:
            mdot_out += mdot_exh_out_cyl
        else:
            # reverse into cylinder from EM
            mdot_in += -mdot_exh_out_cyl
            if mdot_int_into_cyl <= 0:
                h_in = self.exhaust_manifold.state.h
                Y_in = dict(self.exhaust_manifold.state.Y)

        # If both inflows, blend enthalpy by mass (simple)
        if mdot_int_into_cyl > 0 and mdot_exh_out_cyl < 0:
            mi = mdot_int_into_cyl
            me = -mdot_exh_out_cyl
            tot = mi + me
            h_in = (mi * self.intake_manifold.state.h + me * self.exhaust_manifold.state.h) / tot
            Y_in = {}
            keys = set(self.intake_manifold.state.Y) | set(self.exhaust_manifold.state.Y)
            for sp in keys:
                Y_in[sp] = (
                    mi * self.intake_manifold.state.Y.get(sp, 0.0)
                    + me * self.exhaust_manifold.state.Y.get(sp, 0.0)
                ) / tot

        cyl.cv.volume_m3 = V_old  # apply_flux will add dV
        # Temporarily set volume and use dV_dt
        cyl.cv.apply_flux(
            dt,
            mdot_in=mdot_in,
            h_in=h_in,
            Y_in=Y_in,
            mdot_out=mdot_out,
            dV_dt=dV_dt,
        )
        # Snap volume to exact geometric to avoid drift
        cyl.cv.volume_m3 = V_new
        cyl.cv.refresh_state()

        # Update manifolds with opposite fluxes
        # Intake manifold: out to cyl when mdot_im_to_cyl>0; in from cyl when <0
        # Also boundary with ambient
        return mdot_int_into_cyl, mdot_exh_out_cyl

    def _step_manifolds(
        self,
        dt: float,
        cyl_fluxes: list[tuple[Cylinder, float, float]],
    ) -> None:
        """Legacy Euler manifold step — unused; gas exchange runs via GasExchangeODE."""
        raise NotImplementedError(
            "Closed-loop engine uses GasExchangeODE; _step_manifolds is retired."
        )

    def run(
        self,
        *,
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        record_last_cycle_only: bool = True,
        lite_logging: bool = False,
        progress: Callable[[str], None] | None = None,
        on_cycle: Callable[[list[dict[str, Any]]], None] | None = None,
        initial_state: dict[str, Any] | None = None,
        hot_start_path: str | Path | None = None,
    ) -> SimulationResult:
        cfg = self.cfg
        max_cycles = max_cycles or cfg.numerics.max_cycles
        dtheta = ca_step_deg or cfg.numerics.ca_step_deg
        omega_deg_s = cfg.engine.speed_rpm * 360.0 / 60.0
        dt = dtheta / omega_deg_s
        period = cfg.engine.cycle_degrees
        ivc = cfg.valves.intake.close_deg
        evo = cfg.valves.exhaust.open_deg

        def _log(msg: str) -> None:
            if progress is not None:
                progress(msg)

        _log(
            f"Start {self.mode} run | {cfg.engine.n_cylinders} cyl | "
            f"{cfg.engine.speed_rpm:.0f} rpm | CA step {dtheta} deg | max {max_cycles} cycles"
        )
        self._autoignition_events = []
        self._autoignition_histories = {}
        self._cylinder_heat_histories = {}

        # Lite: skip boundary-port hist + species / composition traj (keep P–T–V for KPIs)
        prev_comp = getattr(self.closed_cycle, "record_composition", None)
        if lite_logging and prev_comp is not None:
            self.closed_cycle.record_composition = False

        try:
            return self._run_body(
                cfg=cfg,
                max_cycles=max_cycles,
                dtheta=dtheta,
                omega_deg_s=omega_deg_s,
                dt=dt,
                period=period,
                ivc=ivc,
                evo=evo,
                record_last_cycle_only=record_last_cycle_only,
                lite_logging=lite_logging,
                _log=_log,
                on_cycle=on_cycle,
                initial_state=initial_state,
                hot_start_path=hot_start_path,
            )
        finally:
            if lite_logging and prev_comp is not None:
                self.closed_cycle.record_composition = prev_comp

    def _run_body(
        self,
        *,
        cfg,
        max_cycles: int,
        dtheta: float,
        omega_deg_s: float,
        dt: float,
        period: float,
        ivc: float,
        evo: float,
        record_last_cycle_only: bool,
        lite_logging: bool,
        _log: Callable[[str], None],
        on_cycle: Callable[[list[dict[str, Any]]], None] | None,
        initial_state: dict[str, Any] | None = None,
        hot_start_path: str | Path | None = None,
    ) -> SimulationResult:
        # Open-loop O₂ target from configured injector baselines (dry-recycle setpoint).
        # Absolute-ṁ load holds injector rates; skip fraction retargeting.
        use_mass_balance = self._uses_mass_balanced_injection()
        use_fixed_mdot = self._uses_fixed_injection_mdot()
        use_cycle_avg = self._uses_cycle_averaged_injection()
        intake_o2_target: float | None = None
        m_h2_cmd = sum(
            inj.mdot_kg_s
            for inj in self.injector_runtime
            if inj.enabled and float(inj.Y.get("H2", 0.0)) > 0.9
        )
        m_o2_cmd = sum(
            inj.mdot_kg_s
            for inj in self.injector_runtime
            if inj.enabled and float(inj.Y.get("O2", 0.0)) > 0.9
        )
        R_ar = 8314.462618 / 39.948
        rho_ar = float(cfg.thermo.intake_pressure_Pa) / (
            R_ar * float(cfg.thermo.intake_temperature_K)
        )
        g = cfg.geometry
        v_one = 0.25 * float(np.pi) * float(g.bore_m) ** 2 * float(g.stroke_m)
        m_loop = rho_ar * v_one * int(cfg.engine.n_cylinders) * (
            float(cfg.engine.speed_rpm) / 120.0
        )
        if not use_mass_balance and not use_fixed_mdot and m_o2_cmd > 0.0:
            denom = m_loop + m_o2_cmd + m_h2_cmd
            if denom > 0.0:
                intake_o2_target = m_o2_cmd / denom
        self._injection_o2_target_frac = intake_o2_target
        n_avg = self._injection_avg_window() if use_cycle_avg else 1
        self._recycle_flow_window = deque(maxlen=n_avg)

        ode = GasExchangeODE(
            cylinders=self.cylinders,
            intake_manifold=self.intake_manifold,
            exhaust_manifold=self.exhaust_manifold,
            condenser=self.condenser,
            A_em_to_condenser=self.A_em_to_condenser,
            A_recycle=self.A_recycle,
            crank=self.crank,
            omega_deg_s=omega_deg_s,
            ivc_deg=ivc,
            evo_deg=evo,
            species_names=self.tracked_species,
            injectors=self.injector_runtime,
            water_injector=self.water_injector_runtime,
            intake_runners=self.intake_runners,
            exhaust_runners=self.exhaust_runners,
            condenser_model=self.condenser_model,
            # Cycle averaging holds fixed injector mdots — skip intra-cycle top-up.
            intake_o2_target_frac=None if use_cycle_avg else intake_o2_target,
            intake_ref_mdot=m_loop if (intake_o2_target is not None and not use_cycle_avg) else None,
            mass_balanced_injection=use_mass_balance,
            mass_balance_mdot_kg_s=self._mass_balance_mdot_kg_s,
            em_to_condenser_check_valve=bool(
                getattr(cfg.condenser, "em_to_condenser_check_valve", False)
            ),
            em_to_condenser_reverse_factor=float(
                getattr(cfg.condenser, "em_to_condenser_reverse_factor", 1.0)
            ),
        )
        ode_num = OdeNumerics(
            method=cfg.numerics.ode_method,
            rtol=cfg.numerics.ode_rtol,
            atol=cfg.numerics.ode_atol,
            max_step_s=dt,  # cap adaptive substeps inside each CA sample
            fixed_substeps=cfg.numerics.fixed_substeps,
        )

        monitor = ConvergenceMonitor(tol=cfg.numerics.convergence_rel_tol)
        residuals: list[CycleResiduals] = []
        convergence_history: list[dict[str, Any]] = []
        converged = False
        max_diff = np.inf
        timing_opt = self._make_valve_timing_optimizer()
        opt_cfg = getattr(cfg, "valve_timing_opt", None)
        use_parallel_map = bool(
            timing_opt is not None
            and opt_cfg is not None
            and getattr(opt_cfg, "parallel_map", False)
        )
        use_serial = bool(
            timing_opt is not None
            and (not use_parallel_map or getattr(opt_cfg, "serial_polish", False))
        )
        map_rounds_left = (
            int(getattr(opt_cfg, "parallel_map_rounds", 1)) if use_parallel_map else 0
        )
        parallel_map_report: list[dict[str, Any]] = []
        opt_objective = str(
            getattr(opt_cfg, "objective", "indicated_efficiency")
            if opt_cfg is not None
            else "indicated_efficiency"
        )
        if timing_opt is not None:
            mode_txt = "parallel map" if use_parallel_map else "serial seek"
            _log(
                f"Valve timing seeker ON ({mode_txt}, {opt_objective}) | "
                f"warmup {timing_opt.warmup_cycles} cycles | "
                f"avg {timing_opt.average_cycles} | step {timing_opt.state.step_deg:.1f} deg"
            )

        from noble_loop.hot_start import try_apply_hot_start

        path_arg = hot_start_path
        if path_arg is None and initial_state is None:
            path_arg = getattr(cfg.numerics, "hot_start_path", None)
        if initial_state is not None or path_arg:
            ok, hs_msg = try_apply_hot_start(
                self, initial_state=initial_state, hot_start_path=path_arg
            )
            _log(hs_msg)
            if ok:
                # Rebuild ODE frozen-cp anchors after CV overwrite.
                ode.sync_cantera_anchors()
                if self._uses_mass_balanced_injection():
                    ode.set_mass_balance_mdot(self._mass_balance_mdot_kg_s)

        for cycle in range(max_cycles):
            _log(f"Cycle {cycle + 1}/{max_cycles} …")
            # Live IVC/EVO (may be updated by the seeker between cycles)
            ivc = float(cfg.valves.intake.close_deg)
            evo = float(cfg.valves.exhaust.open_deg)
            for cyl in self.cylinders:
                if record_last_cycle_only:
                    cyl.clear_history()
                cyl.cv.reset_accumulators()
                cyl.indicated_work_closed_J = 0.0
                cyl.fuel_consumed_kg = 0.0
                cyl.heat_release_J = 0.0
                cyl.wall_heat_into_gas_J = 0.0
                # Do not clear closed_pending / ivc_latched: IVC→EVO crosses 720°.
            self.intake_manifold.reset_accumulators()
            self.exhaust_manifold.reset_accumulators()
            if self.condenser is not None:
                self.condenser.reset_accumulators()
            self._im_hist = self._empty_manifold_hist()
            self._em_hist = self._empty_manifold_hist()
            self._cd_hist = self._empty_manifold_hist()
            self._cd_hist["mdot_condensate"] = []
            self._inj_hist = self._empty_injection_hist()
            self._boundary_hist = self._empty_boundary_hist()
            self._cycle_mass_in = 0.0
            self._cycle_mass_out = 0.0
            self._cycle_condensate_kg = 0.0
            self._cycle_h2_in_kg = 0.0
            self._cycle_o2_in_kg = 0.0
            self._cycle_combustion_events = []
            self._cycle_recycle_kg = 0.0
            self._cycle_recycle_o2_kg = 0.0
            self._cycle_recycle_h2_kg = 0.0
            self._cycle_H_inject_J = 0.0
            self._cycle_H_condensate_J = 0.0
            self._cycle_energy_res_parts = {}

            m_cyl_start = sum(c.cv.mass_kg for c in self.cylinders)
            m_im_start = self.intake_manifold.mass_kg
            m_em_start = self.exhaust_manifold.mass_kg
            m_cd_start = self.condenser.mass_kg if self.condenser is not None else 0.0
            m_start = m_cyl_start + m_im_start + m_em_start + m_cd_start
            sp_tracked = ("H2", "O2", "H2O", "AR", "Ar")
            sp_start = {sp: self._system_species_mass_kg(sp) for sp in sp_tracked}
            U_start = (
                sum(c.cv.U_J for c in self.cylinders)
                + self.intake_manifold.U_J
                + self.exhaust_manifold.U_J
                + (self.condenser.U_J if self.condenser is not None else 0.0)
            )

            n_steps = int(round(period / dtheta))
            intake_events = 0
            exhaust_events = 0
            t_abs = 0.0

            for step in range(n_steps):
                theta_g = step * dtheta
                theta_next = (step + 1) * dtheta

                # Discrete IVC / EVO handovers over (theta_g → theta_next)
                for cyl in self.cylinders:
                    loc0 = float(self.crank.local_angle(cyl.cylinder_id, theta_g))
                    loc1 = float(self.crank.local_angle(cyl.cylinder_id, theta_next))
                    if _crossed(loc0, loc1, ivc) and not cyl.ivc_latched:
                        cyl.set_volume(ivc % 720.0)
                        ivc_state = self._ivc_state(cyl)
                        cyl.closed_pending = self.closed_cycle.integrate(ivc_state)
                        traj = getattr(self.closed_cycle, "last_trajectory", None)
                        if traj:
                            cyl.closed_trajectory = {}
                            for k, v in traj.items():
                                if k in ("Y", "Y_u", "Y_b"):
                                    if lite_logging and k == "Y":
                                        continue
                                    cyl.closed_trajectory[k] = [
                                        dict(item) if item is not None else {} for item in v
                                    ]
                                elif isinstance(v, (str, bytes)):
                                    continue
                                else:
                                    # Trajectory series are sequences; scalar
                                    # metadata (soc_deg, duration_deg, …) is
                                    # kept on ``traj`` for L–W gating only.
                                    try:
                                        cyl.closed_trajectory[k] = list(v)
                                    except TypeError:
                                        continue
                        else:
                            cyl.closed_trajectory = None
                        if traj and traj.get("Q_dot_wall_W"):
                            th_key = (
                                "theta_tdc"
                                if traj.get("theta_tdc")
                                else ("theta_local" if traj.get("theta_local") else "theta_path")
                            )
                            self._cylinder_heat_histories[int(cyl.cylinder_id)] = {
                                "cylinder_id": int(cyl.cylinder_id),
                                "theta_deg": list(map(float, traj[th_key])),
                                "Q_dot_wall_W": list(map(float, traj["Q_dot_wall_W"])),
                                "Q_wall_J": list(
                                    map(float, traj.get("Q_wall_J") or [])
                                ),
                                "h_W_m2K": list(
                                    map(float, traj.get("h_W_m2K") or [])
                                ),
                            }
                        if self.autoignition_runtime is not None and traj:
                            from noble_loop.combustion.autoignition_runtime import (
                                evaluate_trajectory_autoignition,
                                result_summary_dict,
                            )

                            ai = evaluate_trajectory_autoignition(
                                self.autoignition_runtime,
                                traj,
                                speed_rpm=float(self.cfg.engine.speed_rpm),
                                spark_timing_deg_aTDC=(
                                    self.cfg.combustion_placeholder.spark_timing_deg_aTDC
                                ),
                                species_masses_kg=ivc_state.species_masses_kg,
                            )
                            cyl.last_autoignition = ai
                            # Persist histories on the closed trajectory for export
                            if cyl.closed_trajectory is not None:
                                cyl.closed_trajectory["tau_s"] = list(map(float, ai.tau_s))
                                cyl.closed_trajectory["dI_knock"] = list(map(float, ai.dI))
                                cyl.closed_trajectory["I_knock"] = list(map(float, ai.I))
                            event = result_summary_dict(ai)
                            event["cylinder_id"] = cyl.cylinder_id
                            event["theta_global_ivc"] = float(theta_g)
                            self._autoignition_events.append(event)
                            # Keep full last-event histories for export plots
                            hist = ai.as_dict()
                            hist["cylinder_id"] = cyl.cylinder_id
                            soc_meta = traj.get("soc_deg") if traj else None
                            dur_meta = traj.get("duration_deg") if traj else None
                            if soc_meta is not None:
                                hist["wiebe_soc_deg"] = float(soc_meta)
                                if dur_meta is not None:
                                    hist["wiebe_eoc_deg"] = float(soc_meta) + float(dur_meta)
                            self._autoignition_histories[int(cyl.cylinder_id)] = hist
                            if self.cfg.autoignition.diagnostics and ai.autoignition_detected:
                                _log(
                                    f"  autoignition cyl{cyl.cylinder_id} at "
                                    f"{ai.theta_autoignition_deg:.2f} deg "
                                    f"(I_max={float(ai.I.max()):.3f}, model={ai.model})"
                                )
                        else:
                            cyl.last_autoignition = None
                        cyl.ivc_latched = True
                        intake_events += 1
                    if _crossed(loc0, loc1, evo):
                        if cyl.closed_pending is not None:
                            self._apply_evo(cyl, cyl.closed_pending)  # type: ignore[arg-type]
                            exhaust_events += 1
                        cyl.ivc_latched = False
                        cyl.evo_applied = True
                        cyl.closed_pending = None
                        cyl.closed_trajectory = None

                # Adaptive ODE advance over this CA sample
                t0 = t_abs
                t1 = t_abs + dt
                # Trapezoid ports from previous sample endpoint (filled by advance)
                m_c0 = ode.last_condensate_mdot
                m_rec0 = max(float(ode.last_recycle_mdot), 0.0)
                m_inj0 = sum(ode.last_injection_mdot.values())
                h2_inj0 = o2_inj0 = 0.0
                for inj in self.injector_runtime:
                    if not inj.enabled:
                        continue
                    mj = float(ode.last_injection_mdot.get(inj.id, 0.0))
                    if float(inj.Y.get("H2", 0.0)) > 0.5:
                        h2_inj0 += mj
                    elif float(inj.Y.get("O2", 0.0)) > 0.5:
                        o2_inj0 += mj

                ode.advance(t0, t1, theta_g, ode_num)

                m_c1 = ode.last_condensate_mdot
                m_rec1 = max(float(ode.last_recycle_mdot), 0.0)
                m_inj1 = sum(ode.last_injection_mdot.values())
                h2_inj1 = o2_inj1 = 0.0
                for inj in self.injector_runtime:
                    if not inj.enabled:
                        continue
                    mj = float(ode.last_injection_mdot.get(inj.id, 0.0))
                    if float(inj.Y.get("H2", 0.0)) > 0.5:
                        h2_inj1 += mj
                    elif float(inj.Y.get("O2", 0.0)) > 0.5:
                        o2_inj1 += mj
                # Prefer RK4-accumulated condensate mass from this CA step.
                if hasattr(ode, "last_condensate_kg_step"):
                    m_cond_kg = max(float(ode.last_condensate_kg_step), 0.0)
                    m_cond = m_cond_kg / dt if dt > 0.0 else 0.0
                else:
                    m_cond = 0.5 * (m_c0 + m_c1)
                    m_cond_kg = max(m_cond, 0.0) * dt
                m_rec = 0.5 * (m_rec0 + m_rec1)
                m_inj = 0.5 * (m_inj0 + m_inj1)
                m_h2 = 0.5 * (h2_inj0 + h2_inj1)
                m_o2 = 0.5 * (o2_inj0 + o2_inj1)
                # Closed loop: injectant in, condensate out (recycle is internal)
                self._cycle_mass_in += max(m_inj, 0.0) * dt
                self._cycle_mass_out += m_cond_kg
                self._cycle_condensate_kg += m_cond_kg
                self._cycle_h2_in_kg += max(m_h2, 0.0) * dt
                self._cycle_o2_in_kg += max(m_o2, 0.0) * dt
                # Enthalpy streams (absolute Cantera reference) for first-law ledger
                for inj in self.injector_runtime:
                    if not inj.enabled:
                        continue
                    mj = float(ode.last_injection_mdot.get(inj.id, 0.0))
                    if mj > 0.0:
                        self._cycle_H_inject_J += mj * float(inj.h_J_per_kg) * dt
                if m_cond_kg > 0.0 and self.condenser is not None:
                    h_rm = float(
                        self.condenser_model.enthalpy_removed_J_per_kg(
                            float(self.condenser.state.T)
                        )
                    )
                    self._cycle_H_condensate_J += m_cond_kg * h_rm
                if m_rec > 0.0 and self.condenser is not None:
                    Y_cd = self.condenser.state.Y
                    self._cycle_recycle_kg += m_rec * dt
                    self._cycle_recycle_o2_kg += m_rec * float(Y_cd.get("O2", 0.0)) * dt
                    self._cycle_recycle_h2_kg += m_rec * float(Y_cd.get("H2", 0.0)) * dt

                theta_rec = theta_next % period
                for cyl in self.cylinders:
                    local_e = float(self.crank.local_angle(cyl.cylinder_id, theta_next))
                    mi, me = ode.last_mdot[cyl.cylinder_id]
                    cyl.record(
                        theta_rec,
                        local_e,
                        mi,
                        me,
                        ivc_deg=ivc,
                        evo_deg=evo,
                        record_species=not lite_logging,
                    )

                self._im_hist["theta"].append(theta_rec)
                self._im_hist["P"].append(self.intake_manifold.state.P)
                self._im_hist["T"].append(self.intake_manifold.state.T)
                self._im_hist["mass"].append(self.intake_manifold.mass_kg)
                if not lite_logging:
                    Y_im = self.intake_manifold.state.Y
                    for sp in self.tracked_species:
                        self._im_hist["Y"][sp].append(float(Y_im.get(sp, 0.0)))
                self._em_hist["theta"].append(theta_rec)
                self._em_hist["P"].append(self.exhaust_manifold.state.P)
                self._em_hist["T"].append(self.exhaust_manifold.state.T)
                self._em_hist["mass"].append(self.exhaust_manifold.mass_kg)
                if not lite_logging:
                    Y_em = self.exhaust_manifold.state.Y
                    for sp in self.tracked_species:
                        self._em_hist["Y"][sp].append(float(Y_em.get(sp, 0.0)))
                if self.condenser is not None:
                    self._cd_hist["theta"].append(theta_rec)
                    self._cd_hist["P"].append(self.condenser.state.P)
                    self._cd_hist["T"].append(self.condenser.state.T)
                    self._cd_hist["mass"].append(self.condenser.mass_kg)
                    self._cd_hist["mdot_condensate"].append(float(ode.last_condensate_mdot))
                    if not lite_logging:
                        Y_cd = self.condenser.state.Y
                        for sp in self.tracked_species:
                            self._cd_hist["Y"][sp].append(float(Y_cd.get(sp, 0.0)))
                if self._inj_hist:
                    self._inj_hist["theta"].append(theta_rec)
                    for inj_id in list(self._inj_hist.keys()):
                        if inj_id == "theta":
                            continue
                        self._inj_hist[inj_id].append(
                            float(ode.last_injection_mdot.get(inj_id, 0.0))
                        )

                if not lite_logging:
                    self._append_boundary_hist(theta_rec, sample_boundary_ports(ode))

                t_abs = t1

            # Approximate CV work/heat accumulators from history for residual reporting
            for cyl in self.cylinders:
                P = np.asarray(cyl.history["P"], dtype=float)
                V = np.asarray(cyl.history["V"], dtype=float)
                if len(P) > 1:
                    cyl.cv.work_J = float(-np.trapezoid(P, V))
                cyl.cv.heat_J = 0.0  # wall heat embedded in U; not separated here
            self.intake_manifold.work_J = 0.0
            self.exhaust_manifold.work_J = 0.0

            # Cycle conservation
            m_end = (
                sum(c.cv.mass_kg for c in self.cylinders)
                + self.intake_manifold.mass_kg
                + self.exhaust_manifold.mass_kg
                + (self.condenser.mass_kg if self.condenser is not None else 0.0)
            )
            m_start = m_cyl_start + m_im_start + m_em_start + m_cd_start
            accumulation = m_end - m_start
            net_in = self._cycle_mass_in - self._cycle_mass_out
            mass_residual = accumulation - net_in

            U_end = (
                sum(c.cv.U_J for c in self.cylinders)
                + self.intake_manifold.U_J
                + self.exhaust_manifold.U_J
                + (self.condenser.U_J if self.condenser is not None else 0.0)
            )
            H_net = 0.0
            Q_net = 0.0
            W_net = 0.0
            cvs = [c.cv for c in self.cylinders] + [self.intake_manifold, self.exhaust_manifold]
            if self.condenser is not None:
                cvs.append(self.condenser)
            for cv in cvs:
                H_net += cv.enthalpy_in_J - cv.enthalpy_out_J
                Q_net += cv.heat_J
                W_net += cv.work_J
            # With ODE path, enthalpy accumulators are not filled; use injectant /
            # condensate mass exchange as the open-system mass ports.
            h_in_est = float(
                np.mean([inj.h_J_per_kg for inj in self.injector_runtime if inj.enabled] or [0.0])
            )
            h_out_est = float(
                self.condenser_model.enthalpy_removed_J_per_kg(
                    float(self.condenser.state.T)
                    if self.condenser is not None
                    else float(self.cfg.condenser.Tw_K)
                )
            )
            H_net = self._cycle_mass_in * h_in_est - self._cycle_mass_out * h_out_est
            W_closed = sum(c.indicated_work_closed_J for c in self.cylinders)
            energy_residual = (U_end - U_start) - (H_net + Q_net + W_net)
            energy_scale = max(abs(H_net) + abs(Q_net) + abs(W_net) + abs(W_closed), 1.0)
            # Resolved energy parts for Sankey / ledger (last cycle wins in summary)
            Q_wall_into = float(sum(c.wall_heat_into_gas_J for c in self.cylinders))
            Q_wall_loss = max(0.0, -Q_wall_into)  # heat from charge → walls
            # Condenser cooling estimate: latent heat of vaporisation of drained H2O
            # (absolute Cantera H_condensate is not comparable to LHV Q_released)
            _H_FG_J_PER_KG = 2.257e6
            Q_condenser_latent = max(0.0, float(self._cycle_condensate_kg) * _H_FG_J_PER_KG)
            dU = float(U_end - U_start)
            self._cycle_energy_res_parts = {
                "Q_wall_into_gas_J": Q_wall_into,
                "Q_wall_loss_J": Q_wall_loss,
                "Q_condenser_latent_est_J": Q_condenser_latent,
                "H_inject_J": float(self._cycle_H_inject_J),
                "H_condensate_J": float(self._cycle_H_condensate_J),
                "dU_J": dU,
                "H_net_est_J": float(H_net),
                "Q_net_cv_J": float(Q_net),
                "W_net_cv_J": float(W_net),
                "energy_residual_J": float(energy_residual),
            }
            throughput = max(self._cycle_mass_in + self._cycle_mass_out, 1e-9)
            residuals.append(
                CycleResiduals(
                    mass_residual_kg=mass_residual,
                    energy_residual_J=energy_residual,
                    mass_throughput_kg=throughput,
                    energy_scale_J=energy_scale,
                )
            )

            state_vec = self._state_vector()
            max_diff, converged = monitor.update(state_vec)
            last = residuals[-1]
            # Cycle-mean CV pressures/temps (from this cycle's CA history)
            def _mean(hist: dict[str, Any], key: str) -> float:
                series = hist.get(key) or []
                return float(np.mean(series)) if series else float("nan")

            fuel_burned_kg = float(sum(c.fuel_consumed_kg for c in self.cylinders))
            # 2 H2 + O2 → 2 H2O (exact MW mass ratios; matches stoich_burn)
            h2o_from_combustion_kg = fuel_burned_kg * _H2O_PER_H2_MASS
            o2_from_combustion_kg = fuel_burned_kg * _O2_PER_H2_MASS

            entry: dict[str, Any] = {
                "cycle": cycle + 1,
                "state_diff": float(max_diff),
                "mass_residual_rel": float(last.mass_rel),
                "energy_residual_rel": float(last.energy_rel),
                "converged": bool(converged and cycle >= 1),
                "P_im_mean_bar": _mean(self._im_hist, "P") / 1e5,
                "P_em_mean_bar": _mean(self._em_hist, "P") / 1e5,
                "T_im_mean_K": _mean(self._im_hist, "T"),
                "T_em_mean_K": _mean(self._em_hist, "T"),
                "m_im_mean_kg": _mean(self._im_hist, "mass"),
                "m_em_mean_kg": _mean(self._em_hist, "mass"),
            }
            if self.condenser is not None and self._cd_hist.get("P"):
                entry["P_cd_mean_bar"] = _mean(self._cd_hist, "P") / 1e5
                entry["T_cd_mean_K"] = _mean(self._cd_hist, "T")
                entry["m_cd_mean_kg"] = _mean(self._cd_hist, "mass")
            # Cylinder cycle-mean pressures (convergence of firing bank)
            for cyl in self.cylinders:
                entry[f"P_cyl{cyl.cylinder_id}_mean_bar"] = (
                    float(np.mean(cyl.history["P"])) / 1e5 if cyl.history.get("P") else float("nan")
                )
                entry[f"T_cyl{cyl.cylinder_id}_mean_K"] = (
                    float(np.mean(cyl.history["T"])) if cyl.history.get("T") else float("nan")
                )
                entry[f"m_cyl{cyl.cylinder_id}_mean_kg"] = (
                    float(np.mean(cyl.history["mass"])) if cyl.history.get("mass") else float("nan")
                )
            entry.update(_ivc_cycle_metrics(self.cylinders, ivc, self.tracked_species))
            entry.update(
                _breathing_metrics_at_ivc(
                    self.cylinders,
                    ivc,
                    rho_ref_kg_m3=float(self.intake_manifold.state.density),
                    displacement_m3=float(self.geometry.displacement_m3),
                )
            )
            comb_events = list(self._cycle_combustion_events)
            entry["combustion_events"] = int(len(comb_events))
            if comb_events:
                durs = np.asarray(
                    [e["burn_duration_deg"] for e in comb_events], dtype=float
                )
                sls = np.asarray(
                    [e["laminar_flame_speed_m_per_s"] for e in comb_events], dtype=float
                )
                socs = np.asarray([e["soc_deg"] for e in comb_events], dtype=float)
                entry["burn_duration_deg"] = float(np.nanmean(durs))
                entry["laminar_flame_speed_m_per_s"] = float(np.nanmean(sls))
                entry["soc_deg"] = float(np.nanmean(socs))
                for e in comb_events:
                    cid = int(e["cylinder_id"])
                    entry[f"burn_duration_cyl{cid}_deg"] = float(e["burn_duration_deg"])
                    entry[f"SL_cyl{cid}_m_per_s"] = float(
                        e["laminar_flame_speed_m_per_s"]
                    )
                    entry[f"soc_cyl{cid}_deg"] = float(e["soc_deg"])
            else:
                entry["burn_duration_deg"] = float("nan")
                entry["laminar_flame_speed_m_per_s"] = float("nan")
                entry["soc_deg"] = float("nan")
            eta_i_cyc = self._cycle_indicated_efficiency(n_steps=n_steps)
            eta_b_cyc = self._cycle_brake_efficiency(n_steps=n_steps)
            entry["eta_indicated_cycle"] = eta_i_cyc
            entry["eta_brake_cycle"] = eta_b_cyc
            eta_cyc = (
                eta_b_cyc
                if opt_objective == "brake_efficiency"
                else eta_i_cyc
            )
            entry["IVC_deg"] = float(ivc)
            entry["EVO_deg"] = float(evo)
            entry["IVO_deg"] = float(cfg.valves.intake.open_deg)
            entry["EVC_deg"] = float(cfg.valves.exhaust.close_deg)
            entry["m_system_total_kg"] = float(
                sum(c.cv.mass_kg for c in self.cylinders)
                + self.intake_manifold.mass_kg
                + self.exhaust_manifold.mass_kg
                + (self.condenser.mass_kg if self.condenser is not None else 0.0)
            )
            entry["m_system_start_kg"] = float(m_start)
            entry["inventory_delta_kg"] = float(entry["m_system_total_kg"] - m_start)
            entry["cycle_mass_in_kg"] = float(self._cycle_mass_in)
            entry["cycle_mass_out_kg"] = float(self._cycle_mass_out)
            entry["cycle_condensate_kg"] = float(self._cycle_condensate_kg)
            entry["cycle_h2_in_kg"] = float(self._cycle_h2_in_kg)
            entry["cycle_o2_in_kg"] = float(self._cycle_o2_in_kg)
            entry["fuel_consumed_kg"] = fuel_burned_kg
            entry["mass_residual_kg"] = float(last.mass_residual_kg)
            entry["boundary_net_kg"] = float(self._cycle_mass_in - self._cycle_mass_out)
            entry["closure_gap_kg"] = float(
                entry["inventory_delta_kg"] - entry["boundary_net_kg"]
            )
            entry["h2o_from_combustion_kg"] = float(h2o_from_combustion_kg)
            entry["o2_from_combustion_kg"] = float(o2_from_combustion_kg)
            entry["condensate_vs_combustion_kg"] = float(
                self._cycle_condensate_kg - h2o_from_combustion_kg
            )
            entry["injection_vs_fuel_burned_kg"] = float(
                self._cycle_mass_in - fuel_burned_kg - o2_from_combustion_kg
            )
            if self._uses_mass_balanced_injection():
                entry["mass_balance_mdot_kg_s"] = float(self._mass_balance_mdot_kg_s)
            # Commanded and delivered injector rates (always — for KPI / live plots).
            t_cyc = max(self._cycle_period_s(), 1e-12)
            m_h2_cmd = sum(
                inj.mdot_kg_s
                for inj in self.injector_runtime
                if inj.enabled and float(inj.Y.get("H2", 0.0)) > 0.9
            )
            m_o2_cmd = sum(
                inj.mdot_kg_s
                for inj in self.injector_runtime
                if inj.enabled and float(inj.Y.get("O2", 0.0)) > 0.9
            )
            entry["mdot_h2_cmd_kg_s"] = float(m_h2_cmd)
            entry["mdot_o2_cmd_kg_s"] = float(m_o2_cmd)
            entry["mdot_h2_inj_kg_s"] = float(self._cycle_h2_in_kg) / t_cyc
            entry["mdot_o2_inj_kg_s"] = float(self._cycle_o2_in_kg) / t_cyc
            if self._uses_cycle_averaged_injection():
                entry["injection_avg_cycles"] = int(self._injection_avg_window())
                entry["cycle_recycle_mdot_kg_s"] = float(
                    self._cycle_recycle_kg / t_cyc
                )
            for sp in sp_tracked:
                m_end_sp = self._system_species_mass_kg(sp)
                entry[f"m_{sp}_start_kg"] = float(sp_start[sp])
                entry[f"m_{sp}_end_kg"] = float(m_end_sp)
                entry[f"dm_{sp}_kg"] = float(m_end_sp - sp_start[sp])
            convergence_history.append(entry)
            if self._uses_mass_balanced_injection():
                self._update_mass_balanced_injection(
                    ode,
                    condensate_kg=float(self._cycle_condensate_kg),
                    fuel_burned_kg=fuel_burned_kg,
                )
            elif self._uses_cycle_averaged_injection():
                self._update_cycle_averaged_injection()
            if on_cycle is not None:
                on_cycle(list(convergence_history))

            opt_note = ""
            if timing_opt is not None and opt_cfg is not None:
                # Parallel star map once warmup completes (and again for extra rounds).
                if (
                    use_parallel_map
                    and map_rounds_left > 0
                    and (cycle + 1) >= timing_opt.warmup_cycles
                ):
                    snap = snapshot_hot_start_thermo(self)
                    total_rounds = int(getattr(opt_cfg, "parallel_map_rounds", 1))
                    round_i = total_rounds - map_rounds_left + 1
                    # Coarse → fine: first round uses step_deg (+ multi-radius star);
                    # later rounds refine at fine_step_deg with ±1·step only.
                    coarse = float(opt_cfg.step_deg)
                    fine = float(getattr(opt_cfg, "fine_step_deg", None) or max(coarse * 0.2, 0.5))
                    map_step = coarse if round_i <= 1 else fine
                    multiples = list(getattr(opt_cfg, "star_multiples", None) or [1.0])
                    if round_i > 1:
                        multiples = [1.0]
                    _log(
                        f"  parallel timing map round {round_i}/{total_rounds} "
                        f"(step={map_step:.1f}°) ..."
                    )
                    report = run_parallel_timing_map(
                        cfg,
                        mode=self.mode,
                        ivc_deg=float(ivc),
                        evo_deg=float(evo),
                        hot_start=snap,
                        step_deg=map_step,
                        ivc_min=float(opt_cfg.ivc_min_deg),
                        ivc_max=float(opt_cfg.ivc_max_deg),
                        evo_min=float(opt_cfg.evo_min_deg),
                        evo_max=float(opt_cfg.evo_max_deg),
                        eval_cycles=int(opt_cfg.parallel_eval_cycles),
                        average_cycles=int(opt_cfg.average_cycles),
                        ca_step_deg=float(dtheta),
                        n_workers=opt_cfg.n_workers,
                        objective=opt_objective,
                        progress=_log,
                        multiples=multiples,
                        accept_tol=float(opt_cfg.accept_tol),
                        scatter_k=float(getattr(opt_cfg, "scatter_k", 1.0)),
                        max_eta_scatter=getattr(opt_cfg, "max_eta_scatter", None),
                    )
                    parallel_map_report.append(report)
                    best = report["best"]
                    self._apply_valve_timing(
                        float(best["ivc_deg"]), float(best["evo_deg"]), ode=ode
                    )
                    timing_opt.state.ivc_deg = float(best["ivc_deg"])
                    timing_opt.state.evo_deg = float(best["evo_deg"])
                    timing_opt.state.baseline_mean = float(best.get("eta_mean") or float("nan"))
                    timing_opt.state.baseline_scatter = float(best.get("eta_std") or 0.0)
                    # After maps, serial polish (if enabled) starts from fine step.
                    timing_opt.state.step_deg = fine
                    map_rounds_left -= 1
                    if map_rounds_left <= 0 and not use_serial:
                        timing_opt.state.phase = "done"
                    accepted = bool(report.get("accepted", True))
                    opt_note = (
                        f" | map {'accept' if accepted else 'keep'} {best['label']} "
                        f"IVC={best['ivc_deg']:.1f} deg EVO={best['evo_deg']:.1f} deg "
                        f"eta={float(best['eta_mean']):.4f}"
                    )
                elif use_serial:
                    new_timing = timing_opt.observe(cycle + 1, float(eta_cyc))
                    if new_timing is not None:
                        new_ivc, new_evo = new_timing
                        self._apply_valve_timing(new_ivc, new_evo, ode=ode)
                        opt_note = (
                            f" | timing -> IVC={new_ivc:.1f} deg EVO={new_evo:.1f} deg"
                        )
                    elif timing_opt.state.phase == "done":
                        opt_note = (
                            f" | timing seek done IVC={timing_opt.state.ivc_deg:.1f} deg "
                            f"EVO={timing_opt.state.evo_deg:.1f} deg"
                        )
                    elif cycle + 1 >= timing_opt.warmup_cycles:
                        tag = "eta_b" if opt_objective == "brake_efficiency" else "eta_i"
                        opt_note = (
                            f" | {tag}={100.0 * eta_cyc:.2f}%"
                            if np.isfinite(eta_cyc)
                            else ""
                        )
                elif cycle + 1 >= timing_opt.warmup_cycles and np.isfinite(eta_cyc):
                    tag = "eta_b" if opt_objective == "brake_efficiency" else "eta_i"
                    opt_note = f" | {tag}={100.0 * eta_cyc:.2f}%"

            _log(
                f"  cycle {cycle + 1} done | mass_res={last.mass_rel:.3e} | "
                f"energy_res={last.energy_rel:.3e} | state_diff={max_diff:.3e}"
                + (
                    f" | VE={100.0 * entry.get('ve_mean', float('nan')):.1f}%"
                    if np.isfinite(entry.get("ve_mean", float("nan")))
                    else ""
                )
                + opt_note
                + (" | CONVERGED" if converged and cycle >= 1 else "")
            )
            suppress = (
                timing_opt is not None
                and timing_opt.should_suppress_state_convergence(cycle + 1)
            )
            stop_on_conv = bool(getattr(cfg.numerics, "stop_on_convergence", True))
            if converged and cycle >= 1 and not suppress and stop_on_conv:
                break

        summary = self._build_summary(
            cycles_run=len(residuals),
            converged=converged,
            max_diff=max_diff,
            residuals=residuals,
            intake_events=intake_events,
            exhaust_events=exhaust_events,
        )
        summary["ode_method"] = cfg.numerics.ode_method
        summary["condensate_kg_last_cycle"] = float(self._cycle_condensate_kg)
        summary["condenser_enabled"] = self.condenser is not None
        summary["energy_ports"] = dict(self._cycle_energy_res_parts)
        summary["H_inject_J_last_cycle"] = float(
            self._cycle_energy_res_parts.get("H_inject_J", 0.0)
        )
        summary["H_condensate_J_last_cycle"] = float(
            self._cycle_energy_res_parts.get("H_condensate_J", 0.0)
        )
        summary["Q_wall_loss_J"] = float(
            self._cycle_energy_res_parts.get("Q_wall_loss_J", 0.0)
        )
        summary["Q_condenser_latent_est_J"] = float(
            self._cycle_energy_res_parts.get("Q_condenser_latent_est_J", 0.0)
        )
        summary["dU_J_last_cycle"] = float(self._cycle_energy_res_parts.get("dU_J", 0.0))
        summary["convergence_history"] = convergence_history
        summary["autoignition"] = {
            # True only when config enables L–W and this run uses Wiebe closed-cycle.
            "enabled": self.autoignition_runtime is not None,
            "config_enabled": bool(cfg.autoignition.enabled),
            "model": (
                cfg.autoignition.model if self.autoignition_runtime is not None else None
            ),
            "events": list(self._autoignition_events),
            "n_autoignition": sum(
                1 for e in self._autoignition_events if e.get("autoignition_detected")
            ),
            "histories": {
                str(cid): hist for cid, hist in self._autoignition_histories.items()
            },
        }
        summary["cylinder_heat_transfer"] = {
            "histories": {
                str(cid): hist for cid, hist in self._cylinder_heat_histories.items()
            },
            "convention": (
                "Q_dot_wall_W is heat rate into the gas (Woschni/constant-h); "
                "negative values mean heat loss from the charge to the walls. "
                "Q_wall_J is the cumulative integral of that rate over IVC→EVO."
            ),
        }
        summary["convergence_tol"] = float(cfg.numerics.convergence_rel_tol)
        summary["max_cycles_limit"] = int(max_cycles)
        summary["stop_on_convergence"] = bool(
            getattr(cfg.numerics, "stop_on_convergence", True)
        )
        summary["ca_step_deg"] = float(dtheta)
        # Weak / KPI convergence: state vector may chatter (EM–condenser) while
        # cycle-mean P_im, P_em and η settle. Does not early-stop the cycle loop.
        from noble_loop.convergence import kpi_stability

        kpi_info = kpi_stability(convergence_history)
        summary["kpi_convergence"] = kpi_info
        summary["kpi_converged"] = bool(kpi_info.get("converged"))
        if timing_opt is not None:
            summary["valve_timing_opt"] = {
                "enabled": True,
                "objective": opt_objective,
                "warmup_cycles": timing_opt.warmup_cycles,
                "average_cycles": timing_opt.average_cycles,
                "parallel_map": use_parallel_map,
                "fixed_open_duration": True,
                "final_IVO_deg": float(self.cfg.valves.intake.open_deg),
                "final_IVC_deg": timing_opt.state.ivc_deg,
                "final_EVO_deg": timing_opt.state.evo_deg,
                "final_EVC_deg": float(self.cfg.valves.exhaust.close_deg),
                "phase": timing_opt.state.phase,
                "baseline_eta": timing_opt.state.baseline_mean,
                "history": list(timing_opt.state.history),
                "parallel_maps": parallel_map_report,
            }
        if not converged:
            if summary["kpi_converged"]:
                summary["warning"] = (
                    f"State not converged within {max_cycles} cycles "
                    f"(max rel state diff={max_diff:.3e}, tol={cfg.numerics.convergence_rel_tol}); "
                    "KPI cycle means stable (weak convergence)"
                )
                _log(
                    f"Finished WEAK KPI convergence | cycles={len(residuals)} | "
                    f"{summary['warning']}"
                )
            else:
                summary["warning"] = (
                    f"Did not converge within {max_cycles} cycles "
                    f"(max rel state diff={max_diff:.3e}, tol={cfg.numerics.convergence_rel_tol})"
                )
                _log(
                    f"Finished WITHOUT convergence | cycles={len(residuals)} | "
                    f"{summary['warning']}"
                )
        else:
            _log(
                f"Finished converged | cycles={len(residuals)} | "
                f"condensate={self._cycle_condensate_kg:.4e} kg/cycle"
            )

        try:
            from noble_loop.hot_start import capture_engine_snapshot

            summary["hot_start_snapshot"] = capture_engine_snapshot(self)
        except Exception as exc:  # noqa: BLE001
            _log(f"hot-start snapshot capture skipped: {exc}")

        return SimulationResult(
            cfg=cfg,
            cycles_run=len(residuals),
            converged=converged,
            max_rel_state_diff=float(max_diff),
            residuals=residuals,
            cylinders=self.cylinders,
            intake_manifold_history=self._im_hist,
            exhaust_manifold_history=self._em_hist,
            condenser_history=self._cd_hist if self.condenser is not None else None,
            injection_history=self._inj_hist if self._inj_hist.get("theta") else None,
            boundary_history=self._boundary_hist if self._boundary_hist.get("theta") else None,
            convergence_history=convergence_history,
            summary=summary,
        )

    def _state_vector(self) -> np.ndarray:
        parts: list[float] = []
        for c in self.cylinders:
            parts.extend([c.cv.mass_kg, c.cv.U_J, c.cv.state.P, c.cv.state.T])
        parts.extend(
            [
                self.intake_manifold.mass_kg,
                self.intake_manifold.U_J,
                self.intake_manifold.state.P,
                self.exhaust_manifold.mass_kg,
                self.exhaust_manifold.U_J,
                self.exhaust_manifold.state.P,
            ]
        )
        if self.condenser is not None:
            parts.extend(
                [
                    self.condenser.mass_kg,
                    self.condenser.U_J,
                    self.condenser.state.P,
                ]
            )
        return np.asarray(parts, dtype=float)

    def _system_species_mass_kg(self, species: str) -> float:
        """Total species mass [kg] across all gas-path control volumes."""
        total = 0.0
        for cv in [c.cv for c in self.cylinders]:
            total += float(cv.species_masses().get(species, 0.0))
        total += float(self.intake_manifold.species_masses().get(species, 0.0))
        total += float(self.exhaust_manifold.species_masses().get(species, 0.0))
        if self.condenser is not None:
            total += float(self.condenser.species_masses().get(species, 0.0))
        return total

    def _build_summary(self, **kwargs: Any) -> dict[str, Any]:
        last = kwargs["residuals"][-1]
        trapped = []
        for c in self.cylinders:
            # mass near IVC from history
            ivc = self.cfg.valves.intake.close_deg
            masses = c.history["mass"]
            locals_ = c.history["theta_local"]
            if locals_:
                idx = int(np.argmin(np.abs(np.asarray(locals_) - ivc)))
                trapped.append(masses[idx])
        V_d = self.geometry.displacement_m3
        rho_ref = self.intake_manifold.state.density
        ve = [m / (rho_ref * V_d) for m in trapped] if trapped else []
        fuel_burned = [float(c.fuel_consumed_kg) for c in self.cylinders]
        q_comb = [float(c.heat_release_J) for c in self.cylinders]
        return {
            "mode": self.mode,
            "cycles_run": kwargs["cycles_run"],
            "converged": kwargs["converged"],
            "max_rel_state_diff": kwargs["max_diff"],
            "mass_residual_kg": last.mass_residual_kg,
            "mass_residual_rel": last.mass_rel,
            "energy_residual_J": last.energy_residual_J,
            "energy_residual_rel": last.energy_rel,
            "trapped_mass_kg": trapped,
            "volumetric_efficiency": ve,
            "fuel_consumed_kg_per_cyl": fuel_burned,
            "fuel_consumed_kg_total": float(sum(fuel_burned)),
            "Q_comb_J_per_cyl": q_comb,
            "Q_comb_J_total": float(sum(q_comb)),
            "intake_events_last_cycle": kwargs.get("intake_events"),
            "exhaust_events_last_cycle": kwargs.get("exhaust_events"),
            "speed_rpm": self.cfg.engine.speed_rpm,
            "warning": None,
        }


def build_engine_from_yaml(
    path: str | Path,
    *,
    mode: str = "motored",
) -> Engine:
    return Engine(load_config(path), mode=mode)
