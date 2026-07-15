"""Four-cylinder gas-exchange engine assembly and time marcher."""

from __future__ import annotations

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
from noble_loop.closed_cycle.wiebe import SimpleWiebeClosedCycleModel
from noble_loop.condenser import CondenserModel
from noble_loop.config import SimulatorConfig, load_config
from noble_loop.convergence import ConvergenceMonitor
from noble_loop.crankshaft import Crankshaft
from noble_loop.cylinder import Cylinder, make_cylinder
from noble_loop.flow import bidirectional_valve_mdot
from noble_loop.geometry import CylinderGeometry
from noble_loop.injection import (
    InjectorRuntime,
    build_tracked_species,
    injectant_enthalpy,
    resolve_mechanism_path,
)
from noble_loop.manifold import ControlVolume
from noble_loop.ode_system import GasExchangeODE, OdeNumerics
from noble_loop.runner import LumpedRunner
from noble_loop.thermo import ThermoBackend
from noble_loop.valve import CylinderValves, Valve

# Mass O2 / mass H2 for 2 H2 + O2 → 2 H2O
_O2_PER_H2_MASS = 8.0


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
        for inj in cfg.injections:
            comp = self._normalize_comp(inj.composition)
            comps_for_track.append(comp)
            Y, h = injectant_enthalpy(
                self.backend,
                comp,
                temperature_K=inj.temperature_K,
                pressure_Pa=cfg.thermo.intake_pressure_Pa,
                basis=inj.basis,
            )
            self.injector_runtime.append(
                InjectorRuntime(
                    id=inj.id,
                    target=inj.target,
                    enabled=inj.enabled,
                    Y=Y,
                    h_J_per_kg=h,
                    mdot_kg_s=inj.mdot_kg_s,
                    pulse_mass_kg=inj.pulse_mass_kg,
                    pulse_start_deg=inj.pulse_start_deg,
                    pulse_duration_deg=inj.pulse_duration_deg,
                    angle_basis=inj.angle_basis,
                )
            )
        if cfg.stoich_injection:
            self._enforce_stoich_h2_o2()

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
        self.condenser_model = CondenserModel(
            water_species=cd.water_species,
            time_constant_s=cd.time_constant_s,
            efficiency=cd.efficiency,
            wall_temperature_K=cd.Tw_K,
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
            cp = cfg.combustion_placeholder
            self.closed_cycle = SimpleWiebeClosedCycleModel(
                self.backend,
                wiebe_a=cp.wiebe_a,
                wiebe_m=cp.wiebe_m,
                start_of_combustion_deg=cp.start_of_combustion_deg,
                duration_deg=cp.duration_deg,
                combustion_efficiency=cp.combustion_efficiency,
                fuel_species=cp.fuel_species,
                equivalence_ratio=cp.equivalence_ratio,
                LHV_J_per_kg=cp.LHV_J_per_kg,
                stoichiometric_AFR=cp.stoichiometric_AFR,
                ca_step_deg=max(1.0, cfg.numerics.ca_step_deg),
                heat_transfer_coeff_W_m2K=cfg.heat_transfer.cylinder_h_W_m2K,
                wall_temperature_K=cfg.heat_transfer.cylinder_Tw_K,
            )
        else:
            self.closed_cycle = MotoredClosedCycleModel(
                self.backend,
                ca_step_deg=max(1.0, cfg.numerics.ca_step_deg),
                adiabatic=True,
            )

        self.mode = mode
        self._im_hist = self._empty_manifold_hist()
        self._em_hist = self._empty_manifold_hist()
        self._cd_hist = self._empty_manifold_hist()
        self._cd_hist["mdot_condensate"] = []
        self._inj_hist = self._empty_injection_hist()
        self._cycle_mass_in = 0.0
        self._cycle_mass_out = 0.0
        self._cycle_condensate_kg = 0.0
        self._cycle_energy_res_parts: dict[str, float] = {}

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

    def _enforce_stoich_h2_o2(self) -> None:
        """Force intake-manifold O2 injector ṁ = 8 × Σ H2 ṁ (stoich mass)."""
        h2_list = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled
            and inj.target == "intake_manifold"
            and float(inj.Y.get("H2", 0.0)) > 0.9
        ]
        o2_list = [
            i
            for i, inj in enumerate(self.injector_runtime)
            if inj.enabled
            and inj.target == "intake_manifold"
            and float(inj.Y.get("O2", 0.0)) > 0.9
        ]
        if not h2_list:
            return
        m_h2 = sum(self.injector_runtime[i].mdot_kg_s for i in h2_list)
        p_h2 = sum(self.injector_runtime[i].pulse_mass_kg for i in h2_list)
        m_o2 = _O2_PER_H2_MASS * m_h2
        p_o2 = _O2_PER_H2_MASS * p_h2
        if not o2_list:
            ref = self.injector_runtime[h2_list[0]]
            Y, h = injectant_enthalpy(
                self.backend,
                {"O2": 1.0},
                temperature_K=300.0,
                pressure_Pa=self.cfg.thermo.intake_pressure_Pa,
                basis="mole",
            )
            self.injector_runtime.append(
                InjectorRuntime(
                    id="o2_stoich_auto",
                    target="intake_manifold",
                    enabled=True,
                    Y=Y,
                    h_J_per_kg=h,
                    mdot_kg_s=m_o2,
                    pulse_mass_kg=p_o2,
                    pulse_start_deg=ref.pulse_start_deg,
                    pulse_duration_deg=ref.pulse_duration_deg,
                    angle_basis=ref.angle_basis,
                )
            )
            return
        # Put all stoich O2 on the first O2 injector; disable extras
        i0 = o2_list[0]
        self.injector_runtime[i0] = replace(
            self.injector_runtime[i0],
            mdot_kg_s=m_o2,
            pulse_mass_kg=p_o2,
            enabled=True,
        )
        for i in o2_list[1:]:
            self.injector_runtime[i] = replace(
                self.injector_runtime[i], enabled=False, mdot_kg_s=0.0, pulse_mass_kg=0.0
            )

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
        # Soft check: recovered P should be near reported
        if abs(cyl.cv.state.P - evo.pressure_Pa) / max(evo.pressure_Pa, 1.0) > 0.05:
            # Prefer conserved (ρ,u,Y); log via diagnostic field
            evo.diagnostic_limits["P_mismatch"] = float(cyl.cv.state.P - evo.pressure_Pa)
        cyl.indicated_work_closed_J += evo.indicated_work_J
        cyl.fuel_consumed_kg += evo.fuel_consumed_kg
        q = float((evo.diagnostic_limits or {}).get("Q_comb_J", 0.0) or 0.0)
        cyl.heat_release_J += q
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
        progress: Callable[[str], None] | None = None,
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
            intake_runners=self.intake_runners,
            exhaust_runners=self.exhaust_runners,
            condenser_model=self.condenser_model,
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

        for cycle in range(max_cycles):
            _log(f"Cycle {cycle + 1}/{max_cycles} …")
            for cyl in self.cylinders:
                if record_last_cycle_only:
                    cyl.clear_history()
                cyl.cv.reset_accumulators()
                cyl.indicated_work_closed_J = 0.0
                cyl.fuel_consumed_kg = 0.0
                cyl.heat_release_J = 0.0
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
            self._cycle_mass_in = 0.0
            self._cycle_mass_out = 0.0
            self._cycle_condensate_kg = 0.0

            m_cyl_start = sum(c.cv.mass_kg for c in self.cylinders)
            m_im_start = self.intake_manifold.mass_kg
            m_em_start = self.exhaust_manifold.mass_kg
            m_cd_start = self.condenser.mass_kg if self.condenser is not None else 0.0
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
                        cyl.closed_pending = self.closed_cycle.integrate(self._ivc_state(cyl))
                        traj = getattr(self.closed_cycle, "last_trajectory", None)
                        if traj:
                            cyl.closed_trajectory = {}
                            for k, v in traj.items():
                                if k == "Y":
                                    cyl.closed_trajectory[k] = [dict(item) for item in v]
                                else:
                                    cyl.closed_trajectory[k] = list(v)
                        else:
                            cyl.closed_trajectory = None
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
                m_inj0 = sum(ode.last_injection_mdot.values())

                ode.advance(t0, t1, theta_g, ode_num)

                m_c1 = ode.last_condensate_mdot
                m_inj1 = sum(ode.last_injection_mdot.values())
                m_cond = 0.5 * (m_c0 + m_c1)
                m_inj = 0.5 * (m_inj0 + m_inj1)
                # Closed loop: injectant in, condensate out (recycle is internal)
                self._cycle_mass_in += max(m_inj, 0.0) * dt
                self._cycle_mass_out += max(m_cond, 0.0) * dt
                self._cycle_condensate_kg += max(m_cond, 0.0) * dt

                theta_rec = theta_next % period
                for cyl in self.cylinders:
                    local_e = float(self.crank.local_angle(cyl.cylinder_id, theta_next))
                    mi, me = ode.last_mdot[cyl.cylinder_id]
                    cyl.record(theta_rec, local_e, mi, me, ivc_deg=ivc, evo_deg=evo)

                self._im_hist["theta"].append(theta_rec)
                self._im_hist["P"].append(self.intake_manifold.state.P)
                self._im_hist["T"].append(self.intake_manifold.state.T)
                self._im_hist["mass"].append(self.intake_manifold.mass_kg)
                Y_im = self.intake_manifold.state.Y
                for sp in self.tracked_species:
                    self._im_hist["Y"][sp].append(float(Y_im.get(sp, 0.0)))
                self._em_hist["theta"].append(theta_rec)
                self._em_hist["P"].append(self.exhaust_manifold.state.P)
                self._em_hist["T"].append(self.exhaust_manifold.state.T)
                self._em_hist["mass"].append(self.exhaust_manifold.mass_kg)
                Y_em = self.exhaust_manifold.state.Y
                for sp in self.tracked_species:
                    self._em_hist["Y"][sp].append(float(Y_em.get(sp, 0.0)))
                if self.condenser is not None:
                    self._cd_hist["theta"].append(theta_rec)
                    self._cd_hist["P"].append(self.condenser.state.P)
                    self._cd_hist["T"].append(self.condenser.state.T)
                    self._cd_hist["mass"].append(self.condenser.mass_kg)
                    self._cd_hist["mdot_condensate"].append(float(ode.last_condensate_mdot))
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
            h_out_est = 4186.0 * max(self.cfg.condenser.Tw_K - 273.15, 0.0)  # liquid drain
            H_net = self._cycle_mass_in * h_in_est - self._cycle_mass_out * h_out_est
            W_closed = sum(c.indicated_work_closed_J for c in self.cylinders)
            energy_residual = (U_end - U_start) - (H_net + Q_net + W_net)
            energy_scale = max(abs(H_net) + abs(Q_net) + abs(W_net) + abs(W_closed), 1.0)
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
            }
            if self.condenser is not None and self._cd_hist.get("P"):
                entry["P_cd_mean_bar"] = _mean(self._cd_hist, "P") / 1e5
                entry["T_cd_mean_K"] = _mean(self._cd_hist, "T")
            # Cylinder cycle-mean pressures (convergence of firing bank)
            for cyl in self.cylinders:
                entry[f"P_cyl{cyl.cylinder_id}_mean_bar"] = (
                    float(np.mean(cyl.history["P"])) / 1e5 if cyl.history.get("P") else float("nan")
                )
            convergence_history.append(entry)
            _log(
                f"  cycle {cycle + 1} done | mass_res={last.mass_rel:.3e} | "
                f"energy_res={last.energy_rel:.3e} | state_diff={max_diff:.3e}"
                + (" | CONVERGED" if converged and cycle >= 1 else "")
            )
            if converged and cycle >= 1:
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
        summary["convergence_history"] = convergence_history
        summary["convergence_tol"] = float(cfg.numerics.convergence_rel_tol)
        if not converged:
            summary["warning"] = (
                f"Did not converge within {max_cycles} cycles "
                f"(max rel state diff={max_diff:.3e}, tol={cfg.numerics.convergence_rel_tol})"
            )
            _log(f"Finished WITHOUT convergence | cycles={len(residuals)} | {summary['warning']}")
        else:
            _log(
                f"Finished converged | cycles={len(residuals)} | "
                f"condensate={self._cycle_condensate_kg:.4e} kg/cycle"
            )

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
