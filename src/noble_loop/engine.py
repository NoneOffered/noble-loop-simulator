"""Four-cylinder gas-exchange engine assembly and time marcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from noble_loop.closed_cycle.base import (
    ClosedCycleModel,
    EngineGeometryView,
    EVOState,
    IVCState,
)
from noble_loop.closed_cycle.motored import MotoredClosedCycleModel
from noble_loop.closed_cycle.wiebe import SimpleWiebeClosedCycleModel
from noble_loop.config import SimulatorConfig, load_config
from noble_loop.convergence import ConvergenceMonitor
from noble_loop.crankshaft import Crankshaft
from noble_loop.cylinder import Cylinder, make_cylinder
from noble_loop.flow import bidirectional_valve_mdot
from noble_loop.geometry import CylinderGeometry
from noble_loop.manifold import ControlVolume
from noble_loop.runner import LumpedRunner
from noble_loop.thermo import ThermoBackend
from noble_loop.valve import CylinderValves, Valve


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
    intake_manifold_history: dict[str, list[float]]
    exhaust_manifold_history: dict[str, list[float]]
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
        self.backend = ThermoBackend(cfg.thermo.mechanism)
        self.geometry = CylinderGeometry.from_config(cfg.geometry)
        self.crank = Crankshaft.from_config(cfg.engine)
        self.crank.validate_firing_order()
        period = cfg.engine.cycle_degrees

        pipes = cfg.pipes
        ht = cfg.heat_transfer
        im_vol = pipes.intake_manifold_volume_m3
        em_vol = pipes.exhaust_manifold_volume_m3
        runner_L = pipes.runner_length_m
        runner_D = pipes.runner_diameter_m
        exh_comp = cfg.thermo.exhaust_composition or cfg.thermo.intake_composition

        self.intake_ambient = ControlVolume.from_TPY(
            "intake_ambient",
            volume_m3=1.0,
            T=cfg.thermo.intake_temperature_K,
            P=cfg.thermo.intake_pressure_Pa,
            Y_or_X=cfg.thermo.intake_composition,
            backend=self.backend,
            basis="mole",
            fixed_boundaries=True,
        )
        self.exhaust_ambient = ControlVolume.from_TPY(
            "exhaust_ambient",
            volume_m3=1.0,
            T=cfg.thermo.exhaust_temperature_K,
            P=cfg.thermo.exhaust_pressure_Pa,
            Y_or_X=exh_comp,
            backend=self.backend,
            basis="mole",
            fixed_boundaries=True,
        )

        self.intake_manifold = ControlVolume.from_TPY(
            "intake_manifold",
            volume_m3=im_vol,
            T=cfg.thermo.intake_temperature_K,
            P=cfg.thermo.intake_pressure_Pa,
            Y_or_X=cfg.thermo.intake_composition,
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

        self.A_intake_boundary = (
            0.25 * np.pi * pipes.intake_boundary_diameter_m**2 * 0.7
        )
        self.A_exhaust_boundary = (
            0.25 * np.pi * pipes.exhaust_boundary_diameter_m**2 * 0.7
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
                composition=cfg.thermo.intake_composition,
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
            )
            self.exhaust_runners[cid] = LumpedRunner(
                f"exhaust_runner_{cid}",
                length_m=runner_L * 0.8,
                diameter_m=runner_D * 0.9,
                roughness_m=pipes.roughness_m,
                minor_loss_K=pipes.minor_loss_K,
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
                fuel_species=cp.fuel_species,
                equivalence_ratio=cp.equivalence_ratio,
                LHV_J_per_kg=cp.LHV_J_per_kg,
                ca_step_deg=min(0.5, cfg.numerics.ca_step_deg),
                heat_transfer_coeff_W_m2K=cfg.heat_transfer.cylinder_h_W_m2K,
                wall_temperature_K=cfg.heat_transfer.cylinder_Tw_K,
            )
        else:
            self.closed_cycle = MotoredClosedCycleModel(
                self.backend,
                ca_step_deg=min(0.5, cfg.numerics.ca_step_deg),
                adiabatic=True,
            )

        self.mode = mode
        self._im_hist: dict[str, list[float]] = {"theta": [], "P": [], "T": [], "mass": []}
        self._em_hist: dict[str, list[float]] = {"theta": [], "P": [], "T": [], "mass": []}
        self._cycle_mass_in = 0.0
        self._cycle_mass_out = 0.0
        self._cycle_energy_res_parts: dict[str, float] = {}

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
        """Update manifolds given per-cylinder (mdot_int_into_cyl, mdot_exh_out_cyl)."""
        # Intake manifold ↔ ambient
        mdot_amb_to_im, _ = bidirectional_valve_mdot(
            self.A_intake_boundary, self.intake_ambient.state, self.intake_manifold.state
        )
        # Exhaust manifold ↔ ambient
        mdot_em_to_amb, _ = bidirectional_valve_mdot(
            self.A_exhaust_boundary, self.exhaust_manifold.state, self.exhaust_ambient.state
        )

        # Aggregate cylinder side for IM
        # mdot_int_into_cyl > 0: IM loses mass to cyl
        im_mdot_out = 0.0
        im_mdot_in = 0.0
        im_h_in = self.intake_manifold.state.h
        im_Y_in = dict(self.intake_manifold.state.Y)
        for cyl, m_i, m_e in cyl_fluxes:
            if m_i > 0:
                im_mdot_out += m_i
            else:
                im_mdot_in += -m_i
                im_h_in = cyl.cv.state.h
                im_Y_in = dict(cyl.cv.state.Y)

        if mdot_amb_to_im > 0:
            im_mdot_in += mdot_amb_to_im
            im_h_in = self.intake_ambient.state.h
            im_Y_in = dict(self.intake_ambient.state.Y)
        else:
            im_mdot_out += -mdot_amb_to_im

        self.intake_manifold.apply_flux(
            dt, mdot_in=im_mdot_in, h_in=im_h_in, Y_in=im_Y_in, mdot_out=im_mdot_out
        )
        self._cycle_mass_in += max(mdot_amb_to_im, 0.0) * dt
        self._cycle_mass_out += max(-mdot_amb_to_im, 0.0) * dt

        # Exhaust manifold
        em_mdot_in = 0.0
        em_mdot_out = 0.0
        em_h_in = self.exhaust_manifold.state.h
        em_Y_in = dict(self.exhaust_manifold.state.Y)
        for cyl, m_i, m_e in cyl_fluxes:
            if m_e > 0:
                em_mdot_in += m_e
                em_h_in = cyl.cv.state.h
                em_Y_in = dict(cyl.cv.state.Y)
            else:
                em_mdot_out += -m_e

        if mdot_em_to_amb > 0:
            em_mdot_out += mdot_em_to_amb
        else:
            em_mdot_in += -mdot_em_to_amb
            em_h_in = self.exhaust_ambient.state.h
            em_Y_in = dict(self.exhaust_ambient.state.Y)

        self.exhaust_manifold.apply_flux(
            dt, mdot_in=em_mdot_in, h_in=em_h_in, Y_in=em_Y_in, mdot_out=em_mdot_out
        )
        self._cycle_mass_out += max(mdot_em_to_amb, 0.0) * dt
        self._cycle_mass_in += max(-mdot_em_to_amb, 0.0) * dt

    def run(
        self,
        *,
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        record_last_cycle_only: bool = True,
    ) -> SimulationResult:
        cfg = self.cfg
        max_cycles = max_cycles or cfg.numerics.max_cycles
        dtheta = ca_step_deg or cfg.numerics.ca_step_deg
        omega_deg_s = cfg.engine.speed_rpm * 360.0 / 60.0
        dt = dtheta / omega_deg_s
        period = cfg.engine.cycle_degrees
        ivc = cfg.valves.intake.close_deg
        evo = cfg.valves.exhaust.open_deg

        monitor = ConvergenceMonitor(tol=cfg.numerics.convergence_rel_tol)
        residuals: list[CycleResiduals] = []
        converged = False
        max_diff = np.inf

        for cycle in range(max_cycles):
            for cyl in self.cylinders:
                if record_last_cycle_only:
                    cyl.clear_history()
                cyl.cv.reset_accumulators()
                # Do not clear closed_pending / ivc_latched: IVC→EVO crosses 720°.
            self.intake_manifold.reset_accumulators()
            self.exhaust_manifold.reset_accumulators()
            self._im_hist = {"theta": [], "P": [], "T": [], "mass": []}
            self._em_hist = {"theta": [], "P": [], "T": [], "mass": []}
            self._cycle_mass_in = 0.0
            self._cycle_mass_out = 0.0

            m_cyl_start = sum(c.cv.mass_kg for c in self.cylinders)
            m_im_start = self.intake_manifold.mass_kg
            m_em_start = self.exhaust_manifold.mass_kg
            U_start = (
                sum(c.cv.U_J for c in self.cylinders)
                + self.intake_manifold.U_J
                + self.exhaust_manifold.U_J
            )

            n_steps = int(round(period / dtheta))
            prev_locals = {
                c.cylinder_id: float(self.crank.local_angle(c.cylinder_id, 0.0))
                for c in self.cylinders
            }

            intake_events = 0
            exhaust_events = 0

            for step in range(n_steps):
                theta_g = step * dtheta
                cyl_fluxes: list[tuple[Cylinder, float, float]] = []

                for cyl in self.cylinders:
                    local = float(self.crank.local_angle(cyl.cylinder_id, theta_g))
                    prev = prev_locals[cyl.cylinder_id]

                    # IVC crossing → run closed cycle, hold pending until EVO
                    if _crossed(prev, local, ivc) and not cyl.ivc_latched:
                        # Ensure volume at IVC
                        cyl.set_volume(ivc)
                        evo_state = self.closed_cycle.integrate(self._ivc_state(cyl))
                        cyl.closed_pending = evo_state
                        cyl.ivc_latched = True
                        intake_events += 1  # IVC counts as end of intake event

                    # EVO crossing → apply pending closed-cycle result
                    if _crossed(prev, local, evo):
                        if cyl.closed_pending is not None:
                            self._apply_evo(cyl, cyl.closed_pending)  # type: ignore[arg-type]
                            exhaust_events += 1
                        cyl.ivc_latched = False
                        cyl.evo_applied = True
                        cyl.closed_pending = None

                    closed = _in_closed_period(local, ivc, evo)
                    mdot_i, mdot_e = 0.0, 0.0
                    if closed:
                        # Valves closed: piston work only. Adapter overwrites at EVO.
                        V_new = cyl.volume_at_local(local)
                        dV_dtheta = cyl.dV_dtheta_deg(local)
                        dV_dt = dV_dtheta * (dtheta / dt)
                        cyl.cv.apply_flux(
                            dt,
                            mdot_in=0.0,
                            h_in=cyl.cv.state.h,
                            Y_in=cyl.cv.Y,
                            mdot_out=0.0,
                            dV_dt=dV_dt,
                        )
                        cyl.cv.volume_m3 = V_new
                        cyl.cv.refresh_state()
                    else:
                        mdot_i, mdot_e = self._step_cylinder_open(cyl, local, dt, dtheta)

                    cyl.record(theta_g, local, mdot_i, mdot_e)
                    cyl_fluxes.append((cyl, mdot_i, mdot_e))
                    prev_locals[cyl.cylinder_id] = local

                self._step_manifolds(dt, cyl_fluxes)
                self._im_hist["theta"].append(theta_g)
                self._im_hist["P"].append(self.intake_manifold.state.P)
                self._im_hist["T"].append(self.intake_manifold.state.T)
                self._im_hist["mass"].append(self.intake_manifold.mass_kg)
                self._em_hist["theta"].append(theta_g)
                self._em_hist["P"].append(self.exhaust_manifold.state.P)
                self._em_hist["T"].append(self.exhaust_manifold.state.T)
                self._em_hist["mass"].append(self.exhaust_manifold.mass_kg)

            # Cycle conservation
            m_end = (
                sum(c.cv.mass_kg for c in self.cylinders)
                + self.intake_manifold.mass_kg
                + self.exhaust_manifold.mass_kg
            )
            m_start = m_cyl_start + m_im_start + m_em_start
            accumulation = m_end - m_start
            net_in = self._cycle_mass_in - self._cycle_mass_out
            mass_residual = accumulation - net_in

            U_end = (
                sum(c.cv.U_J for c in self.cylinders)
                + self.intake_manifold.U_J
                + self.exhaust_manifold.U_J
            )
            # Energy residual: ΔU − (H_in − H_out + Q − W_pistons_on_gas)
            # Accumulators on CVs store work_J as −P dV on gas and heat into gas
            H_net = 0.0
            Q_net = 0.0
            W_net = 0.0
            for cv in (
                [c.cv for c in self.cylinders]
                + [self.intake_manifold, self.exhaust_manifold]
            ):
                H_net += cv.enthalpy_in_J - cv.enthalpy_out_J
                Q_net += cv.heat_J
                W_net += cv.work_J
            # Closed-cycle energy is internal to cylinders (already in U via apply)
            W_closed = sum(c.indicated_work_closed_J for c in self.cylinders)
            # indicated_work is on piston (+∫P dV); gas received −that during closed
            # but we applied EVO U directly so W_closed is not in cv.work_J
            energy_residual = (U_end - U_start) - (H_net + Q_net + W_net)
            # Scale for relative: enthalpy throughput + |W| + |Q|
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
            if converged and cycle >= 1:
                break

            # Reset closed work tally each cycle after recording (kept in summary)
            for c in self.cylinders:
                c.indicated_work_closed_J = 0.0

        summary = self._build_summary(
            cycles_run=len(residuals),
            converged=converged,
            max_diff=max_diff,
            residuals=residuals,
            intake_events=intake_events,
            exhaust_events=exhaust_events,
        )
        if not converged:
            summary["warning"] = (
                f"Did not converge within {max_cycles} cycles "
                f"(max rel state diff={max_diff:.3e}, tol={cfg.numerics.convergence_rel_tol})"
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
        rho_ref = self.intake_ambient.state.density
        ve = [m / (rho_ref * V_d) for m in trapped] if trapped else []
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
