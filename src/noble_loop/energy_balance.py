"""Cycle energy ledger and Sankey payloads for the closed noble-loop engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from noble_loop.engine import SimulationResult


def _pos(x: float) -> float:
    return float(x) if float(x) > 0.0 else 0.0


def _finite(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return v


def build_energy_ledger(
    *,
    performance: dict[str, Any],
    mass_flow: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """First-law / performance ledger for the last cycle [J/cycle].

    ``Q_released − W_indicated`` is split into measured wall heat, condenser
    latent estimate, inventory ``ΔU`` (when positive), and a residual ``other``.
    """
    summary = summary or {}
    mass_flow = mass_flow or {}
    ports = summary.get("energy_ports") if isinstance(summary.get("energy_ports"), dict) else {}

    Q_fuel = _finite(performance.get("Q_fuel_J_cycle"))
    Q_released = _finite(performance.get("Q_released_J_cycle"))
    W_ind = _finite(performance.get("indicated_work_J_total"))
    W_closed = _finite(performance.get("closed_cycle_work_J_total"))
    W_pump = _finite(performance.get("pumping_work_J_total"))
    cycle_rate = _finite(performance.get("cycle_rate_Hz"), 1.0)
    if cycle_rate <= 0.0:
        cycle_rate = 1.0
    P_fric_W = _finite(performance.get("friction_power_W"))
    W_fric = P_fric_W / cycle_rate
    if "brake_power_W" in performance:
        W_brake = _finite(performance["brake_power_W"]) / cycle_rate
    else:
        W_brake = W_ind - W_fric
    if "electric_power_est_kW" in performance:
        W_elec = _finite(performance["electric_power_est_kW"]) * 1000.0 / cycle_rate
    else:
        eta_g = _finite(performance.get("assumed_eta_generator"), 0.95)
        W_elec = eta_g * W_brake

    m_in = _finite(mass_flow.get("system_mass_in_kg"))
    m_out = _finite(mass_flow.get("system_mass_out_kg"))

    H_inject = _finite(
        summary.get("H_inject_J_last_cycle"),
        default=_finite(ports.get("H_inject_J")),
    )
    H_condensate = _finite(
        summary.get("H_condensate_J_last_cycle"),
        default=_finite(ports.get("H_condensate_J")),
    )
    H_net = _finite(summary.get("H_net_J_last_cycle"), default=_finite(ports.get("H_net_est_J")))
    if H_inject == 0.0 and H_condensate == 0.0 and abs(H_net) > 0.0:
        H_inject = _pos(H_net)
        H_condensate = _pos(-H_net)

    energy_residual = _finite(
        summary.get("energy_residual_J"),
        default=_finite(ports.get("energy_residual_J"), default=_finite(summary.get("energy_residual_J_last"))),
    )
    dU = _finite(summary.get("dU_J_last_cycle"), default=_finite(ports.get("dU_J")))

    Q_wall_loss = _finite(
        summary.get("Q_wall_loss_J"),
        default=_finite(ports.get("Q_wall_loss_J"), default=_finite(performance.get("Q_wall_loss_J"))),
    )
    Q_wall_into = _finite(ports.get("Q_wall_into_gas_J"), default=-Q_wall_loss)
    Q_condenser = _finite(
        summary.get("Q_condenser_latent_est_J"),
        default=_finite(
            ports.get("Q_condenser_latent_est_J"),
            default=_finite(performance.get("Q_condenser_latent_est_J")),
        ),
    )

    Q_incomplete = _pos(Q_fuel - Q_released)
    Q_unresolved = _pos(Q_released - W_ind)
    # Partition unresolved into identifiable sinks (non-negative, sum = Q_unresolved)
    rem = Q_unresolved
    Q_wall_alloc = min(_pos(Q_wall_loss), rem)
    rem = _pos(rem - Q_wall_alloc)
    Q_cond_alloc = min(_pos(Q_condenser), rem)
    rem = _pos(rem - Q_cond_alloc)
    Q_dU_alloc = min(_pos(dU), rem)  # only inventory growth absorbs heat-release share
    rem = _pos(rem - Q_dU_alloc)
    Q_other = rem

    W_pump_loss = _pos(-W_pump)
    W_gen_loss = _pos(W_brake - W_elec)

    rows = [
        {"term": "Q_fuel_LHV", "value_J": Q_fuel, "role": "source", "notes": "m_burned × LHV"},
        {
            "term": "Q_released",
            "value_J": Q_released,
            "role": "source",
            "notes": "η_c · m_burned · LHV (heat deposited bookkeeping)",
        },
        {
            "term": "Q_incomplete_combustion",
            "value_J": Q_incomplete,
            "role": "loss",
            "notes": "Q_fuel − Q_released",
        },
        {"term": "W_indicated", "value_J": W_ind, "role": "work", "notes": "∮ P dV"},
        {
            "term": "Q_wall_loss",
            "value_J": Q_wall_alloc,
            "role": "loss",
            "notes": "closed-cycle Woschni heat from charge → walls (measured)",
        },
        {
            "term": "Q_condenser_latent_est",
            "value_J": Q_cond_alloc,
            "role": "loss",
            "notes": "m_condensate × h_fg (≈2.257 MJ/kg) — coolant heat of condensation estimate",
        },
        {
            "term": "dU_inventory",
            "value_J": Q_dU_alloc,
            "role": "storage",
            "notes": "positive ΔU share of Q_released − W_ind (loop inventory growth)",
        },
        {
            "term": "Q_other",
            "value_J": Q_other,
            "role": "residual",
            "notes": "remainder of Q_released − W_ind after wall / condenser / ΔU",
        },
        {
            "term": "W_closed_cycle",
            "value_J": W_closed,
            "role": "work",
            "notes": "IVC→EVO closed work",
        },
        {
            "term": "W_pumping",
            "value_J": W_pump,
            "role": "work",
            "notes": "signed gas-exchange work (negative = loss)",
        },
        {"term": "W_friction", "value_J": W_fric, "role": "loss", "notes": "FMEP model"},
        {"term": "W_brake", "value_J": W_brake, "role": "work", "notes": "W_ind − W_friction"},
        {
            "term": "W_electric",
            "value_J": W_elec,
            "role": "work",
            "notes": "η_generator · W_brake",
        },
        {
            "term": "W_generator_loss",
            "value_J": W_gen_loss,
            "role": "loss",
            "notes": "W_brake − W_electric",
        },
        {
            "term": "Q_unresolved_after_indicated",
            "value_J": Q_unresolved,
            "role": "residual",
            "notes": "Q_released − W_ind (= wall + condenser + ΔU + other)",
        },
        {
            "term": "energy_residual_cycle",
            "value_J": energy_residual,
            "role": "residual",
            "notes": "ΔU − (H_net + Q_net + W_net) first-law check",
        },
        {
            "term": "H_inject",
            "value_J": H_inject,
            "role": "port",
            "notes": "injectant enthalpy in (Cantera absolute reference)",
        },
        {
            "term": "H_condensate",
            "value_J": H_condensate,
            "role": "port",
            "notes": "condensate enthalpy out with vapour reference (absolute)",
        },
        {
            "term": "dU_measured",
            "value_J": dU,
            "role": "storage",
            "notes": "U_end − U_start over last cycle (all CVs)",
        },
        {
            "term": "Q_wall_into_gas_measured",
            "value_J": Q_wall_into,
            "role": "meta",
            "notes": "∑ wall_heat_transfer_J (into gas; typically negative)",
        },
        {
            "term": "system_mass_in_kg",
            "value_J": m_in,
            "role": "meta",
            "notes": "mass companion [kg/cycle]",
        },
        {
            "term": "system_mass_out_kg",
            "value_J": m_out,
            "role": "meta",
            "notes": "mass companion [kg/cycle]",
        },
    ]

    return {
        "basis": "J_per_cycle",
        "cycle_rate_Hz": cycle_rate,
        "speed_rpm": _finite(performance.get("speed_rpm")),
        "eta_indicated_thermal": _finite(performance.get("eta_indicated_thermal")),
        "eta_brake_thermal": _finite(performance.get("eta_brake_thermal")),
        "Q_fuel_J": Q_fuel,
        "Q_released_J": Q_released,
        "Q_incomplete_J": Q_incomplete,
        "W_indicated_J": W_ind,
        "W_closed_J": W_closed,
        "W_pumping_J": W_pump,
        "W_pumping_loss_J": W_pump_loss,
        "W_friction_J": W_fric,
        "W_brake_J": W_brake,
        "W_electric_J": W_elec,
        "W_generator_loss_J": W_gen_loss,
        "Q_unresolved_J": Q_unresolved,
        "Q_wall_loss_J": Q_wall_alloc,
        "Q_wall_loss_measured_J": Q_wall_loss,
        "Q_wall_into_gas_J": Q_wall_into,
        "Q_condenser_latent_est_J": Q_cond_alloc,
        "Q_condenser_latent_measured_J": Q_condenser,
        "dU_J": dU,
        "dU_alloc_J": Q_dU_alloc,
        "Q_other_J": Q_other,
        "energy_residual_J": energy_residual,
        "H_inject_J": H_inject,
        "H_condensate_J": H_condensate,
        "rows": rows,
        "interpretation": {
            "cascade": (
                "Q_fuel → Q_released (+ incomplete) → W_indicated + wall HT + "
                "condenser latent + ΔU + other → W_brake (+ friction) → W_electric"
            ),
            "wall_heat": (
                "Q_wall_loss is the closed-cycle Woschni integral (−∑Q_into_gas), "
                "allocated into the Q_released − W_indicated split."
            ),
            "condenser": (
                "Q_condenser_latent_est = m_condensate × 2.257 MJ/kg (heat of vaporisation). "
                "Absolute Cantera H_condensate is listed separately for first-law checks."
            ),
            "other": (
                "Q_other is whatever remains of Q_released − W_ind after wall, condenser, "
                "and positive ΔU — open-period HT, reference mismatch, bookkeeping."
            ),
        },
    }


def build_energy_sankey(ledger: dict[str, Any]) -> dict[str, Any]:
    """Plotly-ready Sankey ``{nodes, links}`` for the fuel → shaft cascade.

    Link values are forced non-negative and node-wise conserved so Plotly can
    render (negative brake / friction > indicated used to over-count outflows).
    """
    Q_fuel = _pos(ledger.get("Q_fuel_J", 0.0))
    Q_released = _pos(ledger.get("Q_released_J", 0.0))
    Q_incomplete = _pos(ledger.get("Q_incomplete_J", 0.0))
    W_ind = _pos(ledger.get("W_indicated_J", 0.0))
    W_fric_raw = _pos(ledger.get("W_friction_J", 0.0))
    W_brake_signed = _finite(ledger.get("W_brake_J"), 0.0)
    W_elec_signed = _finite(ledger.get("W_electric_J"), 0.0)

    Q_wall = _pos(ledger.get("Q_wall_loss_J", 0.0))
    Q_cond = _pos(ledger.get("Q_condenser_latent_est_J", 0.0))
    Q_dU = _pos(ledger.get("dU_alloc_J", 0.0))
    Q_other = _pos(ledger.get("Q_other_J", 0.0))
    Q_unresolved = _pos(ledger.get("Q_unresolved_J", 0.0))

    if Q_fuel <= 0.0 and Q_released > 0.0:
        Q_fuel = Q_released + Q_incomplete

    # Conserving indicated split: friction + brake = indicated (both ≥ 0)
    if W_ind <= 1e-9:
        W_fric = 0.0
        W_brake = 0.0
        W_elec = 0.0
        W_gen_loss = 0.0
    elif W_brake_signed <= 0.0 or W_fric_raw >= W_ind:
        W_fric = W_ind
        W_brake = 0.0
        W_elec = 0.0
        W_gen_loss = 0.0
    else:
        W_fric = min(W_fric_raw, W_ind)
        W_brake = _pos(W_ind - W_fric)
        if W_elec_signed <= 0.0:
            W_elec = 0.0
            W_gen_loss = W_brake
        else:
            W_elec = min(_pos(W_elec_signed), W_brake)
            W_gen_loss = _pos(W_brake - W_elec)

    # Heat-released split must conserve
    if Q_released > 1e-9:
        to_ind = min(W_ind, Q_released)
        rem = _pos(Q_released - to_ind)
        # Prefer ledger partition; rescale if it does not match rem
        parts = [Q_wall, Q_cond, Q_dU, Q_other]
        part_sum = sum(parts)
        if rem <= 1e-9:
            Q_wall = Q_cond = Q_dU = Q_other = 0.0
        elif part_sum <= 1e-9:
            Q_other = rem
            Q_wall = Q_cond = Q_dU = 0.0
        elif abs(part_sum - rem) > 1e-6 * max(rem, 1.0):
            scale = rem / part_sum
            Q_wall *= scale
            Q_cond *= scale
            Q_dU *= scale
            Q_other *= scale
        else:
            # Absorb float dust into other
            Q_other = _pos(rem - Q_wall - Q_cond - Q_dU)
    else:
        to_ind = 0.0
        Q_wall = Q_cond = Q_dU = Q_other = 0.0

    labels = [
        "Fuel chemical (LHV)",
        "Heat released",
        "Incomplete combustion",
        "Indicated work",
        "Cylinder wall heat",
        "Condenser (latent est.)",
        "Inventory dU",
        "Other / bookkeeping",
        "Friction",
        "Brake work",
        "Generator loss",
        "Electric output",
    ]
    colors = [
        "#7d3c98",
        "#c0392b",
        "#95a5a6",
        "#2471a3",
        "#e67e22",
        "#2980b9",
        "#8e44ad",
        "#a04000",
        "#7f8c8d",
        "#1e8449",
        "#bdc3c7",
        "#117a65",
    ]

    def link(src: int, tgt: int, value: float, label: str, color: str) -> dict[str, Any] | None:
        if value <= 1e-9:
            return None
        return {
            "source": src,
            "target": tgt,
            "value": float(value),
            "label": label,
            "color": color,
        }

    links: list[dict[str, Any]] = []
    for L in (
        link(0, 1, min(Q_released, Q_fuel) if Q_fuel > 0 else Q_released, "eta_c * Q_fuel", "rgba(192,57,43,0.45)"),
        link(0, 2, Q_incomplete, "(1-eta_c)*Q_fuel", "rgba(149,163,166,0.45)"),
        link(1, 3, to_ind, "oint P dV", "rgba(36,113,163,0.45)"),
        link(1, 4, Q_wall, "Woschni wall HT", "rgba(230,126,34,0.45)"),
        link(1, 5, Q_cond, "m_cond * h_fg", "rgba(41,128,185,0.45)"),
        link(1, 6, Q_dU, "inventory growth", "rgba(142,68,173,0.40)"),
        link(1, 7, Q_other, "Q_rel - W_ind - resolved", "rgba(160,64,0,0.40)"),
        link(3, 8, W_fric, "FMEP", "rgba(127,140,141,0.45)"),
        link(3, 9, W_brake, "W_ind - FMEP", "rgba(30,132,73,0.45)"),
        link(9, 10, W_gen_loss, "(1-eta_g)*W_b", "rgba(189,195,199,0.45)"),
        link(9, 11, W_elec, "eta_g * W_b", "rgba(17,122,101,0.50)"),
    ):
        if L is not None:
            links.append(L)

    return {
        "chart_id": "NL-CH-24",
        "title": "Energy balance (last cycle)",
        "unit": "J/cycle",
        "unit_display": "kJ/cycle",
        "scale": 1e-3,
        "nodes": [{"label": lab, "color": col} for lab, col in zip(labels, colors)],
        "links": links,
        "notes": {
            **(ledger.get("interpretation") or {}),
            "sankey_note": (
                "Heat released splits to indicated work, cylinder wall heat, condenser "
                "latent estimate, inventory ΔU, and residual other. Friction / brake follow indicated."
            ),
            "Q_unresolved_J": Q_unresolved,
        },
    }


def build_energy_balance_payload(
    result: SimulationResult,
    *,
    performance: dict[str, Any] | None = None,
    mass_flow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full energy-balance export: ledger + Sankey."""
    from noble_loop.diagnostics import engine_performance, mass_flow_balance

    perf = performance if performance is not None else engine_performance(result)
    balance = mass_flow if mass_flow is not None else mass_flow_balance(result)
    summary = dict(result.summary or {})
    # Enrich performance from summary ports when present
    ports = summary.get("energy_ports") if isinstance(summary.get("energy_ports"), dict) else {}
    if ports:
        perf = dict(perf)
        perf.setdefault("Q_wall_loss_J", ports.get("Q_wall_loss_J"))
        perf.setdefault("Q_condenser_latent_est_J", ports.get("Q_condenser_latent_est_J"))
    ledger = build_energy_ledger(performance=perf, mass_flow=balance, summary=summary)
    sankey = build_energy_sankey(ledger)
    return {
        "ledger": ledger,
        "sankey": sankey,
        "converged": bool(result.converged),
        "cycles_run": int(result.cycles_run),
    }


def write_energy_balance_json(payload: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_energy_balance(
    result: SimulationResult,
    out_dir: str | Path,
    *,
    performance: dict[str, Any] | None = None,
    mass_flow: dict[str, Any] | None = None,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    payload = build_energy_balance_payload(
        result, performance=performance, mass_flow=mass_flow
    )
    path = out_dir / "energy_balance.json"
    write_energy_balance_json(payload, path)
    return {"energy_balance": path}
