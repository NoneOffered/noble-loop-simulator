"""Mixture composition at each gas-path component entry and exit.

The ODE logs bulk CV mass fractions, not separate port streams. Entry/exit
streams are inferred from upstream CV ``Y`` at the same crank-angle sample,
matching ``ode_system._rates_*`` (IM→cyl inflow uses ``im_fast.Y``, etc.).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.config import load_config
from noble_loop.diagnostics import component_cycle_means, mass_flow_balance
from noble_loop.engine import Engine
from ui.sweep_runner import PURE_AR_LOOP_COMPOSITION, apply_operating_point
from tests.helpers.composition_checks import (
    _MIN_REACTANT_Y,
    _PHI_RTOL,
    cycle_mean_Y,
    exhaust_only_indices,
    im_index_for_cylinder,
    intake_only_indices,
    injector_mdots,
    nearest_index,
    phi_mass,
    sample_cylinder_at_local,
    y_at_index,
    y_from_manifold_hist,
    y_sum,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "conventional_engine.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def fired_run(cfg):
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    result = eng.run()
    return eng, pt, result


# --- Initial fill (system entry) ------------------------------------------------


@pytest.mark.integration
def test_initial_fill_pure_argon_all_cvs(cfg) -> None:
    """Loop IC: every gas CV starts as pure argon before the first crank step."""
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=20.0)
    eng = Engine(pt, mode="fired")
    for cv in (eng.intake_manifold, eng.exhaust_manifold, eng.condenser):
        assert cv.Y["AR"] == pytest.approx(1.0, rel=1e-9)
        assert cv.Y.get("O2", 0.0) == pytest.approx(0.0, abs=1e-9)
        assert cv.Y.get("H2", 0.0) == pytest.approx(0.0, abs=1e-9)
    for cyl in eng.cylinders:
        assert cyl.cv.Y["AR"] == pytest.approx(1.0, rel=1e-9)


# --- Injectors → intake manifold (entry) ----------------------------------------


@pytest.mark.integration
def test_injector_exit_composition_and_stoich(fired_run) -> None:
    """Injector exit: pure H₂ / pure O₂ streams; ṁ_O₂/ṁ_H₂ = 8."""
    eng, _pt, _result = fired_run
    for inj in eng.injector_runtime:
        if not inj.enabled or inj.target != "intake_manifold":
            continue
        if float(inj.Y.get("H2", 0.0)) > 0.9:
            assert inj.Y["H2"] == pytest.approx(1.0, rel=1e-9)
            assert inj.Y.get("O2", 0.0) == pytest.approx(0.0, abs=1e-9)
        if float(inj.Y.get("O2", 0.0)) > 0.9:
            assert inj.Y["O2"] == pytest.approx(1.0, rel=1e-9)
            assert inj.Y.get("H2", 0.0) == pytest.approx(0.0, abs=1e-9)
    h2, o2 = injector_mdots(eng)
    assert o2 / h2 == pytest.approx(8.0, rel=1e-12)


# --- Intake manifold (entry: injectors + condenser recycle; exit: runners/valves)


@pytest.mark.integration
def test_intake_manifold_reactants_stoich_at_exit(fired_run) -> None:
    """IM exit to cylinders: reactant ratio stoichiometric in bulk IM during run."""
    eng, _pt, _result = fired_run
    Y = eng.intake_manifold.Y
    assert Y.get("H2", 0.0) > _MIN_REACTANT_Y
    assert Y.get("O2", 0.0) > _MIN_REACTANT_Y
    assert phi_mass(Y) == pytest.approx(1.0, rel=_PHI_RTOL)


@pytest.mark.integration
def test_intake_manifold_history_normalised(fired_run) -> None:
    _eng, _pt, result = fired_run
    Y = result.intake_manifold_history["Y"]
    n = len(result.intake_manifold_history["P"])
    for i in range(0, n, max(1, n // 20)):
        Yi = y_from_manifold_hist(Y, i)
        assert y_sum(Yi) == pytest.approx(1.0, rel=1e-4)


# --- Cylinder intake valve (entry from IM; exit at IVC to closed cycle) ---------


@pytest.mark.integration
def test_cylinder_intake_entry_matches_im_stream(fired_run, cfg) -> None:
    """During intake-only flow, inflow Y is IM bulk Y → reactant φ must match."""
    _eng, pt, result = fired_run
    cyl = result.cylinders[0]
    ivo = float(pt.valves.intake.open_deg)
    ivc = float(pt.valves.intake.close_deg)
    imY = result.intake_manifold_history["Y"]
    idxs = intake_only_indices(cyl, ivo=ivo, ivc=ivc)
    assert len(idxs) > 10
    for i in idxs[:: max(1, len(idxs) // 8)]:
        Y_cyl = y_at_index(cyl.species_history, i)
        j = im_index_for_cylinder(result, cyl, i)
        Y_im = y_from_manifold_hist(imY, j)
        assert phi_mass(Y_im) == pytest.approx(1.0, rel=_PHI_RTOL)
        assert phi_mass(Y_cyl) == pytest.approx(1.0, rel=_PHI_RTOL)


@pytest.mark.integration
def test_cylinder_ivc_entry_to_closed_cycle_stoich(fired_run, cfg) -> None:
    """IVC handover (open → closed): trapped charge reactants at stoich."""
    _eng, pt, result = fired_run
    ivc = float(pt.valves.intake.close_deg)
    for cyl in result.cylinders:
        Y = sample_cylinder_at_local(cyl, ivc)
        assert Y.get("H2", 0.0) > 1e-9
        assert Y.get("O2", 0.0) > 1e-9
        assert phi_mass(Y) == pytest.approx(1.0, rel=_PHI_RTOL)


# --- Closed cycle → cylinder at EVO (exit from burn) ----------------------------


@pytest.mark.integration
def test_cylinder_evo_exit_shows_combustion_products(fired_run, cfg) -> None:
    """EVO exit from closed cycle: more H₂O and less fresh H₂ than at IVC."""
    _eng, pt, result = fired_run
    cyl = result.cylinders[0]
    ivc = float(pt.valves.intake.close_deg)
    evo = float(pt.valves.exhaust.open_deg)
    Y_ivc = sample_cylinder_at_local(cyl, ivc)
    Y_evo = sample_cylinder_at_local(cyl, evo)
    assert Y_evo.get("H2O", 0.0) > Y_ivc.get("H2O", 0.0)
    assert Y_evo.get("H2", 0.0) <= Y_ivc.get("H2", 0.0) + 1e-6


# --- Cylinder exhaust valve (exit to EM during exhaust stroke) ------------------


@pytest.mark.integration
def test_cylinder_exhaust_exit_richer_in_products_than_intake(fired_run, cfg) -> None:
    """Exhaust-only flow: cylinder Y (stream to EM) carries more H₂O than IM."""
    _eng, pt, result = fired_run
    cyl = result.cylinders[0]
    evo = float(pt.valves.exhaust.open_deg)
    evc = float(pt.valves.exhaust.close_deg)
    imY = result.intake_manifold_history["Y"]
    idxs = exhaust_only_indices(cyl, evo=evo, evc=evc)
    assert len(idxs) > 10
    for i in idxs[:: max(1, len(idxs) // 8)]:
        Y_cyl = y_at_index(cyl.species_history, i)
        j = im_index_for_cylinder(result, cyl, i)
        Y_im = y_from_manifold_hist(imY, j)
        assert Y_cyl.get("H2O", 0.0) > Y_im.get("H2O", 0.0)


# --- Exhaust manifold (entry from cylinders; exit to condenser) -----------------


@pytest.mark.integration
def test_exhaust_manifold_entry_dominated_by_products(fired_run) -> None:
    """EM bulk after run: Ar-dominated with H₂O from burn; O₂ below intake target."""
    eng, _pt, _result = fired_run
    Y = eng.exhaust_manifold.Y
    assert Y.get("H2O", 0.0) > 0.01
    assert Y.get("H2", 0.0) < 0.05
    assert Y.get("O2", 0.0) < 0.15
    assert Y.get("AR", 0.0) > 0.5
    assert Y.get("H2O", 0.0) > eng.intake_manifold.Y.get("H2O", 0.0)


@pytest.mark.integration
def test_exhaust_manifold_richer_h2o_than_intake(fired_run) -> None:
    means = component_cycle_means(fired_run[2])
    y_im = means["intake_manifold"]["Y_mean"]
    y_em = means["exhaust_manifold"]["Y_mean"]
    assert y_em["H2O"] > y_im["H2O"]


# --- Condenser (entry from EM; exit: liquid H₂O drain + dry recycle to IM) ------


@pytest.mark.integration
def test_condenser_entry_exit_water_removal(fired_run) -> None:
    """Condenser exit (recycle) is drier than EM entry."""
    eng, _pt, result = fired_run
    y_em = eng.exhaust_manifold.Y
    y_cd = eng.condenser.Y
    assert y_cd.get("H2O", 0.0) < y_em.get("H2O", 0.0)
    assert result.summary.get("condensate_kg_last_cycle", 0.0) > 0.0


@pytest.mark.integration
def test_condenser_recycle_drier_than_exhaust_history(fired_run) -> None:
    _eng, _pt, result = fired_run
    y_em = cycle_mean_Y(result.exhaust_manifold_history["Y"])
    y_cd = cycle_mean_Y(result.condenser_history["Y"])
    assert y_cd["H2O"] < y_em["H2O"]


# --- System-wide mass ports -----------------------------------------------------


@pytest.mark.integration
def test_system_injector_ports_stoichiometric(fired_run) -> None:
    """Boundary mass in: H₂ and O₂ injectors remain paired over a cycle."""
    _eng, _pt, result = fired_run
    bal = mass_flow_balance(result)
    inj_rows = [
        r
        for r in bal["rows"]
        if r["direction"] == "in" and str(r["stream"]).startswith("inject:")
    ]
    h2_m = sum(r["mass_kg_cycle"] for r in inj_rows if "h2" in r["stream"].lower())
    o2_m = sum(r["mass_kg_cycle"] for r in inj_rows if "o2" in r["stream"].lower())
    assert h2_m > 0.0 and o2_m > 0.0
    assert o2_m / h2_m == pytest.approx(8.0, rel=0.05)


@pytest.mark.integration
def test_apply_operating_point_preserves_pure_ar_loop(cfg) -> None:
    pt = apply_operating_point(cfg, speed_rpm=2000.0, o2_mass_pct=25.0)
    assert pt.thermo.intake_composition == PURE_AR_LOOP_COMPOSITION
    assert pt.thermo.exhaust_composition == PURE_AR_LOOP_COMPOSITION


@pytest.mark.integration
def test_all_component_y_normalised_last_cycle(fired_run) -> None:
    """Every CV composition history sums to ~1 (mass fractions)."""
    _eng, _pt, result = fired_run
    checks = [
        ("IM", result.intake_manifold_history["Y"]),
        ("EM", result.exhaust_manifold_history["Y"]),
        ("CD", result.condenser_history["Y"]),
    ]
    for label, Y in checks:
        n = len(next(iter(Y.values())))
        for i in (0, n // 2, n - 1):
            assert y_sum(y_from_manifold_hist(Y, i)) == pytest.approx(1.0, rel=1e-3), label
    for cyl in result.cylinders:
        n = len(cyl.history["P"])
        for i in (0, n // 2, n - 1):
            assert y_sum(y_at_index(cyl.species_history, i)) == pytest.approx(1.0, rel=1e-3)
