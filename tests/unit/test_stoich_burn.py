"""Unit tests for stoichiometric MFB composition update."""

from __future__ import annotations

import pytest

from noble_loop.combustion.stoich_burn import apply_burn_masses, masses_to_Y, stoich_table


@pytest.mark.unit
def test_h2_burn_makes_water_and_conserves_mass():
    o2_per, products = stoich_table("H2")
    h2o_per = products["H2O"]
    m0 = {"H2": 0.01, "O2": 0.10, "N2": 0.89}
    total0 = sum(m0.values())
    m1 = apply_burn_masses(m0, fuel_species="H2", fuel_burned_kg=0.01)
    assert m1.get("H2", 0.0) == pytest.approx(0.0, abs=1e-12)
    assert m1["O2"] == pytest.approx(0.10 - o2_per * 0.01, abs=1e-12)
    assert m1["H2O"] == pytest.approx(h2o_per * 0.01, abs=1e-12)
    assert sum(m1.values()) == pytest.approx(total0, rel=1e-12)
    # Exact MW: reactants == products
    assert 1.0 + o2_per == pytest.approx(h2o_per, rel=1e-12)


@pytest.mark.unit
def test_o2_limited_burn():
    o2_per, products = stoich_table("H2")
    h2o_per = products["H2O"]
    m0 = {"H2": 0.02, "O2": 0.08, "N2": 0.9}
    m1 = apply_burn_masses(m0, fuel_species="H2", fuel_burned_kg=0.02)
    dm = 0.08 / o2_per
    assert m1["H2"] == pytest.approx(0.02 - dm, abs=1e-12)
    assert m1.get("O2", 0.0) == pytest.approx(0.0, abs=1e-12)
    assert m1["H2O"] == pytest.approx(h2o_per * dm, abs=1e-12)


@pytest.mark.unit
def test_masses_to_Y_normalises():
    Y = masses_to_Y({"H2": 1.0, "N2": 3.0})
    assert Y["H2"] == pytest.approx(0.25)
    assert Y["N2"] == pytest.approx(0.75)
