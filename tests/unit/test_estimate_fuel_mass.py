"""Fuel budget at IVC must not exceed species in the trapped charge."""

from __future__ import annotations

import pytest

from noble_loop.closed_cycle.wiebe import estimate_fuel_mass_kg


@pytest.mark.unit
def test_no_phantom_fuel_when_h2_absent() -> None:
    """φ/AFR must not invent fuel when the charge has no H₂."""
    m = estimate_fuel_mass_kg(
        trapped_mass_kg=0.001,
        Y={"O2": 0.2, "AR": 0.8},
        equivalence_ratio=1.0,
        stoichiometric_AFR=34.3,
        fuel_species="H2",
    )
    assert m == pytest.approx(0.0, abs=1e-15)


@pytest.mark.unit
def test_limited_by_h2_and_o2_in_charge() -> None:
    masses = {"H2": 0.00002, "O2": 0.00008, "AR": 0.00090}
    total = sum(masses.values())
    Y = {sp: m / total for sp, m in masses.items()}
    m = estimate_fuel_mass_kg(
        trapped_mass_kg=total,
        Y=Y,
        species_masses_kg=masses,
        fuel_species="H2",
    )
    # 0.00008 kg O₂ limits burn to 0.00001 kg H₂
    assert m == pytest.approx(0.00001, abs=1e-15)


@pytest.mark.unit
def test_fuel_budget_is_h2_mass_when_o2_rich() -> None:
    masses = {"H2": 0.00003, "O2": 0.00050, "AR": 0.00097}
    total = sum(masses.values())
    Y = {sp: m / total for sp, m in masses.items()}
    m = estimate_fuel_mass_kg(
        trapped_mass_kg=total,
        Y=Y,
        species_masses_kg=masses,
        fuel_species="H2",
    )
    assert m == pytest.approx(0.00003, abs=1e-15)


@pytest.mark.unit
def test_optional_max_fuel_fraction_cap() -> None:
    # Y_H2 = 0.20 > 0.08 so the optional fraction cap binds before species limits
    masses = {"H2": 0.00020, "O2": 0.00200, "AR": 0.00005}
    total = sum(masses.values())
    Y = {sp: m / total for sp, m in masses.items()}
    uncapped = estimate_fuel_mass_kg(
        trapped_mass_kg=total, Y=Y, species_masses_kg=masses, fuel_species="H2"
    )
    capped = estimate_fuel_mass_kg(
        trapped_mass_kg=total,
        Y=Y,
        species_masses_kg=masses,
        fuel_species="H2",
        max_fuel_fraction=0.08,
    )
    assert uncapped == pytest.approx(0.00020, abs=1e-15)
    assert capped == pytest.approx(0.08 * total, abs=1e-15)
    assert capped < uncapped
