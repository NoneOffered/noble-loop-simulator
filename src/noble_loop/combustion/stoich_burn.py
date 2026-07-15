"""Simple stoichiometry for prescribed MFB burn (species mass update).

Not a kinetic mechanism — converts fuel + O2 into product species in
mass-proportion to the classical global reaction for common fuels.
"""

from __future__ import annotations


# Per kg of fuel burned: O2 consumed and products formed [kg]
_STOICH: dict[str, dict[str, float | dict[str, float]]] = {
    # 2 H2 + O2 → 2 H2O  →  1 kg H2 + 8 kg O2 → 9 kg H2O
    "H2": {"O2": 8.0, "products": {"H2O": 9.0}},
    # CH4 + 2 O2 → CO2 + 2 H2O  →  1 + 4 → 2.75 + 2.25
    "CH4": {"O2": 4.0, "products": {"CO2": 2.75, "H2O": 2.25}},
}


def stoich_table(fuel_species: str) -> tuple[float, dict[str, float]]:
    key = fuel_species.upper() if fuel_species.upper() == "H2" else fuel_species
    # Canonicalise common aliases
    aliases = {"H2": "H2", "HYDROGEN": "H2", "CH4": "CH4", "METHANE": "CH4"}
    key = aliases.get(fuel_species.upper(), fuel_species)
    if key not in _STOICH:
        # Default to H2-like oxidative water for unknown light fuels with O2
        key = "H2"
    entry = _STOICH[key]
    return float(entry["O2"]), dict(entry["products"])  # type: ignore[arg-type]


def apply_burn_masses(
    species_masses: dict[str, float],
    *,
    fuel_species: str,
    fuel_burned_kg: float,
) -> dict[str, float]:
    """Consume fuel/O2 and form products for ``fuel_burned_kg`` of fuel.

    Limited by available fuel and O2. Total mass is conserved.
    """
    if fuel_burned_kg <= 0.0:
        return dict(species_masses)
    masses = {sp: max(0.0, float(m)) for sp, m in species_masses.items()}
    o2_per_fuel, products = stoich_table(fuel_species)
    avail_fuel = masses.get(fuel_species, 0.0)
    avail_o2 = masses.get("O2", 0.0)
    dm = min(fuel_burned_kg, avail_fuel)
    if o2_per_fuel > 0.0:
        dm = min(dm, avail_o2 / o2_per_fuel)
    if dm <= 0.0:
        return masses
    masses[fuel_species] = avail_fuel - dm
    masses["O2"] = avail_o2 - o2_per_fuel * dm
    for sp, coeff in products.items():
        masses[sp] = masses.get(sp, 0.0) + coeff * dm
    # Drop numerical dust
    return {sp: m for sp, m in masses.items() if m > 1e-16}


def masses_to_Y(masses: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, m) for m in masses.values())
    if total <= 0.0:
        return dict(masses)
    return {sp: max(0.0, m) / total for sp, m in masses.items()}
