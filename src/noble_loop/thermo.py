"""Cantera thermodynamic property backend.

Cantera is the sole production thermodynamic engine. All state setting and
property retrieval go through ``ThermoBackend`` so later solver stages use a
consistent interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cantera as ct
import numpy as np


@dataclass(frozen=True)
class ThermoState:
    """Snapshot of intensive properties at a single thermodynamic state."""

    T: float  # K
    P: float  # Pa
    density: float  # kg/m^3
    u: float  # J/kg specific internal energy
    h: float  # J/kg specific enthalpy
    cp: float  # J/(kg·K)
    cv: float  # J/(kg·K)
    gamma: float  # cp/cv
    speed_of_sound: float  # m/s
    mean_molecular_weight: float  # kg/kmol (Cantera convention)
    X: dict[str, float]  # mole fractions
    Y: dict[str, float]  # mass fractions


class ThermoBackend:
    """Thin, explicit wrapper around a Cantera ``Solution`` object."""

    def __init__(self, mechanism: str = "gri30.yaml") -> None:
        self.mechanism = mechanism
        self._gas = ct.Solution(mechanism)
        self.species_names: list[str] = list(self._gas.species_names)
        self._name_to_index: dict[str, int] = {n: i for i, n in enumerate(self.species_names)}
        self._y_buf = np.zeros(self._gas.n_species, dtype=float)

    @property
    def n_species(self) -> int:
        return self._gas.n_species

    def _composition_string(self, composition: Mapping[str, float]) -> str:
        return ", ".join(f"{sp}:{val}" for sp, val in composition.items())

    def _fill_Y(self, composition: Mapping[str, float]) -> np.ndarray:
        """Mass-fraction array for Cantera (unknown species ignored)."""
        Y = self._y_buf
        Y.fill(0.0)
        for sp, val in composition.items():
            idx = self._name_to_index.get(sp)
            if idx is not None and val > 0.0:
                Y[idx] = float(val)
        s = float(Y.sum())
        if s > 0.0:
            Y /= s
        return Y

    def set_TPX(
        self,
        T: float,
        P: float,
        composition: Mapping[str, float],
        *,
        basis: str = "mole",
    ) -> ThermoState:
        """Set state from temperature (K), pressure (Pa) and composition."""
        if T <= 0.0 or P <= 0.0:
            raise ValueError(f"T and P must be positive, got T={T}, P={P}")
        if basis == "mole":
            comp = self._composition_string(composition)
            self._gas.TPX = T, P, comp
        elif basis == "mass":
            self._gas.TPY = T, P, self._fill_Y(composition)
        else:
            raise ValueError("basis must be 'mole' or 'mass'")
        return self.snapshot()

    def set_density_u_X(
        self,
        density: float,
        u: float,
        composition: Mapping[str, float],
        *,
        basis: str = "mole",
    ) -> ThermoState:
        """Recover state from density (kg/m^3), specific internal energy (J/kg)
        and composition.

        Uses Cantera's density / specific internal energy setter after applying
        the composition. This is the production path for open-system cylinder
        balances in later gates.
        """
        if density <= 0.0:
            raise ValueError(f"density must be positive, got {density}")
        if basis == "mole":
            comp = self._composition_string(composition)
            self._gas.TDX = 300.0, density, comp  # T placeholder; overwritten
            u_ref = float(self._gas.u)
            cv_ref = max(float(self._gas.cv_mass), 500.0)
            T_guess = float(np.clip(300.0 + (u - u_ref) / cv_ref, 200.0, 5000.0))
            self._gas.TDX = T_guess, density, comp
            try:
                self._gas.UV = u, 1.0 / density
            except ct.CanteraError:
                self._gas.TDX = T_guess, density, comp
        elif basis == "mass":
            Y = self._fill_Y(composition)
            self._gas.TDY = 300.0, density, Y
            u_ref = float(self._gas.u)
            cv_ref = max(float(self._gas.cv_mass), 500.0)
            T_guess = float(np.clip(300.0 + (u - u_ref) / cv_ref, 200.0, 5000.0))
            self._gas.TDY = T_guess, density, Y
            try:
                self._gas.UV = u, 1.0 / density
            except ct.CanteraError:
                self._gas.TDY = T_guess, density, Y
        else:
            raise ValueError("basis must be 'mole' or 'mass'")
        # lite=True: hot CA sync path — skip unused mole fractions / sound speed
        return self.snapshot(lite=True)

    def set_uP_X(
        self,
        u: float,
        P: float,
        composition: Mapping[str, float],
        *,
        basis: str = "mass",
        T_guess_K: float = 1000.0,
    ) -> ThermoState:
        """Recover state from specific internal energy, pressure and composition.

        Iterates temperature at fixed ``P`` until ``u(T,P,Y)`` matches. Used by
        the two-zone closed-cycle solver for equal-pressure zone volumes.
        """
        if P <= 0.0:
            raise ValueError(f"P must be positive, got {P}")
        T = float(np.clip(T_guess_K, 200.0, 5000.0))
        st = self.set_TPX(T, P, composition, basis=basis)
        for _ in range(40):
            du = float(st.u) - float(u)
            if abs(du) < 0.05:  # J/kg
                return st
            cv = max(float(st.cv), 200.0)
            T = float(np.clip(T - du / cv, 200.0, 5000.0))
            st = self.set_TPX(T, P, composition, basis=basis)
        return st

    def set_density_T_X(
        self,
        density: float,
        T: float,
        composition: Mapping[str, float],
        *,
        basis: str = "mass",
    ) -> ThermoState:
        """Set density + temperature + composition (mass basis default)."""
        if density <= 0.0 or T <= 0.0:
            raise ValueError(f"density and T must be positive, got {density}, {T}")
        if basis == "mass":
            self._gas.TDY = T, density, self._fill_Y(composition)
        else:
            self._gas.TDX = T, density, self._composition_string(composition)
        return self.snapshot(lite=True)

    def snapshot(self, *, lite: bool = False) -> ThermoState:
        g = self._gas
        cp = float(g.cp_mass)
        cv = float(g.cv_mass)
        if cv <= 0.0:
            raise RuntimeError("non-positive cv from Cantera; state is invalid")
        # Gas-exchange path only needs Y; skip mole fractions / sound speed.
        Y = {name: float(y) for name, y in zip(self.species_names, g.Y) if y > 1e-16}
        if lite:
            X: dict[str, float] = {}
            a = 0.0
        else:
            X = {name: float(x) for name, x in zip(self.species_names, g.X) if x > 1e-16}
            a = float(g.sound_speed)
        return ThermoState(
            T=float(g.T),
            P=float(g.P),
            density=float(g.density),
            u=float(g.int_energy_mass),
            h=float(g.enthalpy_mass),
            cp=cp,
            cv=cv,
            gamma=cp / cv,
            speed_of_sound=a,
            mean_molecular_weight=float(g.mean_molecular_weight),
            X=X,
            Y=Y,
        )

    def Y_vector(self) -> np.ndarray:
        return np.asarray(self._gas.Y, dtype=float)

    def X_vector(self) -> np.ndarray:
        return np.asarray(self._gas.X, dtype=float)

    def mass_fractions_dict(self) -> dict[str, float]:
        return {n: float(y) for n, y in zip(self.species_names, self._gas.Y)}

    def mole_fractions_dict(self) -> dict[str, float]:
        return {n: float(x) for n, x in zip(self.species_names, self._gas.X)}

    def validate_mass_fractions(self, Y: Mapping[str, float], *, atol: float = 1e-12) -> None:
        """Raise if mass fractions are negative or do not sum to one."""
        total = 0.0
        for name, y in Y.items():
            if y < -atol:
                raise ValueError(f"negative mass fraction for {name}: {y}")
            total += float(y)
        if abs(total - 1.0) > 1e-8:
            raise ValueError(f"mass fractions sum to {total}, expected 1")
