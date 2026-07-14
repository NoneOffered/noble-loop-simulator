"""Exact slider-crank cylinder geometry.

Convention
----------
Local crank angle θ = 0° at **firing TDC** (minimum volume / clearance).
θ = 180° at BDC (maximum volume for the geometric cycle).
Gas-exchange TDC is local θ = 360°.

Equations are documented in ``docs/EQUATIONS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noble_loop.config import GeometryConfig


@dataclass(frozen=True)
class CylinderGeometry:
    """Per-cylinder geometric constants (SI)."""

    bore_m: float
    stroke_m: float
    conrod_m: float
    compression_ratio: float

    @classmethod
    def from_config(cls, cfg: GeometryConfig) -> CylinderGeometry:
        return cls(
            bore_m=cfg.bore_m,
            stroke_m=cfg.stroke_m,
            conrod_m=cfg.conrod_m,
            compression_ratio=cfg.compression_ratio,
        )

    @property
    def crank_radius_m(self) -> float:
        return 0.5 * self.stroke_m

    @property
    def piston_area_m2(self) -> float:
        return 0.25 * np.pi * self.bore_m**2

    @property
    def displacement_m3(self) -> float:
        """Per-cylinder swept volume V_d."""
        return self.piston_area_m2 * self.stroke_m

    @property
    def clearance_volume_m3(self) -> float:
        """V_c = V_d / (r − 1)."""
        return self.displacement_m3 / (self.compression_ratio - 1.0)

    def piston_displacement_from_tdc(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        """Distance of piston crown from TDC position (m)."""
        theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
        R = self.crank_radius_m
        L = self.conrod_m
        lam2 = (R / L) ** 2
        s = R * (1.0 - np.cos(theta)) + L * (1.0 - np.sqrt(1.0 - lam2 * np.sin(theta) ** 2))
        return s

    def volume(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        """Instantaneous cylinder volume V(θ) [m³]."""
        return self.clearance_volume_m3 + self.piston_area_m2 * self.piston_displacement_from_tdc(
            theta_deg
        )

    def dvolume_dtheta_rad(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        """dV/dθ with θ in radians [m³/rad]."""
        theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
        R = self.crank_radius_m
        L = self.conrod_m
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        denom = np.sqrt(L**2 - (R * sin_t) ** 2)
        ds_dtheta = R * sin_t + (R**2 * sin_t * cos_t) / denom
        return self.piston_area_m2 * ds_dtheta

    def dvolume_dtheta_deg(self, theta_deg: float | np.ndarray) -> float | np.ndarray:
        """dV/dθ with θ in degrees [m³/deg]."""
        return self.dvolume_dtheta_rad(theta_deg) * (np.pi / 180.0)

    def volume_tdc(self) -> float:
        return float(self.volume(0.0))

    def volume_bdc(self) -> float:
        return float(self.volume(180.0))
