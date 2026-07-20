"""Cylinder wall heat-transfer models (constant-h and Woschni)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from noble_loop.geometry import CylinderGeometry

HeatTransferModelName = Literal["constant", "woschni"]


@dataclass(frozen=True)
class WoschniCoefficients:
    """Classical Woschni (1967) characteristic-velocity coefficients.

    Velocity [m/s]::

        w = C1 · C_m + C2 · (V_d T_r)/(p_r V_r) · (p − p_m)

    ``C2 = 0`` outside the combustion window. Gas-exchange uses a larger ``C1``.
    """

    C1_gas_exchange: float = 6.18
    C1_compression: float = 2.28
    C1_combustion: float = 2.28
    C2_combustion: float = 3.24e-3  # [m/(s·K)] with p in Pa, V in m³


@dataclass
class WoschniReference:
    """Reference state for the combustion-velocity term (usually IVC)."""

    P_Pa: float
    T_K: float
    V_m3: float


def mean_piston_speed_m_s(stroke_m: float, speed_rpm: float) -> float:
    """Mean piston speed C_m = 2 · S · N [m/s]."""
    return 2.0 * float(stroke_m) * float(speed_rpm) / 60.0


def chamber_wall_area_m2(geom: CylinderGeometry, volume_m3: float) -> float:
    """Instantaneous chamber surface: head + piston + liner."""
    Ap = float(geom.piston_area_m2)
    B = float(geom.bore_m)
    V = max(float(volume_m3), 1e-12)
    height = V / Ap
    return 2.0 * Ap + np.pi * B * height


def motored_pressure_Pa(
    *,
    P_ref_Pa: float,
    V_ref_m3: float,
    V_m3: float,
    gamma: float = 1.30,
) -> float:
    """Polytropic motored-pressure estimate for the Woschni (p − p_m) term."""
    if P_ref_Pa <= 0.0 or V_ref_m3 <= 0.0 or V_m3 <= 0.0:
        return max(P_ref_Pa, 0.0)
    return float(P_ref_Pa * (V_ref_m3 / V_m3) ** float(gamma))


def woschni_characteristic_velocity_m_s(
    *,
    mean_piston_speed_m_s: float,
    C1: float,
    C2: float,
    P_Pa: float,
    P_motored_Pa: float,
    T_ref_K: float,
    V_d_m3: float,
    V_ref_m3: float,
    P_ref_Pa: float,
) -> float:
    """Woschni gas velocity scale ``w`` [m/s]."""
    w = float(C1) * float(mean_piston_speed_m_s)
    if C2 > 0.0 and P_ref_Pa > 0.0 and V_ref_m3 > 0.0 and T_ref_K > 0.0:
        w += (
            float(C2)
            * float(V_d_m3)
            * float(T_ref_K)
            / (float(P_ref_Pa) * float(V_ref_m3))
            * (float(P_Pa) - float(P_motored_Pa))
        )
    return float(max(w, 0.05))


def woschni_heat_transfer_coeff_W_m2K(
    *,
    bore_m: float,
    P_Pa: float,
    T_K: float,
    velocity_m_s: float,
) -> float:
    """Woschni convective coefficient [W/(m²·K)].

    SI form (Heywood)::

        h = 3.26 · B^{-0.2} · p_{kPa}^{0.8} · T^{-0.55} · w^{0.8}
    """
    B = max(float(bore_m), 1e-6)
    T = max(float(T_K), 200.0)
    P_kPa = max(float(P_Pa), 1.0) / 1000.0
    w = max(float(velocity_m_s), 0.05)
    return float(3.26 * (B**-0.2) * (P_kPa**0.8) * (T**-0.55) * (w**0.8))


def select_woschni_C(
    coeffs: WoschniCoefficients,
    *,
    phase: Literal["gas_exchange", "compression", "combustion"],
) -> tuple[float, float]:
    if phase == "gas_exchange":
        return coeffs.C1_gas_exchange, 0.0
    if phase == "combustion":
        return coeffs.C1_combustion, coeffs.C2_combustion
    return coeffs.C1_compression, 0.0


@dataclass
class CylinderWallHeatTransfer:
    """Evaluates ``Q̇_w = h A_w (T_w − T)`` with constant-h or Woschni ``h``."""

    model: HeatTransferModelName = "constant"
    wall_temperature_K: float = 450.0
    constant_h_W_m2K: float = 200.0
    coeffs: WoschniCoefficients | None = None
    reference: WoschniReference | None = None
    polytropic_gamma: float = 1.30

    def __post_init__(self) -> None:
        if self.coeffs is None:
            self.coeffs = WoschniCoefficients()

    def set_reference(self, *, P_Pa: float, T_K: float, V_m3: float) -> None:
        self.reference = WoschniReference(P_Pa=float(P_Pa), T_K=float(T_K), V_m3=float(V_m3))

    def heat_transfer_coeff(
        self,
        *,
        geom: CylinderGeometry,
        speed_rpm: float,
        P_Pa: float,
        T_K: float,
        V_m3: float,
        phase: Literal["gas_exchange", "compression", "combustion"] = "compression",
    ) -> float:
        if self.model != "woschni":
            return float(max(self.constant_h_W_m2K, 0.0))
        assert self.coeffs is not None
        Cm = mean_piston_speed_m_s(geom.stroke_m, speed_rpm)
        C1, C2 = select_woschni_C(self.coeffs, phase=phase)
        ref = self.reference
        if ref is None:
            ref = WoschniReference(P_Pa=P_Pa, T_K=T_K, V_m3=V_m3)
        P_m = motored_pressure_Pa(
            P_ref_Pa=ref.P_Pa,
            V_ref_m3=ref.V_m3,
            V_m3=V_m3,
            gamma=self.polytropic_gamma,
        )
        w = woschni_characteristic_velocity_m_s(
            mean_piston_speed_m_s=Cm,
            C1=C1,
            C2=C2,
            P_Pa=P_Pa,
            P_motored_Pa=P_m,
            T_ref_K=ref.T_K,
            V_d_m3=geom.displacement_m3,
            V_ref_m3=ref.V_m3,
            P_ref_Pa=ref.P_Pa,
        )
        return woschni_heat_transfer_coeff_W_m2K(
            bore_m=geom.bore_m,
            P_Pa=P_Pa,
            T_K=T_K,
            velocity_m_s=w,
        )

    def wall_heat_rate_W(
        self,
        *,
        geom: CylinderGeometry,
        speed_rpm: float,
        P_Pa: float,
        T_K: float,
        V_m3: float,
        phase: Literal["gas_exchange", "compression", "combustion"] = "compression",
        wall_area_m2: float | None = None,
    ) -> tuple[float, float, float]:
        """Return ``(Q̇_w [W], h [W/m²K], A_w [m²])`` into the gas."""
        A_w = (
            float(wall_area_m2)
            if wall_area_m2 is not None
            else chamber_wall_area_m2(geom, V_m3)
        )
        h = self.heat_transfer_coeff(
            geom=geom,
            speed_rpm=speed_rpm,
            P_Pa=P_Pa,
            T_K=T_K,
            V_m3=V_m3,
            phase=phase,
        )
        Q_dot = h * A_w * (float(self.wall_temperature_K) - float(T_K))
        return float(Q_dot), float(h), float(A_w)
