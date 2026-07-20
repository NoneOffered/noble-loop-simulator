#!/usr/bin/env python3
"""Comparison cases for gasoline vs hydrogen-scaled Wiebe duration.

Reports flame-speed and turbulence factors separately. Does not run the
full engine — duration solve only.
"""

from __future__ import annotations

import json
from pathlib import Path

from noble_loop.combustion.flame_speed_lookup import lookup_flame_speed, wet_mole_fractions
from noble_loop.combustion.hydrogen_duration import scale_hydrogen_duration

REPO = Path(__file__).resolve().parent
TABLE = REPO / "data" / "flame_speed" / "h2_o2_ar_h2o_laminar_flame_speed.csv"
OUT = REPO / "data" / "flame_speed" / "hydrogen_duration_comparison.json"


def _case(name: str, **kwargs) -> dict:
    diag = scale_hydrogen_duration(**kwargs)
    return {
        "name": name,
        "SL_hydrogen_ambient_m_per_s": diag.SL_hydrogen_ambient_m_per_s,
        "flame_speed_factor": diag.flame_speed_factor,
        "duration_without_turbulence_degCA": diag.duration_without_turbulence_degCA,
        "reference_effective_angle_deg_aTDC": diag.reference_effective_angle_deg_aTDC,
        "hydrogen_effective_angle_deg_aTDC": diag.hydrogen_effective_angle_deg_aTDC,
        "reference_k_ratio": diag.reference_k_ratio,
        "hydrogen_k_ratio": diag.hydrogen_k_ratio,
        "turbulence_duration_factor": diag.turbulence_duration_factor,
        "final_duration_degCA": diag.final_duration_degCA,
        "iteration_count": diag.iteration_count,
        "converged": diag.converged,
        "was_duration_limited": diag.was_duration_limited,
        "warnings": diag.warning_messages,
    }


def main() -> int:
    cases = []
    # 1) Gasoline baseline identity
    cases.append(
        _case(
            "gasoline_baseline",
            SL_hydrogen_ambient_m_per_s=0.40,
            hydrogen_SOC_deg_aTDC=-10.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
        )
    )

    # Lookup real table mixtures where possible
    def sl(x_o2: float, w: float) -> float:
        r = lookup_flame_speed(x_o2, w, csv_path=TABLE, out_of_bounds="clamp")
        if not r.interpolation_successful or r.flame_speed_m_per_s is None:
            raise RuntimeError(f"lookup failed for ({x_o2}, {w}): {r.warning_message}")
        return float(r.flame_speed_m_per_s)

    # Dry-ish stoich-ish noble-loop-ish: X_O2_dry≈0.2, little water
    sl_h2 = sl(0.20, 0.05)
    cases.append(
        _case(
            "hydrogen_same_SOC_speed",
            SL_hydrogen_ambient_m_per_s=sl_h2,
            hydrogen_SOC_deg_aTDC=-10.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
        )
    )
    cases.append(
        _case(
            "hydrogen_advanced_SOC",
            SL_hydrogen_ambient_m_per_s=sl_h2,
            hydrogen_SOC_deg_aTDC=-20.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
        )
    )
    cases.append(
        _case(
            "hydrogen_retarded_SOC",
            SL_hydrogen_ambient_m_per_s=sl_h2,
            hydrogen_SOC_deg_aTDC=5.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
            max_duration_degCA=200.0,
        )
    )
    cases.append(
        _case(
            "hydrogen_low_water",
            SL_hydrogen_ambient_m_per_s=sl(0.25, 0.00),
            hydrogen_SOC_deg_aTDC=-10.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
        )
    )
    cases.append(
        _case(
            "hydrogen_high_water",
            SL_hydrogen_ambient_m_per_s=sl(0.25, 0.30),
            hydrogen_SOC_deg_aTDC=-10.0,
            engine_speed_rpm=2000.0,
            reference_engine_speed_rpm=2000.0,
        )
    )

    # Mixture check print
    mix = wet_mole_fractions(0.20, 0.05)
    payload = {
        "assumptions_requiring_calibration": [
            "gasoline_reference_laminar_flame_speed_m_per_s = 0.40 (engineering assumption)",
            "flame_speed_duration_exponent alpha = 0.7",
            "theta_tke_peak_deg_aTDC = -5, pre=60, post=45.5 (relative TKE shape)",
            "early_burn_fraction = 0.25",
            "gasoline_reference_speed_rpm = 2000 (must match gasoline calibration)",
            "ambient table SL is composition scaling only, not in-cylinder SL",
        ],
        "example_mixture_X_O2_dry_0.20_w_0.05": mix.as_dict(),
        "cases": cases,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")
    for c in cases:
        print(
            f"{c['name']:28s}  SL={c['SL_hydrogen_ambient_m_per_s']:.3f}  "
            f"F_SL={c['flame_speed_factor']:.3f}  F_turb={c['turbulence_duration_factor']:.3f}  "
            f"dt_base={c['duration_without_turbulence_degCA']:.2f}  "
            f"dt_final={c['final_duration_degCA']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
