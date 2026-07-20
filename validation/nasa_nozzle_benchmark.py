"""NASA compressible nozzle benchmark (Gate 2 / Benchmark A)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from noble_loop.flow import (
    choked_mass_flow_parameter,
    critical_pressure_ratio,
    isentropic_orifice_mdot,
    subsonic_mass_flow_parameter,
)
from noble_loop.plotting import figure_size


def nasa_phi(pr: float, gamma: float) -> float:
    """Independent nondimensional mass-flow parameter Φ(pr)."""
    pr_c = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    if pr <= pr_c:
        return float(
            np.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
        )
    return float(
        np.sqrt((2.0 * gamma / (gamma - 1.0)) * (pr ** (2.0 / gamma) - pr ** ((gamma + 1.0) / gamma)))
    )


def run_benchmark(out_dir: Path) -> dict:
    """Pressure-ratio sweep vs NASA equations.

    Acceptance (defined a priori):
      - max relative |Φ_code − Φ_NASA| / Φ_NASA < 1e-10 for pr ≤ 0.999
      - absolute |mdot| < 1e-12 near pr=1
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    gamma, R = 1.4, 287.058
    A, P0, T0 = 1e-4, 101325.0, 288.15
    prs = np.concatenate(
        [
            np.linspace(0.05, critical_pressure_ratio(gamma), 8),
            np.linspace(critical_pressure_ratio(gamma), 0.99, 15),
            np.array([1.0]),
        ]
    )
    phi_code = []
    phi_nasa = []
    mdots = []
    for pr in prs:
        Pd = pr * P0
        m = isentropic_orifice_mdot(A, P0, T0, Pd, gamma, R)
        mdots.append(m)
        pref = A * P0 / np.sqrt(R * T0)
        phi_code.append(m / pref if pref > 0 and pr < 1 else 0.0)
        phi_nasa.append(nasa_phi(pr, gamma) if pr < 1 else 0.0)

    phi_code = np.asarray(phi_code)
    phi_nasa = np.asarray(phi_nasa)
    mask = prs < 0.999
    rel_err = np.abs(phi_code[mask] - phi_nasa[mask]) / np.maximum(phi_nasa[mask], 1e-30)
    max_rel = float(np.max(rel_err))
    abs_near_unity = float(abs(mdots[-1]))

    fig, ax = plt.subplots(figsize=figure_size(width=8.0), constrained_layout=True)
    ax.plot(prs, phi_nasa, "k-", label="NASA Φ")
    ax.plot(prs, phi_code, "r--", label="noble_loop Φ")
    ax.axvline(critical_pressure_ratio(gamma), color="gray", ls=":", label="pr_crit")
    ax.set_xlabel("Pressure ratio P_down/P0")
    ax.set_ylabel("Nondimensional mass-flow parameter Φ")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(out_dir / "nasa_nozzle_phi.png", dpi=150)
    plt.close(fig)

    passed = max_rel < 1e-10 and abs_near_unity < 1e-12
    result = {
        "benchmark": "A_NASA_nozzle",
        "url": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/mass-flow-rate-equations/",
        "access_date": "2026-07-14",
        "gamma": gamma,
        "R": R,
        "max_relative_error_phi": max_rel,
        "abs_mdot_at_pr1": abs_near_unity,
        "acceptance": {"max_rel_phi": 1e-10, "abs_mdot_pr1": 1e-12},
        "pass": passed,
        "parameters_calibrated": [],
        "limitations": "Perfect-gas isentropic orifice; stagnation=static upstream (0-D).",
    }
    (out_dir / "nasa_nozzle_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(run_benchmark(root / "results" / "benchmark_A"), indent=2))
