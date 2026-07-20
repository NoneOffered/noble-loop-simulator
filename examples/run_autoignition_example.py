#!/usr/bin/env python3
"""Generate a development autoignition table, run one end-gas trajectory, plot.

Steps
-----
1. Build (or reuse) the development NPZ table via the offline generator.
2. Synthesise a simple compression end-gas path (or use Douaud–Eyzat if table
   generation is skipped with ``--skip-generate``).
3. Integrate Livengood–Wu and plot T, p, τ, I vs crank angle.

Usage
-----
  python examples/run_autoignition_example.py
  python examples/run_autoignition_example.py --skip-generate  # synthetic τ only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from noble_loop.combustion.autoignition_delay_table import (  # noqa: E402
    TableDelayModel,
    load_autoignition_table,
    make_synthetic_table,
)
from noble_loop.combustion.autoignition_mixture import build_mixture  # noqa: E402
from noble_loop.combustion.livengood_wu import (  # noqa: E402
    EndGasState,
    integrate_livengood_wu,
)


def _polytropic_trajectory(
    *,
    theta: np.ndarray,
    T0: float = 400.0,
    p0: float = 1.2e5,
    gamma: float = 1.35,
    cr: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple volume-ratio compression for demo (not the engine integrator)."""
    # Approximate V/V_tdc from crank (flat for illustration near TDC)
    # Use a raised-cosine volume ratio from IVC (~-140) to TDC (0)
    th = np.asarray(theta, dtype=float)
    # Map [-140, 40] → compression then expansion
    x = np.clip((th + 140.0) / 140.0, 0.0, 2.0)
    # Volume ratio ~ CR at start → 1 at TDC → expands after
    vr = 1.0 + (cr - 1.0) * 0.5 * (1.0 + np.cos(np.pi * np.minimum(x, 2.0 - x)))
    # At TDC x=1 → cos(π)=−1 → vr=1; at IVC x=0 → vr=CR
    T = T0 * (cr / vr) ** (gamma - 1.0)
    p = p0 * (cr / vr) ** gamma
    return T, p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "data" / "autoignition" / "autoignition_example.png",
    )
    args = parser.parse_args(argv)

    table_path = REPO / "data" / "autoignition" / "h2_o2_ar_h2o_autoignition_delay.npz"
    mix = build_mixture(1.0, 0.1, 0.5)

    if not args.skip_generate:
        from generate_autoignition_delay_table import (  # type: ignore
            DEFAULT_CONFIG,
            DEVELOPMENT_GRID,
            generate,
        )

        cfg = dict(DEFAULT_CONFIG)
        cfg["output_name"] = "h2_o2_ar_h2o_autoignition_delay.npz"
        # Keep example fast: slightly shorter max time
        cfg["max_time_s"] = 0.5
        print("Generating development autoignition table (Cantera)…")
        generate(grid=DEVELOPMENT_GRID, cfg=cfg, dry_run=False, workers=args.workers)

    if table_path.is_file():
        table = load_autoignition_table(table_path)
        model = TableDelayModel(table, out_of_range="clamp")
        model_name = "lookup_table"
    else:
        print("No table on disk — using synthetic Arrhenius tau for the demo plot.")
        table = make_synthetic_table(
            T_K=[600.0, 800.0, 1000.0, 1200.0, 1500.0],
            p_Pa=[1e5, 10e5, 50e5, 100e5],
            phi=[1.0],
            X_H2O=[0.0, 0.1, 0.2],
            X_Ar=[0.0, 0.5, 0.7],
            tau_fn=lambda T, p, phi, w, a: float(
                np.exp(6000.0 / T) / ((p / 1e5) ** 1.3) * 2e-5
            ),
        )
        model = TableDelayModel(table, out_of_range="clamp")
        model_name = "synthetic"

    theta = np.linspace(-140.0, 40.0, 181)
    T_u, p = _polytropic_trajectory(theta=theta)
    states = [
        EndGasState(theta_deg=float(th), T_u_K=float(Tu), p_Pa=float(pp), m_u_kg=1e-3)
        for th, Tu, pp in zip(theta, T_u, p)
    ]
    speed_rpm = 1500.0
    result = integrate_livengood_wu(
        states,
        delay_model=model,
        speed_rpm=speed_rpm,
        mix=mix,
        integral_start="intake_valve_closure",
        no_ignition_policy="infinite_delay",
    )

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
    axes[0].plot(result.theta_deg, T_u, color="#c44e52")
    axes[0].set_ylabel("T_u [K]")
    axes[0].set_title(f"Autoignition example ({model_name})")
    axes[1].plot(result.theta_deg, p / 1e5, color="#4c72b0")
    axes[1].set_ylabel("p [bar]")
    axes[2].semilogy(result.theta_deg, np.clip(result.tau_s, 1e-8, 1e2), color="#55a868")
    axes[2].set_ylabel("tau [s]")
    axes[3].plot(result.theta_deg, result.I, color="#8172b2", label="I (Livengood-Wu)")
    axes[3].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[3].set_ylabel("I [-]")
    axes[3].set_xlabel("Crank angle [deg aTDC]")
    if result.autoignition_detected and result.theta_autoignition_deg is not None:
        for ax in axes:
            ax.axvline(result.theta_autoignition_deg, color="#dd8452", ls=":", lw=1.2)
        axes[3].legend(
            [f"AI @ {result.theta_autoignition_deg:.1f} deg"], loc="upper left"
        )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"Wrote {args.out}")
    print(
        f"autoignition_detected={result.autoignition_detected} "
        f"theta_AI={result.theta_autoignition_deg} I_max={float(result.I.max()):.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
