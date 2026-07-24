#!/usr/bin/env python3
"""Offline H2–O2–AR–H2O laminar flame-speed lookup-table generator.

Uses Cantera's freely propagating premixed flame (FreeFlame) with the
Wang–Slavinskaya–Haidn H2 mechanism.

Parallelisation
---------------
Each dry-O2 mole fraction is a column solved in its own worker process.
Within a column, water mole fraction increases from low to high and each
successful solution seeds the next via ``flame.to_pandas()`` continuation.
Columns are farmed out with ``ProcessPoolExecutor``.

This script does not modify the engine simulation. Integrate the generated
table via noble_loop.combustion.flame_speed_lookup (Phase B, separately).

Assumptions
-----------
- Stoichiometric hydrogen–oxygen (phi = 1, H2:O2 = 2:1 on a dry basis)
- Fixed unburned temperature and pressure (see CONFIG)
- Argon is the principal dry diluent; water is residual / product diluent
- Mole fractions throughout
- Table axes: dry-mixture oxygen mole fraction, wet-mixture water mole fraction
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Editable configuration
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent

CONFIG = {
    # Thermodynamic / mixture assumptions
    "temperature_K": 298.15,
    "pressure_Pa": 101325.0,
    "equivalence_ratio": 1.0,
    # Wang H2 mechanism (required species: H2, O2, AR, H2O)
    "mechanism_path": str(REPO_ROOT / "mechanisms" / "wang_h2" / "wang_h2.yaml"),
    "required_species": ("H2", "O2", "AR", "H2O"),
    # Table axes (mole fractions) — edit these lists to change the domain
    "X_O2_dry": [
        0.05,
        0.075,
        0.10,
        0.125,
        0.15,
        0.175,
        0.20,
        0.225,
        0.25,
        0.275,
        0.30,
        1.0 / 3.0,
    ],
    "X_H2O_wet": [
        0.00,
        0.025,
        0.05,
        0.075,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
    ],
    # Cantera FreeFlame settings
    "transport_model": "multicomponent",
    "soret_enabled": True,
    "width_m": 0.05,
    "ratio": 3.0,
    "slope": 0.08,
    "curve": 0.16,
    "prune": 0.02,
    "loglevel": 0,
    # Parallelism: None -> os.cpu_count(); 1 -> serial
    "n_workers": None,
    # Outputs
    "output_dir": str(REPO_ROOT / "data" / "flame_speed"),
    "long_csv_name": "h2_o2_ar_h2o_laminar_flame_speed.csv",
    "rect_csv_name": "h2_o2_ar_h2o_laminar_flame_speed_rect.csv",
    "metadata_name": "h2_o2_ar_h2o_laminar_flame_speed_meta.json",
    "contour_name": "h2_o2_ar_h2o_laminar_flame_speed_contour.png",
    "heatmap_name": "h2_o2_ar_h2o_laminar_flame_speed_heatmap.png",
}

# ---------------------------------------------------------------------------
# Mixture helpers (shared with lookup module when available)
# ---------------------------------------------------------------------------

try:
    from noble_loop.combustion.flame_speed_lookup import wet_mole_fractions
except ImportError:  # script run before install / without PYTHONPATH
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from noble_loop.combustion.flame_speed_lookup import wet_mole_fractions


@dataclass
class FlameJob:
    X_O2_dry: float
    X_H2O_wet: float
    priority: float


@dataclass
class FlameResult:
    temperature_K: float
    pressure_Pa: float
    equivalence_ratio: float
    X_O2_dry: float
    X_H2O_wet: float
    X_H2: float
    X_O2: float
    X_Ar: float
    X_H2O: float
    flame_speed_m_per_s: float
    converged: bool
    mechanism: str
    transport_model: str
    error_message: str


# Process-local Cantera state for continuation within a worker
_WORKER: dict = {
    "gas": None,
    "mechanism": None,
    "cfg": None,
    "last_solution_df": None,
}


def _confirm_mechanism_species(gas, required: tuple[str, ...]) -> None:
    names = set(gas.species_names)
    missing = [sp for sp in required if sp not in names]
    if missing:
        raise RuntimeError(
            f"Mechanism is missing required species {missing}. "
            f"Available: {sorted(names)}"
        )


def _build_o2_columns(
    x_o2_list: list[float], x_w_list: list[float]
) -> list[list[FlameJob]]:
    """One column per dry O2; water increases within the column for continuation.

    Columns are ordered high-O2 first so more reactive mixtures start sooner.
    """
    waters = sorted(float(w) for w in x_w_list)
    columns: list[list[FlameJob]] = []
    for x_o2 in sorted((float(x) for x in x_o2_list), reverse=True):
        columns.append(
            [
                FlameJob(X_O2_dry=x_o2, X_H2O_wet=w, priority=-x_o2 + 2.0 * w)
                for w in waters
            ]
        )
    return columns


def _init_worker(cfg: dict) -> None:
    import cantera as ct

    mechanism = str(cfg["mechanism_path"])
    gas = ct.Solution(mechanism)
    _confirm_mechanism_species(gas, tuple(cfg["required_species"]))
    _WORKER["gas"] = gas
    _WORKER["mechanism"] = mechanism
    _WORKER["cfg"] = cfg
    _WORKER["last_solution_df"] = None


def _set_soret(flame, enabled: bool) -> None:
    if hasattr(flame, "soret_enabled"):
        flame.soret_enabled = enabled
    else:
        flame.set_soret_enabled(enabled)


def _solve_one(job: FlameJob) -> FlameResult:
    import cantera as ct

    cfg = _WORKER["cfg"]
    gas = _WORKER["gas"]
    assert cfg is not None and gas is not None

    mix = wet_mole_fractions(job.X_O2_dry, job.X_H2O_wet)
    x = mix.as_dict()
    mechanism = Path(cfg["mechanism_path"]).name
    transport = str(cfg["transport_model"])
    base = dict(
        temperature_K=float(cfg["temperature_K"]),
        pressure_Pa=float(cfg["pressure_Pa"]),
        equivalence_ratio=float(cfg["equivalence_ratio"]),
        X_O2_dry=mix.X_O2_dry,
        X_H2O_wet=mix.X_H2O_wet,
        X_H2=mix.X_H2,
        X_O2=mix.X_O2,
        X_Ar=mix.X_Ar,
        X_H2O=mix.X_H2O,
        mechanism=mechanism,
        transport_model=transport,
    )

    # Widen the domain as water dilution increases (thicker flames).
    width = float(cfg["width_m"]) * (1.0 + 2.0 * mix.X_H2O_wet)

    try:
        gas.TPX = cfg["temperature_K"], cfg["pressure_Pa"], x
        flame = ct.FreeFlame(gas, width=width)
        flame.set_refine_criteria(
            ratio=float(cfg["ratio"]),
            slope=float(cfg["slope"]),
            curve=float(cfg["curve"]),
            prune=float(cfg["prune"]),
        )

        # Cantera 3.x continuation expects a pandas DataFrame from to_pandas().
        prev_df = _WORKER["last_solution_df"]
        if prev_df is not None:
            flame.set_initial_guess(data=prev_df)
        else:
            flame.set_initial_guess()

        # Stage 1: mixture-averaged, no Soret
        flame.transport_model = "mixture-averaged"
        _set_soret(flame, False)
        flame.solve(loglevel=int(cfg["loglevel"]), auto=True)

        # Stage 2: target transport + Soret
        flame.transport_model = transport
        _set_soret(flame, bool(cfg["soret_enabled"]))
        flame.solve(loglevel=int(cfg["loglevel"]), auto=True)

        su = float(flame.velocity[0])
        if not np.isfinite(su) or su <= 0.0:
            raise RuntimeError(f"Non-physical flame speed Su={su}")

        _WORKER["last_solution_df"] = flame.to_pandas()
        return FlameResult(
            **base,
            flame_speed_m_per_s=su,
            converged=True,
            error_message="",
        )
    except Exception as exc:
        # Do not silently replace failed solutions with zero.
        # Keep last good continuation state for later points in this column.
        msg = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc(limit=4)
        return FlameResult(
            **base,
            flame_speed_m_per_s=float("nan"),
            converged=False,
            error_message=f"{msg} | {tb.splitlines()[-1] if tb else ''}",
        )


def _solve_o2_column(jobs: list[FlameJob]) -> list[FlameResult]:
    """Solve increasing water dilution for one dry-O2 column (local continuation)."""
    _WORKER["last_solution_df"] = None
    ordered = sorted(jobs, key=lambda j: j.X_H2O_wet)
    return [_solve_one(job) for job in ordered]


def run_table(cfg: dict, *, n_workers: int | None = None) -> list[FlameResult]:
    import cantera as ct  # noqa: F401 — fail early if missing

    columns = _build_o2_columns(list(cfg["X_O2_dry"]), list(cfg["X_H2O_wet"]))
    n_points = sum(len(c) for c in columns)
    workers = n_workers if n_workers is not None else cfg.get("n_workers")
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))
    workers = min(workers, len(columns)) if columns else 1

    gas = __import__("cantera").Solution(str(cfg["mechanism_path"]))
    _confirm_mechanism_species(gas, tuple(cfg["required_species"]))
    del gas

    print(
        f"Solving {n_points} flames across {len(columns)} O2-columns "
        f"with {workers} worker(s); mechanism={cfg['mechanism_path']}"
    )

    if workers == 1:
        _init_worker(cfg)
        results: list[FlameResult] = []
        for col in columns:
            results.extend(_solve_o2_column(col))
        results.sort(key=lambda r: (r.X_O2_dry, r.X_H2O_wet))
        return results

    results = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(cfg,),
    ) as pool:
        futures = [pool.submit(_solve_o2_column, col) for col in columns]
        for fut in as_completed(futures):
            results.extend(fut.result())

    results.sort(key=lambda r: (r.X_O2_dry, r.X_H2O_wet))
    return results


def write_outputs(results: list[FlameResult], cfg: dict) -> dict[str, Path]:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    long_path = out_dir / cfg["long_csv_name"]
    fieldnames = [
        "temperature_K",
        "pressure_Pa",
        "equivalence_ratio",
        "X_O2_dry",
        "X_H2O_wet",
        "X_H2",
        "X_O2",
        "X_Ar",
        "X_H2O",
        "flame_speed_m_per_s",
        "converged",
        "mechanism",
        "transport_model",
        "error_message",
    ]
    with long_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    x_o2 = np.array(sorted({r.X_O2_dry for r in results}), dtype=float)
    x_w = np.array(sorted({r.X_H2O_wet for r in results}), dtype=float)
    speed = np.full((x_w.size, x_o2.size), np.nan)
    converged = np.zeros((x_w.size, x_o2.size), dtype=bool)
    o2_i = {float(v): i for i, v in enumerate(x_o2)}
    w_i = {float(v): i for i, v in enumerate(x_w)}
    for r in results:
        i, j = w_i[r.X_H2O_wet], o2_i[r.X_O2_dry]
        converged[i, j] = r.converged
        speed[i, j] = r.flame_speed_m_per_s if r.converged else np.nan

    rect_path = out_dir / cfg["rect_csv_name"]
    with rect_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["X_H2O_wet\\X_O2_dry", *[f"{v:.12g}" for v in x_o2]])
        for i, w in enumerate(x_w):
            writer.writerow(
                [
                    f"{w:.12g}",
                    *[
                        f"{speed[i, j]:.8g}" if np.isfinite(speed[i, j]) else ""
                        for j in range(x_o2.size)
                    ],
                ]
            )

    n_ok = int(sum(1 for r in results if r.converged))
    n_fail = len(results) - n_ok
    failed_regions = [
        {
            "X_O2_dry": r.X_O2_dry,
            "X_H2O_wet": r.X_H2O_wet,
            "error_message": r.error_message,
        }
        for r in results
        if not r.converged
    ]

    import cantera as ct

    meta = {
        "generation_date_utc": datetime.now(timezone.utc).isoformat(),
        "cantera_version": ct.__version__,
        "mechanism": cfg["mechanism_path"],
        "mechanism_name": Path(cfg["mechanism_path"]).name,
        "temperature_K": cfg["temperature_K"],
        "pressure_Pa": cfg["pressure_Pa"],
        "equivalence_ratio": cfg["equivalence_ratio"],
        "transport_model": cfg["transport_model"],
        "soret_enabled": cfg["soret_enabled"],
        "grid_settings": {
            "width_m": cfg["width_m"],
            "ratio": cfg["ratio"],
            "slope": cfg["slope"],
            "curve": cfg["curve"],
            "prune": cfg["prune"],
        },
        "parallelism": {
            "n_workers": cfg.get("n_workers"),
            "strategy": "one ProcessPool worker per X_O2_dry column; "
            "within-column water continuation via to_pandas()",
        },
        "axes": {
            "X_O2_dry": {
                "description": "Oxygen mole fraction in the dry stoichiometric H2/O2/Ar mixture",
                "values": list(cfg["X_O2_dry"]),
            },
            "X_H2O_wet": {
                "description": "Water mole fraction in the wet mixture; dry species scaled by (1-w)",
                "values": list(cfg["X_H2O_wet"]),
            },
        },
        "mixture_definition": {
            "X_H2_dry": "2 * X_O2_dry",
            "X_Ar_dry": "1 - X_H2_dry - X_O2_dry",
            "wet": "X_i = (1 - w) * X_i_dry for i in {H2,O2,Ar}; X_H2O = w",
        },
        "n_points": len(results),
        "n_converged": n_ok,
        "n_failed": n_fail,
        "failed_points": failed_regions,
        "outputs": {
            "long_csv": str(long_path),
            "rectangular_csv": str(rect_path),
        },
    }
    meta_path = out_dir / cfg["metadata_name"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    contour_path = out_dir / cfg["contour_name"]
    heatmap_path = out_dir / cfg["heatmap_name"]
    _plot_maps(x_o2, x_w, speed, converged, contour_path, heatmap_path)

    # Companion Wiebe burn-duration maps on the same axes (no Cantera re-solve)
    try:
        from noble_loop.combustion.duration_maps import export_wiebe_duration_maps

        dur_paths = export_wiebe_duration_maps(flame_speed_csv=long_path, out_dir=out_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: Wiebe duration maps not written ({exc})")
        dur_paths = {}

    return {
        "long_csv": long_path,
        "rect_csv": rect_path,
        "metadata": meta_path,
        "contour": contour_path,
        "heatmap": heatmap_path,
        **{f"duration_{k}": v for k, v in dur_paths.items()},
    }


def _plot_maps(
    x_o2: np.ndarray,
    x_w: np.ndarray,
    speed: np.ndarray,
    converged: np.ndarray,
    contour_path: Path,
    heatmap_path: Path,
) -> None:
    """Contour + heatmap; failed points marked (never plotted as Su=0)."""
    from matplotlib.colors import BoundaryNorm
    from noble_loop.plotting import (
        discrete_contourf,
        discrete_jet_cmap,
        nice_contour_levels,
    )

    O2, W = np.meshgrid(x_o2, x_w)
    masked = np.ma.array(speed, mask=~converged | ~np.isfinite(speed))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    if np.isfinite(speed[converged]).any():
        discrete_contourf(
            ax,
            O2,
            W,
            masked,
            cbar_label="Laminar flame speed [m/s]",
            fig=fig,
            target_bands=10,
            extend="both",
        )
    fail_o2 = O2[~converged]
    fail_w = W[~converged]
    if fail_o2.size:
        ax.scatter(
            fail_o2,
            fail_w,
            marker="x",
            c="red",
            s=60,
            linewidths=1.5,
            label="failed / non-burning",
            zorder=5,
        )
        ax.legend(loc="best")
    ax.set_xlabel(r"Dry $X_{\mathrm{O_2}}$")
    ax.set_ylabel(r"Wet $X_{\mathrm{H_2O}}$")
    ax.set_title("H2–O2–Ar–H2O laminar flame speed")
    fig.tight_layout()
    fig.savefig(contour_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    levels = nice_contour_levels(np.ma.filled(masked, np.nan), target_bands=10)
    cmap = discrete_jet_cmap(max(len(levels) - 1, 2))
    cmap.set_bad(color="#d0d0d0")
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)
    im = ax.imshow(
        masked,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        norm=norm,
        extent=[x_o2[0], x_o2[-1], x_w[0], x_w[-1]],
    )
    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        ticks=levels,
        spacing="uniform",
        pad=0.12,
        extend="both",
        fraction=0.046,
    )
    cbar.set_label("Laminar flame speed [m/s]")
    if fail_o2.size:
        ax.scatter(
            fail_o2, fail_w, marker="x", c="red", s=50, linewidths=1.5, label="failed"
        )
        ax.legend(loc="best")
    ax.set_xlabel(r"Dry $X_{\mathrm{O_2}}$")
    ax.set_ylabel(r"Wet $X_{\mathrm{H_2O}}$")
    ax.set_title("Flame-speed heatmap (grey / × = failed, not zero)")
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)


def _trial_config(cfg: dict) -> dict:
    """Small subset for a fast convergence check."""
    trial = dict(cfg)
    trial["X_O2_dry"] = [0.20, 0.30, 1.0 / 3.0]
    trial["X_H2O_wet"] = [0.00, 0.10, 0.20]
    trial["output_dir"] = str(Path(cfg["output_dir"]) / "trial")
    trial["long_csv_name"] = "trial_" + cfg["long_csv_name"]
    trial["rect_csv_name"] = "trial_" + cfg["rect_csv_name"]
    trial["metadata_name"] = "trial_" + cfg["metadata_name"]
    trial["contour_name"] = "trial_" + cfg["contour_name"]
    trial["heatmap_name"] = "trial_" + cfg["heatmap_name"]
    return trial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Generate a small trial table before the full domain",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate the full configured table",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Process-pool size (default: CONFIG n_workers or CPU count)",
    )
    parser.add_argument(
        "--mechanism",
        type=str,
        default=None,
        help="Override mechanism YAML path",
    )
    args = parser.parse_args(argv)

    if not args.trial and not args.full:
        args.trial = True
        args.full = True

    cfg = dict(CONFIG)
    if args.mechanism:
        cfg["mechanism_path"] = args.mechanism
    if args.workers is not None:
        cfg["n_workers"] = args.workers

    modes: list[tuple[str, dict]] = []
    if args.trial:
        modes.append(("trial", _trial_config(cfg)))
    if args.full:
        modes.append(("full", cfg))

    for label, c in modes:
        print(f"\n=== {label} table ===")
        results = run_table(c, n_workers=c.get("n_workers"))
        paths = write_outputs(results, c)
        n_ok = sum(1 for r in results if r.converged)
        n_fail = len(results) - n_ok
        print(f"Converged: {n_ok}/{len(results)}; failed: {n_fail}")
        if n_fail:
            print("Failed mixtures (X_O2_dry, X_H2O_wet):")
            for r in results:
                if not r.converged:
                    print(
                        f"  ({r.X_O2_dry:.6g}, {r.X_H2O_wet:.6g}): "
                        f"{r.error_message[:120]}"
                    )
        print("Outputs:")
        for k, p in paths.items():
            print(f"  {k}: {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
