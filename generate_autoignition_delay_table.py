#!/usr/bin/env python3
"""Offline H2/O2/Ar/H2O autoignition-delay lookup-table generator.

Uses Cantera IdealGasReactor (adiabatic, constant volume) with the project's
Wang–Slavinskaya–Haidn hydrogen mechanism. Ignition delay is the time of
maximum dT/dt. Optional secondary criteria (ΔT rise, max OH / max d[OH]/dt)
are recorded when requested.

Mixture definition (wet mole fractions)
---------------------------------------
See ``noble_loop.combustion.autoignition_mixture``:

    X_H2O, X_Ar  — wet mole-fraction dilutions
    φ            — hydrogen equivalence ratio
    X_H2 = r*(2φ)/(1+2φ), X_O2 = r/(1+2φ), r = 1 - X_H2O - X_Ar

Outputs
-------
NPZ array file + JSON metadata sidecar under ``data/autoignition/``.

Restart
-------
Completed (T,p,φ,X_H2O,X_Ar) points already present in the output NPZ are
skipped.

Usage examples
--------------
  # Report case count only (development grid)
  python generate_autoignition_delay_table.py --grid development --dry-run

  # Generate small development table
  python generate_autoignition_delay_table.py --grid development --workers 4

  # Production grid (large — review count first)
  python generate_autoignition_delay_table.py --grid production --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Grid presets
# ---------------------------------------------------------------------------

# Development: small enough for CI / local tests (~ few hundred cases)
DEVELOPMENT_GRID = {
    "T_K": [700.0, 850.0, 1000.0, 1200.0, 1400.0],
    "p_Pa": [1.0e5, 10.0e5, 50.0e5, 100.0e5],  # 1, 10, 50, 100 bar
    "phi": [1.0],
    "X_H2O": [0.0, 0.2, 0.4],
    "X_Ar": [0.0, 0.4, 0.7],
}

# Production: denser T near rapid-change region; still bounded.
# Note: wet mole-fraction axes are NOT a free cartesian product —
# only points with X_H2O + X_Ar < 1 are solved (invalid cells stay NaN).
PRODUCTION_GRID = {
    "T_K": [
        600.0,
        650.0,
        700.0,
        750.0,
        800.0,
        850.0,
        900.0,
        950.0,
        1000.0,
        1050.0,
        1100.0,
        1200.0,
        1300.0,
        1400.0,
        1500.0,
    ],
    "p_Pa": [
        1.0e5,
        2.0e5,
        5.0e5,
        10.0e5,
        20.0e5,
        50.0e5,
        100.0e5,
        200.0e5,
        500.0e5,
    ],  # 1–500 bar
    "phi": [1.0],
    "X_H2O": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "X_Ar": [0.0, 0.2, 0.4, 0.6, 0.8, 0.9],
}

DEFAULT_CONFIG = {
    "mechanism_path": str(REPO_ROOT / "mechanisms" / "wang_h2" / "wang_h2.yaml"),
    "required_species": ("H2", "O2", "AR", "H2O", "OH"),
    "max_time_s": 1.0,
    "reactor_rtol": 1.0e-10,
    "reactor_atol": 1.0e-16,
    "temperature_rise_K": 400.0,  # optional secondary criterion
    "record_oh_criteria": True,
    "n_workers": None,  # None -> cpu_count
    "output_dir": str(REPO_ROOT / "data" / "autoignition"),
    "output_name": "h2_o2_ar_h2o_autoignition_delay.npz",
}


@dataclass(frozen=True)
class IgnitionJob:
    T_K: float
    p_Pa: float
    phi: float
    X_H2O: float
    X_Ar: float


@dataclass
class IgnitionResult:
    T_K: float
    p_Pa: float
    phi: float
    X_H2O: float
    X_Ar: float
    X_H2: float
    X_O2: float
    tau_dTdt_max_s: float
    tau_dT_s: float
    tau_OH_max_s: float
    tau_dOH_dt_max_s: float
    ignited: bool
    error_message: str


_WORKER: dict = {"gas": None, "cfg": None, "mechanism": None}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_cases(grid: dict) -> tuple[int, int]:
    """Return (valid cases, raw cartesian product size)."""
    n_tp = len(grid["T_K"]) * len(grid["p_Pa"]) * len(grid["phi"])
    n_comp_valid = 0
    n_comp_raw = 0
    for w in grid["X_H2O"]:
        for a in grid["X_Ar"]:
            n_comp_raw += 1
            if float(w) + float(a) < 1.0 - 1e-15:
                n_comp_valid += 1
    return n_tp * n_comp_valid, n_tp * n_comp_raw


def _validate_grid(grid: dict) -> None:
    """Ensure axes are usable; invalid (X_H2O, X_Ar) pairs are skipped at job build."""
    try:
        from noble_loop.combustion.autoignition_mixture import build_mixture, validate_dilution
    except ImportError:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from noble_loop.combustion.autoignition_mixture import build_mixture, validate_dilution

    for phi in grid["phi"]:
        if float(phi) <= 0.0:
            raise ValueError(f"phi must be > 0, got {phi}")
    for w in grid["X_H2O"]:
        if float(w) < 0.0 or float(w) >= 1.0:
            raise ValueError(f"X_H2O must be in [0, 1), got {w}")
    for a in grid["X_Ar"]:
        if float(a) < 0.0 or float(a) >= 1.0:
            raise ValueError(f"X_Ar must be in [0, 1), got {a}")
    ok = False
    for w in grid["X_H2O"]:
        for a in grid["X_Ar"]:
            if float(w) + float(a) < 1.0 - 1e-15:
                validate_dilution(float(grid["phi"][0]), float(w), float(a))
                build_mixture(float(grid["phi"][0]), float(w), float(a))
                ok = True
    if not ok:
        raise ValueError("Grid has no valid (X_H2O, X_Ar) pairs with sum < 1")


def _composition_valid(w: float, a: float) -> bool:
    return float(w) + float(a) < 1.0 - 1e-15


def _init_worker(cfg: dict) -> None:
    import cantera as ct

    gas = ct.Solution(str(cfg["mechanism_path"]))
    names = set(gas.species_names)
    missing = [sp for sp in cfg["required_species"] if sp not in names]
    if missing:
        raise RuntimeError(f"Mechanism missing species {missing}")
    _WORKER["gas"] = gas
    _WORKER["cfg"] = cfg
    _WORKER["mechanism"] = str(cfg["mechanism_path"])


def _solve_one(job: IgnitionJob) -> IgnitionResult:
    import cantera as ct

    from noble_loop.combustion.autoignition_mixture import build_mixture

    cfg = _WORKER["cfg"]
    mix = build_mixture(job.phi, job.X_H2O, job.X_Ar)
    X = mix.as_dict()

    nan = float("nan")
    base = dict(
        T_K=job.T_K,
        p_Pa=job.p_Pa,
        phi=job.phi,
        X_H2O=job.X_H2O,
        X_Ar=job.X_Ar,
        X_H2=mix.X_H2,
        X_O2=mix.X_O2,
        tau_dTdt_max_s=nan,
        tau_dT_s=nan,
        tau_OH_max_s=nan,
        tau_dOH_dt_max_s=nan,
        ignited=False,
        error_message="",
    )
    try:
        # Fresh Solution per case avoids Cantera/numpy resize issues when
        # reusing a process-local gas across many reactors.
        gas = ct.Solution(str(cfg["mechanism_path"]))
        gas.TPX = job.T_K, job.p_Pa, X
        try:
            r = ct.IdealGasReactor(gas, name="ign", energy="on", clone=True)
        except TypeError:
            r = ct.IdealGasReactor(gas, name="ign", energy="on")
        r.volume = 1.0
        net = ct.ReactorNet([r])
        net.rtol = float(cfg["reactor_rtol"])
        net.atol = float(cfg["reactor_atol"])

        t_max = float(cfg["max_time_s"])
        dT_thresh = float(cfg["temperature_rise_K"])
        T0 = float(r.T)
        oh_idx = gas.species_index("OH") if "OH" in gas.species_names else None

        times: list[float] = [0.0]
        temps: list[float] = [T0]
        ohs: list[float] = [float(gas.X[oh_idx]) if oh_idx is not None else 0.0]

        # Adaptive sampling via successive advances
        dt = 1e-8
        t = 0.0
        while t < t_max:
            t_target = min(t + dt, t_max)
            net.advance(t_target)
            t = float(net.time)
            times.append(t)
            temps.append(float(r.T))
            if oh_idx is not None:
                ohs.append(float(gas.X[oh_idx]))
            # Grow step, but refine if temperature is rising fast
            if len(temps) >= 2 and temps[-1] - temps[-2] > 5.0:
                dt = max(dt * 0.5, 1e-10)
            else:
                dt = min(dt * 1.5, 1e-3)
            if temps[-1] > T0 + 0.9 * dT_thresh and t > 10 * times[1]:
                # Continue a bit past ignition for dT/dt peak capture
                if temps[-1] > T0 + 1.5 * dT_thresh:
                    break

        t_arr = np.asarray(times, dtype=float)
        T_arr = np.asarray(temps, dtype=float)
        if t_arr.size < 3:
            base["error_message"] = "Insufficient samples"
            return IgnitionResult(**base)

        dTdt = np.gradient(T_arr, t_arr)
        i_peak = int(np.nanargmax(dTdt))
        # Require a meaningful temperature rise to call it ignition
        if T_arr.max() - T0 < 0.25 * dT_thresh:
            base["error_message"] = "No ignition before max_time"
            return IgnitionResult(**base)

        tau_peak = float(t_arr[i_peak])
        base["tau_dTdt_max_s"] = tau_peak
        base["ignited"] = True

        # Temperature-rise criterion
        T_target = T0 + dT_thresh
        above = np.where(T_arr >= T_target)[0]
        if above.size:
            i = int(above[0])
            if i == 0:
                base["tau_dT_s"] = float(t_arr[0])
            else:
                # Linear interpolate
                frac = (T_target - T_arr[i - 1]) / max(T_arr[i] - T_arr[i - 1], 1e-30)
                base["tau_dT_s"] = float(t_arr[i - 1] + frac * (t_arr[i] - t_arr[i - 1]))

        if oh_idx is not None and cfg.get("record_oh_criteria", True):
            oh_arr = np.asarray(ohs, dtype=float)
            base["tau_OH_max_s"] = float(t_arr[int(np.nanargmax(oh_arr))])
            doh = np.gradient(oh_arr, t_arr)
            base["tau_dOH_dt_max_s"] = float(t_arr[int(np.nanargmax(doh))])

        return IgnitionResult(**base)
    except Exception as exc:
        base["error_message"] = f"{type(exc).__name__}: {exc}"
        return IgnitionResult(**base)


def _jobs_from_grid(grid: dict) -> list[IgnitionJob]:
    jobs: list[IgnitionJob] = []
    for T in grid["T_K"]:
        for p in grid["p_Pa"]:
            for phi in grid["phi"]:
                for w in grid["X_H2O"]:
                    for a in grid["X_Ar"]:
                        if not _composition_valid(w, a):
                            continue
                        jobs.append(
                            IgnitionJob(
                                T_K=float(T),
                                p_Pa=float(p),
                                phi=float(phi),
                                X_H2O=float(w),
                                X_Ar=float(a),
                            )
                        )
    return jobs


def _index_maps(grid: dict) -> dict[str, dict[float, int]]:
    maps = {}
    for key in ("T_K", "p_Pa", "phi", "X_H2O", "X_Ar"):
        vals = [float(v) for v in grid[key]]
        maps[key] = {v: i for i, v in enumerate(vals)}
    return maps


def _load_existing(path: Path, grid: dict) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    try:
        # Restart only if axes match exactly
        for key in ("T_K", "p_Pa", "phi", "X_H2O", "X_Ar"):
            if not np.allclose(data[key], np.asarray(grid[key], dtype=float)):
                print(f"Existing table axes differ on {key}; starting fresh.")
                return None
        return np.asarray(data["tau_s"], dtype=float)
    finally:
        data.close()


def generate(
    *,
    grid: dict,
    cfg: dict,
    dry_run: bool = False,
    workers: int | None = None,
) -> Path | None:
    _validate_grid(grid)
    n_valid, n_raw = _count_cases(grid)
    shape = (
        len(grid["T_K"]),
        len(grid["p_Pa"]),
        len(grid["phi"]),
        len(grid["X_H2O"]),
        len(grid["X_Ar"]),
    )
    print("Autoignition-delay table generation")
    print(f"  mechanism : {cfg['mechanism_path']}")
    print(f"  grid shape: {shape}  (T, p, phi, X_H2O, X_Ar)")
    print(f"  n_cases   : {n_valid} valid  ({n_raw} raw cartesian; invalid dilutions skipped)")
    print(f"  max_time  : {cfg['max_time_s']} s")
    print(f"  rtol/atol : {cfg['reactor_rtol']} / {cfg['reactor_atol']}")
    if dry_run:
        print("Dry run — no Cantera solves.")
        return None

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["output_name"]

    tau = _load_existing(out_path, grid)
    if tau is None:
        tau = np.full(shape, np.nan, dtype=float)

    maps = _index_maps(grid)
    jobs = _jobs_from_grid(grid)
    n_cases = len(jobs)
    pending: list[IgnitionJob] = []
    for job in jobs:
        i = maps["T_K"][job.T_K]
        j = maps["p_Pa"][job.p_Pa]
        k = maps["phi"][job.phi]
        m = maps["X_H2O"][job.X_H2O]
        n = maps["X_Ar"][job.X_Ar]
        if np.isfinite(tau[i, j, k, m, n]):
            continue
        pending.append(job)

    print(f"  completed : {n_cases - len(pending)}")
    print(f"  pending   : {len(pending)}")

    n_workers = workers if workers is not None else cfg.get("n_workers")
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    n_workers = max(1, int(n_workers))

    results: list[IgnitionResult] = []
    failures = 0
    no_ign = 0

    def _store(res: IgnitionResult) -> None:
        nonlocal failures, no_ign
        i = maps["T_K"][res.T_K]
        j = maps["p_Pa"][res.p_Pa]
        k = maps["phi"][res.phi]
        m = maps["X_H2O"][res.X_H2O]
        n = maps["X_Ar"][res.X_Ar]
        if res.ignited and np.isfinite(res.tau_dTdt_max_s):
            tau[i, j, k, m, n] = float(res.tau_dTdt_max_s)
        else:
            tau[i, j, k, m, n] = np.nan
            no_ign += 1
            if res.error_message and "No ignition" not in res.error_message:
                failures += 1
        results.append(res)

    if not pending:
        print("Nothing to do.")
    elif n_workers == 1:
        _init_worker(cfg)
        for idx, job in enumerate(pending, 1):
            res = _solve_one(job)
            _store(res)
            if idx % 10 == 0 or idx == len(pending):
                print(f"  progress {idx}/{len(pending)}")
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(cfg,),
        ) as pool:
            futs = {pool.submit(_solve_one, job): job for job in pending}
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    res = fut.result()
                except Exception as exc:
                    job = futs[fut]
                    res = IgnitionResult(
                        T_K=job.T_K,
                        p_Pa=job.p_Pa,
                        phi=job.phi,
                        X_H2O=job.X_H2O,
                        X_Ar=job.X_Ar,
                        X_H2=float("nan"),
                        X_O2=float("nan"),
                        tau_dTdt_max_s=float("nan"),
                        tau_dT_s=float("nan"),
                        tau_OH_max_s=float("nan"),
                        tau_dOH_dt_max_s=float("nan"),
                        ignited=False,
                        error_message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    )
                _store(res)
                if done % 10 == 0 or done == len(pending):
                    print(f"  progress {done}/{len(pending)}")

    # Persist
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from noble_loop.combustion.autoignition_delay_table import save_autoignition_table

    mech_path = Path(cfg["mechanism_path"])
    try:
        import cantera as ct

        ct_version = ct.__version__
    except Exception:
        ct_version = "unknown"

    metadata = {
        "format": "noble_loop_autoignition_delay_v1",
        "generation_date_utc": datetime.now(timezone.utc).isoformat(),
        "mechanism_path": str(mech_path),
        "mechanism_sha256": _file_sha256(mech_path) if mech_path.is_file() else None,
        "cantera_version": ct_version,
        "ignition_criterion": "time_of_max_dT_dt",
        "secondary_criteria": {
            "temperature_rise_K": cfg["temperature_rise_K"],
            "max_OH": bool(cfg.get("record_oh_criteria", True)),
            "max_dOH_dt": bool(cfg.get("record_oh_criteria", True)),
        },
        "reactor": "IdealGasReactor adiabatic constant-volume",
        "solver_rtol": cfg["reactor_rtol"],
        "solver_atol": cfg["reactor_atol"],
        "max_time_s": cfg["max_time_s"],
        "tau_units": "s",
        "pressure_units": "Pa",
        "temperature_units": "K",
        "dilution_basis": "wet_mole_fraction",
        "species_definition": {
            "X_H2O": "wet mole fraction of water",
            "X_Ar": "wet mole fraction of argon",
            "phi": "mole (X_H2/X_O2)/2",
            "X_H2": "r*(2*phi)/(1+2*phi)",
            "X_O2": "r/(1+2*phi)",
            "r": "1-X_H2O-X_Ar",
        },
        "grids": {k: list(map(float, grid[k])) for k in grid},
        "n_cases": n_cases,
        "n_cases_raw_cartesian": n_raw,
        "n_ignited": int(np.isfinite(tau).sum()),
        "n_no_ignition": int((~np.isfinite(tau)).sum()),
        "n_solver_failures": failures,
        "invalid_dilution_policy": "skipped (X_H2O+X_Ar>=1 stored as NaN)",
    }
    save_autoignition_table(
        out_path,
        T_K=grid["T_K"],
        p_Pa=grid["p_Pa"],
        phi=grid["phi"],
        X_H2O=grid["X_H2O"],
        X_Ar=grid["X_Ar"],
        tau_s=tau,
        metadata=metadata,
    )

    # Also write long-form CSV of this run's results for inspection
    csv_path = out_dir / (Path(cfg["output_name"]).stem + "_results.csv")
    if results:
        import csv

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
            w.writeheader()
            for r in results:
                w.writerow(asdict(r))

    print("Summary")
    print(f"  ignited     : {metadata['n_ignited']}")
    print(f"  no-ignition : {metadata['n_no_ignition']}")
    print(f"  failures    : {failures}")
    print(f"  wrote       : {out_path}")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid",
        choices=("development", "production"),
        default="development",
        help="Preset grid (default: development)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report case count only")
    parser.add_argument("--workers", type=int, default=None, help="Process pool size")
    parser.add_argument("--max-time", type=float, default=None, help="Max reactor time [s]")
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Output NPZ filename inside data/autoignition/",
    )
    parser.add_argument(
        "--mechanism",
        type=str,
        default=None,
        help="Override mechanism YAML path",
    )
    args = parser.parse_args(argv)

    grid = DEVELOPMENT_GRID if args.grid == "development" else PRODUCTION_GRID
    cfg = dict(DEFAULT_CONFIG)
    if args.grid == "production":
        cfg["output_name"] = "h2_o2_ar_h2o_autoignition_delay_production.npz"
    if args.output_name:
        cfg["output_name"] = args.output_name
    if args.max_time is not None:
        cfg["max_time_s"] = float(args.max_time)
    if args.mechanism:
        cfg["mechanism_path"] = str(args.mechanism)

    print(json.dumps({k: (list(v) if isinstance(v, list) else v) for k, v in grid.items()}, indent=2))
    generate(grid=grid, cfg=cfg, dry_run=args.dry_run, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
