"""Chemistry-derived autoignition-delay lookup table.

Table axes (SI internally)::

    τ = f(T_u [K], p [Pa], φ [-], X_H2O [-], X_Ar [-])

Interpolation is performed in **log10(τ)** space with multilinear interpolation
on a regular grid. Invalid / no-ignition nodes are stored as NaN. A cell that
touches any NaN corner is rejected (no silent interpolation through invalid
points). Out-of-range queries raise by default; optional boundary clamping is
explicit.

Portable storage: NPZ array file + JSON sidecar metadata (numpy-native; no
HDF5 dependency).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from noble_loop.combustion.autoignition_mixture import AutoignitionMixture, build_mixture
from noble_loop.combustion.livengood_wu import DelayModel, OutOfRangePolicy

OutOfBoundsMode = Literal["error", "clamp"]


AXIS_NAMES = ("T_K", "p_Pa", "phi", "X_H2O", "X_Ar")


@dataclass(frozen=True)
class AutoignitionLookupResult:
    tau_s: float | None
    log10_tau: float | None
    was_clamped: bool
    interpolation_successful: bool
    no_ignition: bool
    warning_message: str


@dataclass
class AutoignitionDelayTable:
    """Rectangular 5-D ignition-delay table."""

    T_K: np.ndarray
    p_Pa: np.ndarray
    phi: np.ndarray
    X_H2O: np.ndarray
    X_Ar: np.ndarray
    tau_s: np.ndarray  # shape (nT, nP, nPhi, nW, nAr); NaN = no ignition
    metadata: dict[str, Any]
    source_path: Path | None = None

    @property
    def axes(self) -> tuple[np.ndarray, ...]:
        return (self.T_K, self.p_Pa, self.phi, self.X_H2O, self.X_Ar)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(a.size) for a in self.axes)

    def limits(self) -> dict[str, tuple[float, float]]:
        return {
            name: (float(ax[0]), float(ax[-1]))
            for name, ax in zip(AXIS_NAMES, self.axes, strict=True)
        }


def _require_sorted_unique(name: str, grid: np.ndarray) -> np.ndarray:
    g = np.asarray(grid, dtype=float).ravel()
    if g.size < 1:
        raise ValueError(f"Empty axis '{name}'")
    if not np.all(np.diff(g) > 0.0):
        raise ValueError(f"Axis '{name}' must be strictly increasing: {g}")
    return g


def validate_table(table: AutoignitionDelayTable) -> None:
    """Validate axis monotonicity and tau array shape."""
    for name, ax in zip(AXIS_NAMES, table.axes, strict=True):
        _require_sorted_unique(name, ax)
    expected = table.shape
    if table.tau_s.shape != expected:
        raise ValueError(
            f"tau_s shape {table.tau_s.shape} does not match axes {expected}"
        )
    if table.tau_s.dtype.kind not in "fc":
        raise ValueError("tau_s must be floating-point")


def _bracket(grid: np.ndarray, value: float) -> tuple[int, int, float, bool]:
    g = np.asarray(grid, dtype=float)
    if g.size == 1:
        return 0, 0, 0.0, abs(value - g[0]) > 1e-15
    if value < g[0] or value > g[-1]:
        if value < g[0]:
            return 0, 0, 0.0, True
        return g.size - 1, g.size - 1, 0.0, True
    i1 = int(np.searchsorted(g, value, side="right"))
    i0 = max(0, i1 - 1)
    i1 = min(g.size - 1, i1)
    if i0 == i1:
        return i0, i1, 0.0, False
    span = g[i1] - g[i0]
    t = 0.0 if abs(span) < 1e-18 else (value - g[i0]) / span
    return i0, i1, float(t), False


def _multilinear_log10(
    tau: np.ndarray,
    indices: Sequence[tuple[int, int, float]],
) -> tuple[float | None, bool]:
    """Multilinear interpolation of log10(tau) over a hyper-rectangle.

    Returns (log10_tau, ok). ``ok`` is False if any *contributing* corner
    (weight > 0) is non-finite or ≤0. Zero-weight corners are ignored so that
    exact grid-node queries still recover when a neighbour cell is NaN.
    """
    # Collect 2^ndim corner values
    ndim = len(indices)
    n_corners = 1 << ndim
    log_vals = np.empty(n_corners, dtype=float)
    weights = np.empty(n_corners, dtype=float)

    for c in range(n_corners):
        idx: list[int] = []
        w = 1.0
        for d, (i0, i1, t) in enumerate(indices):
            use_hi = bool((c >> d) & 1)
            idx.append(i1 if use_hi else i0)
            w *= t if use_hi else (1.0 - t)
        weights[c] = w
        # Exact face/node queries set some corner weights to 0 — skip those
        # so NaN neighbours do not poison a valid tabulated node.
        if w <= 1e-15:
            log_vals[c] = 0.0
            continue
        val = float(tau[tuple(idx)])
        if not np.isfinite(val) or val <= 0.0:
            return None, False
        log_vals[c] = np.log10(val)

    return float(np.dot(weights, log_vals)), True


def lookup_autoignition_delay(
    table: AutoignitionDelayTable,
    *,
    T_u_K: float,
    p_Pa: float,
    phi: float,
    X_H2O: float,
    X_Ar: float,
    out_of_range: OutOfBoundsMode = "error",
) -> AutoignitionLookupResult:
    """Interpolate τ [s] in log10 space at the requested state."""
    query = {
        "T_K": float(T_u_K),
        "p_Pa": float(p_Pa),
        "phi": float(phi),
        "X_H2O": float(X_H2O),
        "X_Ar": float(X_Ar),
    }
    limits = table.limits()
    brackets: list[tuple[int, int, float]] = []
    was_clamped = False
    for name, ax in zip(AXIS_NAMES, table.axes, strict=True):
        i0, i1, t, clamped = _bracket(ax, query[name])
        was_clamped = was_clamped or clamped
        brackets.append((i0, i1, t))

    if was_clamped and out_of_range == "error":
        lim_txt = ", ".join(
            f"{n}=[{lo:g},{hi:g}]" for n, (lo, hi) in limits.items()
        )
        raise ValueError(
            "Autoignition table query out of range: "
            f"T_u={T_u_K:g} K, p={p_Pa:g} Pa ({p_Pa/1e5:g} bar), "
            f"phi={phi:g}, X_H2O={X_H2O:g}, X_Ar={X_Ar:g}. "
            f"Table limits: {lim_txt}. "
            "Set out_of_range='clamp' to use boundary values (no extrapolation)."
        )

    log10_tau, ok = _multilinear_log10(table.tau_s, brackets)
    if not ok or log10_tau is None:
        return AutoignitionLookupResult(
            tau_s=None,
            log10_tau=None,
            was_clamped=was_clamped,
            interpolation_successful=False,
            no_ignition=True,
            warning_message=(
                "Interpolation rejected: one or more surrounding table nodes "
                f"are NaN/no-ignition near T_u={T_u_K:g} K, p={p_Pa:g} Pa, "
                f"phi={phi:g}, X_H2O={X_H2O:g}, X_Ar={X_Ar:g}. "
                "Invalid nodes are never treated as finite delay."
            ),
        )

    tau = float(10.0 ** log10_tau)
    warning = ""
    if was_clamped:
        warning = (
            "AUTOIGNITION TABLE CLAMP: query outside domain; using boundary cell. "
            f"Requested T_u={T_u_K:g} K, p={p_Pa:g} Pa, phi={phi:g}, "
            f"X_H2O={X_H2O:g}, X_Ar={X_Ar:g}; returned tau={tau:g} s."
        )
    return AutoignitionLookupResult(
        tau_s=tau,
        log10_tau=float(log10_tau),
        was_clamped=was_clamped,
        interpolation_successful=True,
        no_ignition=False,
        warning_message=warning,
    )


def save_autoignition_table(
    path: str | Path,
    *,
    T_K: Sequence[float],
    p_Pa: Sequence[float],
    phi: Sequence[float],
    X_H2O: Sequence[float],
    X_Ar: Sequence[float],
    tau_s: np.ndarray,
    metadata: Mapping[str, Any],
) -> Path:
    """Write NPZ data + JSON metadata sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    T = _require_sorted_unique("T_K", np.asarray(T_K, dtype=float))
    P = _require_sorted_unique("p_Pa", np.asarray(p_Pa, dtype=float))
    Ph = _require_sorted_unique("phi", np.asarray(phi, dtype=float))
    W = _require_sorted_unique("X_H2O", np.asarray(X_H2O, dtype=float))
    A = _require_sorted_unique("X_Ar", np.asarray(X_Ar, dtype=float))
    tau = np.asarray(tau_s, dtype=float)
    expected = (T.size, P.size, Ph.size, W.size, A.size)
    if tau.shape != expected:
        raise ValueError(f"tau_s shape {tau.shape} != {expected}")

    np.savez_compressed(
        path,
        T_K=T,
        p_Pa=P,
        phi=Ph,
        X_H2O=W,
        X_Ar=A,
        tau_s=tau,
    )
    meta = dict(metadata)
    meta.setdefault("format", "noble_loop_autoignition_delay_v1")
    meta.setdefault("tau_units", "s")
    meta.setdefault("pressure_units", "Pa")
    meta.setdefault("temperature_units", "K")
    meta.setdefault("dilution_basis", "wet_mole_fraction")
    meta.setdefault(
        "composition_definition",
        "X_H2O, X_Ar wet mole fractions; r=1-X_H2O-X_Ar; "
        "X_H2=r*(2*phi)/(1+2*phi); X_O2=r/(1+2*phi)",
    )
    meta.setdefault("interpolation", "multilinear in log10(tau)")
    meta.setdefault("axes", list(AXIS_NAMES))
    meta.setdefault(
        "axis_sizes",
        {n: int(s) for n, s in zip(AXIS_NAMES, expected, strict=True)},
    )
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if path.suffix == ".npz":
        meta_path = path.with_name(path.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_autoignition_table(path: str | Path) -> AutoignitionDelayTable:
    """Load an NPZ autoignition table and validate metadata/dimensions."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=False)
    required = {"T_K", "p_Pa", "phi", "X_H2O", "X_Ar", "tau_s"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"NPZ missing arrays {sorted(missing)}: {path}")

    meta_path = path.with_name(path.stem + "_meta.json")
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        fmt = metadata.get("format")
        if fmt not in (None, "noble_loop_autoignition_delay_v1"):
            raise ValueError(f"Unsupported table format {fmt!r} in {meta_path}")
        if metadata.get("tau_units") not in (None, "s"):
            raise ValueError(
                f"Expected tau_units='s', got {metadata.get('tau_units')!r}"
            )
        if metadata.get("pressure_units") not in (None, "Pa"):
            raise ValueError(
                f"Expected pressure_units='Pa', got {metadata.get('pressure_units')!r}"
            )

    table = AutoignitionDelayTable(
        T_K=np.asarray(data["T_K"], dtype=float),
        p_Pa=np.asarray(data["p_Pa"], dtype=float),
        phi=np.asarray(data["phi"], dtype=float),
        X_H2O=np.asarray(data["X_H2O"], dtype=float),
        X_Ar=np.asarray(data["X_Ar"], dtype=float),
        tau_s=np.asarray(data["tau_s"], dtype=float),
        metadata=metadata,
        source_path=path,
    )
    validate_table(table)
    return table


class TableDelayModel(DelayModel):
    """DelayModel wrapping :class:`AutoignitionDelayTable`."""

    name = "lookup_table"

    def __init__(
        self,
        table: AutoignitionDelayTable,
        *,
        out_of_range: OutOfRangePolicy = "error",
    ) -> None:
        self.table = table
        self.out_of_range: OutOfBoundsMode = (
            "clamp" if out_of_range == "clamp" else "error"
        )

    def tau_s(
        self,
        T_u_K: float,
        p_Pa: float,
        mix: AutoignitionMixture,
    ) -> float:
        res = lookup_autoignition_delay(
            self.table,
            T_u_K=T_u_K,
            p_Pa=p_Pa,
            phi=mix.phi,
            X_H2O=mix.X_H2O,
            X_Ar=mix.X_Ar,
            out_of_range=self.out_of_range,
        )
        if not res.interpolation_successful or res.tau_s is None:
            return float("nan")
        return float(res.tau_s)


class DouaudEyzatDelayModel(DelayModel):
    """DelayModel wrapping the gasoline Douaud–Eyzat correlation."""

    name = "douaud_eyzat"

    def __init__(self, octane_number: float = 90.0) -> None:
        from noble_loop.combustion.douaud_eyzat import DouaudEyzatParams

        self.params = DouaudEyzatParams(octane_number=float(octane_number))

    def tau_s(
        self,
        T_u_K: float,
        p_Pa: float,
        mix: AutoignitionMixture,
    ) -> float:
        del mix  # correlation ignores H2 mixture composition
        from noble_loop.combustion.douaud_eyzat import douaud_eyzat_tau_s

        return douaud_eyzat_tau_s(T_u_K, p_Pa, params=self.params)


def make_synthetic_table(
    *,
    T_K: Sequence[float],
    p_Pa: Sequence[float],
    phi: Sequence[float] = (1.0,),
    X_H2O: Sequence[float] = (0.0,),
    X_Ar: Sequence[float] = (0.0,),
    tau_fn=None,
) -> AutoignitionDelayTable:
    """Build an in-memory table from a callable ``tau_fn(T,p,phi,w,a) → s``."""
    if tau_fn is None:
        # Simple Arrhenius-like synthetic: tau = exp(B/T) / p^n
        def tau_fn(T, p, phi, w, a):  # type: ignore[misc]
            del phi, w, a
            return float(np.exp(8000.0 / T) / ((p / 1e5) ** 1.2) * 1e-4)

    T = np.asarray(T_K, dtype=float)
    P = np.asarray(p_Pa, dtype=float)
    Ph = np.asarray(phi, dtype=float)
    W = np.asarray(X_H2O, dtype=float)
    A = np.asarray(X_Ar, dtype=float)
    tau = np.empty((T.size, P.size, Ph.size, W.size, A.size), dtype=float)
    for i, t in enumerate(T):
        for j, p in enumerate(P):
            for k, ph in enumerate(Ph):
                for m, w in enumerate(W):
                    for n, a in enumerate(A):
                        build_mixture(ph, w, a)  # validate
                        tau[i, j, k, m, n] = float(tau_fn(t, p, ph, w, a))
    return AutoignitionDelayTable(
        T_K=T,
        p_Pa=P,
        phi=Ph,
        X_H2O=W,
        X_Ar=A,
        tau_s=tau,
        metadata={"format": "noble_loop_autoignition_delay_v1", "synthetic": True},
    )
