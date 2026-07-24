"""Stable large-N series reduction for interactive matplotlib charts.

Interactive redraws stay responsive at 20k–100k+ samples by keeping the full
arrays in memory and plotting a viewport-aware min–max envelope (preserves
extrema) or LTTB (shape-preserving). Exports always use the full series.
"""

from __future__ import annotations

import numpy as np

# Target vertices for interactive display at 1:1 zoom.
DEFAULT_DISPLAY_BUDGET = 4_000
# Hard floor / ceiling so zoom never collapses or explodes point count.
_MIN_BUDGET = 256
_MAX_BUDGET = 12_000


def display_budget(n: int, *, target: int = DEFAULT_DISPLAY_BUDGET) -> int:
    """Return how many points to draw for a series of length *n*."""
    if n <= 0:
        return 0
    return int(min(n, max(_MIN_BUDGET, min(int(target), _MAX_BUDGET))))


def needs_decimation(n: int, *, target: int = DEFAULT_DISPLAY_BUDGET) -> bool:
    return int(n) > int(target)


def slice_by_xlim(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict to samples inside *xlim* (with a one-bin pad)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size == 0 or xlim is None:
        return xa, ya
    lo, hi = float(xlim[0]), float(xlim[1])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return xa, ya
    pad = 0.02 * (hi - lo)
    mask = (xa >= lo - pad) & (xa <= hi + pad)
    if not np.any(mask):
        # Fall back to nearest neighbours so the axes are not empty.
        mid = 0.5 * (lo + hi)
        i = int(np.argmin(np.abs(xa - mid)))
        i0 = max(0, i - 1)
        i1 = min(xa.size, i + 2)
        return xa[i0:i1], ya[i0:i1]
    return xa[mask], ya[mask]


def minmax_downsample(x: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Bucket min–max downsample: two extrema per bucket, order preserved.

    Guarantees peaks / troughs survive — critical for pressure and mdot traces.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = int(xa.size)
    if n == 0 or n_out <= 0:
        return xa[:0], ya[:0]
    if n <= n_out:
        return xa, ya
    # Even number of slots (min+max pairs); keep endpoints.
    n_inner = max(2, n_out - 2)
    if n_inner % 2:
        n_inner -= 1
    n_buckets = max(1, n_inner // 2)
    edges = np.linspace(1, n - 1, n_buckets + 1, dtype=int)
    out_x: list[float] = [float(xa[0])]
    out_y: list[float] = [float(ya[0])]
    for b0, b1 in zip(edges[:-1], edges[1:]):
        if b1 <= b0:
            continue
        sl = slice(int(b0), int(b1))
        ys = ya[sl]
        xs = xa[sl]
        i_min = int(np.argmin(ys))
        i_max = int(np.argmax(ys))
        pair = (i_min, i_max) if i_min < i_max else (i_max, i_min)
        for i in pair:
            out_x.append(float(xs[i]))
            out_y.append(float(ys[i]))
    out_x.append(float(xa[-1]))
    out_y.append(float(ya[-1]))
    return np.asarray(out_x, dtype=float), np.asarray(out_y, dtype=float)


def lttb_downsample(x: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Largest-Triangle-Three-Buckets downsample (Sveinn Steinarsson)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = int(xa.size)
    if n == 0 or n_out <= 0:
        return xa[:0], ya[:0]
    if n <= n_out or n_out < 3:
        return xa, ya

    bucket_size = (n - 2) / (n_out - 2)
    keep = np.empty(n_out, dtype=np.intp)
    keep[0] = 0
    keep[-1] = n - 1
    a = 0
    for i in range(n_out - 2):
        avg_range_start = int(np.floor((i + 1) * bucket_size)) + 1
        avg_range_end = int(np.floor((i + 2) * bucket_size)) + 1
        avg_range_end = min(avg_range_end, n)
        if avg_range_end <= avg_range_start:
            avg_range_end = avg_range_start + 1
        avg_x = float(np.mean(xa[avg_range_start:avg_range_end]))
        avg_y = float(np.mean(ya[avg_range_start:avg_range_end]))

        range_offs = int(np.floor(i * bucket_size)) + 1
        range_to = int(np.floor((i + 1) * bucket_size)) + 1
        range_to = min(range_to, n - 1)
        if range_to <= range_offs:
            range_to = range_offs + 1

        point_ax = float(xa[a])
        point_ay = float(ya[a])
        max_area = -1.0
        next_a = range_offs
        for j in range(range_offs, range_to):
            area = abs(
                (point_ax - avg_x) * (ya[j] - point_ay)
                - (point_ax - xa[j]) * (avg_y - point_ay)
            ) * 0.5
            if area > max_area:
                max_area = area
                next_a = j
        keep[i + 1] = next_a
        a = next_a
    return xa[keep], ya[keep]


def prepare_series(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlim: tuple[float, float] | None = None,
    budget: int = DEFAULT_DISPLAY_BUDGET,
    method: str = "minmax",
) -> tuple[np.ndarray, np.ndarray, dict[str, int | str | bool]]:
    """Viewport-crop then downsample for display.

    Returns ``(x_draw, y_draw, meta)`` where *meta* describes what happened.
    """
    xs, ys = slice_by_xlim(x, y, xlim)
    n_full = int(np.asarray(x).size)
    n_view = int(xs.size)
    target = display_budget(n_view, target=budget)
    meta: dict[str, int | str | bool] = {
        "n_full": n_full,
        "n_view": n_view,
        "n_drawn": n_view,
        "decimated": False,
        "method": method,
    }
    if n_view <= target:
        return xs, ys, meta
    if method == "lttb":
        xd, yd = lttb_downsample(xs, ys, target)
    else:
        xd, yd = minmax_downsample(xs, ys, target)
    meta["n_drawn"] = int(xd.size)
    meta["decimated"] = True
    return xd, yd, meta
