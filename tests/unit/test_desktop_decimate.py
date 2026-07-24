"""Unit tests for large-N series decimation used by the desktop UI."""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.desktop.decimate import (
    lttb_downsample,
    minmax_downsample,
    needs_decimation,
    prepare_series,
)


@pytest.mark.unit
def test_minmax_preserves_extrema_at_100k():
    n = 100_000
    x = np.linspace(0.0, 720.0, n)
    y = np.sin(2 * np.pi * x / 720.0)
    y[12_345] = 50.0
    y[67_890] = -40.0
    xd, yd = minmax_downsample(x, y, 4_000)
    assert xd.size <= 4_000
    assert xd.size >= 100
    assert float(np.max(yd)) == pytest.approx(50.0)
    assert float(np.min(yd)) == pytest.approx(-40.0)


@pytest.mark.unit
def test_lttb_reduces_20k():
    n = 20_000
    x = np.linspace(0.0, 1.0, n)
    y = np.cos(40 * np.pi * x) + 0.1 * np.random.default_rng(0).normal(size=n)
    xd, yd = lttb_downsample(x, y, 2_000)
    assert xd.size == 2_000
    assert xd[0] == pytest.approx(x[0])
    assert xd[-1] == pytest.approx(x[-1])


@pytest.mark.unit
def test_prepare_series_viewport():
    x = np.linspace(0.0, 720.0, 50_000)
    y = np.linspace(-1.0, 1.0, 50_000)
    xd, yd, meta = prepare_series(x, y, xlim=(100.0, 200.0), budget=1_000)
    assert meta["decimated"] is True
    assert meta["n_full"] == 50_000
    assert xd.size <= 1_200
    assert float(xd.min()) >= 90.0
    assert float(xd.max()) <= 210.0


@pytest.mark.unit
def test_needs_decimation_threshold():
    assert needs_decimation(5000, target=4000)
    assert not needs_decimation(100, target=4000)
