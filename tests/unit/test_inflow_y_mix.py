"""Mass-weighted inflow mixing must not invent ballast from reverse flow."""

from __future__ import annotations

import numpy as np

from noble_loop.ode_system import FastState, _rates_im


def _fst(Y: np.ndarray, *, h: float = 1.0e6) -> FastState:
    return FastState(
        T=300.0,
        P=1.0e5,
        density=1.0,
        u=h - 1.0e5,
        h=h,
        cp=1000.0,
        cv=700.0,
        gamma=1.4,
        R=287.0,
        Y=Y,
    )


def test_im_mixes_recycle_and_cylinder_reverse_y() -> None:
    """Recycle + intake reverse must mass-weight Y_in (not last-writer-wins)."""
    # All tracked species are state: O2, H2, AR
    Y_im = np.array([0.1, 0.1, 0.8])
    Y_recycle = np.array([0.2, 0.0, 0.8])
    Y_cyl = np.array([0.0, 0.5, 0.5])
    im = _fst(Y_im)
    amb = _fst(Y_recycle, h=2.0e6)
    cyl_fst = _fst(Y_cyl, h=3.0e6)
    # Include a zero-flow cylinder that must not poison the mix accumulator
    Y_poison = np.array([0.0, 0.0, 1.0])
    cyl_fluxes = [
        (object(), 0.0, 0.0, _fst(Y_poison), Y_poison),
        (object(), -0.02, 0.0, cyl_fst, Y_cyl),
    ]
    n_sp = 3

    dm, _dU, ds = _rates_im(
        0.05,
        0.0,
        im,
        Y_im,
        0.03,
        amb,
        cyl_fluxes,
        n_sp,
        0.0,
        amb_Y_in=Y_recycle,
    )

    m_in = 0.05
    Y_in = (0.02 * Y_cyl + 0.03 * Y_recycle) / m_in
    ds_expected = m_in * Y_in

    assert dm == m_in
    np.testing.assert_allclose(ds, ds_expected, rtol=1e-12)
    # Poisoned mix would be (0 + recycle) or include Y_poison / mdot
    assert abs(float(ds.sum()) - dm) < 1e-12
    ds_wrong = m_in * Y_recycle
    assert abs(ds[1] - ds_wrong[1]) > 1e-6
