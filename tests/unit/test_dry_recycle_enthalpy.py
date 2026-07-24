"""Perfect-dryer recycle must carry dry-gas enthalpy, not wet mixture h."""

from __future__ import annotations

import numpy as np
import pytest

from noble_loop.ode_system import (
    FastState,
    _rates_condenser,
    _rates_im,
    dry_recycle_stream_enthalpy,
)


def _fst(Y: np.ndarray, *, h: float, T: float = 800.0) -> FastState:
    return FastState(
        T=T,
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


@pytest.mark.unit
def test_dry_recycle_enthalpy_splits_wet_stream() -> None:
    h_wet = -2.0e6
    h_strip = -1.3e7
    m_wet = 0.01
    y_w = 0.15
    m_dry = m_wet * (1.0 - y_w)
    h_dry = dry_recycle_stream_enthalpy(m_wet, h_wet, m_dry, h_strip)
    # ṁ_wet·h_wet = ṁ_dry·h_dry + ṁ_strip·h_strip
    assert m_wet * h_wet == pytest.approx(m_dry * h_dry + (m_wet - m_dry) * h_strip)
    # Dry gas is less negative than wet mixture enthalpy
    assert h_dry > h_wet


@pytest.mark.unit
def test_im_and_cd_use_dry_recycle_enthalpy() -> None:
    """CD→IM dry ṁ must not carry wet h (that collapses IM toward the T floor)."""
    # Species: O2, H2O, AR
    Y_im = np.array([0.2, 0.0, 0.8])
    Y_cd_wet = np.array([0.17, 0.15, 0.68])
    Y_dry = np.array([0.2, 0.0, 0.8])
    Y_em = np.array([0.1, 0.2, 0.7])

    h_wet = -2.0e6
    h_strip = -1.3e7
    m_wet = 0.01
    m_dry = 0.0085
    h_dry = dry_recycle_stream_enthalpy(m_wet, h_wet, m_dry, h_strip)

    im = _fst(Y_im, h=5.0e5, T=350.0)
    cd = _fst(Y_cd_wet, h=h_wet, T=800.0)
    em = _fst(Y_em, h=1.0e6, T=900.0)

    # Wrong legacy path: dry ṁ × wet h
    _dm_bad, dU_im_bad, _ = _rates_im(
        0.05,
        0.0,
        im,
        Y_im,
        m_dry,
        cd,
        [],
        3,
        0.0,
        amb_Y_in=Y_dry,
        amb_h_in=None,  # falls back to cd.h (wet)
    )
    _dm_ok, dU_im_ok, _ = _rates_im(
        0.05,
        0.0,
        im,
        Y_im,
        m_dry,
        cd,
        [],
        3,
        0.0,
        amb_Y_in=Y_dry,
        amb_h_in=h_dry,
    )
    assert dU_im_ok == pytest.approx(m_dry * h_dry)
    assert dU_im_bad == pytest.approx(m_dry * h_wet)
    assert dU_im_ok > dU_im_bad  # less energy deficit into IM

    _dm_cd, dU_cd, _ = _rates_condenser(
        0.05,
        0.0,
        cd,
        Y_cd_wet,
        0.0,
        em,
        Y_em,
        m_dry,
        im,
        3,
        0.0,
        Y_out_recycle=Y_dry,
        h_out_recycle=h_dry,
    )
    # CD loses the same enthalpy IM gains (antisymmetric recycle gas)
    assert dU_cd == pytest.approx(-m_dry * h_dry)
