"""Total gas-path inventory helper."""

from __future__ import annotations

import pandas as pd
import pytest

from noble_loop.plotting import last_system_total_mass_kg, system_total_mass_from_convergence_df


@pytest.mark.unit
def test_last_system_total_mass_kg_prefers_end_of_cycle_column() -> None:
    summary = {
        "convergence_history": [
            {"cycle": 1, "m_system_total_kg": 0.001},
            {"cycle": 2, "m_system_total_kg": 0.0012},
        ]
    }
    assert last_system_total_mass_kg(summary) == pytest.approx(0.0012)


@pytest.mark.unit
def test_system_total_mass_from_cycle_mean_fallback() -> None:
    df = pd.DataFrame(
        {
            "cycle": [1, 2],
            "m_im_mean_kg": [0.0002, 0.0003],
            "m_em_mean_kg": [0.0001, 0.0001],
            "m_cyl1_mean_kg": [0.0004, 0.0005],
        }
    )
    total = system_total_mass_from_convergence_df(df)
    assert float(total.iloc[-1]) == pytest.approx(0.0009)
    assert last_system_total_mass_kg({"convergence_history": df.to_dict("records")}) == pytest.approx(
        0.0009
    )
