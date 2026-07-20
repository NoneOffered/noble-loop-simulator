"""Unit tests for cylinder wall heat-transfer diagnostic plot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from noble_loop.diagnostics import plot_cylinder_heat_transfer


@pytest.mark.unit
def test_cylinder_heat_transfer_plot_writes_png(tmp_path: Path) -> None:
    th = np.linspace(-100.0, 40.0, 40)
    # Positive into-gas early, then loss after combustion (negative into-gas)
    qdot = 2000.0 - 80.0 * (th + 20.0)  # W into gas
    qcum = np.cumsum(qdot) * (th[1] - th[0]) / (6.0 * 1500.0)  # rough
    result = SimpleNamespace(
        summary={
            "cylinder_heat_transfer": {
                "histories": {
                    "1": {
                        "cylinder_id": 1,
                        "theta_deg": th.tolist(),
                        "Q_dot_wall_W": qdot.tolist(),
                        "Q_wall_J": qcum.tolist(),
                        "h_W_m2K": [500.0] * len(th),
                    }
                }
            }
        },
        cylinders=[],
    )
    path = tmp_path / "cylinder_heat_transfer.png"
    plot_cylinder_heat_transfer(result, path)  # type: ignore[arg-type]
    assert path.is_file() and path.stat().st_size > 0
