"""Generate Wiebe burn-duration maps from the existing flame-speed table.

Does not re-run Cantera. Example::

    python scripts/plot_wiebe_burn_duration_maps.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from noble_loop.combustion.duration_maps import export_wiebe_duration_maps


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=root
        / "data"
        / "flame_speed"
        / "h2_o2_ar_h2o_laminar_flame_speed.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to the flame-speed CSV directory",
    )
    parser.add_argument(
        "--soc",
        type=float,
        default=-10.0,
        help="Hydrogen SOC [deg aTDC] used for turbulence-scaled duration",
    )
    args = parser.parse_args()
    paths = export_wiebe_duration_maps(
        flame_speed_csv=args.csv,
        out_dir=args.out_dir,
        hydrogen_SOC_deg_aTDC=args.soc,
    )
    for k, p in paths.items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()
