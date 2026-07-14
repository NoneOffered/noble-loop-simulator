"""Example: run motored four-cylinder engine and export diagnostics."""

from __future__ import annotations

from pathlib import Path

from noble_loop.diagnostics import run_and_export

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "results" / "motored"
    result = run_and_export(ROOT / "config" / "conventional_engine.yaml", out, mode="motored")
    print(f"Converged: {result.converged} in {result.cycles_run} cycles")
    print(f"Mass residual (rel): {result.summary.get('mass_residual_rel')}")
    print(f"Energy residual (rel): {result.summary.get('energy_residual_rel')}")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
