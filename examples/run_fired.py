"""Example: run fired (Wiebe placeholder) four-cylinder engine."""

from __future__ import annotations

from pathlib import Path

from noble_loop.diagnostics import run_and_export

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "results" / "fired"
    result = run_and_export(ROOT / "config" / "conventional_engine.yaml", out, mode="fired")
    print(f"Converged: {result.converged} in {result.cycles_run} cycles")
    print("NOTE: Wiebe stage proves software coupling only — not combustion validation.")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
