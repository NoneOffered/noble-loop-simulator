"""Native desktop UI for the Noble Loop Simulator (no browser)."""

from __future__ import annotations

__all__ = ["main"]


def main() -> None:
    from noble_loop.desktop.cli import main as _main

    _main()
