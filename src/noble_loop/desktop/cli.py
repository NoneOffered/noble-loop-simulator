"""CLI entry for the desktop application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Noble Loop Simulator — desktop CAE (full web parity in a native window). "
            "Pass --native for the matplotlib-only shell."
        ),
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Launch the matplotlib-native shell instead of the full CAE",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Engine YAML to preload (--native only)",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Results folder to open on launch (--native only)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="API bind host (CAE shell)")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="API bind port (default 8765, or next free). CAE shell only.",
    )
    args = parser.parse_args(argv)

    if not args.native:
        # Full parity: React CAE inside Qt WebEngine (no external browser).
        from noble_loop.desktop.cae_shell import launch_cae_shell

        try:
            raise SystemExit(launch_cae_shell(host=args.host, port=args.port))
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            print("Falling back to --native shell.", file=sys.stderr)
            args.native = True

    # Matplotlib must use the QtAgg backend before any pyplot import in the UI.
    import matplotlib

    matplotlib.use("QtAgg")

    from PySide6.QtWidgets import QApplication

    from noble_loop.desktop.main_window import MainWindow
    from noble_loop.desktop.style import apply_publication_style

    apply_publication_style()
    app = QApplication(sys.argv)
    app.setApplicationName("Noble Loop Simulator")
    app.setOrganizationName("NobleLoop")

    win = MainWindow()
    if args.config is not None:
        win._config_path = Path(args.config)
        win._refresh_config_label()
    if args.results is not None:
        win._load_results(Path(args.results))
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
