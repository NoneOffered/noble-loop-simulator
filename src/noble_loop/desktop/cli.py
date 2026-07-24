"""CLI entry for the native desktop application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Noble Loop Simulator — native desktop UI (no browser)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Engine YAML to preload",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Results folder to open on launch",
    )
    args = parser.parse_args(argv)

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
