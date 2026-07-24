"""Full-parity desktop shell: FastAPI + bundled React CAE in Qt WebEngine.

This is the same UI as the web CAE (project, sweeps, optimisation, Hamilton,
ntfy, balances, duration maps) running inside a native window — no external
browser. Use ``noble-loop-desktop --native`` for the matplotlib-only shell.
"""

from __future__ import annotations

import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QMainWindow, QMessageBox

REPO_ROOT = Path(__file__).resolve().parents[3]
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def frontend_ready() -> bool:
    return (FRONTEND_DIST / "index.html").is_file()


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def wait_health(url: str, *, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.2)
    return False


def start_api_server(*, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> tuple[str, threading.Thread]:
    """Start uvicorn serving API + frontend/dist in a daemon thread."""
    import uvicorn

    from noble_loop.api.app import app as fastapi_app

    # Ensure static UI is mounted (idempotent).
    from noble_loop.api.app import mount_frontend

    mount_frontend(fastapi_app)

    config = uvicorn.Config(
        fastapi_app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _run() -> None:
        server.run()

    thread = threading.Thread(target=_run, name="npl-desktop-api", daemon=True)
    thread.start()
    base = f"http://{host}:{port}"
    if not wait_health(f"{base}/api/health"):
        raise RuntimeError(f"API failed to start at {base}")
    return base, thread


def pick_port(host: str = DEFAULT_HOST, preferred: int = DEFAULT_PORT) -> int:
    if not _port_open(host, preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class CaeShellWindow(QMainWindow):
    """Native window hosting the full React CAE."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/") + "/"
        self.setWindowTitle("Noble Loop Simulator")
        self.resize(1600, 1000)

        self.view = QWebEngineView(self)
        self.setCentralWidget(self.view)
        self.view.load(QUrl(self.base_url))

        file_menu = self.menuBar().addMenu("&File")
        reload_act = QAction("Reload CAE", self)
        reload_act.triggered.connect(self.view.reload)
        file_menu.addAction(reload_act)
        open_ext = QAction("Open in system browser…", self)
        open_ext.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(self.base_url)))
        file_menu.addAction(open_ext)
        file_menu.addSeparator()
        quit_act = QAction("Quit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("About", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            "Noble Loop Simulator — desktop CAE\n\n"
            "Full parity with the web interface (project, sweeps, optimisation,\n"
            "Hamilton, ntfy, balances, duration maps) inside a native window.\n\n"
            f"Serving: {self.base_url}",
        )


def launch_cae_shell(
    *,
    host: str = DEFAULT_HOST,
    port: int | None = None,
) -> int:
    """Boot API+UI and show the Qt shell. Returns QApplication exit code."""
    import sys

    from PySide6.QtWidgets import QApplication

    if not frontend_ready():
        raise FileNotFoundError(
            f"Frontend build missing at {FRONTEND_DIST}. "
            "Run: cd frontend && npx vite build"
        )

    port = int(port if port is not None else pick_port(host, DEFAULT_PORT))
    base, _thread = start_api_server(host=host, port=port)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Noble Loop Simulator")
    app.setOrganizationName("NobleLoop")
    win = CaeShellWindow(base)
    win.show()
    return int(app.exec())
