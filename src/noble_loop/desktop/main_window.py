"""Main window for the native Noble Loop desktop application."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from noble_loop.config import load_config
from noble_loop.desktop.canvas import PublicationCanvas
from noble_loop.desktop.charts import ChartSpec, discover_result_charts
from noble_loop.desktop.workers import SimulationWorker, config_summary, start_simulation_thread

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "config" / "conventional_engine.yaml"
DEFAULT_OUT = REPO_ROOT / "results" / "desktop_run"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Noble Loop Simulator — Desktop")
        self.resize(1400, 900)

        self._config_path = DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else Path()
        self._out_dir = DEFAULT_OUT
        self._charts: list[ChartSpec] = []
        self._thread = None
        self._worker: SimulationWorker | None = None

        self._build_ui()
        self._build_menu()
        self._refresh_config_label()
        # Auto-load last desktop / UI results if present.
        for candidate in (DEFAULT_OUT, REPO_ROOT / "results" / "ui_run"):
            if (candidate / "cycle.csv").is_file():
                self._out_dir = candidate
                self._load_results(candidate)
                break

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_cfg = QAction("Open config…", self)
        open_cfg.triggered.connect(self._open_config)
        file_menu.addAction(open_cfg)
        open_res = QAction("Open results folder…", self)
        open_res.triggered.connect(self._open_results)
        file_menu.addAction(open_res)
        file_menu.addSeparator()
        quit_act = QAction("Quit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        help_menu = self.menuBar().addMenu("&Help")
        about = QAction("About", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)

        run_box = QGroupBox("Run")
        form = QFormLayout(run_box)

        self._cfg_label = QLabel("")
        self._cfg_label.setWordWrap(True)
        form.addRow("Config", self._cfg_label)

        self._mode = QComboBox()
        self._mode.addItems(["fired", "motored"])
        form.addRow("Mode", self._mode)

        self._speed = QDoubleSpinBox()
        self._speed.setRange(100.0, 20000.0)
        self._speed.setDecimals(0)
        self._speed.setSuffix(" rpm")
        self._speed.setValue(2000.0)
        form.addRow("Speed", self._speed)

        self._max_cycles = QSpinBox()
        self._max_cycles.setRange(1, 5000)
        self._max_cycles.setValue(30)
        form.addRow("Max cycles", self._max_cycles)

        self._ca_step = QDoubleSpinBox()
        self._ca_step.setRange(0.05, 5.0)
        self._ca_step.setDecimals(3)
        self._ca_step.setSingleStep(0.05)
        self._ca_step.setSuffix(" °")
        self._ca_step.setValue(0.5)
        form.addRow("CA step", self._ca_step)

        self._out_label = QLabel(str(self._out_dir))
        self._out_label.setWordWrap(True)
        form.addRow("Output", self._out_label)

        btn_row = QHBoxLayout()
        self._run_btn = QPushButton("Run simulation")
        self._run_btn.clicked.connect(self._start_run)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel_run)
        btn_row.addWidget(self._run_btn)
        btn_row.addWidget(self._cancel_btn)
        form.addRow(btn_row)

        left_layout.addWidget(run_box)

        charts_box = QGroupBox("Charts")
        charts_layout = QVBoxLayout(charts_box)
        self._chart_list = QListWidget()
        self._chart_list.currentRowChanged.connect(self._on_chart_selected)
        charts_layout.addWidget(self._chart_list)
        reload_btn = QPushButton("Reload results")
        reload_btn.clicked.connect(lambda: self._load_results(self._out_dir))
        charts_layout.addWidget(reload_btn)
        left_layout.addWidget(charts_box, stretch=1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        self._canvas = PublicationCanvas()
        right_layout.addWidget(self._canvas, stretch=1)

        log_box = QGroupBox("Log")
        log_layout = QVBoxLayout(log_box)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(9)
        self._log.setFont(mono)
        self._log.setFixedHeight(160)
        log_layout.addWidget(self._log)
        right_layout.addWidget(log_box)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 1060])

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _refresh_config_label(self) -> None:
        if not self._config_path or not self._config_path.is_file():
            self._cfg_label.setText("(no config)")
            return
        try:
            cfg = load_config(self._config_path)
            self._cfg_label.setText(f"{self._config_path.name}\n{config_summary(cfg)}")
            self._speed.setValue(float(cfg.engine.speed_rpm))
            self._max_cycles.setValue(int(cfg.numerics.max_cycles))
            self._ca_step.setValue(float(cfg.numerics.ca_step_deg))
        except Exception as exc:  # noqa: BLE001
            self._cfg_label.setText(f"{self._config_path.name}\n({exc})")

    def _append_log(self, msg: str) -> None:
        self._log.appendPlainText(msg)
        self.statusBar().showMessage(msg[:120])

    def _open_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open engine config",
            str(self._config_path.parent if self._config_path else REPO_ROOT),
            "YAML (*.yaml *.yml);;All files (*)",
        )
        if path:
            self._config_path = Path(path)
            self._refresh_config_label()

    def _open_results(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "Open results folder",
            str(self._out_dir if self._out_dir.is_dir() else REPO_ROOT / "results"),
        )
        if path:
            self._out_dir = Path(path)
            self._out_label.setText(str(self._out_dir))
            self._load_results(self._out_dir)

    def _load_results(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        self._out_dir = out_dir
        self._out_label.setText(str(out_dir))
        self._charts = discover_result_charts(out_dir)
        self._chart_list.clear()
        for spec in self._charts:
            item = QListWidgetItem(f"[{spec.chart_id}] {spec.title}")
            self._chart_list.addItem(item)
        if self._charts:
            self._chart_list.setCurrentRow(0)
            self._append_log(f"Loaded {len(self._charts)} charts from {out_dir}")
        else:
            self._canvas.clear()
            self._append_log(f"No charts found in {out_dir}")

    def _on_chart_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._charts):
            self._canvas.clear()
            return
        self._canvas.set_chart(self._charts[row])

    def _start_run(self) -> None:
        if self._worker is not None:
            QMessageBox.warning(self, "Busy", "A simulation is already running.")
            return
        if not self._config_path.is_file():
            QMessageBox.warning(self, "Config", "Choose a valid config YAML first.")
            return
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._run_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._append_log("Starting simulation…")

        worker = SimulationWorker(
            config_path=self._config_path,
            out_dir=self._out_dir,
            mode=self._mode.currentText(),
            max_cycles=int(self._max_cycles.value()),
            ca_step_deg=float(self._ca_step.value()),
            speed_rpm=float(self._speed.value()),
        )
        worker.progress.connect(self._append_log)
        worker.finished.connect(self._on_run_finished)
        worker.failed.connect(self._on_run_failed)
        self._worker = worker
        self._thread, _ = start_simulation_thread(worker)

    def _cancel_run(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self._append_log("Cancel requested…")

    def _on_run_finished(self, payload: dict) -> None:
        self._worker = None
        self._thread = None
        self._run_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        out = Path(payload["out_dir"])
        ok = "converged" if payload.get("converged") else "not converged"
        self._append_log(f"Done — {ok}, {payload.get('cycles_run')} cycles → {out}")
        self._load_results(out)

    def _on_run_failed(self, message: str) -> None:
        self._worker = None
        self._thread = None
        self._run_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._append_log(f"ERROR: {message}")
        QMessageBox.critical(self, "Simulation failed", message)

    def _about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            "Noble Loop Simulator — native desktop UI\n\n"
            "Runs locally without a browser.\n"
            "Charts use publication styling; large series are viewport-decimated "
            "for stable interaction (20k–100k+ points) and exported at full resolution.",
        )
