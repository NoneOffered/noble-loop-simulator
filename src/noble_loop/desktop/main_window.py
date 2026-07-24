"""Main window for the native Noble Loop desktop application."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from noble_loop.config import load_config
from noble_loop.desktop.canvas import PublicationCanvas
from noble_loop.desktop.catalog import (
    CYCLE_PLOT_DEFS,
    DEFAULT_CYCLE_PLOT_IDS,
    available_catalog_ids,
    build_catalog_payload,
    build_selected_catalog_charts,
)
from noble_loop.desktop.charts import ChartSpec, discover_result_charts
from noble_loop.desktop.kpis import dashboard_kpis, format_kpi, meta_line
from noble_loop.desktop.optimisation_view import OptimisationView
from noble_loop.desktop.sweep_view import (
    DEFAULT_SWEEP_KPIS,
    SWEEP_AXIS_DEFS,
    available_sweep_kpis,
    axis_def,
    build_sweep_charts,
    linspace_range,
    load_sweep_csv,
    sweep_summary,
)
from noble_loop.desktop.workers import (
    SimulationWorker,
    SweepWorker,
    config_summary,
    start_simulation_thread,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "config" / "conventional_engine.yaml"
DEFAULT_OUT = REPO_ROOT / "results" / "desktop_run"
DEFAULT_SWEEP = REPO_ROOT / "results" / "sweeps" / "parameter_sweep.csv"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Noble Loop Simulator — Desktop")
        self.resize(1480, 960)

        self._config_path = DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else Path()
        self._out_dir = DEFAULT_OUT
        self._sweep_path = DEFAULT_SWEEP if DEFAULT_SWEEP.is_file() else Path()
        self._export_charts: list[ChartSpec] = []
        self._catalog_charts: list[ChartSpec] = []
        self._sweep_charts: list[ChartSpec] = []
        self._plot_checks: dict[str, QCheckBox] = {}
        self._sweep_checks: dict[str, QCheckBox] = {}
        self._kpi_labels: list[QLabel] = []
        self._thread = None
        self._worker: SimulationWorker | SweepWorker | None = None

        self._build_ui()
        self._build_menu()
        self._refresh_config_label()
        for candidate in (DEFAULT_OUT, REPO_ROOT / "results" / "ui_run"):
            if (candidate / "cycle.csv").is_file():
                self._out_dir = candidate
                self._load_results(candidate)
                break
        if self._sweep_path.is_file():
            self._load_sweep(self._sweep_path)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_cfg = QAction("Open config…", self)
        open_cfg.triggered.connect(self._open_config)
        file_menu.addAction(open_cfg)
        open_res = QAction("Open results folder…", self)
        open_res.triggered.connect(self._open_results)
        file_menu.addAction(open_res)
        open_sw = QAction("Open sweep CSV…", self)
        open_sw.triggered.connect(self._open_sweep)
        file_menu.addAction(open_sw)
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
        outer = QVBoxLayout(root)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, stretch=1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.addWidget(self._build_run_box())
        left_layout.addWidget(self._build_kpi_box())
        left_layout.addStretch(1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_cycle_tab(), "Crank-angle plots")
        self._tabs.addTab(self._build_sweep_tab(), "Parameter sweeps")
        self._opt_view = OptimisationView(
            repo_root=REPO_ROOT,
            config_path_getter=lambda: self._config_path,
            log_fn=self._append_log,
            progress_fn=self._set_progress,
        )
        self._tabs.addTab(self._opt_view, "Optimisation")
        self._tabs.addTab(self._build_exports_tab(), "Exported figures")
        right_layout.addWidget(self._tabs, stretch=1)

        log_box = QGroupBox("Diagnostics")
        log_layout = QVBoxLayout(log_box)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        log_layout.addWidget(self._progress)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(9)
        self._log.setFont(mono)
        self._log.setFixedHeight(150)
        log_layout.addWidget(self._log)
        right_layout.addWidget(log_box)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1120])

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _build_run_box(self) -> QWidget:
        run_box = QGroupBox("Single-case run")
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

        self._o2 = QDoubleSpinBox()
        self._o2.setRange(0.01, 20.0)
        self._o2.setDecimals(3)
        self._o2.setSingleStep(0.05)
        self._o2.setSuffix(" g/cycle")
        self._o2.setValue(0.78)
        self._o2.setToolTip("O₂ dose per engine cycle (stoich H₂ follow-on), matching the web UI.")
        form.addRow("O₂ load", self._o2)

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
        return run_box

    def _build_kpi_box(self) -> QWidget:
        box = QGroupBox("Dashboard KPIs")
        layout = QVBoxLayout(box)
        self._meta_label = QLabel("No results loaded")
        self._meta_label.setWordWrap(True)
        layout.addWidget(self._meta_label)
        grid = QGridLayout()
        self._kpi_labels = []
        for i in range(8):
            lab = QLabel("—")
            lab.setWordWrap(True)
            lab.setStyleSheet(
                "QLabel { background: #f4f4f4; border: 1px solid #d0d0d0; padding: 6px; }"
            )
            grid.addWidget(lab, i // 2, i % 2)
            self._kpi_labels.append(lab)
        layout.addLayout(grid)
        return box

    def _build_cycle_tab(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        side = QVBoxLayout()

        cyl_row = QHBoxLayout()
        cyl_row.addWidget(QLabel("Cylinder"))
        self._cyl = QComboBox()
        self._cyl.addItems(["1", "2", "3", "4"])
        self._cyl.currentIndexChanged.connect(self._refresh_catalog_charts)
        cyl_row.addWidget(self._cyl)
        side.addLayout(cyl_row)

        side.addWidget(QLabel("Plot catalog (web-aligned)"))
        for d in CYCLE_PLOT_DEFS:
            cb = QCheckBox(d.label)
            cb.setChecked(d.id in DEFAULT_CYCLE_PLOT_IDS)
            cb.stateChanged.connect(self._refresh_catalog_charts)
            self._plot_checks[d.id] = cb
            side.addWidget(cb)

        self._catalog_list = QListWidget()
        self._catalog_list.currentRowChanged.connect(self._on_catalog_selected)
        side.addWidget(self._catalog_list, stretch=1)
        reload_btn = QPushButton("Refresh plots")
        reload_btn.clicked.connect(self._refresh_catalog_charts)
        side.addWidget(reload_btn)

        self._catalog_canvas = PublicationCanvas()
        layout.addLayout(side, stretch=0)
        layout.addWidget(self._catalog_canvas, stretch=1)
        return w

    def _build_sweep_tab(self) -> QWidget:
        """Full parameter-sweep setup matching web ParameterSweepTab."""
        w = QWidget()
        layout = QHBoxLayout(w)

        side_host = QWidget()
        side = QVBoxLayout(side_host)
        side.setContentsMargins(0, 0, 0, 0)

        setup = QGroupBox("Sweep setup (web-aligned)")
        form = QFormLayout(setup)

        self._sw_xaxis = QComboBox()
        for d in SWEEP_AXIS_DEFS:
            self._sw_xaxis.addItem(f"{d.label} [{d.unit}]", d.id)
        self._sw_xaxis.setCurrentIndex(
            max(0, self._sw_xaxis.findData("compression_ratio"))
        )
        self._sw_xaxis.currentIndexChanged.connect(self._on_sw_xaxis_changed)
        form.addRow("X-axis", self._sw_xaxis)

        self._sw_xmin = QDoubleSpinBox()
        self._sw_xmax = QDoubleSpinBox()
        self._sw_xpts = QSpinBox()
        self._sw_xpts.setRange(1, 500)
        for box in (self._sw_xmin, self._sw_xmax):
            box.setDecimals(4)
            box.setRange(-1e6, 1e6)
        form.addRow("X min", self._sw_xmin)
        form.addRow("X max", self._sw_xmax)
        form.addRow("X points", self._sw_xpts)
        self._sw_xpreview = QLabel("")
        self._sw_xpreview.setWordWrap(True)
        form.addRow("Preview", self._sw_xpreview)
        for sig in (
            self._sw_xmin.valueChanged,
            self._sw_xmax.valueChanged,
            self._sw_xpts.valueChanged,
        ):
            sig.connect(self._update_sw_preview)

        self._sw_series_on = QCheckBox("Overlay lines (second dimension)")
        self._sw_series_on.stateChanged.connect(self._on_sw_series_toggled)
        form.addRow(self._sw_series_on)

        self._sw_saxis = QComboBox()
        for d in SWEEP_AXIS_DEFS:
            self._sw_saxis.addItem(f"{d.label} [{d.unit}]", d.id)
        self._sw_saxis.setCurrentIndex(max(0, self._sw_saxis.findData("m_o2_g_cycle")))
        self._sw_saxis.currentIndexChanged.connect(self._on_sw_saxis_changed)
        form.addRow("Series axis", self._sw_saxis)
        self._sw_smin = QDoubleSpinBox()
        self._sw_smax = QDoubleSpinBox()
        self._sw_spts = QSpinBox()
        self._sw_spts.setRange(1, 100)
        for box in (self._sw_smin, self._sw_smax):
            box.setDecimals(4)
            box.setRange(-1e6, 1e6)
        form.addRow("Series min", self._sw_smin)
        form.addRow("Series max", self._sw_smax)
        form.addRow("Series points", self._sw_spts)

        self._sw_valve = QComboBox()
        for v in ("ivo", "ivc", "evo", "evc"):
            self._sw_valve.addItem(v.upper(), v)
        self._sw_valve.setCurrentIndex(self._sw_valve.findData("ivc"))
        form.addRow("Valve event", self._sw_valve)

        form.addRow(QLabel("Fixed operating point (non-swept axes)"))
        self._sw_speed = QDoubleSpinBox()
        self._sw_speed.setRange(100, 20000)
        self._sw_speed.setDecimals(0)
        self._sw_speed.setSuffix(" rpm")
        self._sw_speed.setValue(2000)
        form.addRow("Speed", self._sw_speed)
        self._sw_o2 = QDoubleSpinBox()
        self._sw_o2.setRange(0.01, 20)
        self._sw_o2.setDecimals(3)
        self._sw_o2.setSuffix(" g/cycle")
        self._sw_o2.setValue(0.78)
        form.addRow("O₂ load", self._sw_o2)
        self._sw_spark = QDoubleSpinBox()
        self._sw_spark.setRange(-40, 40)
        self._sw_spark.setDecimals(1)
        self._sw_spark.setSuffix(" °aTDC")
        self._sw_spark.setValue(-10)
        form.addRow("Spark", self._sw_spark)
        self._sw_cr = QDoubleSpinBox()
        self._sw_cr.setRange(5, 25)
        self._sw_cr.setDecimals(2)
        self._sw_cr.setValue(10)
        form.addRow("CR", self._sw_cr)
        self._sw_pbar = QDoubleSpinBox()
        self._sw_pbar.setRange(0.05, 5)
        self._sw_pbar.setDecimals(4)
        self._sw_pbar.setSuffix(" bar")
        self._sw_pbar.setValue(1.01325)
        form.addRow("Loop P", self._sw_pbar)

        self._sw_workers = QSpinBox()
        self._sw_workers.setRange(1, 64)
        self._sw_workers.setValue(2)
        form.addRow("Workers", self._sw_workers)

        btn_row = QHBoxLayout()
        self._sw_run_btn = QPushButton("Run sweep")
        self._sw_run_btn.clicked.connect(self._start_sweep)
        self._sw_cancel_btn = QPushButton("Cancel")
        self._sw_cancel_btn.setEnabled(False)
        self._sw_cancel_btn.clicked.connect(self._cancel_sweep)
        self._sw_reload_btn = QPushButton("Reload results")
        self._sw_reload_btn.clicked.connect(
            lambda: self._load_sweep(self._sweep_path or DEFAULT_SWEEP)
        )
        btn_row.addWidget(self._sw_run_btn)
        btn_row.addWidget(self._sw_cancel_btn)
        btn_row.addWidget(self._sw_reload_btn)
        form.addRow(btn_row)

        self._sweep_label = QLabel("No sweep CSV")
        self._sweep_label.setWordWrap(True)
        form.addRow(self._sweep_label)
        side.addWidget(setup)

        side.addWidget(QLabel("KPI series"))
        self._sweep_kpi_host = QVBoxLayout()
        side.addLayout(self._sweep_kpi_host)
        self._sweep_list = QListWidget()
        self._sweep_list.currentRowChanged.connect(self._on_sweep_selected)
        side.addWidget(self._sweep_list, stretch=1)
        open_btn = QPushButton("Open sweep CSV…")
        open_btn.clicked.connect(self._open_sweep)
        side.addWidget(open_btn)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_host)
        scroll.setMinimumWidth(340)

        self._sweep_canvas = PublicationCanvas()
        layout.addWidget(scroll, stretch=0)
        layout.addWidget(self._sweep_canvas, stretch=1)

        self._apply_sw_axis_defaults(self._sw_xaxis.currentData(), for_series=False)
        self._apply_sw_axis_defaults(self._sw_saxis.currentData(), for_series=True)
        self._on_sw_series_toggled()
        self._update_sw_preview()
        self._seed_sw_from_config()
        return w

    def _apply_sw_axis_defaults(self, axis_id: str | None, *, for_series: bool) -> None:
        d = axis_def(str(axis_id or SWEEP_AXIS_DEFS[0].id))
        if for_series:
            self._sw_smin.setValue(d.default_min)
            self._sw_smax.setValue(d.default_max)
            self._sw_spts.setValue(d.default_points)
            self._sw_smin.setSingleStep(d.step)
            self._sw_smax.setSingleStep(d.step)
        else:
            self._sw_xmin.setValue(d.default_min)
            self._sw_xmax.setValue(d.default_max)
            self._sw_xpts.setValue(d.default_points)
            self._sw_xmin.setSingleStep(d.step)
            self._sw_xmax.setSingleStep(d.step)
            valve = str(axis_id) == "valve"
            self._sw_valve.setEnabled(valve)

    def _on_sw_xaxis_changed(self) -> None:
        self._apply_sw_axis_defaults(self._sw_xaxis.currentData(), for_series=False)
        self._update_sw_preview()

    def _on_sw_saxis_changed(self) -> None:
        self._apply_sw_axis_defaults(self._sw_saxis.currentData(), for_series=True)

    def _on_sw_series_toggled(self) -> None:
        on = self._sw_series_on.isChecked()
        for w in (
            self._sw_saxis,
            self._sw_smin,
            self._sw_smax,
            self._sw_spts,
        ):
            w.setEnabled(on)

    def _update_sw_preview(self) -> None:
        try:
            vals = linspace_range(self._sw_xmin.value(), self._sw_xmax.value(), self._sw_xpts.value())
            if len(vals) <= 8:
                text = ", ".join(f"{v:g}" for v in vals)
            else:
                text = f"{vals[0]:g} … {vals[-1]:g} ({len(vals)} pts)"
        except Exception:  # noqa: BLE001
            text = "—"
        self._sw_xpreview.setText(text)

    def _seed_sw_from_config(self) -> None:
        if not self._config_path or not self._config_path.is_file():
            return
        try:
            from ui.sweep_runner import STANDARD_O2_G_CYCLE

            cfg = load_config(self._config_path)
            self._sw_speed.setValue(float(cfg.engine.speed_rpm))
            self._sw_o2.setValue(float(STANDARD_O2_G_CYCLE))
            self._sw_cr.setValue(float(cfg.geometry.compression_ratio))
            self._sw_pbar.setValue(float(cfg.thermo.intake_pressure_Pa) / 1e5)
            spark = getattr(cfg.combustion, "spark_timing_deg_aTDC", None)
            if spark is not None:
                self._sw_spark.setValue(float(spark))
        except Exception:  # noqa: BLE001
            pass

    def _build_sweep_payload(self) -> dict:
        x_axis = str(self._sw_xaxis.currentData())
        x_values = linspace_range(self._sw_xmin.value(), self._sw_xmax.value(), self._sw_xpts.value())
        payload: dict = {
            "x_axis": x_axis,
            "x_values": x_values,
            "speed_rpm": float(self._sw_speed.value()),
            "m_o2_g_cycle": float(self._sw_o2.value()),
            "spark_timing_deg_aTDC": float(self._sw_spark.value()),
            "compression_ratio": float(self._sw_cr.value()),
            "system_pressure_Pa": float(self._sw_pbar.value()) * 1e5,
            "valve_event": str(self._sw_valve.currentData() or "ivc"),
            "mode": "fired",
            "max_cycles": int(self._max_cycles.value()) if hasattr(self, "_max_cycles") else 50,
            "ca_step_deg": float(self._ca_step.value()) if hasattr(self, "_ca_step") else 0.25,
            "n_workers": int(self._sw_workers.value()),
        }
        if self._sw_series_on.isChecked():
            s_axis = str(self._sw_saxis.currentData())
            if s_axis == x_axis:
                raise ValueError("Series axis must differ from X-axis")
            payload["series_axis"] = s_axis
            payload["series_values"] = linspace_range(
                self._sw_smin.value(), self._sw_smax.value(), self._sw_spts.value()
            )
        return payload

    def _start_sweep(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.warning(self, "Busy", "A job is already running.")
            return
        if not self._config_path or not self._config_path.is_file():
            QMessageBox.warning(self, "Config", "Open an engine config first.")
            return
        try:
            payload = self._build_sweep_payload()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Sweep setup", str(exc))
            return
        out_csv = DEFAULT_SWEEP
        n = len(payload["x_values"]) * max(1, len(payload.get("series_values") or [1]))
        self._append_log(
            f"Starting parameter sweep: {payload['x_axis']} · {n} point(s) → {out_csv}"
        )
        self._progress.setValue(0)
        self._sw_run_btn.setEnabled(False)
        self._sw_cancel_btn.setEnabled(True)
        worker = SweepWorker(
            config_path=self._config_path,
            payload=payload,
            out_csv=out_csv,
        )
        worker.progress.connect(self._append_log)
        worker.progress_frac.connect(self._set_progress)
        worker.finished.connect(self._on_sweep_finished)
        worker.failed.connect(self._on_sweep_failed)
        self._thread, self._worker = start_simulation_thread(worker)

    def _cancel_sweep(self) -> None:
        if isinstance(self._worker, SweepWorker):
            self._worker.request_cancel()
            self._append_log("Cancel requested (finishes current point)…")

    def _on_sweep_finished(self, result: dict) -> None:
        self._sw_run_btn.setEnabled(True)
        self._sw_cancel_btn.setEnabled(False)
        self._set_progress(1.0)
        csv_path = Path(str(result.get("csv") or DEFAULT_SWEEP))
        self._append_log(f"Sweep done: {result.get('n_points')} points → {csv_path}")
        self._load_sweep(csv_path)
        for i in range(self._tabs.count()):
            if self._tabs.tabText(i).lower().startswith("parameter"):
                self._tabs.setCurrentIndex(i)
                break

    def _on_sweep_failed(self, msg: str) -> None:
        self._sw_run_btn.setEnabled(True)
        self._sw_cancel_btn.setEnabled(False)
        self._append_log(f"Sweep failed: {msg}")
        QMessageBox.critical(self, "Sweep failed", msg)

    def _build_exports_tab(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        side = QVBoxLayout()
        self._export_list = QListWidget()
        self._export_list.currentRowChanged.connect(self._on_export_selected)
        side.addWidget(self._export_list, stretch=1)
        reload_btn = QPushButton("Reload exports")
        reload_btn.clicked.connect(lambda: self._load_results(self._out_dir))
        side.addWidget(reload_btn)
        self._export_canvas = PublicationCanvas()
        layout.addLayout(side, stretch=0)
        layout.addWidget(self._export_canvas, stretch=1)
        return w

    def _refresh_config_label(self) -> None:
        if not self._config_path or not self._config_path.is_file():
            self._cfg_label.setText("(no config)")
            return
        try:
            from ui.sweep_runner import STANDARD_O2_G_CYCLE

            cfg = load_config(self._config_path)
            self._cfg_label.setText(f"{self._config_path.name}\n{config_summary(cfg)}")
            self._speed.setValue(float(cfg.engine.speed_rpm))
            self._max_cycles.setValue(int(cfg.numerics.max_cycles))
            self._ca_step.setValue(float(cfg.numerics.ca_step_deg))
            self._o2.setValue(float(STANDARD_O2_G_CYCLE))
            if hasattr(self, "_sw_speed"):
                self._seed_sw_from_config()
        except Exception as exc:  # noqa: BLE001
            self._cfg_label.setText(f"{self._config_path.name}\n({exc})")

    def _append_log(self, msg: str) -> None:
        self._log.appendPlainText(msg)
        self.statusBar().showMessage(msg[:120])

    def _set_progress(self, frac: float) -> None:
        self._progress.setValue(int(max(0.0, min(1.0, float(frac))) * 100))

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
            self._load_results(Path(path))

    def _open_sweep(self) -> None:
        start = str(self._sweep_path.parent if self._sweep_path else REPO_ROOT / "results" / "sweeps")
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open parameter sweep CSV",
            start,
            "CSV (*.csv);;All files (*)",
        )
        if path:
            self._load_sweep(Path(path))
            self._tabs.setCurrentIndex(1)

    def _update_kpis(self, out_dir: Path) -> None:
        items = dashboard_kpis(out_dir)
        self._meta_label.setText(meta_line(out_dir))
        for i, lab in enumerate(self._kpi_labels):
            if i < len(items):
                lab.setText(format_kpi(items[i]))
            else:
                lab.setText("—")

    def _load_results(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        self._out_dir = out_dir
        self._out_label.setText(str(out_dir))
        self._update_kpis(out_dir)

        # Enable only plots that have data for cyl 1.
        payload = build_catalog_payload(
            out_dir, cylinder_id=1, config_path=self._config_path or None
        )
        avail = set(available_catalog_ids(payload)) if payload else set()
        for pid, cb in self._plot_checks.items():
            cb.setEnabled(pid in avail or not avail)
            if avail and pid not in avail:
                cb.setChecked(False)

        self._refresh_catalog_charts()

        self._export_charts = discover_result_charts(out_dir)
        self._export_list.clear()
        for spec in self._export_charts:
            self._export_list.addItem(QListWidgetItem(f"[{spec.chart_id}] {spec.title}"))
        if self._export_charts:
            self._export_list.setCurrentRow(0)

        inj = next((c for c in self._export_charts if c.chart_id == "NL-DESK-INJ"), None)
        self._append_log(f"Loaded results from {out_dir}")
        if inj is not None:
            bits = [f"{s.label} μ={s.mean_fmt}" for s in inj.series if s.mean_fmt]
            if bits:
                self._append_log("Injection means: " + "; ".join(bits))

    def _refresh_catalog_charts(self) -> None:
        selected = [pid for pid, cb in self._plot_checks.items() if cb.isChecked()]
        cyl = int(self._cyl.currentText())
        self._catalog_charts = build_selected_catalog_charts(
            self._out_dir,
            selected,
            cylinder_id=cyl,
            config_path=self._config_path or None,
        )
        self._catalog_list.clear()
        for spec in self._catalog_charts:
            self._catalog_list.addItem(QListWidgetItem(f"[{spec.chart_id}] {spec.title}"))
        if self._catalog_charts:
            self._catalog_list.setCurrentRow(0)
        else:
            self._catalog_canvas.clear()

    def _on_catalog_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._catalog_charts):
            self._catalog_canvas.clear()
            return
        self._catalog_canvas.set_chart(self._catalog_charts[row])

    def _on_export_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._export_charts):
            self._export_canvas.clear()
            return
        self._export_canvas.set_chart(self._export_charts[row])

    def _clear_sweep_kpi_checks(self) -> None:
        while self._sweep_kpi_host.count():
            item = self._sweep_kpi_host.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._sweep_checks.clear()

    def _load_sweep(self, path: Path) -> None:
        path = Path(path)
        df = load_sweep_csv(path)
        self._sweep_path = path
        self._clear_sweep_kpi_checks()
        if df is None or df.empty:
            self._sweep_label.setText(f"Could not read {path}")
            self._sweep_charts = []
            self._sweep_list.clear()
            self._sweep_canvas.clear()
            return
        self._sweep_label.setText(f"{path.name} · {sweep_summary(df)}")
        avail = available_sweep_kpis(df)
        for d in avail:
            cb = QCheckBox(d.label)
            cb.setChecked(d.key in DEFAULT_SWEEP_KPIS)
            cb.stateChanged.connect(lambda *_a, _df=df: self._rebuild_sweep_charts(_df))
            self._sweep_checks[d.key] = cb
            self._sweep_kpi_host.addWidget(cb)
        self._rebuild_sweep_charts(df)
        self._append_log(f"Loaded sweep {path}")

    def _rebuild_sweep_charts(self, df) -> None:
        keys = [k for k, cb in self._sweep_checks.items() if cb.isChecked()]
        self._sweep_charts = build_sweep_charts(df, keys)
        self._sweep_list.clear()
        for spec in self._sweep_charts:
            self._sweep_list.addItem(QListWidgetItem(f"[{spec.chart_id}] {spec.title}"))
        if self._sweep_charts:
            self._sweep_list.setCurrentRow(0)
        else:
            self._sweep_canvas.clear()

    def _on_sweep_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._sweep_charts):
            self._sweep_canvas.clear()
            return
        self._sweep_canvas.set_chart(self._sweep_charts[row])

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
        self._set_progress(0.0)
        self._append_log("Starting simulation…")

        worker = SimulationWorker(
            config_path=self._config_path,
            out_dir=self._out_dir,
            mode=self._mode.currentText(),
            max_cycles=int(self._max_cycles.value()),
            ca_step_deg=float(self._ca_step.value()),
            speed_rpm=float(self._speed.value()),
            m_o2_g_cycle=float(self._o2.value()),
        )
        worker.progress.connect(self._append_log)
        worker.progress_frac.connect(self._set_progress)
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
        self._set_progress(1.0)
        out = Path(payload["out_dir"])
        ok = "converged" if payload.get("converged") else "not converged"
        self._append_log(f"Done — {ok}, {payload.get('cycles_run')} cycles → {out}")
        self._load_results(out)
        self._tabs.setCurrentIndex(0)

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
            "Aligned with the web CAE for single-case O₂ load, dashboard KPIs,\n"
            "crank-angle plot catalog (with valve/spark events), sweep KPI viewing,\n"
            "and the full local optimisation wizard (setup → sample → surrogate →\n"
            "map optimise → export). Hamilton/ntfy remain web-only.",
        )
