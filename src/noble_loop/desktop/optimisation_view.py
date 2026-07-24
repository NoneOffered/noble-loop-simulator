"""Desktop Optimisation tab — local parity with the web OptimisationTab wizard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from noble_loop.config import load_config
from noble_loop.desktop.canvas import PublicationCanvas
from noble_loop.desktop.opt_maps import OPT_MAP_QUANTITIES, render_map_heatmap
from noble_loop.desktop.opt_sample_dialogs import SampleDetailDialog, SampleTableDialog
from noble_loop.desktop.opt_workers import OptimiseWorker, SamplingWorker, start_opt_thread
from noble_loop.optimisation import service as opt
from noble_loop.optimisation.schema import OptimisationStudy, StudyStage
from noble_loop.optimisation.variables import PRESET_LABELS, apply_preset, default_variables, normalize_valve_variables

STAGES: list[tuple[str, str]] = [
    ("setup", "1. Setup"),
    ("variables", "2. Variables"),
    ("objectives", "3. Objectives"),
    ("constraints", "4. Constraints"),
    ("sampling", "5. Sampling"),
    ("surrogate", "6. Surrogates"),
    ("optimisation", "7. Optimise"),
    ("map_review", "8. Maps"),
    ("export", "9. Export"),
]


class OptimisationView(QWidget):
    """Nine-stage local optimisation workbench."""

    def __init__(
        self,
        *,
        repo_root: Path,
        config_path_getter,
        log_fn,
        progress_fn,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo_root = Path(repo_root)
        self._config_path_getter = config_path_getter
        self._log = log_fn
        self._progress = progress_fn
        self.study: OptimisationStudy | None = None
        self._thread = None
        self._worker = None
        self._last_quality: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.addLayout(self._build_toolbar())

        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, stretch=1)

        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 0, 0)
        self._stage_list = QListWidget()
        for _sid, label in STAGES:
            self._stage_list.addItem(label)
        self._stage_list.currentRowChanged.connect(self._on_stage_changed)
        left_l.addWidget(self._stage_list)
        self._header = QLabel("No study loaded")
        self._header.setWordWrap(True)
        left_l.addWidget(self._header)
        split.addWidget(left)

        mid = QWidget()
        mid_l = QVBoxLayout(mid)
        mid_l.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        self._pages: dict[str, QWidget] = {}
        self._build_pages()
        for _sid, _ in STAGES:
            self._stack.addWidget(self._pages[_sid])
        mid_l.addWidget(self._stack)
        split.addWidget(mid)

        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0)
        map_row = QHBoxLayout()
        self._map_qty = QComboBox()
        for q in OPT_MAP_QUANTITIES:
            self._map_qty.addItem(q["label"], q["key"])
        self._map_qty.currentIndexChanged.connect(self._refresh_map)
        self._map_source = QComboBox()
        self._map_source.addItem("Optimised cells", "cells")
        self._map_source.addItem("Samples", "samples")
        self._map_source.currentIndexChanged.connect(self._refresh_map)
        map_row.addWidget(QLabel("Map"))
        map_row.addWidget(self._map_qty, stretch=1)
        map_row.addWidget(self._map_source)
        right_l.addLayout(map_row)
        self._map_canvas = PublicationCanvas()
        right_l.addWidget(self._map_canvas, stretch=1)
        split.addWidget(right)

        split.setSizes([220, 520, 520])
        self._stage_list.setCurrentRow(0)
        self.refresh_study_list()

    # ------------------------------------------------------------------ toolbar
    def _build_toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._study_combo = QComboBox()
        self._study_combo.currentIndexChanged.connect(self._on_study_selected)
        row.addWidget(QLabel("Study"))
        row.addWidget(self._study_combo, stretch=1)
        new_btn = QPushButton("New")
        new_btn.clicked.connect(self._new_study)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self._delete_study)
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.refresh_study_list)
        row.addWidget(new_btn)
        row.addWidget(del_btn)
        row.addWidget(reload_btn)

        row.addWidget(QLabel("Workers"))
        self._workers = QSpinBox()
        self._workers.setRange(1, 128)
        self._workers.setValue(4)
        row.addWidget(self._workers)
        self._mock = QCheckBox("Mock evaluator")
        row.addWidget(self._mock)
        return row

    # ------------------------------------------------------------------ pages
    def _build_pages(self) -> None:
        self._pages["setup"] = self._page_setup()
        self._pages["variables"] = self._page_variables()
        self._pages["objectives"] = self._page_objectives()
        self._pages["constraints"] = self._page_constraints()
        self._pages["sampling"] = self._page_sampling()
        self._pages["surrogate"] = self._page_surrogate()
        self._pages["optimisation"] = self._page_optimisation()
        self._pages["map_review"] = self._page_maps()
        self._pages["export"] = self._page_export()

    def _page_setup(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self._name = QLabel("—")
        form.addRow("Name", self._name)
        self._mode = QComboBox()
        self._mode.addItem("Complete speed–load map", "complete_speed_load_map")
        self._mode.addItem("Single operating point", "single_operating_point")
        form.addRow("Operating mode", self._mode)
        self._preset = QComboBox()
        for pid, label in PRESET_LABELS.items():
            self._preset.addItem(label, pid)
        form.addRow("Variable preset", self._preset)
        self._n_speed = QSpinBox()
        self._n_speed.setRange(2, 40)
        self._n_speed.setValue(5)
        form.addRow("Speed grid N", self._n_speed)
        self._n_load = QSpinBox()
        self._n_load.setRange(2, 40)
        self._n_load.setValue(5)
        form.addRow("Load grid N", self._n_load)
        self._load_min = QDoubleSpinBox()
        self._load_min.setDecimals(4)
        self._load_min.setRange(0.01, 50.0)
        self._load_min.setValue(0.39)
        form.addRow("Load min [g/cycle]", self._load_min)
        self._load_max = QDoubleSpinBox()
        self._load_max.setDecimals(4)
        self._load_max.setRange(0.01, 50.0)
        self._load_max.setValue(0.78)
        form.addRow("Load max [g/cycle]", self._load_max)
        self._seed = QSpinBox()
        self._seed.setRange(0, 10_000_000)
        self._seed.setValue(1)
        form.addRow("Random seed", self._seed)
        apply = QPushButton("Apply setup / Continue")
        apply.clicked.connect(self._apply_setup)
        form.addRow(apply)
        return w

    def _page_variables(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._var_table = QTableWidget(0, 5)
        self._var_table.setHorizontalHeaderLabels(["Enabled", "Key", "Lower", "Upper", "Default"])
        layout.addWidget(self._var_table)
        btn = QPushButton("Apply variables / Continue")
        btn.clicked.connect(self._apply_variables)
        layout.addWidget(btn)
        return w

    def _page_objectives(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._obj_table = QTableWidget(0, 5)
        self._obj_table.setHorizontalHeaderLabels(["Enabled", "Primary", "Key", "Sense", "Weight"])
        layout.addWidget(self._obj_table)
        btn = QPushButton("Apply objectives / Continue")
        btn.clicked.connect(self._apply_objectives)
        layout.addWidget(btn)
        return w

    def _page_constraints(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._con_table = QTableWidget(0, 5)
        self._con_table.setHorizontalHeaderLabels(["Enabled", "Hard", "Key", "Op", "Limit"])
        layout.addWidget(self._con_table)
        self._include_nc = QCheckBox("Include non-converged samples in surrogate fit")
        layout.addWidget(self._include_nc)
        btn = QPushButton("Apply constraints / Continue")
        btn.clicked.connect(self._apply_constraints)
        layout.addWidget(btn)
        return w

    def _page_sampling(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        form = QFormLayout()
        self._samp_method = QComboBox()
        self._samp_method.addItem("Latin hypercube", "latin_hypercube")
        self._samp_method.addItem("Sobol", "sobol")
        self._samp_method.addItem("Full factorial", "full_factorial")
        self._samp_method.addItem("Adaptive", "adaptive")
        form.addRow("Method", self._samp_method)
        self._n_samples = QSpinBox()
        self._n_samples.setRange(1, 100_000)
        self._n_samples.setValue(64)
        form.addRow("N samples", self._n_samples)
        self._cases_per_job = QSpinBox()
        self._cases_per_job.setRange(1, 10_000)
        self._cases_per_job.setValue(16)
        form.addRow("Cases per job", self._cases_per_job)
        layout.addLayout(form)
        self._samp_status = QLabel("—")
        self._samp_status.setWordWrap(True)
        layout.addWidget(self._samp_status)
        row = QHBoxLayout()
        prep = QPushButton("Prepare plan")
        prep.clicked.connect(lambda: self._run_sampling(prepare_only=True))
        run = QPushButton("Prepare + Evaluate")
        run.clicked.connect(lambda: self._run_sampling(prepare_only=False))
        cancel = QPushButton("Cancel job")
        cancel.clicked.connect(self._cancel_job)
        table = QPushButton("Sample table…")
        table.clicked.connect(self._open_sample_table)
        clear = QPushButton("Clear cache")
        clear.clicked.connect(self._clear_cache)
        adaptive = QPushButton("Adaptive +8")
        adaptive.clicked.connect(self._adaptive_sample)
        for b in (prep, run, cancel, table, clear, adaptive):
            row.addWidget(b)
        layout.addLayout(row)
        rerun_row = QHBoxLayout()
        self._rerun_feasible = QCheckBox("feasible")
        self._rerun_nc = QCheckBox("numerical_non_convergence")
        self._rerun_nc.setChecked(True)
        self._rerun_fail = QCheckBox("hpc_infrastructure_failure")
        rerun_btn = QPushButton("Re-run by status")
        rerun_btn.clicked.connect(self._rerun_by_status)
        for w in (self._rerun_feasible, self._rerun_nc, self._rerun_fail, rerun_btn):
            rerun_row.addWidget(w)
        layout.addLayout(rerun_row)
        next_btn = QPushButton("Continue to surrogates")
        next_btn.clicked.connect(lambda: self._goto_stage("surrogate"))
        layout.addWidget(next_btn)
        layout.addStretch(1)
        return w

    def _page_surrogate(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._surr_kind = QComboBox()
        self._surr_kind.addItem("RBF", "rbf")
        self._surr_kind.addItem("Gaussian process (GPR)", "gpr")
        self._surr_kind.addItem("Random forest", "random_forest")
        form = QFormLayout()
        form.addRow("Surrogate", self._surr_kind)
        layout.addLayout(form)
        fit = QPushButton("Fit surrogates")
        fit.clicked.connect(self._fit_surrogate)
        layout.addWidget(fit)
        self._quality = QTextEdit()
        self._quality.setReadOnly(True)
        layout.addWidget(self._quality, stretch=1)
        next_btn = QPushButton("Continue to optimise")
        next_btn.clicked.connect(lambda: self._goto_stage("optimisation"))
        layout.addWidget(next_btn)
        return w

    def _page_optimisation(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._confirm = QCheckBox("Confirm candidates with full engine model")
        self._confirm.setChecked(True)
        layout.addWidget(self._confirm)
        run = QPushButton("Run map optimisation")
        run.clicked.connect(self._run_optimise)
        cancel = QPushButton("Cancel job")
        cancel.clicked.connect(self._cancel_job)
        layout.addWidget(run)
        layout.addWidget(cancel)
        self._opt_status = QLabel("—")
        self._opt_status.setWordWrap(True)
        layout.addWidget(self._opt_status)
        next_btn = QPushButton("Continue to map review")
        next_btn.clicked.connect(lambda: self._goto_stage("map_review"))
        layout.addWidget(next_btn)
        layout.addStretch(1)
        return w

    def _page_maps(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel("Use the right-hand map panel to inspect decision / KPI fields."))
        self._map_field = QComboBox()
        self._map_field.addItem("Raw decisions", "raw")
        self._map_field.addItem("Smoothed", "smoothed")
        self._map_field.addItem("Confirmed", "confirmed")
        layout.addWidget(self._map_field)
        refresh = QPushButton("Refresh map")
        refresh.clicked.connect(self._refresh_map)
        smooth = QPushButton("Smooth maps")
        smooth.clicked.connect(lambda: self._smooth_maps(confirm=False))
        smooth_c = QPushButton("Smooth + re-confirm")
        smooth_c.clicked.connect(lambda: self._smooth_maps(confirm=True))
        layout.addWidget(refresh)
        layout.addWidget(smooth)
        layout.addWidget(smooth_c)
        self._map_info = QLabel("—")
        self._map_info.setWordWrap(True)
        layout.addWidget(self._map_info)
        next_btn = QPushButton("Continue to export")
        next_btn.clicked.connect(lambda: self._goto_stage("export"))
        layout.addWidget(next_btn)
        layout.addStretch(1)
        return w

    def _page_export(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self._export_info = QLabel("—")
        self._export_info.setWordWrap(True)
        layout.addWidget(self._export_info)
        robust = QPushButton("Run robustness")
        robust.clicked.connect(self._run_robustness)
        draft = QPushButton("Export draft")
        draft.clicked.connect(lambda: self._export(draft=True))
        final = QPushButton("Export final")
        final.clicked.connect(lambda: self._export(draft=False))
        layout.addWidget(robust)
        layout.addWidget(draft)
        layout.addWidget(final)
        layout.addStretch(1)
        return w

    # ------------------------------------------------------------------ study CRUD
    def refresh_study_list(self, *, select_id: str | None = None) -> None:
        current = select_id or (
            self._study_combo.currentData() if self._study_combo.count() else None
        )
        self._study_combo.blockSignals(True)
        self._study_combo.clear()
        for h in opt.list_studies(self.repo_root):
            sid = h.get("study_id") or h.get("id")
            name = h.get("name") or sid
            self._study_combo.addItem(f"{name} ({sid})", sid)
        self._study_combo.blockSignals(False)
        if current:
            idx = self._study_combo.findData(current)
            if idx >= 0:
                self._study_combo.setCurrentIndex(idx)
                return
        if self._study_combo.count():
            self._study_combo.setCurrentIndex(0)
            self._on_study_selected(0)
        else:
            self.study = None
            self._sync_forms()

    def _on_study_selected(self, _idx: int) -> None:
        sid = self._study_combo.currentData()
        if not sid:
            self.study = None
            self._sync_forms()
            return
        try:
            self.study = opt.load_study(str(sid), self.repo_root)
        except Exception as exc:  # noqa: BLE001
            self._log(f"Failed to load study: {exc}")
            self.study = None
        self._sync_forms()
        self._refresh_map()

    def _new_study(self) -> None:
        cfg_path = Path(self._config_path_getter())
        if not cfg_path.is_file():
            QMessageBox.warning(self, "Config", "Open a valid engine YAML first.")
            return
        name, ok = QInputDialog.getText(self, "New study", "Study name:", text="Desktop optimisation study")
        if not ok or not name.strip():
            return
        try:
            cfg = load_config(cfg_path)
            study = opt.create_study(
                cfg=cfg,
                name=name.strip(),
                preset="spark_only",
                repo_root=self.repo_root,
            )
            self._log(f"Created study {study.study_id}")
            self.refresh_study_list(select_id=study.study_id)
            self.study = study
            self._sync_forms()
            self._goto_stage("setup")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Create study", str(exc))

    def _delete_study(self) -> None:
        sid = self._study_combo.currentData()
        if not sid:
            return
        if QMessageBox.question(self, "Delete", f"Delete study {sid}?") != QMessageBox.StandardButton.Yes:
            return
        opt.delete_study(str(sid), self.repo_root)
        self._log(f"Deleted study {sid}")
        self.refresh_study_list()

    # ------------------------------------------------------------------ sync UI
    def _sync_forms(self) -> None:
        s = self.study
        if s is None:
            self._header.setText("No study loaded")
            return
        self._header.setText(
            f"{s.name}\n"
            f"stage={s.stage.value if hasattr(s.stage, 'value') else s.stage} · "
            f"status={s.status.value if hasattr(s.status, 'value') else s.status}\n"
            f"samples={len(s.samples)} · done={s.n_completed_samples} · feasible={s.n_feasible_samples} · "
            f"cells={len(s.map_cells)}"
        )
        self._name.setText(s.name)
        # setup
        mode = s.operating_mode.value if hasattr(s.operating_mode, "value") else str(s.operating_mode)
        mi = self._mode.findData(mode)
        if mi >= 0:
            self._mode.setCurrentIndex(mi)
        if s.variable_preset:
            pi = self._preset.findData(s.variable_preset)
            if pi >= 0:
                self._preset.setCurrentIndex(pi)
        ax = s.map_axes
        self._n_speed.setValue(int(ax.speed_rpm_n))
        self._n_load.setValue(int(ax.load_n))
        self._load_min.setValue(float(ax.load_min))
        self._load_max.setValue(float(ax.load_max))
        self._seed.setValue(int(s.random_seed or 1))
        # variables
        self._fill_var_table()
        self._fill_obj_table()
        self._fill_con_table()
        self._include_nc.setChecked(bool(s.include_nonconverged_in_fit))
        # sampling
        sm = s.sampling_method.value if hasattr(s.sampling_method, "value") else str(s.sampling_method)
        si = self._samp_method.findData(sm)
        if si >= 0:
            self._samp_method.setCurrentIndex(si)
        self._n_samples.setValue(int(s.n_samples or 64))
        self._cases_per_job.setValue(int(s.cases_per_job or 16))
        pending = sum(1 for c in s.samples if str(getattr(c.status, "value", c.status)) == "pending")
        self._samp_status.setText(
            f"{len(s.samples)} planned · {s.n_completed_samples} completed · "
            f"{pending} pending · {s.n_feasible_samples} feasible"
        )
        self._opt_status.setText(f"{len(s.map_cells)} map cells · {len(s.optimisation_runs)} opt runs")
        self._map_info.setText(f"{len(s.map_cells)} cells available for review")
        self._export_info.setText(f"Output dir: {s.output_dir or opt.study_dir(s.study_id, self.repo_root)}")
        # stage selection
        stage = s.stage.value if hasattr(s.stage, "value") else str(s.stage)
        for i, (sid, _) in enumerate(STAGES):
            if sid == stage or (stage == "confirmation" and sid == "export"):
                self._stage_list.blockSignals(True)
                self._stage_list.setCurrentRow(i)
                self._stack.setCurrentIndex(i)
                self._stage_list.blockSignals(False)
                break

    def _fill_var_table(self) -> None:
        s = self.study
        assert s is not None
        rows = [v for v in s.variables if not v.ui_hidden]
        self._var_table.setRowCount(len(rows))
        for r, v in enumerate(rows):
            en = QTableWidgetItem()
            en.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            en.setCheckState(Qt.CheckState.Checked if v.enabled else Qt.CheckState.Unchecked)
            en.setData(Qt.ItemDataRole.UserRole, v.key)
            self._var_table.setItem(r, 0, en)
            self._var_table.setItem(r, 1, QTableWidgetItem(v.key))
            self._var_table.setItem(r, 2, QTableWidgetItem("" if v.lower is None else str(v.lower)))
            self._var_table.setItem(r, 3, QTableWidgetItem("" if v.upper is None else str(v.upper)))
            self._var_table.setItem(r, 4, QTableWidgetItem("" if v.default is None else str(v.default)))

    def _fill_obj_table(self) -> None:
        s = self.study
        assert s is not None
        self._obj_table.setRowCount(len(s.objectives))
        for r, o in enumerate(s.objectives):
            en = QTableWidgetItem()
            en.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            en.setCheckState(Qt.CheckState.Checked if o.enabled else Qt.CheckState.Unchecked)
            en.setData(Qt.ItemDataRole.UserRole, o.key)
            pr = QTableWidgetItem()
            pr.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            pr.setCheckState(Qt.CheckState.Checked if o.primary else Qt.CheckState.Unchecked)
            self._obj_table.setItem(r, 0, en)
            self._obj_table.setItem(r, 1, pr)
            self._obj_table.setItem(r, 2, QTableWidgetItem(o.key))
            self._obj_table.setItem(r, 3, QTableWidgetItem(o.sense))
            self._obj_table.setItem(r, 4, QTableWidgetItem(str(o.weight)))

    def _fill_con_table(self) -> None:
        s = self.study
        assert s is not None
        self._con_table.setRowCount(len(s.constraints))
        for r, c in enumerate(s.constraints):
            en = QTableWidgetItem()
            en.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            en.setCheckState(Qt.CheckState.Checked if c.enabled else Qt.CheckState.Unchecked)
            en.setData(Qt.ItemDataRole.UserRole, c.key)
            hard = QTableWidgetItem()
            hard.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            hard.setCheckState(Qt.CheckState.Checked if c.hard else Qt.CheckState.Unchecked)
            self._con_table.setItem(r, 0, en)
            self._con_table.setItem(r, 1, hard)
            self._con_table.setItem(r, 2, QTableWidgetItem(c.key))
            self._con_table.setItem(r, 3, QTableWidgetItem(c.operator))
            self._con_table.setItem(r, 4, QTableWidgetItem(str(c.limit)))

    def _on_stage_changed(self, row: int) -> None:
        if row < 0:
            return
        self._stack.setCurrentIndex(row)

    def _goto_stage(self, stage_id: str) -> None:
        if self.study is None:
            return
        self.study = opt.update_study(self.study, {"stage": stage_id}, self.repo_root)
        for i, (sid, _) in enumerate(STAGES):
            if sid == stage_id:
                self._stage_list.setCurrentRow(i)
                break
        self._sync_forms()

    # ------------------------------------------------------------------ apply patches
    def _require_study(self) -> OptimisationStudy | None:
        if self.study is None:
            QMessageBox.warning(self, "Study", "Create or load a study first.")
            return None
        return self.study

    def _apply_setup(self) -> None:
        s = self._require_study()
        if s is None:
            return
        preset = str(self._preset.currentData())
        cfg_path = Path(self._config_path_getter())
        cfg = load_config(cfg_path) if cfg_path.is_file() else None
        variables = s.variables
        if cfg is not None:
            variables = normalize_valve_variables(apply_preset(default_variables(cfg), preset))
        axes = s.map_axes.model_dump(mode="json")
        axes.update(
            {
                "speed_rpm_n": int(self._n_speed.value()),
                "load_n": int(self._n_load.value()),
                "load_min": float(self._load_min.value()),
                "load_max": float(self._load_max.value()),
                "load_metric": "m_o2_g_cycle",
            }
        )
        self.study = opt.update_study(
            s,
            {
                "operating_mode": self._mode.currentData(),
                "variable_preset": preset,
                "variables": [v.model_dump(mode="json") for v in variables],
                "map_axes": axes,
                "random_seed": int(self._seed.value()),
                "stage": "variables",
            },
            self.repo_root,
        )
        self._log("Setup applied")
        self._goto_stage("variables")

    def _apply_variables(self) -> None:
        s = self._require_study()
        if s is None:
            return
        by_key = {v.key: v.model_dump(mode="json") for v in s.variables}
        for r in range(self._var_table.rowCount()):
            key = self._var_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            if key not in by_key:
                continue
            by_key[key]["enabled"] = self._var_table.item(r, 0).checkState() == Qt.CheckState.Checked
            for col, field in ((2, "lower"), (3, "upper"), (4, "default")):
                txt = (self._var_table.item(r, col).text() if self._var_table.item(r, col) else "").strip()
                if txt == "":
                    continue
                try:
                    by_key[key][field] = float(txt)
                except ValueError:
                    pass
        self.study = opt.update_study(
            s,
            {"variables": list(by_key.values()), "stage": "objectives"},
            self.repo_root,
        )
        self._goto_stage("objectives")

    def _apply_objectives(self) -> None:
        s = self._require_study()
        if s is None:
            return
        objs = [o.model_dump(mode="json") for o in s.objectives]
        for r in range(self._obj_table.rowCount()):
            key = self._obj_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for o in objs:
                if o["key"] != key:
                    continue
                o["enabled"] = self._obj_table.item(r, 0).checkState() == Qt.CheckState.Checked
                o["primary"] = self._obj_table.item(r, 1).checkState() == Qt.CheckState.Checked
                sense = self._obj_table.item(r, 3).text().strip()
                if sense in ("maximise", "minimise"):
                    o["sense"] = sense
                try:
                    o["weight"] = float(self._obj_table.item(r, 4).text())
                except ValueError:
                    pass
        self.study = opt.update_study(s, {"objectives": objs, "stage": "constraints"}, self.repo_root)
        self._goto_stage("constraints")

    def _apply_constraints(self) -> None:
        s = self._require_study()
        if s is None:
            return
        cons = [c.model_dump(mode="json") for c in s.constraints]
        for r in range(self._con_table.rowCount()):
            key = self._con_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for c in cons:
                if c["key"] != key:
                    continue
                c["enabled"] = self._con_table.item(r, 0).checkState() == Qt.CheckState.Checked
                c["hard"] = self._con_table.item(r, 1).checkState() == Qt.CheckState.Checked
                try:
                    c["limit"] = float(self._con_table.item(r, 4).text())
                except ValueError:
                    pass
        self.study = opt.update_study(
            s,
            {
                "constraints": cons,
                "include_nonconverged_in_fit": self._include_nc.isChecked(),
                "sampling_method": self._samp_method.currentData(),
                "n_samples": int(self._n_samples.value()),
                "stage": "sampling",
            },
            self.repo_root,
        )
        self._goto_stage("sampling")

    # ------------------------------------------------------------------ jobs
    def _busy(self) -> bool:
        return self._worker is not None

    def _cancel_job(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self._log("Cancel requested…")

    def _run_sampling(self, *, prepare_only: bool) -> None:
        s = self._require_study()
        if s is None or self._busy():
            return
        cfg_path = Path(self._config_path_getter())
        # Persist sampling settings first
        self.study = opt.update_study(
            s,
            {
                "sampling_method": self._samp_method.currentData(),
                "n_samples": int(self._n_samples.value()),
                "cases_per_job": int(self._cases_per_job.value()),
                "stage": "sampling",
            },
            self.repo_root,
        )
        if prepare_only:
            try:
                cfg = load_config(cfg_path)
                self.study = opt.prepare_sampling(self.study, cfg=cfg, repo_root=self.repo_root)
                self._log(f"Prepared {len(self.study.samples)} samples")
                self._sync_forms()
                self._refresh_map()
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Prepare sampling", str(exc))
            return

        worker = SamplingWorker(
            study=self.study,
            config_path=cfg_path,
            repo_root=self.repo_root,
            use_mock=self._mock.isChecked(),
            n_workers=int(self._workers.value()),
            prepare=True,
        )
        worker.progress.connect(self._log)
        worker.progress_frac.connect(self._progress)
        worker.finished.connect(self._on_sampling_done)
        worker.failed.connect(self._on_job_failed)
        self._worker = worker
        self._thread, _ = start_opt_thread(worker)

    def _on_sampling_done(self, study: object) -> None:
        self._worker = None
        self._thread = None
        self.study = study  # type: ignore[assignment]
        opt.save_study(self.study, self.repo_root)
        self._log(
            f"Sampling done — {self.study.n_completed_samples} completed, "
            f"{self.study.n_feasible_samples} feasible"
        )
        self._sync_forms()
        self._refresh_map()

    def _fit_surrogate(self) -> None:
        s = self._require_study()
        if s is None:
            return
        try:
            kind = str(self._surr_kind.currentData())
            self.study = opt.update_study(s, {"surrogate_kind": kind}, self.repo_root)
            result = opt.advance_to_surrogate(self.study, self.repo_root)
            self.study = result["study"]
            self._last_quality = result.get("quality")
            self._quality.setPlainText(
                __import__("json").dumps(self._last_quality, indent=2, default=str)
                if self._last_quality
                else "(no quality payload)"
            )
            self._log("Surrogates fitted")
            self._sync_forms()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Fit surrogate", str(exc))

    def _run_optimise(self) -> None:
        s = self._require_study()
        if s is None or self._busy():
            return
        worker = OptimiseWorker(
            study=s,
            config_path=Path(self._config_path_getter()),
            repo_root=self.repo_root,
            confirm=self._confirm.isChecked(),
            use_mock=self._mock.isChecked(),
            n_workers=int(self._workers.value()),
        )
        worker.progress.connect(self._log)
        worker.progress_frac.connect(self._progress)
        worker.finished.connect(self._on_optimise_done)
        worker.failed.connect(self._on_job_failed)
        self._worker = worker
        self._thread, _ = start_opt_thread(worker)

    def _on_optimise_done(self, study: object) -> None:
        self._worker = None
        self._thread = None
        self.study = study  # type: ignore[assignment]
        self._log(f"Optimisation done — {len(self.study.map_cells)} cells")
        self._sync_forms()
        self._map_source.setCurrentIndex(0)
        self._refresh_map()
        self._goto_stage("map_review")

    def _on_job_failed(self, msg: str) -> None:
        self._worker = None
        self._thread = None
        self._log(f"ERROR: {msg}")
        QMessageBox.critical(self, "Optimisation job failed", msg)

    def _clear_cache(self) -> None:
        s = self._require_study()
        if s is None:
            return
        info = opt.clear_study_cache(
            s, reset_samples=True, clear_plan=True, repo_root=self.repo_root
        )
        self.study = opt.load_study(s.study_id, self.repo_root)
        self._log(f"Cache cleared: {info}")
        self._sync_forms()
        self._refresh_map()

    def _open_sample_table(self) -> None:
        s = self._require_study()
        if s is None:
            return
        dlg = SampleTableDialog(s, self)
        if dlg.exec() and dlg.selected_case_id:
            case = next((c for c in s.samples if c.case_id == dlg.selected_case_id), None)
            if case is not None:
                SampleDetailDialog(s, case, self).exec()

    def _adaptive_sample(self) -> None:
        s = self._require_study()
        if s is None:
            return
        try:
            cfg = load_config(Path(self._config_path_getter()))
            self.study = opt.add_adaptive_samples(s, cfg=cfg, n_new=8, repo_root=self.repo_root)
            self._log(f"Added adaptive samples — total {len(self.study.samples)}")
            self._sync_forms()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Adaptive sample", str(exc))

    def _rerun_by_status(self) -> None:
        s = self._require_study()
        if s is None or self._busy():
            return
        statuses = []
        if self._rerun_feasible.isChecked():
            statuses.append("feasible")
        if self._rerun_nc.isChecked():
            statuses.append("numerical_non_convergence")
        if self._rerun_fail.isChecked():
            statuses.append("hpc_infrastructure_failure")
        if not statuses:
            QMessageBox.information(self, "Re-run", "Select at least one status.")
            return
        try:
            reset_ids = opt.reset_samples_by_status(s, statuses=statuses, repo_root=self.repo_root)
            self.study = opt.load_study(s.study_id, self.repo_root)
            self._log(f"Reset {len(reset_ids)} samples ({statuses}); evaluating…")
            self._sync_forms()
            worker = SamplingWorker(
                study=self.study,
                config_path=Path(self._config_path_getter()),
                repo_root=self.repo_root,
                use_mock=self._mock.isChecked(),
                n_workers=int(self._workers.value()),
                prepare=False,
            )
            worker.progress.connect(self._log)
            worker.progress_frac.connect(self._progress)
            worker.finished.connect(self._on_sampling_done)
            worker.failed.connect(self._on_job_failed)
            self._worker = worker
            self._thread, _ = start_opt_thread(worker)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Re-run by status", str(exc))

    def _smooth_maps(self, *, confirm: bool) -> None:
        s = self._require_study()
        if s is None:
            return
        try:
            cfg = load_config(Path(self._config_path_getter()))
            self.study = opt.smooth_study_maps(s, self.repo_root)
            if confirm:
                self.study = opt.confirm_smoothed_maps(
                    self.study,
                    cfg=cfg,
                    use_mock=self._mock.isChecked(),
                    n_workers=int(self._workers.value()),
                    repo_root=self.repo_root,
                )
            self._log("Maps smoothed" + (" + confirmed" if confirm else ""))
            self._sync_forms()
            self._refresh_map()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Smooth maps", str(exc))

    def _run_robustness(self) -> None:
        s = self._require_study()
        if s is None:
            return
        try:
            cfg = load_config(Path(self._config_path_getter()))
            self.study = opt.run_study_robustness(
                s,
                cfg=cfg,
                use_mock=self._mock.isChecked(),
                n_workers=int(self._workers.value()),
                repo_root=self.repo_root,
            )
            self._export_info.setText(
                "Robustness:\n"
                + __import__("json").dumps(self.study.robustness_results or {}, indent=2, default=str)[:4000]
            )
            self._log("Robustness complete")
            self._sync_forms()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Robustness", str(exc))

    def _export(self, *, draft: bool) -> None:
        s = self._require_study()
        if s is None:
            return
        try:
            paths = opt.export_current(s, self.repo_root, draft=draft)
            self.study = opt.load_study(s.study_id, self.repo_root)
            self._export_info.setText(
                "Exported:\n" + "\n".join(f"{k}: {v}" for k, v in paths.items())
            )
            self._log(f"Export ({'draft' if draft else 'final'}) complete")
            self._sync_forms()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export", str(exc))

    def _refresh_map(self) -> None:
        if self.study is None:
            self._map_canvas.clear()
            return
        key = str(self._map_qty.currentData() or "eta_brake_thermal")
        source = str(self._map_source.currentData() or "cells")
        field = "raw"
        if hasattr(self, "_map_field"):
            field = str(self._map_field.currentData() or "raw")
        try:
            self._draw_map_onto_canvas(key, source, field=field)
        except Exception as exc:  # noqa: BLE001
            self._log(f"Map render failed: {exc}")
            self._map_canvas.clear()

    def _draw_map_onto_canvas(self, key: str, source: str, *, field: str = "raw") -> None:
        import matplotlib.pyplot as plt

        fig = render_map_heatmap(
            self.study, quantity_key=key, source=source, field=field  # type: ignore[arg-type]
        )
        # Replace PublicationCanvas figure content by copying PNG buffer — robust.
        from io import BytesIO

        from matplotlib.image import imread

        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img = imread(buf)
        self._map_canvas._disconnect_xlim()
        self._map_canvas._fig.clear()
        ax = self._map_canvas._fig.add_subplot(111)
        ax.imshow(img)
        ax.axis("off")
        self._map_canvas._canvas.draw_idle()
        self._map_canvas._info.setText(f"{source} · {field} · {key}")
