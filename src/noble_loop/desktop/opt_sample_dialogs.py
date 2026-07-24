"""Sample table / detail dialogs for desktop optimisation."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
)

from noble_loop.optimisation.schema import OptimisationStudy, SampleCase


def _status(case: SampleCase) -> str:
    return case.status.value if hasattr(case.status, "value") else str(case.status)


def _out(case: SampleCase, key: str) -> str:
    outs = case.outputs or {}
    v = outs.get(key)
    if v is None:
        return "—"
    try:
        return f"{float(v):.4g}"
    except (TypeError, ValueError):
        return str(v)


class SampleTableDialog(QDialog):
    def __init__(self, study: OptimisationStudy, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Samples — {study.name}")
        self.resize(1100, 560)
        self.study = study
        self.selected_case_id: str | None = None

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                f"{len(study.samples)} samples · "
                f"{study.n_completed_samples} done · "
                f"{study.n_feasible_samples} feasible"
            )
        )
        enabled_keys = [v.key for v in study.variables if v.enabled and not v.ui_hidden]
        cols = ["case", "N [rpm]", "load", *enabled_keys[:4], "status", "η_b", "P_peak", "limiting"]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.doubleClicked.connect(self._accept_row)
        layout.addWidget(self.table)

        for case in study.samples:
            if case.excluded:
                continue
            r = self.table.rowCount()
            self.table.insertRow(r)
            vals = [
                case.case_id,
                f"{case.speed_rpm:.0f}",
                f"{case.load_value:.4g}",
            ]
            for k in enabled_keys[:4]:
                d = (case.decision or {}).get(k)
                vals.append("—" if d is None else f"{float(d):.4g}")
            vals.extend(
                [
                    _status(case),
                    _out(case, "eta_brake_thermal"),
                    _out(case, "P_peak_bar"),
                    case.limiting_constraint or "—",
                ]
            )
            for c, text in enumerate(vals):
                item = QTableWidgetItem(str(text))
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, case.case_id)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Close
        )
        buttons.button(QDialogButtonBox.StandardButton.Open).setText("Open detail")
        buttons.accepted.connect(self._accept_row)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept_row(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.table.item(rows[0].row(), 0)
        if item is None:
            return
        self.selected_case_id = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
        self.accept()


class SampleDetailDialog(QDialog):
    def __init__(self, study: OptimisationStudy, case: SampleCase, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Sample {case.case_id}")
        self.resize(640, 520)
        layout = QVBoxLayout(self)
        header = (
            f"Status: {_status(case)}\n"
            f"N = {case.speed_rpm:.0f} rpm · load = {case.load_value:.4g}\n"
            f"Limiting: {case.limiting_constraint or '—'}\n"
            f"Error: {case.error or '—'}"
        )
        layout.addWidget(QLabel(header))

        body = QTextEdit()
        body.setReadOnly(True)
        lines = ["Decisions:"]
        for k, v in sorted((case.decision or {}).items()):
            lines.append(f"  {k} = {v}")
        lines.append("")
        lines.append("Outputs:")
        for k, v in sorted((case.outputs or {}).items()):
            lines.append(f"  {k} = {v}")
        if case.constraint_values:
            lines.append("")
            lines.append("Constraints:")
            for k, v in sorted(case.constraint_values.items()):
                m = (case.constraint_margins or {}).get(k)
                lines.append(f"  {k} = {v}  (margin {m})")
        body.setPlainText("\n".join(lines))
        layout.addWidget(body)

        row = QHBoxLayout()
        case_dir = Path(study.output_dir or "") / "cases" / case.case_id
        hint = QLabel(f"CA archive: {case_dir if case_dir.is_dir() else '(not generated)'}")
        hint.setWordWrap(True)
        row.addWidget(hint, stretch=1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
