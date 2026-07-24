"""Interactive Matplotlib canvas with viewport-aware re-decimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from noble_loop.desktop.charts import ChartSpec, prepare_series_plot_onto, render_chart
from noble_loop.desktop.decimate import DEFAULT_DISPLAY_BUDGET, needs_decimation
from noble_loop.desktop.style import EXPORT_DPI, apply_publication_style


class PublicationCanvas(QWidget):
    """Embed a chart and redraw a decimated view whenever the x-limits change."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        apply_publication_style()
        self._spec: ChartSpec | None = None
        self._budget = DEFAULT_DISPLAY_BUDGET
        self._redrawing = False
        self._cid_xlim: Any = None
        self._xlim_timer = QTimer(self)
        self._xlim_timer.setSingleShot(True)
        self._xlim_timer.setInterval(80)
        self._xlim_timer.timeout.connect(lambda: self._redraw(full_limits=False))

        self._fig = Figure(figsize=(10.0, 10.0 / 1.65), layout="constrained")
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        self._info = QLabel("")
        self._info.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        export_btn = QToolButton()
        export_btn.setText("Export…")
        export_btn.setToolTip("Export full-resolution PNG / PDF / SVG (no decimation)")
        export_btn.clicked.connect(self.export_figure)

        bar = QHBoxLayout()
        bar.addWidget(self._toolbar, stretch=1)
        bar.addWidget(self._info)
        bar.addWidget(export_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self._canvas, stretch=1)

    @property
    def figure(self) -> Figure:
        return self._fig

    def clear(self) -> None:
        self._disconnect_xlim()
        self._spec = None
        self._fig.clear()
        self._canvas.draw_idle()
        self._info.setText("")

    def set_chart(self, spec: ChartSpec | None) -> None:
        self._spec = spec
        self._redraw(full_limits=True)

    def _disconnect_xlim(self) -> None:
        if self._cid_xlim is not None and self._fig.axes:
            try:
                self._fig.axes[0].callbacks.disconnect(self._cid_xlim)
            except Exception:
                pass
        self._cid_xlim = None

    def _current_xlim(self) -> tuple[float, float] | None:
        if not self._fig.axes:
            return None
        lo, hi = self._fig.axes[0].get_xlim()
        return float(lo), float(hi)

    def _redraw(self, *, full_limits: bool = False) -> None:
        if self._redrawing:
            return
        self._redrawing = True
        try:
            prev_xlim = None if full_limits else self._current_xlim()
            self._disconnect_xlim()
            self._fig.clear()
            if self._spec is None:
                self._canvas.draw_idle()
                self._info.setText("")
                return

            ax = self._fig.add_subplot(111)
            use_xlim = None
            if self._spec.kind == "lines" and not full_limits:
                use_xlim = prev_xlim
            info = prepare_series_plot_onto(
                self._fig,
                ax,
                self._spec,
                xlim=use_xlim,
                budget=self._budget,
                full_resolution=False,
            )
            if use_xlim is not None:
                ax.set_xlim(*use_xlim)
            self._canvas.draw_idle()
            self._info.setText(info)

            if self._spec.kind == "lines" and self._spec.series and any(
                needs_decimation(s.x.size, target=self._budget) for s in self._spec.series
            ):
                self._cid_xlim = self._fig.axes[0].callbacks.connect(
                    "xlim_changed", self._on_xlim_changed
                )
        finally:
            self._redrawing = False

    def _on_xlim_changed(self, _ax: Any) -> None:
        if self._redrawing or self._spec is None:
            return
        # Debounce pan/zoom so 100k-point re-decimation does not thrash.
        self._xlim_timer.start()

    def export_figure(self) -> None:
        if self._spec is None:
            QMessageBox.information(self, "Export", "No chart to export.")
            return
        path_str, _filter = QFileDialog.getSaveFileName(
            self,
            "Export publication figure",
            f"{self._spec.chart_id}.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path_str:
            return
        path = Path(path_str)
        fig = render_chart(self._spec, full_resolution=True)
        try:
            fig.savefig(path, dpi=EXPORT_DPI, bbox_inches="tight")
        finally:
            import matplotlib.pyplot as plt

            plt.close(fig)
        QMessageBox.information(self, "Export", f"Wrote {path}")
