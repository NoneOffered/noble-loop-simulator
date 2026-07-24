"""Background workers for long-running simulation jobs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from noble_loop.config import SimulatorConfig, load_config
from noble_loop.diagnostics import export_all
from noble_loop.engine import Engine


class SimulationWorker(QObject):
    """Run ``Engine`` + ``export_all`` off the GUI thread."""

    progress = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        *,
        config_path: Path,
        out_dir: Path,
        mode: str = "fired",
        max_cycles: int | None = None,
        ca_step_deg: float | None = None,
        speed_rpm: float | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.config_path = Path(config_path)
        self.out_dir = Path(out_dir)
        self.mode = str(mode)
        self.max_cycles = max_cycles
        self.ca_step_deg = ca_step_deg
        self.speed_rpm = speed_rpm
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            self.progress.emit(f"Loading {self.config_path}")
            cfg = load_config(self.config_path)
            updates: dict[str, Any] = {}
            if self.speed_rpm is not None:
                updates["speed_rpm"] = float(self.speed_rpm)
            if updates:
                cfg.engine = cfg.engine.model_copy(update=updates)
            num_updates: dict[str, Any] = {}
            if self.max_cycles is not None:
                num_updates["max_cycles"] = int(self.max_cycles)
            if self.ca_step_deg is not None:
                num_updates["ca_step_deg"] = float(self.ca_step_deg)
            if num_updates:
                cfg.numerics = cfg.numerics.model_copy(update=num_updates)

            self.out_dir.mkdir(parents=True, exist_ok=True)
            hs = self.out_dir / "hot_start_state.json"
            hs_path = str(hs) if hs.is_file() else getattr(cfg.numerics, "hot_start_path", None)

            eng = Engine(cfg, mode=self.mode)
            n_max = int(self.max_cycles if self.max_cycles is not None else cfg.numerics.max_cycles)

            def on_progress(msg: str) -> None:
                if self._cancel:
                    raise RuntimeError("Cancelled")
                self.progress.emit(msg)

            def on_cycle(history: list[dict[str, Any]]) -> None:
                if self._cancel:
                    raise RuntimeError("Cancelled")
                n = len(history)
                self.progress.emit(f"Cycle {n}/{n_max}")

            result = eng.run(
                max_cycles=self.max_cycles,
                ca_step_deg=self.ca_step_deg,
                progress=on_progress,
                on_cycle=on_cycle,
                hot_start_path=hs_path,
            )
            if self.speed_rpm is not None:
                result.summary["speed_rpm"] = float(self.speed_rpm)
            export_all(result, self.out_dir, progress=on_progress)
            self.finished.emit(
                {
                    "out_dir": str(self.out_dir.resolve()),
                    "converged": bool(result.converged),
                    "cycles_run": int(result.cycles_run),
                    "summary": result.summary,
                }
            )
        except Exception as exc:  # noqa: BLE001 — surface any worker failure to UI
            self.failed.emit(str(exc))


def start_simulation_thread(
    worker: SimulationWorker,
) -> tuple[QThread, SimulationWorker]:
    """Move *worker* onto a new ``QThread`` and start it."""
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    worker.failed.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return thread, worker


def config_summary(cfg: SimulatorConfig) -> str:
    return (
        f"{cfg.geometry.bore_m * 1e3:.1f}×{cfg.geometry.stroke_m * 1e3:.1f} mm · "
        f"{cfg.engine.speed_rpm:.0f} rpm · "
        f"max {cfg.numerics.max_cycles} cycles · "
        f"Δθ={cfg.numerics.ca_step_deg:g}°"
    )
