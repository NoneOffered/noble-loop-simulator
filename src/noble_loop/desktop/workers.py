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
    progress_frac = Signal(float)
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
        m_o2_g_cycle: float | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.config_path = Path(config_path)
        self.out_dir = Path(out_dir)
        self.mode = str(mode)
        self.max_cycles = max_cycles
        self.ca_step_deg = ca_step_deg
        self.speed_rpm = speed_rpm
        self.m_o2_g_cycle = m_o2_g_cycle
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            from ui.sweep_runner import STANDARD_O2_G_CYCLE, apply_operating_point

            self.progress.emit(f"Loading {self.config_path}")
            self.progress_frac.emit(0.02)
            cfg = load_config(self.config_path)
            speed = float(self.speed_rpm if self.speed_rpm is not None else cfg.engine.speed_rpm)
            o2 = float(
                self.m_o2_g_cycle if self.m_o2_g_cycle is not None else STANDARD_O2_G_CYCLE
            )
            cfg = apply_operating_point(
                cfg,
                speed_rpm=speed,
                m_o2_g_cycle=o2,
                max_cycles=self.max_cycles,
                ca_step_deg=self.ca_step_deg,
            )

            self.out_dir.mkdir(parents=True, exist_ok=True)
            hs = self.out_dir / "hot_start_state.json"
            hs_path = str(hs) if hs.is_file() else getattr(cfg.numerics, "hot_start_path", None)

            eng = Engine(cfg, mode=self.mode)
            n_max = int(self.max_cycles if self.max_cycles is not None else cfg.numerics.max_cycles)
            self.progress.emit(
                f"Start {self.mode} | {speed:.0f} rpm | O₂ {o2:g} g/cycle | max {n_max} cycles"
            )

            def on_progress(msg: str) -> None:
                if self._cancel:
                    raise RuntimeError("Cancelled")
                self.progress.emit(msg)

            def on_cycle(history: list[dict[str, Any]]) -> None:
                if self._cancel:
                    raise RuntimeError("Cancelled")
                n = len(history)
                self.progress_frac.emit(min(0.9, n / max(n_max, 1)))
                self.progress.emit(f"Cycle {n}/{n_max}")

            result = eng.run(
                max_cycles=self.max_cycles,
                ca_step_deg=self.ca_step_deg,
                progress=on_progress,
                on_cycle=on_cycle,
                hot_start_path=hs_path,
            )
            result.summary["speed_rpm"] = float(speed)
            result.summary["m_o2_g_cycle"] = float(o2)
            result.summary["mdot_o2_g_s"] = float(o2) * float(speed) / 120.0
            self.progress_frac.emit(0.92)
            export_all(result, self.out_dir, progress=on_progress)
            self.progress_frac.emit(1.0)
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


class SweepWorker(QObject):
    """Run ``run_parameter_sweep`` off the GUI thread."""

    progress = Signal(str)
    progress_frac = Signal(float)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        *,
        config_path: Path,
        payload: dict[str, Any],
        out_csv: Path,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.config_path = Path(config_path)
        self.payload = dict(payload)
        self.out_csv = Path(out_csv)
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            from ui.sweep_runner import run_parameter_sweep, save_sweep_csv

            cfg = load_config(self.config_path)
            p = self.payload

            n_expected = max(
                1,
                len(p.get("x_values") or [])
                * max(1, len(p.get("series_values") or [1]) if p.get("series_axis") else 1),
            )
            done_seen = 0

            def progress(msg: Any = None, *_a: Any, **_k: Any) -> None:
                nonlocal done_seen
                if self._cancel:
                    raise RuntimeError("Cancelled")
                if msg is None:
                    return
                text = str(msg)
                self.progress.emit(text)
                # "Parameter sweep i/n_jobs: …"
                try:
                    if "/" in text:
                        part = text.split("/", 1)[0]
                        digits = "".join(ch for ch in part[::-1] if ch.isdigit())[::-1]
                        if digits:
                            done_seen = max(done_seen, int(digits))
                except Exception:  # noqa: BLE001
                    pass
                self.progress_frac.emit(min(0.95, 0.05 + 0.9 * done_seen / float(n_expected)))

            self.progress.emit(
                f"Parameter sweep: {p.get('x_axis')} × {len(p.get('x_values') or [])} "
                f"(series={p.get('series_axis') or 'none'})"
            )
            self.progress_frac.emit(0.02)
            df = run_parameter_sweep(
                cfg,
                x_axis=str(p["x_axis"]),
                x_values=list(p["x_values"]),
                series_axis=p.get("series_axis") or None,
                series_values=p.get("series_values"),
                speed_rpm=float(p["speed_rpm"]),
                m_o2_g_cycle=float(p["m_o2_g_cycle"]) if p.get("m_o2_g_cycle") is not None else None,
                spark_timing_deg_aTDC=p.get("spark_timing_deg_aTDC"),
                compression_ratio=p.get("compression_ratio"),
                system_pressure_Pa=p.get("system_pressure_Pa"),
                valve_event=str(p.get("valve_event") or "ivc"),
                mode=str(p.get("mode") or "fired"),
                max_cycles=int(p.get("max_cycles") or 50),
                ca_step_deg=float(p.get("ca_step_deg") or 0.25),
                n_workers=p.get("n_workers"),
                progress=progress,
            )
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            save_sweep_csv(df, self.out_csv)
            self.progress_frac.emit(1.0)
            self.finished.emit(
                {
                    "csv": str(self.out_csv.resolve()),
                    "n_points": int(len(df)),
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def start_simulation_thread(
    worker: SimulationWorker | SweepWorker,
) -> tuple[QThread, SimulationWorker | SweepWorker]:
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
