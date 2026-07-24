"""QThread workers for local optimisation jobs (no Hamilton)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from noble_loop.config import SimulatorConfig, load_config
from noble_loop.optimisation import service as opt
from noble_loop.optimisation.schema import OptimisationStudy


class _OptWorkerBase(QObject):
    progress = Signal(str)
    progress_frac = Signal(float)
    finished = Signal(object)  # OptimisationStudy or dict
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def _cancel_check(self) -> bool:
        return bool(self._cancel)

    def _on_progress(self, *args: Any) -> None:
        if self._cancel:
            raise RuntimeError("Cancelled")
        if not args:
            return
        if len(args) == 1:
            self.progress.emit(str(args[0]))
            return
        frac = float(args[0]) if args[0] is not None else 0.0
        msg = str(args[1]) if len(args) > 1 else ""
        self.progress_frac.emit(max(0.0, min(1.0, frac)))
        if msg:
            self.progress.emit(msg)


class SamplingWorker(_OptWorkerBase):
    """Prepare (optional) + evaluate pending samples."""

    def __init__(
        self,
        *,
        study: OptimisationStudy,
        config_path: Path,
        repo_root: Path,
        use_mock: bool = False,
        n_workers: int | None = None,
        prepare: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.study = study
        self.config_path = Path(config_path)
        self.repo_root = Path(repo_root)
        self.use_mock = bool(use_mock)
        self.n_workers = n_workers
        self.prepare = bool(prepare)

    def run(self) -> None:
        try:
            cfg = load_config(self.config_path)
            study = self.study
            if self.prepare:
                self.progress.emit("Preparing sampling plan…")
                self.progress_frac.emit(0.02)
                study = opt.prepare_sampling(study, cfg=cfg, repo_root=self.repo_root)
            self.progress.emit("Evaluating samples…")
            study = opt.evaluate_pending_samples(
                study,
                cfg=cfg,
                use_mock=self.use_mock,
                n_workers=self.n_workers,
                repo_root=self.repo_root,
                progress=self._on_progress,
                cancel_check=self._cancel_check,
            )
            self.progress_frac.emit(1.0)
            self.finished.emit(study)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class OptimiseWorker(_OptWorkerBase):
    """Surrogate map search + optional full-model confirmation."""

    def __init__(
        self,
        *,
        study: OptimisationStudy,
        config_path: Path,
        repo_root: Path,
        confirm: bool = True,
        use_mock: bool = False,
        n_workers: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.study = study
        self.config_path = Path(config_path)
        self.repo_root = Path(repo_root)
        self.confirm = bool(confirm)
        self.use_mock = bool(use_mock)
        self.n_workers = n_workers

    def run(self) -> None:
        try:
            cfg = load_config(self.config_path)
            self.progress.emit("Optimising map…")
            study = opt.optimise_map(
                self.study,
                cfg=cfg,
                confirm=self.confirm,
                use_mock=self.use_mock,
                n_workers=self.n_workers,
                repo_root=self.repo_root,
                progress=self._on_progress,
            )
            self.progress_frac.emit(1.0)
            self.finished.emit(study)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def start_opt_thread(worker: _OptWorkerBase) -> tuple[QThread, _OptWorkerBase]:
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


def baseline_cfg_from_study(study: OptimisationStudy) -> SimulatorConfig:
    return SimulatorConfig.model_validate(study.baseline_config)
