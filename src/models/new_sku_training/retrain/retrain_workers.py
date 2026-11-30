"""Qt workers for the Apollo PatchCore retraining workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PyQt5.QtCore import QThread, pyqtSignal

from .retrain_backend import (
    PatchCoreRetrainSession,
    save_false_and_augment,
)


class InferenceWorker(QThread):
    statusSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(object)
    errorSignal = pyqtSignal(str)

    def __init__(
        self,
        session: PatchCoreRetrainSession,
        *,
        bank_path: str,
        good_folder: str,
        detection_folders: list[str],
        result_subdir: str,
        percentile: float,
        combination_mode: str,
        area_filter_enabled: bool,
        min_area_px: int,
        parent=None,
    ):
        super().__init__(parent)
        self.session = session
        self.bank_path = Path(bank_path)
        self.good_folder = Path(good_folder)
        self.detection_folders = [
            Path(path) for path in detection_folders
        ]
        self.result_subdir = Path(result_subdir)
        self.percentile = float(percentile)
        self.combination_mode = str(combination_mode)
        self.area_filter_enabled = bool(area_filter_enabled)
        self.min_area_px = int(min_area_px)

    def run(self):
        try:
            result = self.session.run_inference(
                bank_path=self.bank_path,
                good_folder=self.good_folder,
                detection_folders=self.detection_folders,
                result_subdir=self.result_subdir,
                percentile=self.percentile,
                combination_mode=self.combination_mode,
                area_filter_enabled=self.area_filter_enabled,
                min_area_px=self.min_area_px,
                log_fn=self.statusSignal.emit,
            )
            self.finishedSignal.emit(result)
        except Exception as exc:
            self.errorSignal.emit(
                f"{type(exc).__name__}: {exc}"
            )


class SaveFalseWorker(QThread):
    statusSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(object)
    errorSignal = pyqtSignal(str)

    def __init__(
        self,
        false_paths: Iterable[str],
        false_dir: str,
        parent=None,
    ):
        super().__init__(parent)
        self.false_paths = [
            Path(path) for path in false_paths
        ]
        self.false_dir = Path(false_dir)

    def run(self):
        try:
            result = save_false_and_augment(
                self.false_paths,
                self.false_dir,
                log_fn=self.statusSignal.emit,
            )
            self.finishedSignal.emit(result)
        except Exception as exc:
            self.errorSignal.emit(
                f"{type(exc).__name__}: {exc}"
            )


class RetrainWorker(QThread):
    statusSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(object)
    errorSignal = pyqtSignal(str)

    def __init__(
        self,
        session: PatchCoreRetrainSession,
        *,
        bank_path: str,
        false_dir: str,
        output_path: str,
        max_bank_size: int | None,
        include_augmented: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.session = session
        self.bank_path = Path(bank_path)
        self.false_dir = Path(false_dir)
        self.output_path = Path(output_path)
        self.max_bank_size = max_bank_size
        self.include_augmented = bool(include_augmented)

    def run(self):
        try:
            result = self.session.retrain(
                bank_path=self.bank_path,
                false_dir=self.false_dir,
                output_path=self.output_path,
                max_bank_size=self.max_bank_size,
                include_augmented=self.include_augmented,
                log_fn=self.statusSignal.emit,
            )
            self.finishedSignal.emit(result)
        except Exception as exc:
            self.errorSignal.emit(
                f"{type(exc).__name__}: {exc}"
            )
