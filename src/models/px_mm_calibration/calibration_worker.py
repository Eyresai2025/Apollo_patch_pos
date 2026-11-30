from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
from PyQt5.QtCore import QThread, pyqtSignal

from . import calibration_logic as logic


class CalibrationDetectionWorker(QThread):
    """Background YOLO/SAHI calibration worker.

    A single worker can process one side or all five sides. The model is loaded
    once per worker run so an all-five calibration does not repeatedly reload
    the same checkpoint.
    """

    statusSignal = pyqtSignal(str)
    progressSignal = pyqtSignal(str, int, int)
    roleFinished = pyqtSignal(str, object)
    errorSignal = pyqtSignal(str, str)
    allFinished = pyqtSignal(object)

    def __init__(
        self,
        *,
        jobs: List[Dict],
        model_path: str,
        confidence: float,
        sticker_width_mm: float,
        sticker_height_mm: float,
        basis: str,
        auto_save: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.jobs = [dict(job or {}) for job in jobs]
        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.sticker_width_mm = float(sticker_width_mm)
        self.sticker_height_mm = float(sticker_height_mm)
        self.basis = str(basis or "both")
        self.auto_save = bool(auto_save)

    def run(self):
        results: Dict[str, Dict] = {}
        try:
            self.statusSignal.emit(f"Loading sticker model: {self.model_path}")
            model = logic.load_model(self.model_path)
        except Exception as exc:
            self.errorSignal.emit("model", f"Model load failed: {exc}")
            return

        for job in self.jobs:
            role = str(job.get("role") or "")
            image_path = Path(str(job.get("image_path") or ""))
            output_path = Path(str(job.get("output_path") or ""))
            try:
                if not image_path.is_file():
                    raise FileNotFoundError(f"Cropped image not found: {image_path}")

                self.statusSignal.emit(f"{role}: loading cropped image")
                image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise RuntimeError(f"Unable to read image: {image_path}")

                h, w = image.shape[:2]
                self.statusSignal.emit(f"{role}: detecting calibration stickers")
                detections = logic.run_sticker_inference(
                    model,
                    image,
                    conf_threshold=self.confidence,
                    progress_cb=lambda n, t, r=role: self.progressSignal.emit(r, n, t),
                )

                payload = {
                    "role": role,
                    "image_path": str(image_path.resolve()),
                    "image_width": int(w),
                    "image_height": int(h),
                    "detections": detections,
                    "output_path": str(output_path.resolve()),
                }

                if self.auto_save:
                    calibration = logic.build_calibration(
                        detections,
                        image_width=w,
                        sticker_width_mm=self.sticker_width_mm,
                        sticker_height_mm=self.sticker_height_mm,
                        basis=self.basis,
                    )
                    calibration.update(
                        {
                            "role": role,
                            "source_image": str(image_path.resolve()),
                            "model_path": str(Path(self.model_path).resolve()),
                            "detection_confidence": self.confidence,
                        }
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    logic.save_calibration(calibration, str(output_path))
                    payload["calibration"] = calibration
                    payload["saved"] = True

                results[role] = payload
                self.roleFinished.emit(role, payload)
            except Exception as exc:
                message = f"{role}: {exc}"
                results[role] = {"role": role, "error": str(exc), "saved": False}
                self.errorSignal.emit(role, message)

        self.allFinished.emit(results)
