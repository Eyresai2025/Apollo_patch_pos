"""Version-aware Feature Threshold page for Apollo New SKU workflow.

Version 1
---------
Keeps the existing PatchCore patch-only percentile threshold flow unchanged.

Version 2
---------
Uses the AI-team DINOv2 grouped GOOD-only K-fold calibration.  The visible
Version-2 settings are intentionally limited to Tile Size, Folds and Percentile.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .threshold_from_patches import calculate_threshold_from_patch_folder
from .dinov2_kfold import calculate_dinov2_kfold_threshold
from .subpatch_v3 import calculate_subpatch_threshold
from .resnet34_v4 import calculate_resnet34_threshold


ROLES = ("sidewall1", "sidewall2", "innerwall", "tread", "bead")
ROLE_LABELS = {
    "sidewall1": "Sidewall 1",
    "sidewall2": "Sidewall 2",
    "innerwall": "Inner Side",
    "tread": "Tread",
    "bead": "Bead",
}
VERSION_INFO = {
    "v1": {
        "display": "Version 1 - PatchCore",
        "badge": "VERSION 1 · PATCHCORE",
        "subtitle": "PatchCore model + good patch folder + percentile",
    },
    "v2": {
        "display": "Version 2 - DINOv2",
        "badge": "VERSION 2 · DINOV2 K-FOLD",
        "subtitle": "DINOv2 memory bank + good patches + K-fold calibration",
    },
    "v4": {"display": "Version 4 - ResNet34", "badge": "VERSION 4 · RESNET34",
           "subtitle": "ResNet34 trained bank + Patch Creation GOOD patches + percentile"},
    "v3": {
        "display": "Version 3 - SubPatch",
        "badge": "VERSION 3 · SUBPATCH",
        "subtitle": "SubPatch memory bank + Patch Creation GOOD patches + percentile",
    },
}


def _safe_sku(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return "unknown_sku"
    value = re.sub(r'[<>:"/\\|?*]+', "_", value)
    value = re.sub(r"\s+", "_", value).strip("._")
    return value or "unknown_sku"


def _v2_side(role: str) -> str:
    return "inner" if role == "innerwall" else role


class _SignalTextStream:
    """File-like stream that forwards printed lines to the GUI log."""

    def __init__(self, emitter):
        self._emitter = emitter
        self._buffer = ""

    def write(self, text) -> int:
        value = str(text or "")
        if not value:
            return 0
        self._buffer += value
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._emitter(line.rstrip())
        return len(value)

    def flush(self) -> None:
        if self._buffer.strip():
            self._emitter(self._buffer.rstrip())
        self._buffer = ""

    def isatty(self) -> bool:
        return False


class ThresholdWorker(QThread):
    """Run one or more threshold jobs sequentially away from the GUI thread."""

    statusSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(dict)
    errorSignal = pyqtSignal(str)

    def __init__(self, jobs: list[dict], parent=None):
        super().__init__(parent)
        self.jobs = [dict(job) for job in jobs]

    def run(self) -> None:
        try:
            results: Dict[str, Dict[str, Any]] = {}
            for index, job in enumerate(self.jobs, 1):
                role = str(job["side"])
                version = str(job.pop("threshold_version", "v1")).lower()
                label = ROLE_LABELS.get(role, role)
                version_label = VERSION_INFO.get(version, {}).get("display", version)

                self.statusSignal.emit(
                    f"[{index}/{len(self.jobs)}] Calculating {label} "
                    f"threshold - {version_label}..."
                )

                ui_stream = _SignalTextStream(self.statusSignal.emit)
                with redirect_stdout(ui_stream), redirect_stderr(ui_stream):
                    if version == "v2":
                        result = calculate_dinov2_kfold_threshold(**job)
                    elif version == "v4":
                        result = calculate_resnet34_threshold(**job)
                    elif version == "v3":
                        result = calculate_subpatch_threshold(**job)
                    else:
                        result = calculate_threshold_from_patch_folder(**job)
                        result = dict(result or {})
                        result.setdefault("threshold_version", "v1")
                        result.setdefault("training_version", "v1")
                        result.setdefault("pipeline", "patchcore_v1_threshold")
                ui_stream.flush()

                result = dict(result or {})
                result["threshold_version"] = version
                results[role] = result
                self.statusSignal.emit(
                    f"{label} completed | threshold="
                    f"{result.get('threshold', result.get('threshold_value', '-'))}"
                )

            self.finishedSignal.emit(results)
        except Exception as exc:
            self.errorSignal.emit(f"{type(exc).__name__}: {exc}")


class RoleCard(QFrame):
    clicked = pyqtSignal(str)

    def __init__(self, role: str):
        super().__init__()
        self.role = role
        self.setObjectName("ThresholdRoleCard")
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(3)

        row = QHBoxLayout()
        title = QLabel(ROLE_LABELS[role])
        title.setStyleSheet(
            "font:700 10pt 'Segoe UI';color:#571c86;border:none;"
        )
        self.status = QLabel("Not calculated")
        self.status.setMinimumWidth(94)
        self.status.setAlignment(Qt.AlignCenter)
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(self.status)

        self.subtitle = QLabel(VERSION_INFO["v1"]["subtitle"])
        self.subtitle.setWordWrap(True)
        self.subtitle.setStyleSheet(
            "font:500 8.1pt 'Segoe UI';color:#84798c;border:none;"
        )
        layout.addLayout(row)
        layout.addWidget(self.subtitle)
        self.set_active(False)
        self.set_state("waiting")

    def mousePressEvent(self, event):
        self.clicked.emit(self.role)
        super().mousePressEvent(event)

    def set_active(self, active: bool):
        self.setStyleSheet(
            "QFrame#ThresholdRoleCard{"
            + (
                "background:#fbf7ff;border:2px solid #7c3aed;border-radius:12px;"
                if active
                else "background:#fff;border:1px solid #e5dbea;border-radius:12px;"
            )
            + "}"
        )

    def set_version(self, version: str):
        self.subtitle.setText(
            VERSION_INFO.get(version, VERSION_INFO["v1"])["subtitle"]
        )

    def set_state(self, state: str):
        if state == "done":
            text, style = "Completed", "background:#ecfdf3;color:#18864b;"
        elif state == "failed":
            text, style = "Failed", "background:#fff1f1;color:#c62828;"
        elif state == "running":
            text, style = "Running", "background:#fff8e8;color:#a46800;"
        else:
            text, style = "Not calculated", "background:#f5f2f7;color:#786e80;"
        self.status.setText(text)
        self.status.setStyleSheet(
            style
            + "border:none;border-radius:9px;padding:3px 8px;"
            "font:700 8pt 'Segoe UI';"
        )


class FeatureThresholdPage(QWidget):
    """Version-aware five-side threshold calibration page."""

    thresholdSaved = pyqtSignal(str, dict)
    continueRequested = pyqtSignal()

    def __init__(
        self,
        media_path: str,
        project_root: str,
        sku_name_provider: Optional[Callable[[], str]] = None,
        camera_serials: Optional[Dict[str, str]] = None,
        sidewall_serials: Optional[Dict[str, str]] = None,
        template_assets_provider: Optional[Callable[[], Dict[str, Dict[str, Any]]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.media_path = Path(media_path).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.sku_name_provider = sku_name_provider

        self.active_role = "sidewall1"
        self.threshold_version = "v1"
        self.worker: Optional[ThresholdWorker] = None
        self.running_roles: list[str] = []
        self.role_cards: Dict[str, RoleCard] = {}
        self._context_sku = ""

        self.states: Dict[str, Dict[str, Any]] = {
            role: {
                "patch_input": "",
                "v1_model_path": "",
                "v1_threshold_json": "",
                "v1_scores_csv": "",
                "v1_percentile": 99.0,
                "v2_model_path": "",
                "v2_good1_folder": "",
                "v2_good2_folder": "",
                "v2_output_folder": "",
                "v2_tile_size": 672,
                "v2_folds": 5,
                "v2_percentile": 99.9,
                "result_v1": {},
                "result_v2": {},
                "v3_model_path": "",
                "v3_threshold_json": "",
                "v3_percentile": 99.0,
                "result_v3": {},
                "v4_model_path": "", "v4_threshold_json": "", "v4_percentile": 99.0, "result_v4": {},
                "last_result_version": "",
            }
            for role in ROLES
        }

        self._build_ui()
        self.refresh_context()

    @property
    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _sku(self) -> str:
        return _safe_sku(
            self.sku_name_provider() if self.sku_name_provider else ""
        )

    def _button(self, text: str, primary: bool = False) -> QPushButton:
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.setMinimumHeight(36)
        button.setStyleSheet(
            (
                "QPushButton{background:#571c86;color:#fff;border:none;border-radius:9px;"
                "padding:0 17px;font:700 9pt 'Segoe UI';}"
                "QPushButton:hover{background:#6b2aa3;}"
            )
            if primary
            else (
                "QPushButton{background:#fff;color:#571c86;border:1px solid #dacde7;"
                "border-radius:9px;padding:0 15px;font:700 9pt 'Segoe UI';}"
                "QPushButton:hover{background:#faf7fc;}"
            )
        )
        return button

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e5dcea;border-radius:14px;}"
        )
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        self.page_title = QLabel("PatchCore Feature Threshold")
        self.page_title.setStyleSheet(
            "font:700 16pt 'Segoe UI';color:#571c86;border:none;"
        )
        self.page_subtitle = QLabel(
            "Version 1 keeps the existing PatchCore threshold flow. "
            "Version 2 uses the DINOv2 grouped GOOD-only K-fold calibration "
            "with version-specific model and output artifacts."
        )
        self.page_subtitle.setWordWrap(True)
        self.page_subtitle.setStyleSheet(
            "font:500 9pt 'Segoe UI';color:#7d7186;border:none;"
        )
        outer.addWidget(self.page_title)
        outer.addWidget(self.page_subtitle)

        content = QHBoxLayout()
        content.setSpacing(12)

        left = QFrame()
        left.setFixedWidth(285)
        left.setStyleSheet(
            "QFrame{background:#fbf9fc;border:1px solid #e7dfea;border-radius:12px;}"
        )
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        heading = QLabel("Inspection Views")
        heading.setStyleSheet(
            "font:700 10pt 'Segoe UI';color:#571c86;border:none;"
        )
        left_layout.addWidget(heading)

        for role in ROLES:
            row = RoleCard(role)
            row.clicked.connect(self.set_active_role)
            self.role_cards[role] = row
            left_layout.addWidget(row)
        left_layout.addStretch(1)
        content.addWidget(left)

        right = QFrame()
        right.setStyleSheet(
            "QFrame{background:#fbfafc;border:1px solid #e7dfea;border-radius:12px;}"
        )
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)

        header = QHBoxLayout()
        self.active_title = QLabel("Sidewall 1 Threshold")
        self.active_title.setStyleSheet(
            "font:700 11pt 'Segoe UI';color:#571c86;border:none;"
        )
        header.addWidget(self.active_title)
        header.addStretch(1)

        version_label = QLabel("Threshold Version")
        version_label.setStyleSheet(
            "font:700 8.5pt 'Segoe UI';color:#6e6276;border:none;"
        )
        self.version_combo = QComboBox()
        self.version_combo.setMinimumWidth(195)
        self.version_combo.setMinimumHeight(34)
        arrow_path = (Path(__file__).resolve().parent / "threshold_dropdown_chevron.svg").as_posix()
        self.version_combo.setStyleSheet(
            "QComboBox{background:#ffffff;color:#392449;border:1px solid #9765cf;"
            "border-radius:8px;padding:0 44px 0 12px;font:600 9pt 'Segoe UI';}"
            "QComboBox:hover{border:1px solid #7127ae;background:#fcf9ff;}"
            "QComboBox:focus{border:2px solid #7127ae;}"
            "QComboBox::drop-down{width:34px;border:0;border-left:1px solid #e0cfed;"
            "border-top-right-radius:7px;border-bottom-right-radius:7px;background:#f4eafa;}"
            "QComboBox::down-arrow{image:url('" + arrow_path + "');width:14px;height:14px;}"
            "QComboBox QAbstractItemView{background:#ffffff;color:#392449;"
            "border:1px solid #cdb4e4;selection-background-color:#f0e3fb;"
            "selection-color:#571c86;outline:none;}"
        )
        self.version_combo.addItem(VERSION_INFO["v1"]["display"], "v1")
        self.version_combo.addItem(VERSION_INFO["v2"]["display"], "v2")
        self.version_combo.addItem(VERSION_INFO["v3"]["display"], "v3")
        self.version_combo.addItem(VERSION_INFO["v4"]["display"], "v4")

        self.version_badge = QLabel(VERSION_INFO["v1"]["badge"])
        self.version_badge.setStyleSheet(
            "background:#f3e8ff;color:#571c86;border:none;border-radius:10px;"
            "padding:5px 10px;font:700 8pt 'Segoe UI';"
        )

        header.addWidget(version_label)
        header.addWidget(self.version_combo)
        header.addWidget(self.version_badge)
        right_layout.addLayout(header)

        form = QFrame()
        form.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;border-radius:11px;}"
        )
        grid = QGridLayout(form)
        grid.setContentsMargins(12, 12, 12, 12)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(1, 1)

        self.patch_edit = QLineEdit()
        self.v2_good2_edit = QLineEdit()
        self.model_edit = QLineEdit()
        self.threshold_edit = QLineEdit()
        self.threshold_edit.setReadOnly(True)
        self.scores_edit = QLineEdit()
        self.scores_edit.setReadOnly(True)

        for edit in (
            self.patch_edit,
            self.v2_good2_edit,
            self.model_edit,
            self.threshold_edit,
            self.scores_edit,
        ):
            edit.setMinimumHeight(36)
            edit.setStyleSheet(
                "QLineEdit{background:#fff;color:#4c4353;border:1px solid #ddd3e5;"
                "border-radius:8px;padding:0 10px;font:500 9pt 'Segoe UI';}"
            )

        (
            self.patch_label,
            self.patch_browse_button,
        ) = self._add_path_row(
            grid, 0, "Good Patch Folder", self.patch_edit, self._choose_patch_folder
        )
        (
            self.v2_good2_label,
            self.v2_good2_browse_button,
        ) = self._add_path_row(
            grid, 1, "GOOD 2 Patch Folder", self.v2_good2_edit, self._choose_good2_folder
        )
        (
            self.model_label,
            self.model_browse_button,
        ) = self._add_path_row(
            grid, 2, "PatchCore Model", self.model_edit, self._choose_model
        )
        (
            self.threshold_label,
            self.threshold_browse_button,
        ) = self._add_path_row(
            grid,
            3,
            "Threshold JSON Output",
            self.threshold_edit,
            self._choose_threshold_output,
        )
        (
            self.scores_label,
            self.scores_browse_button,
        ) = self._add_path_row(
            grid,
            4,
            "Patch Scores CSV",
            self.scores_edit,
            self._choose_scores_output,
        )

        settings_label = QLabel("Threshold Settings")
        settings_label.setStyleSheet(
            "font:700 9pt 'Segoe UI';color:#571c86;border:none;"
        )
        grid.addWidget(settings_label, 5, 0)

        # Version-1 settings.
        self.v1_settings_widget = QWidget()
        v1_settings = QHBoxLayout(self.v1_settings_widget)
        v1_settings.setContentsMargins(0, 0, 0, 0)
        v1_settings.setSpacing(8)

        self.percentile_spin = QDoubleSpinBox()
        self.percentile_spin.setRange(0.01, 100.0)
        self.percentile_spin.setDecimals(2)
        self.percentile_spin.setSingleStep(0.1)
        self.percentile_spin.setValue(99.0)
        self.percentile_spin.setSuffix(" %")
        self.percentile_spin.setMinimumHeight(34)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 256)
        self.batch_spin.setValue(32)
        self.batch_spin.setPrefix("Batch ")
        self.batch_spin.setMinimumHeight(34)

        self.recursive_check = QCheckBox("Search patch images recursively")
        self.recursive_check.setChecked(True)
        self.recursive_check.setStyleSheet(
            "QCheckBox{color:#4f4658;font:600 9pt 'Segoe UI';border:none;}"
        )

        v1_settings.addWidget(self.percentile_spin)
        v1_settings.addWidget(self.batch_spin)
        v1_settings.addWidget(self.recursive_check)
        v1_settings.addStretch(1)

        # Version-2 settings: only the three requested parameters.
        self.v2_settings_widget = QWidget()
        v2_settings = QHBoxLayout(self.v2_settings_widget)
        v2_settings.setContentsMargins(0, 0, 0, 0)
        v2_settings.setSpacing(8)

        self.tile_size_spin = QSpinBox()
        self.tile_size_spin.setRange(14, 8192)
        self.tile_size_spin.setSingleStep(14)
        self.tile_size_spin.setValue(672)
        self.tile_size_spin.setPrefix("Tile Size ")
        self.tile_size_spin.setMinimumHeight(34)

        self.folds_spin = QSpinBox()
        self.folds_spin.setRange(2, 20)
        self.folds_spin.setValue(5)
        self.folds_spin.setPrefix("Folds ")
        self.folds_spin.setMinimumHeight(34)

        self.v2_percentile_spin = QDoubleSpinBox()
        self.v2_percentile_spin.setRange(0.01, 99.9999)
        self.v2_percentile_spin.setDecimals(3)
        self.v2_percentile_spin.setSingleStep(0.1)
        self.v2_percentile_spin.setValue(99.9)
        self.v2_percentile_spin.setPrefix("Percentile ")
        self.v2_percentile_spin.setSuffix(" %")
        self.v2_percentile_spin.setMinimumHeight(34)

        v2_settings.addWidget(self.tile_size_spin)
        v2_settings.addWidget(self.folds_spin)
        v2_settings.addWidget(self.v2_percentile_spin)
        v2_settings.addStretch(1)

        self.v3_settings_widget = QWidget()
        v3_settings = QHBoxLayout(self.v3_settings_widget)
        v3_settings.setContentsMargins(0, 0, 0, 0)
        self.v3_percentile_spin = QDoubleSpinBox()
        self.v3_percentile_spin.setRange(0.01, 100.0)
        self.v3_percentile_spin.setDecimals(2)
        self.v3_percentile_spin.setSingleStep(0.1)
        self.v3_percentile_spin.setValue(99.0)
        self.v3_percentile_spin.setPrefix("Percentile ")
        self.v3_percentile_spin.setSuffix(" %")
        self.v3_percentile_spin.setMinimumHeight(34)
        v3_settings.addWidget(self.v3_percentile_spin)
        v3_settings.addStretch(1)

        grid.addWidget(self.v3_settings_widget, 5, 1, 1, 2)
        grid.addWidget(self.v1_settings_widget, 5, 1, 1, 2)
        grid.addWidget(self.v2_settings_widget, 5, 1, 1, 2)
        right_layout.addWidget(form)

        status_box = QFrame()
        status_box.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;border-radius:11px;}"
        )
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(12, 10, 12, 10)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(
            "font:700 9.5pt 'Segoe UI';color:#571c86;border:none;"
        )
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        self.progress.setStyleSheet(
            "QProgressBar{background:#eee9f5;border:none;border-radius:6px;}"
            "QProgressBar::chunk{background:#571c86;border-radius:6px;}"
        )
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(260)
        self.log.setPlaceholderText(
            "Threshold calculation output will appear here..."
        )
        self.log.setStyleSheet(
            "QPlainTextEdit{background:#fbfafc;color:#4e4655;border:1px solid #eee7f4;"
            "border-radius:9px;padding:8px;font:9pt 'Consolas';}"
        )
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.progress)
        status_layout.addWidget(self.log)
        right_layout.addWidget(status_box, 1)

        actions = QHBoxLayout()
        self.open_btn = self._button("Open Output Folder")
        self.run_btn = self._button("Calculate Sidewall 1 Threshold", True)
        self.run_all_btn = self._button("Calculate All 5 Sides")
        self.next_btn = self._button("Next: Validation")
        self.open_btn.clicked.connect(self.open_output)
        self.run_btn.clicked.connect(self.run_selected)
        self.run_all_btn.clicked.connect(self.run_all)
        self.next_btn.clicked.connect(self._request_continue)
        actions.addWidget(self.open_btn)
        actions.addStretch(1)
        actions.addWidget(self.run_all_btn)
        actions.addWidget(self.run_btn)
        actions.addWidget(self.next_btn)
        right_layout.addLayout(actions)

        content.addWidget(right, 1)
        outer.addLayout(content, 1)
        root.addWidget(card, 1)

        self.version_combo.currentIndexChanged.connect(
            self._on_version_changed
        )
        self._apply_version_ui()

    def _add_path_row(self, grid, row, label_text, edit, callback):
        label = QLabel(label_text)
        label.setStyleSheet(
            "font:700 9pt 'Segoe UI';color:#571c86;border:none;"
        )
        button = self._button("Browse")
        button.clicked.connect(callback)
        grid.addWidget(label, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(button, row, 2)
        return label, button

    def _defaults(self, role: str, version: str | None = None) -> Dict[str, str]:
        version = str(version or self.threshold_version).lower()
        sku = self._sku()
        threshold_root = self.media_path / "feature_threshold" / sku / role
        patch_input = (
            self.media_path
            / "patch_creation"
            / sku
            / role
            / "patches_rtor1"
        ).resolve()

        if version == "v4":
            out = (threshold_root / "version_4").resolve()
            model = (self.media_path / "training" / sku / role / "version_4" / "model_resnet34_384.pth").resolve()
            return {"patch_input": str(patch_input), "model_path": str(model),
                    "output_folder": str(out), "threshold_json": str(out / "thresholds.json"),
                    "scores_csv": str(out / "good_scores.csv")}
        if version == "v3":
            out = (threshold_root / "version_3").resolve()
            model = (self.media_path / "training" / sku / role / "version_3" / "model_finegrained.pth").resolve()
            return {
                "patch_input": str(patch_input),
                "model_path": str(model),
                "output_folder": str(out),
                "threshold_json": str((out / "thresholds.json").resolve()),
                "scores_csv": str((out / "good_scores.csv").resolve()),
            }

        if version == "v2":
            side_name = _v2_side(role)
            output_folder = (threshold_root / "version_2").resolve()
            model = (
                self.media_path
                / "training"
                / sku
                / role
                / "version_2"
                / f"{sku}_{side_name}_dinov2_memory_bank.pt"
            ).resolve()
            return {
                "patch_input": str(patch_input),
                "model_path": str(model),
                "output_folder": str(output_folder),
                "threshold_json": str(
                    (output_folder / "threshold_kfold.json").resolve()
                ),
            }

        model = (
            self.media_path
            / "training"
            / sku
            / role
            / f"{sku}_{role}_patchcore_model.pth"
        ).resolve()
        return {
            "patch_input": str(patch_input),
            "model_path": str(model),
            "threshold_json": str(
                (threshold_root / "threshold.json").resolve()
            ),
            "scores_csv": str(
                (threshold_root / f"{role}_patch_scores.csv").resolve()
            ),
        }

    def _result_key(self, version: str | None = None) -> str:
        return f"result_{version or self.threshold_version}"

    def _load_result_from_disk(
        self,
        role: str,
        version: str,
    ) -> dict[str, Any]:
        defaults = self._defaults(role, version)
        threshold_path = Path(defaults["threshold_json"])
        if not threshold_path.is_file():
            return {}
        try:
            payload = json.loads(
                threshold_path.read_text(encoding="utf-8")
            )
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}

        payload["threshold_json_path"] = str(threshold_path.resolve())
        payload["threshold_version"] = version
        payload["training_version"] = version
        payload["role"] = role
        payload["sku_name"] = self._sku()
        payload.setdefault("patch_input", defaults["patch_input"])
        payload.setdefault("model_path", defaults["model_path"])
        if version == "v4":
            payload.setdefault("pipeline", "resnet34_v4_threshold")
            payload.setdefault("output_folder", defaults["output_folder"])
            payload.setdefault("scores_csv_path", defaults["scores_csv"])
        if version == "v3":
            payload.setdefault("pipeline", "subpatch_v3_threshold")
            payload.setdefault("output_folder", defaults["output_folder"])
            payload.setdefault("scores_csv_path", defaults["scores_csv"])
        elif version == "v2":
            payload.setdefault("pipeline", "dinov2_kfold")
            payload.setdefault("output_folder", defaults["output_folder"])
            payload.setdefault("scores_csv_path", "")
            if "threshold" not in payload and "score_threshold" in payload:
                payload["threshold"] = payload["score_threshold"]
        else:
            payload.setdefault("pipeline", "patchcore_v1_threshold")
            payload.setdefault(
                "scores_csv_path",
                str(
                    payload.get("scores_csv")
                    or defaults["scores_csv"]
                ),
            )
        return payload

    def refresh_context(self) -> None:
        sku = self._sku()
        sku_changed = sku != self._context_sku
        if sku_changed:
            self._context_sku = sku
            for role in ROLES:
                v1 = self._defaults(role, "v1")
                v2 = self._defaults(role, "v2")
                v3 = self._defaults(role, "v3")
                v4 = self._defaults(role, "v4")
                state = self.states[role]
                state.update(
                    {
                        "patch_input": v1["patch_input"],
                        "v1_model_path": v1["model_path"],
                        "v1_threshold_json": v1["threshold_json"],
                        "v1_scores_csv": v1["scores_csv"],
                        "v1_percentile": 99.0,
                        "v2_good1_folder": v2["patch_input"],
                        "v2_good2_folder": "",
                        "v2_model_path": v2["model_path"],
                        "v2_output_folder": v2["output_folder"],
                        "v2_tile_size": 672,
                        "v2_folds": 5,
                        "v2_percentile": 99.9,
                        "result_v1": {},
                        "result_v2": {},
                        "v4_model_path": v4["model_path"], "v4_threshold_json": v4["threshold_json"],
                        "v4_percentile": 99.0, "result_v4": {},
                        "v3_model_path": v3["model_path"],
                        "v3_threshold_json": v3["threshold_json"],
                        "v3_percentile": 99.0,
                        "result_v3": {},
                "v4_model_path": "", "v4_threshold_json": "", "v4_percentile": 99.0, "result_v4": {},
                "v3_model_path": "",
                "v3_threshold_json": "",
                "v3_percentile": 99.0,
                "result_v3": {},
                "v4_model_path": "", "v4_threshold_json": "", "v4_percentile": 99.0, "result_v4": {},
                        "last_result_version": "",
                    }
                )

        for role in ROLES:
            state = self.states[role]
            for version in ("v1", "v2", "v3", "v4"):
                result = self._load_result_from_disk(role, version)
                if result:
                    state[self._result_key(version)] = result

            # Restore the latest calculated version from disk.
            candidates = []
            for version in ("v1", "v2", "v3", "v4"):
                path = Path(self._defaults(role, version)["threshold_json"])
                if path.is_file():
                    candidates.append((path.stat().st_mtime, version))
            if candidates and not state.get("last_result_version"):
                state["last_result_version"] = max(candidates)[1]

        self._refresh_role_cards()
        self.set_active_role(self.active_role, save_previous=False)

    def _refresh_role_cards(self):
        for role, card in self.role_cards.items():
            card.set_version(self.threshold_version)
            result = self.states[role].get(self._result_key()) or {}
            card.set_state("done" if result else "waiting")

    def _apply_version_ui(self):
        v2 = self.threshold_version == "v2"
        v4 = self.threshold_version == "v4"
        v3 = self.threshold_version in ("v3", "v4")
        info = VERSION_INFO[self.threshold_version]
        self.version_badge.setText(info["badge"])

        self.page_title.setText(
            "DINOv2 K-Fold Feature Threshold" if v2 else
            "ResNet34 Feature Threshold" if v4 else "SubPatch Feature Threshold" if v3 else "PatchCore Feature Threshold"
        )
        self.patch_label.setText("GOOD 1 Patch Folder" if v2 else "Good Patch Folder")
        self.v2_good2_label.setVisible(v2)
        self.v2_good2_edit.setVisible(v2)
        self.v2_good2_browse_button.setVisible(v2)
        self.model_label.setText("DINOv2 Model" if v2 else "ResNet34 Model" if v4 else "SubPatch Model" if v3 else "PatchCore Model")
        self.threshold_label.setText(
            "Output Folder" if v2 else "Threshold JSON Output"
        )

        self.scores_label.setVisible(not v2 and not v3)
        self.scores_edit.setVisible(not v2 and not v3)
        self.scores_browse_button.setVisible(not v2 and not v3)
        self.v1_settings_widget.setVisible(not v2 and not v3)
        self.v2_settings_widget.setVisible(v2)
        self.v3_settings_widget.setVisible(v3)

        self._refresh_role_cards()

    def _on_version_changed(self):
        new_version = str(
            self.version_combo.currentData() or "v1"
        ).lower()
        if new_version == self.threshold_version:
            return
        self._save_active_state()
        self.threshold_version = new_version
        self._apply_version_ui()
        self.set_active_role(
            self.active_role,
            save_previous=False,
        )

    def set_active_role(self, role: str, save_previous: bool = True):
        if role not in ROLES:
            return
        if save_previous:
            self._save_active_state()

        self.active_role = role
        for key, card in self.role_cards.items():
            card.set_active(key == role)

        state = self.states[role]
        defaults = self._defaults(role)

        self.active_title.setText(f"{ROLE_LABELS[role]} Threshold")
        self.run_btn.setText(
            f"Calculate {ROLE_LABELS[role]} Threshold"
        )

        patch_value = str(
            state.get("patch_input")
            or defaults["patch_input"]
        )

        if self.threshold_version == "v4":
            self.patch_edit.setText(patch_value)
            self.model_edit.setText(str(state.get("v4_model_path") or defaults["model_path"]))
            self.threshold_edit.setText(str(state.get("v4_threshold_json") or defaults["threshold_json"]))
            self.scores_edit.setText(defaults["scores_csv"])
            self.v3_percentile_spin.setValue(float(state.get("v4_percentile", 99.0)))
        elif self.threshold_version == "v3":
            self.patch_edit.setText(patch_value)
            self.model_edit.setText(str(state.get("v3_model_path") or defaults["model_path"]))
            self.threshold_edit.setText(str(state.get("v3_threshold_json") or defaults["threshold_json"]))
            self.scores_edit.setText(defaults["scores_csv"])
            self.v3_percentile_spin.setValue(float(state.get("v3_percentile", 99.0)))
        elif self.threshold_version == "v2":
            model_value = str(
                state.get("v2_model_path")
                or defaults["model_path"]
            )
            output_value = str(
                state.get("v2_output_folder")
                or defaults["output_folder"]
            )
            self.patch_edit.setText(str(state.get("v2_good1_folder") or patch_value))
            self.v2_good2_edit.setText(str(state.get("v2_good2_folder") or ""))
            self.model_edit.setText(model_value)
            self.threshold_edit.setText(output_value)
            self.scores_edit.clear()
            self.tile_size_spin.setValue(
                int(state.get("v2_tile_size", 672))
            )
            self.folds_spin.setValue(
                int(state.get("v2_folds", 5))
            )
            self.v2_percentile_spin.setValue(
                float(state.get("v2_percentile", 99.9))
            )
        else:
            model_value = str(
                state.get("v1_model_path")
                or defaults["model_path"]
            )
            threshold_value = str(
                state.get("v1_threshold_json")
                or defaults["threshold_json"]
            )
            scores_value = str(
                state.get("v1_scores_csv")
                or defaults["scores_csv"]
            )
            self.patch_edit.setText(patch_value)
            self.model_edit.setText(model_value)
            self.threshold_edit.setText(threshold_value)
            self.scores_edit.setText(scores_value)
            self.percentile_spin.setValue(
                float(state.get("v1_percentile", 99.0))
            )

        result = state.get(self._result_key()) or {}
        self.status_label.setText(
            "Threshold calculated"
            if result
            else "Ready"
        )

    def _save_active_state(self):
        if not hasattr(self, "patch_edit"):
            return
        state = self.states[self.active_role]
        state["patch_input"] = self.patch_edit.text().strip()

        if self.threshold_version == "v4":
            state["v4_model_path"] = self.model_edit.text().strip()
            state["v4_threshold_json"] = self.threshold_edit.text().strip()
            state["v4_percentile"] = float(self.v3_percentile_spin.value())
        elif self.threshold_version == "v3":
            state["v3_model_path"] = self.model_edit.text().strip()
            state["v3_threshold_json"] = self.threshold_edit.text().strip()
            state["v3_percentile"] = float(self.v3_percentile_spin.value())
        elif self.threshold_version == "v2":
            state["v2_good1_folder"] = self.patch_edit.text().strip()
            state["v2_good2_folder"] = self.v2_good2_edit.text().strip()
            state["v2_model_path"] = self.model_edit.text().strip()
            state["v2_output_folder"] = (
                self.threshold_edit.text().strip()
            )
            state["v2_tile_size"] = int(
                self.tile_size_spin.value()
            )
            state["v2_folds"] = int(self.folds_spin.value())
            state["v2_percentile"] = float(
                self.v2_percentile_spin.value()
            )
        else:
            state["v1_model_path"] = self.model_edit.text().strip()
            state["v1_threshold_json"] = (
                self.threshold_edit.text().strip()
            )
            state["v1_scores_csv"] = (
                self.scores_edit.text().strip()
            )
            state["v1_percentile"] = float(
                self.percentile_spin.value()
            )

    def _choose_patch_folder(self):
        start = self.patch_edit.text() or str(
            self.media_path
            / "patch_creation"
            / self._sku()
            / self.active_role
        )
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose Good Patch Folder",
            start,
        )
        if selected:
            self.patch_edit.setText(
                str(Path(selected).resolve())
            )

    def _choose_good2_folder(self):
        start = self.v2_good2_edit.text() or self.patch_edit.text() or str(self.media_path)
        selected = QFileDialog.getExistingDirectory(self, "Choose GOOD 2 Patch Folder", start)
        if selected:
            self.v2_good2_edit.setText(str(Path(selected).resolve()))

    def _choose_model(self):
        defaults = self._defaults(self.active_role)
        start_path = Path(
            self.model_edit.text()
            or defaults["model_path"]
        )
        start = (
            start_path.parent
            if start_path.parent.exists()
            else self.media_path / "training" / self._sku()
        )

        if self.threshold_version == "v2":
            caption = (
                f"Choose {ROLE_LABELS[self.active_role]} "
                "DINOv2 Memory Bank"
            )
            file_filter = "DINOv2 Memory Bank (*.pt);;All Files (*)"
        else:
            caption = (
                f"Choose {ROLE_LABELS[self.active_role]} "
                "PatchCore Model"
            )
            file_filter = "PatchCore Model (*.pth);;All Files (*)"

        selected, _ = QFileDialog.getOpenFileName(
            self,
            caption,
            str(start.resolve()),
            file_filter,
        )
        if selected:
            self.model_edit.setText(
                str(Path(selected).resolve())
            )

    def _choose_threshold_output(self):
        if self.threshold_version == "v2":
            start = self.threshold_edit.text() or str(
                Path(self._defaults(self.active_role)["output_folder"])
            )
            selected = QFileDialog.getExistingDirectory(
                self,
                "Choose Version-2 Threshold Output Folder",
                start,
            )
            if selected:
                self.threshold_edit.setText(
                    str(Path(selected).resolve())
                )
            return

        start = self.threshold_edit.text()
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Choose Threshold JSON Output",
            start,
            "JSON (*.json)",
        )
        if selected:
            path = Path(selected)
            if path.suffix.lower() != ".json":
                path = path.with_suffix(".json")
            self.threshold_edit.setText(str(path.resolve()))

    def _choose_scores_output(self):
        if self.threshold_version == "v2":
            return
        start = self.scores_edit.text()
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Choose Scores CSV Output",
            start,
            "CSV (*.csv)",
        )
        if selected:
            path = Path(selected)
            if path.suffix.lower() != ".csv":
                path = path.with_suffix(".csv")
            self.scores_edit.setText(str(path.resolve()))

    def _job(self, role: str) -> Dict[str, Any]:
        if role == self.active_role:
            self._save_active_state()

        state = self.states[role]
        defaults = self._defaults(role)
        patch_input = Path(
            str(
                state.get("patch_input")
                or defaults["patch_input"]
            )
        )

        if not patch_input.is_dir():
            raise FileNotFoundError(
                f"{ROLE_LABELS[role]} patch folder not found:\n"
                f"{patch_input}"
            )

        if self.threshold_version == "v4":
            model = Path(str(state.get("v4_model_path") or defaults["model_path"]))
            threshold_json = Path(str(state.get("v4_threshold_json") or defaults["threshold_json"]))
            if not model.is_file():
                raise FileNotFoundError(f"{ROLE_LABELS[role]} ResNet34 model not found:\n{model}")
            percentile = float(state.get("v4_percentile", 99.0))
            if not (0 < percentile <= 100):
                raise ValueError("ResNet34 percentile must be greater than 0 and at most 100.")
            return {"threshold_version": "v4", "side": role, "sku": self._sku(),
                    "patch_input": patch_input, "model_path": model,
                    "threshold_json_path": threshold_json,
                    "scores_csv_path": threshold_json.parent / "good_scores.csv", "percentile": percentile}

        if self.threshold_version == "v3":
            model = Path(str(state.get("v3_model_path") or defaults["model_path"]))
            threshold_json = Path(str(state.get("v3_threshold_json") or defaults["threshold_json"]))
            if not model.is_file():
                raise FileNotFoundError(f"{ROLE_LABELS[role]} SubPatch model not found:\n{model}")
            percentile = float(state.get("v3_percentile", 99.0))
            if not (0 < percentile <= 100):
                raise ValueError("SubPatch percentile must be greater than 0 and at most 100.")
            return {
                "threshold_version": "v3", "side": role, "sku": self._sku(),
                "patch_input": patch_input, "model_path": model,
                "threshold_json_path": threshold_json,
                "scores_csv_path": threshold_json.parent / "good_scores.csv",
                "percentile": percentile,
            }

        if self.threshold_version == "v2":
            model = Path(
                str(
                    state.get("v2_model_path")
                    or defaults["model_path"]
                )
            )
            output_folder = Path(
                str(
                    state.get("v2_output_folder")
                    or defaults["output_folder"]
                )
            )

            if not model.is_file():
                raise FileNotFoundError(
                    f"{ROLE_LABELS[role]} DINOv2 model not found:\n"
                    f"{model}"
                )

            tile_size = int(state.get("v2_tile_size", 672))
            folds = int(state.get("v2_folds", 5))
            percentile = float(
                state.get("v2_percentile", 99.9)
            )

            if tile_size <= 0 or tile_size % 14 != 0:
                raise ValueError(
                    f"{ROLE_LABELS[role]} Tile Size must be "
                    "positive and divisible by 14."
                )
            if folds < 2:
                raise ValueError("Folds must be at least 2.")
            if not (0.0 < percentile < 100.0):
                raise ValueError(
                    "Percentile must be between 0 and 100."
                )

            good1 = Path(str(state.get("v2_good1_folder") or patch_input)).expanduser()
            good2_text = str(state.get("v2_good2_folder") or "").strip()
            if not good2_text:
                raise ValueError(f"{ROLE_LABELS[role]}: select the GOOD 2 Patch Folder for Version 2.")
            good2 = Path(good2_text).expanduser()
            for label, folder in (("GOOD 1", good1), ("GOOD 2", good2)):
                if not folder.is_dir():
                    raise FileNotFoundError(f"{ROLE_LABELS[role]} {label} patch folder not found:\n{folder}")
            if good1.resolve() == good2.resolve():
                raise ValueError("GOOD 1 and GOOD 2 must be different folders.")
            output_folder.mkdir(parents=True, exist_ok=True)
            return {
                "threshold_version": "v2",
                "good1_folder": good1,
                "good2_folder": good2,
                "side": role,
                "patch_input": patch_input,
                "model_path": model,
                "output_folder": output_folder,
                "tile_size": tile_size,
                "folds": folds,
                "percentile": percentile,
                "extra_metadata": {
                    "sku_name": self._sku(),
                    "role": role,
                    "display_name": ROLE_LABELS[role],
                    "patch_folder": str(
                        patch_input.resolve()
                    ),
                    "model_path": str(model.resolve()),
                    "output_folder": str(
                        output_folder.resolve()
                    ),
                    "calculation_mode": (
                        "DINOV2_GROUPED_GOOD_ONLY_KFOLD"
                    ),
                },
            }

        model = Path(
            str(
                state.get("v1_model_path")
                or defaults["model_path"]
            )
        )
        threshold = Path(
            str(
                state.get("v1_threshold_json")
                or defaults["threshold_json"]
            )
        )
        scores = Path(
            str(
                state.get("v1_scores_csv")
                or defaults["scores_csv"]
            )
        )

        if not model.is_file():
            raise FileNotFoundError(
                f"{ROLE_LABELS[role]} PatchCore model not found:\n"
                f"{model}"
            )

        threshold.parent.mkdir(parents=True, exist_ok=True)
        scores.parent.mkdir(parents=True, exist_ok=True)

        return {
            "threshold_version": "v1",
            "side": role,
            "patch_input": patch_input,
            "model_path": model,
            "threshold_json_path": threshold,
            "scores_csv_path": scores,
            "percentile": float(
                state.get("v1_percentile", 99.0)
            ),
            "recursive": bool(
                self.recursive_check.isChecked()
            ),
            "image_batch_size": int(
                self.batch_spin.value()
            ),
            "extra_metadata": {
                "sku_name": self._sku(),
                "role": role,
                "display_name": ROLE_LABELS[role],
                "patch_folder": str(
                    patch_input.resolve()
                ),
                "model_path": str(model.resolve()),
                "threshold_json_path": str(
                    threshold.resolve()
                ),
                "scores_csv_path": str(scores.resolve()),
                "calculation_mode": "PATCH_FOLDER_ONLY",
                "threshold_version": "v1",
            },
        }

    def _start(self, roles: list[str]):
        if self.is_running:
            return

        try:
            jobs = [self._job(role) for role in roles]
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Feature Threshold",
                str(exc),
            )
            return

        version_name = VERSION_INFO[
            self.threshold_version
        ]["display"]

        self.log.clear()
        self.log.appendPlainText(
            f"Starting {version_name} threshold calibration..."
        )
        self.progress.setRange(0, 0)
        self.status_label.setText(
            "Calculating threshold..."
        )
        self._set_controls(False)
        self.running_roles = list(roles)

        for role in roles:
            self.role_cards[role].set_state("running")

        self.worker = ThresholdWorker(jobs, self)
        self.worker.statusSignal.connect(
            self._append_status
        )
        self.worker.finishedSignal.connect(self._finished)
        self.worker.errorSignal.connect(self._error)
        self.worker.start()

    def run_selected(self):
        self._start([self.active_role])

    def run_all(self):
        self._save_active_state()

        if self.threshold_version == "v4":
            pct = float(self.v3_percentile_spin.value())
            for state in self.states.values():
                state["v4_percentile"] = pct
        elif self.threshold_version == "v3":
            pct = float(self.v3_percentile_spin.value())
            for state in self.states.values():
                state["v3_percentile"] = pct
        elif self.threshold_version == "v2":
            tile_size = int(self.tile_size_spin.value())
            folds = int(self.folds_spin.value())
            percentile = float(
                self.v2_percentile_spin.value()
            )
            for state in self.states.values():
                state["v2_tile_size"] = tile_size
                state["v2_folds"] = folds
                state["v2_percentile"] = percentile
        else:
            percentile = float(
                self.percentile_spin.value()
            )
            for state in self.states.values():
                state["v1_percentile"] = percentile

        self._start(list(ROLES))

    def _set_controls(self, enabled: bool):
        for widget in (
            self.patch_edit,
            self.model_edit,
            self.threshold_edit,
            self.scores_edit,
            self.version_combo,
            self.percentile_spin,
            self.recursive_check,
            self.batch_spin,
            self.tile_size_spin,
            self.folds_spin,
            self.v2_percentile_spin,
            self.v3_percentile_spin,
            self.patch_browse_button,
            self.model_browse_button,
            self.threshold_browse_button,
            self.scores_browse_button,
            self.run_btn,
            self.run_all_btn,
            self.next_btn,
            self.open_btn,
        ):
            widget.setEnabled(enabled)

    def _append_status(self, message: str):
        text = str(message or "").strip()
        if not text:
            return
        self.log.appendPlainText(text)
        scroll = self.log.verticalScrollBar()
        scroll.setValue(scroll.maximum())
        self.status_label.setText(text[:110])

    def _finished(self, results: Dict[str, Dict[str, Any]]):
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.status_label.setText(
            "Threshold calculation completed"
        )

        for role, raw_result in results.items():
            result = dict(raw_result or {})
            version = str(
                result.get("threshold_version")
                or self.threshold_version
            ).lower()
            defaults = self._defaults(role, version)

            result.setdefault("sku_name", self._sku())
            result.setdefault("role", role)
            result.setdefault(
                "display_name",
                ROLE_LABELS[role],
            )
            result["threshold_version"] = version
            result.setdefault("training_version", version)
            result.setdefault(
                "patch_input",
                defaults["patch_input"],
            )
            result.setdefault(
                "model_path",
                defaults["model_path"],
            )

            if version == "v4":
                result.setdefault("pipeline", "resnet34_v4_threshold")
            if version == "v3":
                result.setdefault("pipeline", "subpatch_v3_threshold")
                result.setdefault("output_folder", defaults["output_folder"])
                result.setdefault("threshold_json_path", defaults["threshold_json"])
                result.setdefault("scores_csv_path", defaults["scores_csv"])
            elif version == "v2":
                result.setdefault(
                    "pipeline",
                    "dinov2_kfold",
                )
                result.setdefault(
                    "output_folder",
                    defaults["output_folder"],
                )
                result.setdefault(
                    "threshold_json_path",
                    defaults["threshold_json"],
                )
                result.setdefault("scores_csv_path", "")
            else:
                result.setdefault(
                    "pipeline",
                    "patchcore_v1_threshold",
                )
                result.setdefault(
                    "threshold_json_path",
                    defaults["threshold_json"],
                )
                result.setdefault(
                    "scores_csv_path",
                    defaults["scores_csv"],
                )

            if (
                "threshold" not in result
                and "threshold_value" in result
            ):
                result["threshold"] = result[
                    "threshold_value"
                ]
            if (
                "threshold" not in result
                and "score_threshold" in result
            ):
                result["threshold"] = result[
                    "score_threshold"
                ]

            state = self.states[role]
            state[self._result_key(version)] = dict(result)
            state["last_result_version"] = version

            if version == self.threshold_version:
                self.role_cards[role].set_state("done")

            self.thresholdSaved.emit(
                role,
                dict(result),
            )

            self.log.appendPlainText(
                f"\n{ROLE_LABELS[role]}:\n"
                f"Version: {VERSION_INFO.get(version, {}).get('display', version)}\n"
                f"Threshold: {result.get('threshold', '-')}\n"
                f"Patch count: {result.get('patch_count', result.get('good_patch_count', '-'))}\n"
                f"Model: {result.get('model_path', '')}\n"
                f"Threshold JSON: {result.get('threshold_json_path', '')}"
            )
            if version == "v2":
                self.log.appendPlainText(
                    f"Output folder: {result.get('output_folder', '')}\n"
                    f"Components CSV: {result.get('good_components_csv_path', '')}"
                )
            else:
                self.log.appendPlainText(
                    f"Scores CSV: {result.get('scores_csv_path', '')}"
                )

        self._set_controls(True)
        self.running_roles = []

        if self.worker:
            self.worker.deleteLater()
            self.worker = None

        self.set_active_role(
            self.active_role,
            save_previous=False,
        )
        QMessageBox.information(
            self,
            "Feature Threshold",
            (
                f"{VERSION_INFO[self.threshold_version]['display']} "
                "threshold calculation completed."
            ),
        )

    def _error(self, message: str):
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText(
            "Threshold calculation failed"
        )
        self.log.appendPlainText(str(message))

        for role in self.running_roles or [self.active_role]:
            self.role_cards[role].set_state("failed")

        self._set_controls(True)
        self.running_roles = []

        if self.worker:
            self.worker.deleteLater()
            self.worker = None

        QMessageBox.critical(
            self,
            "Feature Threshold Error",
            str(message),
        )

    def _request_continue(self):
        if self.is_running:
            QMessageBox.warning(
                self,
                "Feature Threshold",
                "Wait for the current threshold calculation to finish.",
            )
            return
        self.continueRequested.emit()

    def get_threshold_assets(self) -> Dict[str, Dict[str, Any]]:
        """Return the most recently calculated threshold artifact per role."""
        self._save_active_state()
        assets: Dict[str, Dict[str, Any]] = {}

        for role in ROLES:
            state = self.states[role]

            # Refresh both versions from disk so reopening Apollo restores state.
            disk_results = {}
            for version in ("v1", "v2", "v3", "v4"):
                result = self._load_result_from_disk(
                    role,
                    version,
                )
                if result:
                    state[self._result_key(version)] = result
                    disk_results[version] = result

            version = str(
                state.get("last_result_version")
                or ""
            )
            if version not in ("v1", "v2"):
                candidates = []
                for candidate_version in ("v1", "v2"):
                    path = Path(
                        self._defaults(
                            role,
                            candidate_version,
                        )["threshold_json"]
                    )
                    if path.is_file():
                        candidates.append(
                            (
                                path.stat().st_mtime,
                                candidate_version,
                            )
                        )
                if candidates:
                    version = max(candidates)[1]

            if version not in ("v1", "v2"):
                continue

            result = dict(
                state.get(self._result_key(version))
                or disk_results.get(version)
                or {}
            )
            if not result:
                continue

            result["sku_name"] = self._sku()
            result["role"] = role
            result["threshold_version"] = version
            result.setdefault(
                "training_version",
                version,
            )
            assets[role] = result
            state["last_result_version"] = version

        return assets

    def open_output(self):
        self._save_active_state()
        if self.threshold_version in ("v3", "v4"):
            folder = Path(self._defaults(self.active_role, self.threshold_version)["output_folder"])
        elif self.threshold_version == "v2":
            folder = Path(
                self.states[self.active_role].get(
                    "v2_output_folder"
                )
                or self._defaults(
                    self.active_role,
                    "v2",
                )["output_folder"]
            )
        else:
            threshold_path = Path(
                self.states[self.active_role].get(
                    "v1_threshold_json"
                )
                or self._defaults(
                    self.active_role,
                    "v1",
                )["threshold_json"]
            )
            folder = threshold_path.parent

        folder.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Open Threshold Folder",
                str(exc),
            )
