"""Version-aware New SKU model-training page.

Version 1 keeps the existing PatchCore patch-only training unchanged.
Version 2 uses the supplied DINOv2 full-memory-bank builder and exposes only
``tile_size`` in the Training Settings row.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import Qt, QThread, pyqtSignal  # type: ignore
from PyQt5.QtGui import QFont, QPainter, QPen, QColor  # type: ignore
from PyQt5.QtWidgets import (  # type: ignore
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
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .training_service import FiveSideTrainingWorker, LocalTrainingWorker


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _safe_name(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return "unknown_sku"
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text).strip("._")
    return text or "unknown_sku"




class ApolloVersionCombo(QComboBox):
    """Version selector with a visible, consistently rendered dropdown chevron."""

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor("#6D2FA0"), 2.1)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        x = self.width() - 17
        y = self.height() // 2
        painter.drawLine(x - 5, y - 2, x, y + 3)
        painter.drawLine(x, y + 3, x + 5, y - 2)
        painter.end()

class RoleTrainingRow(QFrame):
    """Compact clickable inspection-side selector."""

    selected = pyqtSignal(str)

    def __init__(self, role: str, display_name: str, pipeline_name: str, parent=None):
        super().__init__(parent)
        self.role = role
        self.display_name = display_name
        self._active = False
        self._state = "waiting"

        self.setObjectName("TrainingRoleRow")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(64)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 10, 8)
        layout.setSpacing(10)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        self.title_label = QLabel(display_name)
        self.pipeline_label = QLabel(pipeline_name)
        self.pipeline_label.setToolTip(pipeline_name)
        text_layout.addWidget(self.title_label)
        text_layout.addWidget(self.pipeline_label)
        layout.addLayout(text_layout, 1)

        self.status_label = QLabel("Not trained")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFixedSize(82, 24)
        layout.addWidget(self.status_label, 0, Qt.AlignVCenter)
        self.refresh_style()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.selected.emit(self.role)
        super().mousePressEvent(event)

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self.refresh_style()

    def set_state(self, state: str, text: str) -> None:
        self._state = str(state or "waiting")
        self.status_label.setText(text)
        self.refresh_style()

    def set_pipeline_text(self, text: str) -> None:
        self.pipeline_label.setText(text)
        self.pipeline_label.setToolTip(text)

    def set_training_enabled(self, enabled: bool) -> None:
        self.setEnabled(enabled)

    def refresh_style(self) -> None:
        if self._active:
            bg, border = "#f3eafa", "#6b2aa3"
        elif self._state == "done":
            bg, border = "#eff9f2", "#b8dec2"
        elif self._state == "failed":
            bg, border = "#fff3f1", "#efc8c2"
        elif self._state == "running":
            bg, border = "#eef5ff", "#bfd4ef"
        else:
            bg, border = "#ffffff", "#e3d9ec"

        self.setStyleSheet(
            f"""
            QFrame#TrainingRoleRow {{
                background:{bg}; border:1px solid {border}; border-radius:10px;
            }}
            QFrame#TrainingRoleRow:hover {{
                border:1px solid #8b53b4; background:#f8f3fc;
            }}
            QFrame#TrainingRoleRow:disabled {{
                background:#f3f0f5; border:1px solid #e5dfea;
            }}
            QLabel {{ background:transparent; border:none; }}
            """
        )
        self.title_label.setStyleSheet(
            "font:700 10pt 'Segoe UI'; color:#571c86; background:transparent; border:none;"
        )
        self.pipeline_label.setStyleSheet(
            "font:500 8.2pt 'Segoe UI'; color:#887d94; background:transparent; border:none;"
        )

        status_styles = {
            "done": ("#e8f6ed", "#26733a"),
            "failed": ("#fff0ed", "#b43b2f"),
            "running": ("#eaf3ff", "#246a9a"),
            "waiting": ("#f4eff8", "#7a6e86"),
        }
        status_bg, status_fg = status_styles.get(self._state, status_styles["waiting"])
        self.status_label.setStyleSheet(
            f"background:{status_bg}; color:{status_fg}; border-radius:12px; "
            "padding:0 6px; font:700 7.7pt 'Segoe UI';"
        )


class NewSKUTrainingPage(QWidget):
    """Per-view local training page with V1/V2 selection."""

    trainingSaved = pyqtSignal(str, dict)
    continueRequested = pyqtSignal()
    retrainRequested = pyqtSignal(str, dict)

    ROLE_INFO = {
        "sidewall1": "Sidewall 1",
        "sidewall2": "Sidewall 2",
        "innerwall": "Inner Side",
        "tread": "Tread",
        "bead": "Bead",
    }
    ROLE_ORDER = ("sidewall1", "sidewall2", "tread", "innerwall", "bead")

    VERSION_INFO = {
        "v1": {
            "display": "Version 1 - PatchCore",
            "sidebar": "PatchCore V1",
            "badge": "VERSION 1 · PATCHCORE",
        },
        "v2": {
            "display": "Version 2 - DINOv2",
            "sidebar": "DINOv2 memory bank",
            "badge": "VERSION 2 · DINOV2",
        },
        "v4": {"display": "Version 4 - ResNet34", "sidebar": "ResNet34 V4", "badge": "VERSION 4 · RESNET34"},
        "v3": {
            "display": "Version 3 - SubPatch",
            "sidebar": "SubPatch V3",
            "badge": "VERSION 3 · SUBPATCH",
        },
    }

    def __init__(
        self,
        media_path: str,
        project_root: str,
        sku_name_provider: Optional[Callable[[], str]] = None,
        camera_serials: Optional[Dict[str, str]] = None,
        template_assets_provider: Optional[Callable[[], Dict[str, Dict[str, Any]]]] = None,
        offset_assets_provider: Optional[Callable[[], Dict[str, Dict[str, Any]]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.media_path = Path(media_path).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.sku_name_provider = sku_name_provider

        # Kept in the constructor for API compatibility with new_sku_page.py.
        self.camera_serials = dict(camera_serials or {})
        self.template_assets_provider = template_assets_provider
        self.offset_assets_provider = offset_assets_provider

        self.active_role = "sidewall1"
        self.training_version = "v1"
        self._context_sku = ""
        self.worker: Optional[QThread] = None
        self.running_role: Optional[str] = None
        self._loading_widgets = False

        self.states: Dict[str, Dict[str, Any]] = {
            role: self._empty_state(role) for role in self.ROLE_INFO
        }
        self.role_rows: Dict[str, RoleTrainingRow] = {}

        self._build_ui()
        self.refresh_context()
        self.set_active_role("sidewall1")

    @property
    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _current_sku_name(self) -> str:
        if callable(self.sku_name_provider):
            try:
                value = self.sku_name_provider()
                if value:
                    return _safe_name(str(value))
            except Exception:
                pass
        return "unknown_sku"

    @staticmethod
    def _v2_side_name(role: str) -> str:
        return "inner" if role == "innerwall" else role

    def _result_key(self, version: Optional[str] = None) -> str:
        return f"result_{version or self.training_version}"

    def _output_key(self, version: Optional[str] = None) -> str:
        return f"out_path_{version or self.training_version}"

    def _result_for(self, role: str, version: Optional[str] = None) -> Dict[str, Any]:
        return dict(self.states[role].get(self._result_key(version)) or {})

    def _set_result_for(self, role: str, version: str, result: Dict[str, Any]) -> None:
        self.states[role][self._result_key(version)] = dict(result or {})
        if result.get("model_path"):
            self.states[role]["last_result_version"] = version

    def _make_button(self, text: str, variant: str = "secondary") -> QPushButton:
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.setFixedHeight(38)
        if variant == "primary":
            bg, hover, fg, border = "#571c86", "#6b2aa3", "#ffffff", "none"
        elif variant == "success":
            bg, hover, fg, border = "#1f9d55", "#18854a", "#ffffff", "none"
        else:
            bg, hover, fg, border = "#ffffff", "#faf7fd", "#571c86", "1px solid #d7cae7"
        button.setStyleSheet(
            f"""
            QPushButton {{
                background:{bg}; color:{fg}; border:{border}; border-radius:19px;
                padding:0 18px; font:700 10pt 'Segoe UI';
            }}
            QPushButton:hover {{ background:{hover}; }}
            QPushButton:disabled {{ background:#d6cce1; color:#f4f0f8; border:none; }}
            """
        )
        return button

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        page_card = QFrame()
        page_card.setObjectName("PageCard")
        layout = QVBoxLayout(page_card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header_left = QVBoxLayout()
        title = QLabel("PatchCore Model Training")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Train one anomaly model for each inspection view. Version 1 keeps the existing "
            "PatchCore pipeline; Version 2 builds the DINOv2 full GOOD-memory bank."
        )
        subtitle.setObjectName("PageSubTitle")
        subtitle.setWordWrap(True)
        header_left.addWidget(title)
        header_left.addWidget(subtitle)
        header.addLayout(header_left, 1)

        self.cloud_button = self._make_button("Cloud Training", "secondary")
        self.cloud_button.clicked.connect(self._show_cloud_placeholder)
        header.addWidget(self.cloud_button, 0, Qt.AlignTop)
        layout.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(14)

        sidebar = QFrame()
        sidebar.setObjectName("InnerCard")
        sidebar.setFixedWidth(285)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 12, 12, 12)
        side_layout.setSpacing(8)

        side_title = QLabel("Inspection Models")
        side_title.setObjectName("SectionTitle")
        side_layout.addWidget(side_title)

        for role, display in self.ROLE_INFO.items():
            row = RoleTrainingRow(role, display, "PatchCore V1", self)
            row.selected.connect(self.set_active_role)
            self.role_rows[role] = row
            side_layout.addWidget(row)
        side_layout.addStretch(1)
        content.addWidget(sidebar)

        main = QFrame()
        main.setObjectName("InnerCard")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(10)

        role_header = QHBoxLayout()
        self.active_title = QLabel("Sidewall 1 Training")
        self.active_title.setObjectName("SectionTitle")
        role_header.addWidget(self.active_title)
        role_header.addStretch(1)

        version_label = QLabel("Training Version")
        version_label.setStyleSheet(
            "font:700 8.5pt 'Segoe UI'; color:#6b5e78; border:none;"
        )
        role_header.addWidget(version_label)

        self.version_combo = ApolloVersionCombo()
        self.version_combo.setObjectName("ApolloTrainingVersionSelector")
        self.version_combo.addItem(self.VERSION_INFO["v1"]["display"], "v1")
        self.version_combo.addItem(self.VERSION_INFO["v2"]["display"], "v2")
        self.version_combo.addItem(self.VERSION_INFO["v3"]["display"], "v3")
        self.version_combo.addItem(self.VERSION_INFO["v4"]["display"], "v4")
        self.version_combo.setFixedHeight(36)
        self.version_combo.setMinimumWidth(210)
        self.version_combo.setCursor(Qt.PointingHandCursor)
        self.version_combo.setToolTip("Choose Version 1 PatchCore, Version 2 DINOv2, or Version 3 SubPatch")
        self.version_combo.setStyleSheet("""
            QComboBox#ApolloTrainingVersionSelector {
                background-color: #FFFFFF;
                color: #3D2452;
                border: 1px solid #BDA1D7;
                border-radius: 9px;
                padding: 0px 39px 0px 12px;
                font: 600 10pt 'Segoe UI';
            }
            QComboBox#ApolloTrainingVersionSelector:hover {
                background-color: #FCF9FF;
                border: 1px solid #853FC3;
            }
            QComboBox#ApolloTrainingVersionSelector:focus {
                border: 2px solid #6D2FA0;
            }
            QComboBox#ApolloTrainingVersionSelector::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 33px;
                border-left: 1px solid #E8DDEE;
                border-top-right-radius: 8px;
                border-bottom-right-radius: 8px;
                background: #F5EEFA;
            }
            QComboBox#ApolloTrainingVersionSelector::down-arrow {
                image: none;
                width: 0px;
                height: 0px;
            }
            QComboBox#ApolloTrainingVersionSelector QAbstractItemView {
                background: #FFFFFF;
                color: #3D2452;
                border: 1px solid #CDB4E1;
                selection-background-color: #F1E6FA;
                selection-color: #52217B;
                outline: 0;
                padding: 5px;
                font: 10pt 'Segoe UI';
            }
        """)
        self.version_combo.currentIndexChanged.connect(self._on_version_changed)
        role_header.addWidget(self.version_combo)

        self.pipeline_badge = QLabel(self.VERSION_INFO["v1"]["badge"])
        self.pipeline_badge.setAlignment(Qt.AlignCenter)
        self.pipeline_badge.setFixedHeight(26)
        self.pipeline_badge.setStyleSheet(
            "background:#f2ebf8; color:#571c86; border:1px solid #dfd2ec; "
            "border-radius:13px; padding:0 12px; font:700 8.5pt 'Segoe UI';"
        )
        role_header.addWidget(self.pipeline_badge)
        main_layout.addLayout(role_header)

        config_card = QFrame()
        config_card.setStyleSheet(
            "QFrame { background:#ffffff; border:1px solid #e7deef; border-radius:12px; }"
        )
        self.config_grid = QGridLayout(config_card)
        self.config_grid.setContentsMargins(12, 10, 12, 10)
        self.config_grid.setHorizontalSpacing(10)
        self.config_grid.setVerticalSpacing(8)

        patch_label = QLabel("Augmented Patch Folder")
        patch_label.setStyleSheet("font:700 9pt 'Segoe UI'; color:#571c86; border:none;")
        self.patch_folder_edit = QLineEdit()
        self.patch_folder_edit.setReadOnly(True)
        self.patch_folder_edit.setMinimumHeight(34)
        self.patch_browse_button = self._make_button("Browse", "secondary")
        self.patch_browse_button.setFixedWidth(94)
        self.patch_browse_button.clicked.connect(self._browse_patch_folder)
        self.config_grid.addWidget(patch_label, 0, 0)
        self.config_grid.addWidget(self.patch_folder_edit, 0, 1)
        self.config_grid.addWidget(self.patch_browse_button, 0, 2)

        output_label = QLabel("Output Model")
        output_label.setStyleSheet("font:700 9pt 'Segoe UI'; color:#571c86; border:none;")
        self.output_edit = QLineEdit()
        self.output_edit.setReadOnly(True)
        self.output_edit.setMinimumHeight(34)
        self.output_browse_button = self._make_button("Browse", "secondary")
        self.output_browse_button.setFixedWidth(94)
        self.output_browse_button.clicked.connect(self._browse_output_model)
        self.config_grid.addWidget(output_label, 1, 0)
        self.config_grid.addWidget(self.output_edit, 1, 1)
        self.config_grid.addWidget(self.output_browse_button, 1, 2)

        settings_label = QLabel("Training Settings")
        settings_label.setStyleSheet("font:700 9pt 'Segoe UI'; color:#571c86; border:none;")
        self.config_grid.addWidget(settings_label, 2, 0)

        self.v1_settings_widget = QWidget()
        v1_row = QHBoxLayout(self.v1_settings_widget)
        v1_row.setContentsMargins(0, 0, 0, 0)
        v1_row.setSpacing(8)

        self.coreset_spin = QDoubleSpinBox()
        self.coreset_spin.setRange(1.0, 100.0)
        self.coreset_spin.setDecimals(1)
        self.coreset_spin.setSuffix(" % coreset")
        self.coreset_spin.setValue(10.0)
        self.coreset_spin.valueChanged.connect(self._store_widget_values)
        v1_row.addWidget(self.coreset_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(32)
        self.batch_spin.setPrefix("Batch ")
        self.batch_spin.valueChanged.connect(self._store_widget_values)
        v1_row.addWidget(self.batch_spin)

        self.worker_spin = QSpinBox()
        self.worker_spin.setRange(0, max(1, os.cpu_count() or 1))
        self.worker_spin.setValue(0)
        self.worker_spin.setPrefix("Workers ")
        self.worker_spin.valueChanged.connect(self._store_widget_values)
        v1_row.addWidget(self.worker_spin)

        self.recursive_check = QCheckBox("Search patch images recursively")
        self.recursive_check.setChecked(True)
        self.recursive_check.stateChanged.connect(self._store_widget_values)
        v1_row.addWidget(self.recursive_check)
        v1_row.addStretch(1)

        self.v2_settings_widget = QWidget()
        v2_row = QHBoxLayout(self.v2_settings_widget)
        v2_row.setContentsMargins(0, 0, 0, 0)
        v2_row.setSpacing(8)

        self.tile_size_spin = QSpinBox()
        self.tile_size_spin.setRange(14, 4096)
        self.tile_size_spin.setSingleStep(14)
        self.tile_size_spin.setValue(672)
        self.tile_size_spin.setPrefix("Tile Size ")
        self.tile_size_spin.valueChanged.connect(self._store_widget_values)
        self.tile_size_spin.setToolTip(
            "Version 2 expects every patch image to be exactly tile_size × tile_size. "
            "The value must be divisible by the DINOv2 patch size 14."
        )
        v2_row.addWidget(self.tile_size_spin)
        v2_row.addStretch(1)

        self.config_grid.addWidget(self.v1_settings_widget, 2, 1, 1, 2)
        self.config_grid.addWidget(self.v2_settings_widget, 2, 1, 1, 2)
        self.config_grid.setColumnStretch(1, 1)
        main_layout.addWidget(config_card)

        status_card = QFrame()
        status_card.setStyleSheet(
            "QFrame { background:#ffffff; border:1px solid #e7deef; border-radius:12px; }"
        )
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(12, 10, 12, 10)
        status_layout.setSpacing(6)

        status_header = QHBoxLayout()
        self.status_title = QLabel("Ready")
        self.status_title.setStyleSheet(
            "font:700 10pt 'Segoe UI'; color:#571c86; border:none;"
        )
        status_header.addWidget(self.status_title)
        status_header.addStretch(1)

        self.result_pill = QLabel("NOT TRAINED")
        self.result_pill.setAlignment(Qt.AlignCenter)
        self.result_pill.setFixedHeight(24)
        status_header.addWidget(self.result_pill)
        status_layout.addLayout(status_header)
        self._set_result_pill("waiting", "NOT TRAINED")

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        self.progress.setStyleSheet(
            "QProgressBar { background:#eee9f5; border:none; border-radius:6px; } "
            "QProgressBar::chunk { background:#571c86; border-radius:6px; }"
        )
        status_layout.addWidget(self.progress)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(500)
        self.log_box.setFixedHeight(150)
        self.log_box.setFont(QFont("Consolas", 9))
        self.log_box.setPlaceholderText("Training output will appear here...")
        self.log_box.setStyleSheet(
            "QPlainTextEdit { background:#fbfafc; color:#4d4656; border:1px solid #eee7f4; "
            "border-radius:9px; padding:8px; }"
        )
        status_layout.addWidget(self.log_box)

        self.result_summary = QLabel("No local model has been trained for this view.")
        self.result_summary.setWordWrap(True)
        self.result_summary.setStyleSheet(
            "background:#fbf9fd; color:#655c70; border:1px solid #ece4f3; "
            "border-radius:9px; padding:9px 12px; font:600 8.8pt 'Segoe UI';"
        )
        status_layout.addWidget(self.result_summary)
        main_layout.addWidget(status_card, 1)

        action_row = QHBoxLayout()
        self.open_output_button = self._make_button("Open Output Folder", "secondary")
        self.open_output_button.clicked.connect(self.open_output_folder)
        action_row.addWidget(self.open_output_button)

        self.retrain_button = self._make_button("Retrain Model", "secondary")
        self.retrain_button.setToolTip(
            "Open the existing false-detection retraining workspace for the selected version and view."
        )
        self.retrain_button.clicked.connect(self._request_retrain)
        action_row.addWidget(self.retrain_button)

        action_row.addStretch(1)

        self.train_all_button = self._make_button("Train All 5 Sides", "success")
        self.train_all_button.clicked.connect(self.start_all_training)
        action_row.addWidget(self.train_all_button)

        self.local_train_button = self._make_button("Start Sidewall 1 Training", "primary")
        self.local_train_button.clicked.connect(self.start_active_training)
        action_row.addWidget(self.local_train_button)

        self.next_button = self._make_button("Next: Feature Threshold", "secondary")
        self.next_button.clicked.connect(self._request_continue)
        action_row.addWidget(self.next_button)
        main_layout.addLayout(action_row)

        content.addWidget(main, 1)
        layout.addLayout(content, 1)
        root.addWidget(page_card, 1)

    def _set_result_pill(self, state: str, text: str) -> None:
        styles = {
            "waiting": ("#f4eff8", "#7a6e86"),
            "running": ("#eaf3ff", "#246a9a"),
            "done": ("#e8f6ed", "#26733a"),
            "failed": ("#fff0ed", "#b43b2f"),
            "partial": ("#fff8e8", "#8a6500"),
        }
        bg, fg = styles.get(state, styles["waiting"])
        self.result_pill.setText(text)
        self.result_pill.setStyleSheet(
            f"background:{bg}; color:{fg}; border-radius:12px; "
            "padding:0 10px; font:700 8pt 'Segoe UI';"
        )

    def _v3_patch_folder(self, role: str) -> Path:
        return (self.media_path / "patch_creation" / self._current_sku_name() / role / "patches_rtor1").resolve()

    def _default_patch_folder(self, role: str) -> Path:
        sku = self._current_sku_name()
        root = self.media_path / "augmentation" / sku / role
        candidates = [root / "04_augmented_patches", root / "augmented_patches", root]
        for candidate in candidates:
            if candidate.is_dir() and self._has_images(candidate, recursive=True):
                return candidate.resolve()
        return candidates[0].resolve()

    @staticmethod
    def _has_images(folder: Path, recursive: bool) -> bool:
        if not folder.is_dir():
            return False
        iterator = folder.rglob("*") if recursive else folder.glob("*")
        return any(path.is_file() and path.suffix.lower() in IMAGE_EXTS for path in iterator)

    def _default_output_model(self, role: str, version: str) -> Path:
        sku = self._current_sku_name()
        base = self.media_path / "training" / sku / role
        if version == "v4":
            return (base / "version_4" / "model_resnet34_384.pth").resolve()
        if version == "v3":
            return (base / "version_3" / "model_finegrained.pth").resolve()
        if version == "v2":
            file_role = self._v2_side_name(role)
            return (
                base
                / "version_2"
                / f"{sku}_{file_role}_dinov2_memory_bank.pt"
            ).resolve()
        return (base / f"{sku}_{role}_patchcore_model.pth").resolve()

    def _empty_state(self, role: str) -> Dict[str, Any]:
        return {
            "raw_train_folder": "",
            "raw_train_folder_manual": False,
            "out_path_v1": "",
            "out_path_v2": "",
            "out_path_v3": "",
            "out_path_v4": "",
            "coreset_percentage": 0.10,
            "batch_size": 32,
            "num_workers": 0,
            "recursive": True,
            "tile_size": 672,
            "result_v1": {},
            "result_v2": {},
            "result_v3": {},
            "result_v4": {},
            "last_result_version": "",
        }

    def _summary_candidates(self, role: str, version: str, model_path: Path) -> list[Path]:
        sku_root = (self.media_path / "training" / self._current_sku_name()).resolve()
        if version == "v4":
            return [model_path.parent / "resnet34_training_summary.json"]
        if version == "v3":
            return [model_path.parent / "subpatch_training_summary.json"]
        if version == "v2":
            return [
                model_path.parent / "dinov2_training_summary.json",
                sku_root / "dinov2_training_summary.json",
            ]
        return [
            model_path.parent / "main_patch_training_summary.json",
            sku_root / "main_patch_training_summary.json",
        ]

    def _restore_existing_result(self, role: str, version: str) -> None:
        state = self.states[role]
        result_key = self._result_key(version)
        if state.get(result_key):
            return

        model_path = Path(str(state.get(self._output_key(version)) or ""))
        if not model_path.is_file():
            return

        side_name = self._v2_side_name(role) if version == "v2" else role
        item: Dict[str, Any] = {}
        summary_path = Path()
        for candidate in self._summary_candidates(role, version, model_path):
            if not candidate.is_file():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                for row in list(payload.get("results") or []):
                    if str(row.get("name") or "") == side_name:
                        item = dict(row)
                        summary_path = candidate
                        break
            except Exception:
                pass
            if item:
                break

        result = {
            "sku_name": self._context_sku,
            "role": role,
            "display_name": self.ROLE_INFO[role],
            "training_version": version,
            "pipeline": "resnet34_v4" if version == "v4" else "subpatch_v3" if version == "v3" else ("dinov2_memory_bank" if version == "v2" else "patchcore_v1"),
            "model_path": str(model_path.resolve()),
            "summary_path": str(summary_path.resolve()) if summary_path.is_file() else "",
            "patch_folder": str(item.get("patch_folder") or state.get("raw_train_folder") or ""),
            "generated_training_patch_count": int(item.get("patch_image_count", 0) or 0),
            "successful_input_count": int(item.get("successful_patch_image_count", 0) or 0),
            "failed_input_count": int(item.get("failed_patch_image_count", 0) or 0),
            "memory_bank_shape": [
                int(item.get("memory_bank_patch_count", 0) or 0),
                int(item.get("memory_bank_feature_dimension", 0) or 0),
            ],
            "total_pipeline_time": float(item.get("elapsed_seconds", 0.0) or 0.0),
        }
        if version == "v2":
            result.update(
                {
                    "tile_size": int(item.get("tile_size", state.get("tile_size", 672)) or 672),
                    "dino_patch_size": int(item.get("dino_patch_size", 14) or 14),
                    "grid_size": int(item.get("grid_size", 0) or 0),
                    "features_per_image": int(item.get("features_per_image", 0) or 0),
                    "model_name": str(item.get("model_name", "facebook/dinov2-small")),
                    "embedding_dim": int(item.get("memory_bank_feature_dimension", 384) or 384),
                }
            )
        self._set_result_for(role, version, result)

    def _apply_context_defaults(self, restore_existing: bool = True) -> None:
        for role, state in self.states.items():
            if self.training_version in ("v3", "v4"):
                if not str(state.get("raw_train_folder", "")).find("patch_creation") >= 0:
                    state["pre_v3_patch_folder"] = state.get("raw_train_folder", "")
                state["raw_train_folder"] = str(state.get("v4_patch_folder" if self.training_version == "v4" else "v3_patch_folder") or self._v3_patch_folder(role))
            elif ("patch_creation" in str(state.get("raw_train_folder", "")) or bool(state.get("v3_patch_folder") and state.get("raw_train_folder") == state.get("v3_patch_folder"))):
                state["raw_train_folder"] = str(state.get("pre_v3_patch_folder") or self._default_patch_folder(role))
            elif not bool(state.get("raw_train_folder_manual")):
                state["raw_train_folder"] = str(self._default_patch_folder(role))

            if not state.get("out_path_v1"):
                state["out_path_v1"] = str(self._default_output_model(role, "v1"))
            if not state.get("out_path_v2"):
                state["out_path_v2"] = str(self._default_output_model(role, "v2"))
            if not state.get("out_path_v4"):
                state["out_path_v4"] = str(self._default_output_model(role, "v4"))
            if not state.get("out_path_v3"):
                state["out_path_v3"] = str(self._default_output_model(role, "v3"))

            if restore_existing:
                self._restore_existing_result(role, "v1")
                self._restore_existing_result(role, "v2")
                self._restore_existing_result(role, "v3")
                self._restore_existing_result(role, "v4")
                if not state.get("last_result_version"):
                    existing = []
                    for version in ("v1", "v2", "v3", "v4"):
                        result = self._result_for(role, version)
                        path = Path(str(result.get("model_path") or ""))
                        if path.is_file():
                            try:
                                existing.append((path.stat().st_mtime, version))
                            except OSError:
                                pass
                    if existing:
                        state["last_result_version"] = max(existing)[1]

    def reset_for_sku(self, sku_name: Optional[str] = None) -> None:
        if self.is_running:
            return
        sku = _safe_name(sku_name or self._current_sku_name())
        self._context_sku = sku
        self.states = {role: self._empty_state(role) for role in self.ROLE_INFO}
        self.active_role = "sidewall1"
        self._apply_context_defaults(restore_existing=True)
        self._refresh_role_states()
        self._load_active_state()
        self.status_title.setText("Ready")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.log_box.clear()

    def refresh_context(self) -> None:
        sku = self._current_sku_name()
        if sku != self._context_sku:
            self.reset_for_sku(sku)
            return
        self._apply_context_defaults(restore_existing=True)
        self._refresh_role_states()
        self._load_active_state()

    def set_active_role(self, role: str) -> None:
        if self.is_running or role not in self.ROLE_INFO:
            return
        self._store_widget_values()
        self.active_role = role
        self._refresh_role_states()
        self._load_active_state()

    def _on_version_changed(self) -> None:
        if self._loading_widgets or self.is_running:
            return
        self._store_widget_values()
        version = str(self.version_combo.currentData() or "v1")
        if version not in self.VERSION_INFO:
            version = "v1"
        self.training_version = version
        self._apply_context_defaults(restore_existing=True)
        self._refresh_role_states()
        self._load_active_state()
        self.log_box.clear()
        self.status_title.setText("Ready")

    def _load_active_state(self) -> None:
        if self.active_role not in self.states:
            return
        state = self.states[self.active_role]
        self._loading_widgets = True
        try:
            self.active_title.setText(f"{self.ROLE_INFO[self.active_role]} Training")
            self.pipeline_badge.setText(self.VERSION_INFO[self.training_version]["badge"])
            self.local_train_button.setText(
                f"Start {self.ROLE_INFO[self.active_role]} Training"
            )
            self.patch_folder_edit.setText(str(state.get("raw_train_folder") or ""))
            self.output_edit.setText(str(state.get(self._output_key()) or ""))

            self.coreset_spin.setValue(float(state.get("coreset_percentage", 0.10)) * 100.0)
            self.batch_spin.setValue(int(state.get("batch_size", 32)))
            self.worker_spin.setValue(int(state.get("num_workers", 0)))
            self.recursive_check.setChecked(bool(state.get("recursive", True)))
            self.tile_size_spin.setValue(int(state.get("tile_size", 672)))

            is_v1 = self.training_version == "v1"
            self.v1_settings_widget.setVisible(is_v1)
            self.v2_settings_widget.setVisible(self.training_version == "v2")
            self.v1_settings_widget.setVisible(is_v1)
            self.patch_browse_button.setVisible(True)
            self.output_browse_button.setVisible(True)
            self.patch_folder_edit.setReadOnly(True)
            self.output_edit.setReadOnly(True)
            self.config_grid.itemAtPosition(0, 0).widget().setText("Patch Creation Folder" if self.training_version in ("v3", "v4") else "Augmented Patch Folder")

            # The button opens the existing false-detection retraining workspace
            # for every version. It must never launch ordinary model training.
            self.retrain_button.setEnabled(not self.is_running)
            self.retrain_button.setToolTip(
                "Open the false-detection retraining workspace for the selected version and view."
            )

            self.train_all_button.setToolTip(
                "Train all five PatchCore Version-1 models."
                if is_v1
                else (("Build all five ResNet34 Version-4 memory banks from Patch Creation." if self.training_version == "v4" else "Build all five SubPatch Version-3 memory banks from Patch Creation.") if self.training_version in ("v3", "v4") else "Build all five DINOv2 Version-2 full memory banks.")
            )
            self._show_result(self._result_for(self.active_role, self.training_version))
        finally:
            self._loading_widgets = False

    def _store_widget_values(self, *_args) -> None:
        if self._loading_widgets or self.active_role not in self.states:
            return
        state = self.states[self.active_role]
        if self.training_version not in ("v3", "v4"):
            state["raw_train_folder"] = self.patch_folder_edit.text().strip()
        state[self._output_key()] = self.output_edit.text().strip()
        state["coreset_percentage"] = float(self.coreset_spin.value()) / 100.0
        state["batch_size"] = int(self.batch_spin.value())
        state["num_workers"] = int(self.worker_spin.value())
        state["recursive"] = bool(self.recursive_check.isChecked())
        state["tile_size"] = int(self.tile_size_spin.value())

    def _refresh_role_states(self) -> None:
        pipeline_text = self.VERSION_INFO[self.training_version]["sidebar"]
        for role, row in self.role_rows.items():
            row.set_pipeline_text(pipeline_text)
            completed = bool(self._result_for(role, self.training_version).get("model_path"))
            row.set_state("done", "Completed") if completed else row.set_state(
                "waiting", "Not trained"
            )
            row.set_active(role == self.active_role)

    def _browse_patch_folder(self) -> None:
        if self.is_running:
            return
        start = self.patch_folder_edit.text().strip() or str(self.media_path)
        selected = QFileDialog.getExistingDirectory(
            self, "Select Patch Creation Folder" if self.training_version in ("v3", "v4") else "Select Augmented Patch Folder", start
        )
        if not selected:
            return
        state = self.states[self.active_role]
        state["raw_train_folder"] = str(Path(selected).expanduser().resolve())
        if self.training_version in ("v3", "v4"):
            state["v4_patch_folder" if self.training_version == "v4" else "v3_patch_folder"] = state["raw_train_folder"]
        else:
            state["raw_train_folder_manual"] = True
        state[self._result_key()] = {}
        self._load_active_state()
        self._refresh_role_states()

    def _browse_output_model(self) -> None:
        if self.is_running:
            return
        state = self.states[self.active_role]
        current = str(state.get(self._output_key()) or self._default_output_model(
            self.active_role, self.training_version
        ))
        if self.training_version in ("v3", "v4"):
            title = "Save Version-4 ResNet34 Model" if self.training_version == "v4" else "Save Version-3 SubPatch Model"
            file_filter = "PyTorch Model (*.pth);;All Files (*)"
            default_suffix = ".pth"
        elif self.training_version == "v2":
            title = "Save Version-2 DINOv2 Memory Bank"
            file_filter = "PyTorch Memory Bank (*.pt);;All Files (*)"
            default_suffix = ".pt"
        else:
            title = "Save Version-1 PatchCore Model"
            file_filter = "PyTorch Model (*.pth);;All Files (*)"
            default_suffix = ".pth"

        selected, _ = QFileDialog.getSaveFileName(self, title, current, file_filter)
        if not selected:
            return
        path = Path(selected).expanduser()
        if not path.suffix:
            path = path.with_suffix(default_suffix)
        state[self._output_key()] = str(path.resolve())
        state[self._result_key()] = {}
        self._load_active_state()
        self._refresh_role_states()

    def _validate_active_config(self) -> Optional[Dict[str, Any]]:
        self._store_widget_values()
        role = self.active_role
        state = self.states[role]
        sku = self._current_sku_name()

        if sku == "unknown_sku":
            QMessageBox.warning(self, "Training", "Complete and save SKU Setup first.")
            return None

        patch_folder = Path(str(state.get("raw_train_folder") or ""))
        output_model = Path(str(state.get(self._output_key()) or ""))
        recursive = True if self.training_version in ("v2", "v3", "v4") else bool(state.get("recursive", True))

        if not patch_folder.is_dir():
            QMessageBox.warning(
                self,
                "Training",
                f"Choose a valid {'Patch Creation' if self.training_version in ('v3', 'v4') else 'augmented'} patch folder for {self.ROLE_INFO[role]}.\n\n"
                f"{patch_folder}",
            )
            return None
        if not self._has_images(patch_folder, recursive=recursive):
            QMessageBox.warning(self, "Training", f"No patch images found in:\n{patch_folder}")
            return None
        if not str(output_model):
            QMessageBox.warning(self, "Training", "Choose the output model path.")
            return None

        config: Dict[str, Any] = {
            "training_version": self.training_version,
            "role": role,
            "display_name": self.ROLE_INFO[role],
            "sku_name": sku,
            "patch_folder": str(patch_folder.resolve()),
            "out_path": str(output_model.resolve()),
        }

        if self.training_version in ("v3", "v4"):
            return config
        if self.training_version == "v2":
            tile_size = int(state.get("tile_size", 672))
            if tile_size <= 0 or tile_size % 14 != 0:
                QMessageBox.warning(
                    self,
                    "Version 2 Training",
                    f"Tile Size must be a positive multiple of 14.\n\nCurrent value: {tile_size}",
                )
                return None
            config["tile_size"] = tile_size
        else:
            config.update(
                {
                    "coreset_percentage": float(state.get("coreset_percentage", 0.10)),
                    "batch_size": int(state.get("batch_size", 32)),
                    "num_workers": int(state.get("num_workers", 0)),
                    "recursive": bool(state.get("recursive", True)),
                }
            )
        return config

    def _build_all_training_config(self) -> Optional[Dict[str, Any]]:
        self._store_widget_values()
        sku = self._current_sku_name()
        if sku == "unknown_sku":
            QMessageBox.warning(self, "Train All 5 Sides", "Complete and save SKU Setup first.")
            return None

        errors: list[str] = []
        jobs: list[Dict[str, Any]] = []
        for role in self.ROLE_ORDER:
            state = self.states[role]
            folder = Path(str(state.get("v4_patch_folder" if self.training_version == "v4" else "v3_patch_folder") or self._v3_patch_folder(role))) if self.training_version in ("v3", "v4") else Path(str(state.get("raw_train_folder") or self._default_patch_folder(role)))
            model = Path(
                str(
                    state.get(self._output_key())
                    or self._default_output_model(role, self.training_version)
                )
            )
            recursive = True if self.training_version in ("v2", "v3", "v4") else bool(state.get("recursive", True))
            if not folder.is_dir():
                errors.append(f"{self.ROLE_INFO[role]}: invalid patch folder: {folder}")
            elif not self._has_images(folder, recursive=recursive):
                errors.append(f"{self.ROLE_INFO[role]}: no patch images found in {folder}")

            if self.training_version in ("v3", "v4"):
                jobs.append({"name": role, "enabled": True, "patch_folder": str(folder.resolve()), "out_model": str(model.resolve())})
            elif self.training_version == "v2":
                tile_size = int(state.get("tile_size", 672))
                if tile_size <= 0 or tile_size % 14 != 0:
                    errors.append(
                        f"{self.ROLE_INFO[role]}: Tile Size {tile_size} must be divisible by 14"
                    )
                jobs.append(
                    {
                        "name": self._v2_side_name(role),
                        "enabled": True,
                        "patch_folder": str(folder.resolve()),
                        "out_model": str(model.resolve()),
                        "tile_size": tile_size,
                    }
                )
            else:
                jobs.append(
                    {
                        "name": role,
                        "enabled": True,
                        "patch_folder": str(folder.resolve()),
                        "out_model": str(model.resolve()),
                        "image_batch_size": int(state.get("batch_size", 32)),
                        "num_workers": int(state.get("num_workers", 0)),
                        "coreset_percentage": float(state.get("coreset_percentage", 0.10)),
                        "recursive": bool(state.get("recursive", True)),
                    }
                )

        if errors:
            QMessageBox.warning(
                self,
                "Train All 5 Sides",
                "Please correct these inputs:\n\n" + "\n".join(errors),
            )
            return None

        root = (self.media_path / "training" / sku).resolve()
        if self.training_version in ("v3", "v4"):
            return {"training_version": self.training_version, "pipeline": "resnet34_v4" if self.training_version == "v4" else "subpatch_v3", "sku_name": sku,
                    "cycle_config_root": str(root), "output_root": str(root), "jobs": jobs}
        if self.training_version == "v2":
            return {
                "training_version": "v2",
                "pipeline": "dinov2_memory_bank",
                "cycle_config_root": str(root),
                "output_root": str(root),
                "model_name": "facebook/dinov2-small",
                "tile_size": 672,
                "dino_patch_size": 14,
                "embedding_dim": 384,
                "device": "auto",
                "save_as_fp16": False,
                "recursive": True,
                "progress_every": 20,
                "overwrite": True,
                "jobs": jobs,
            }

        return {
            "training_version": "v1",
            "pipeline": "patchcore_v1",
            "cycle_name": f"{sku}_patch_only_training_cycle",
            "cycle_config_root": str(root),
            "output_root": str(root),
            "max_parallel_workers": min(2, max(1, os.cpu_count() or 1)),
            "cuda_visible_devices": "0",
            "cpu_threads_per_worker": 1,
            "device": "auto",
            "image_batch_size": 32,
            "num_workers": 0,
            "input_size": 224,
            "feature_patch_size": 3,
            "coreset_percentage": 0.1,
            "seed": 0,
            "recursive": True,
            "jobs": jobs,
        }

    def start_active_training(self) -> None:
        if self.is_running:
            return
        config = self._validate_active_config()
        if config is None:
            return

        role = self.active_role
        display = self.ROLE_INFO[role]
        version_name = self.VERSION_INFO[self.training_version]["display"]
        setting_line = (
            f"Tile Size: {config['tile_size']}\n\n"
            if self.training_version == "v2"
            else ""
        )
        reply = QMessageBox.question(
            self,
            f"Train {display}",
            f"Start {version_name} training for {display}?\n\n"
            f"{setting_line}Output model:\n{config['out_path']}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.running_role = role
        self.log_box.clear()
        self.log_box.appendPlainText(f"Starting {display} - {version_name}...")
        self.status_title.setText(f"Training {display}")
        self._set_result_pill("running", "RUNNING")
        self.progress.setRange(0, 0)
        self.role_rows[role].set_state("running", "Running")
        self._set_controls_enabled(False)

        self.worker = LocalTrainingWorker(config, str(self.project_root), self)
        self.worker.statusSignal.connect(self._on_training_status)
        self.worker.finishedSignal.connect(
            lambda result, r=role: self._on_training_finished(r, result)
        )
        self.worker.errorSignal.connect(
            lambda message, r=role: self._on_training_error(r, message)
        )
        self.worker.start()

    def start_all_training(self) -> None:
        if self.is_running:
            return
        config = self._build_all_training_config()
        if config is None:
            return

        version_name = self.VERSION_INFO[self.training_version]["display"]
        extra = (
            "Each side uses its own Tile Size value and the DINOv2 full-memory-bank builder."
            if self.training_version == "v2"
            else ("Each side uses Patch Creation patches with the AI team's fixed SubPatch settings." if self.training_version in ("v3", "v4") else "Each model uses its augmented patch folder directly.")
        )
        reply = QMessageBox.question(
            self,
            "Train All 5 Sides",
            f"Start {version_name} training for all five inspection views?\n\n{extra}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.running_role = "all"
        self.log_box.clear()
        self.log_box.appendPlainText(f"Starting all five sides - {version_name}...")
        self.status_title.setText("Training all five sides")
        self._set_result_pill("running", "RUNNING ALL")
        self.progress.setRange(0, 0)
        for row in self.role_rows.values():
            row.set_state("running", "Running")
        self._set_controls_enabled(False)

        self.worker = FiveSideTrainingWorker(config, str(self.project_root), self)
        self.worker.statusSignal.connect(self._on_training_status)
        self.worker.finishedSignal.connect(self._on_all_training_finished)
        self.worker.errorSignal.connect(self._on_all_training_error)
        self.worker.start()

    def _on_all_training_finished(self, summary: Dict[str, Any]) -> None:
        version = str(summary.get("training_version") or self.training_version)
        role_map = {
            "sidewall1": "sidewall1",
            "sidewall2": "sidewall2",
            "tread": "tread",
            "inner": "innerwall",
            "innerwall": "innerwall",
            "bead": "bead",
        }
        failed: list[str] = []

        for item in list(summary.get("results") or []):
            role = role_map.get(str(item.get("name", "")))
            if not role:
                continue
            if str(item.get("status", "")) == "success" and item.get("out_model_path"):
                result = {
                    "sku_name": self._current_sku_name(),
                    "role": role,
                    "display_name": self.ROLE_INFO[role],
                    "training_version": version,
                    "pipeline": "resnet34_v4" if version == "v4" else "subpatch_v3" if version == "v3" else ("dinov2_memory_bank" if version == "v2" else "patchcore_v1"),
                    "model_path": str(item.get("out_model_path", "")),
                    "summary_path": str(summary.get("summary_path", "")),
                    "patch_folder": str(item.get("patch_folder", "")),
                    "worker_log": str(item.get("worker_log", "")),
                    "total_pipeline_time": float(item.get("elapsed_seconds", 0.0) or 0.0),
                    "generated_training_patch_count": int(item.get("patch_image_count", 0) or 0),
                    "successful_input_count": int(
                        item.get("successful_patch_image_count", 0) or 0
                    ),
                    "failed_input_count": int(item.get("failed_patch_image_count", 0) or 0),
                    "memory_bank_shape": [
                        int(item.get("memory_bank_patch_count", 0) or 0),
                        int(item.get("memory_bank_feature_dimension", 0) or 0),
                    ],
                    "cycle_output_root": str(summary.get("cycle_output_root", "")),
                }
                if version == "v2":
                    result.update(
                        {
                            "tile_size": int(item.get("tile_size", 672) or 672),
                            "dino_patch_size": int(item.get("dino_patch_size", 14) or 14),
                            "grid_size": int(item.get("grid_size", 0) or 0),
                            "features_per_image": int(item.get("features_per_image", 0) or 0),
                            "model_name": str(
                                item.get("model_name", "facebook/dinov2-small")
                            ),
                            "embedding_dim": int(
                                item.get("memory_bank_feature_dimension", 384) or 384
                            ),
                        }
                    )
                self._set_result_for(role, version, result)
                self.role_rows[role].set_state("done", "Completed")
                self.trainingSaved.emit(role, dict(result))
            else:
                self.role_rows[role].set_state("failed", "Failed")
                failed.append(self.ROLE_INFO[role])

        self.progress.setRange(0, 100)
        self.progress.setValue(100 if not failed else 0)
        self._set_result_pill("done" if not failed else "partial", "COMPLETED" if not failed else "PARTIAL")
        self.status_title.setText(
            "Five-side training completed"
            if not failed
            else "Five-side training completed with failures"
        )
        self._set_controls_enabled(True)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.running_role = None
        self._show_result(self._result_for(self.active_role, self.training_version))

        message = (
            "All completed artifacts were saved in their version-specific training folders.\n\n"
            f"SKU training root:\n{summary.get('cycle_output_root', '')}"
        )
        if failed:
            message += "\n\nFailed or skipped: " + ", ".join(failed)
        QMessageBox.information(self, "Five-Side Training", message)

    def _on_all_training_error(self, message: str) -> None:
        for role, row in self.role_rows.items():
            if not self._result_for(role, self.training_version).get("model_path"):
                row.set_state("failed", "Failed")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_result_pill("failed", "FAILED")
        self.status_title.setText("Five-side training failed")
        self.log_box.appendPlainText(str(message))
        self._set_controls_enabled(True)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.running_role = None
        QMessageBox.critical(self, "Five-Side Training Error", str(message))

    def _set_controls_enabled(self, enabled: bool) -> None:
        for row in self.role_rows.values():
            row.set_training_enabled(enabled)
        self.version_combo.setEnabled(enabled)
        self.patch_browse_button.setEnabled(enabled)
        self.output_browse_button.setEnabled(enabled)
        self.coreset_spin.setEnabled(enabled)
        self.batch_spin.setEnabled(enabled)
        self.worker_spin.setEnabled(enabled)
        self.recursive_check.setEnabled(enabled)
        self.tile_size_spin.setEnabled(enabled)
        self.train_all_button.setEnabled(enabled)
        self.local_train_button.setEnabled(enabled)
        self.next_button.setEnabled(enabled)
        self.cloud_button.setEnabled(enabled)
        self.open_output_button.setEnabled(enabled)
        self.retrain_button.setEnabled(enabled)

    def _on_training_status(self, message: str) -> None:
        text = str(message).strip()
        if not text:
            return
        self.log_box.appendPlainText(text)
        scroll = self.log_box.verticalScrollBar()
        scroll.setValue(scroll.maximum())
        self.status_title.setText(text[:110])

    def _on_training_finished(self, role: str, result: Dict[str, Any]) -> None:
        result = dict(result or {})
        version = str(result.get("training_version") or self.training_version)
        result.setdefault("sku_name", self._current_sku_name())
        result.setdefault("role", role)
        result.setdefault("display_name", self.ROLE_INFO[role])
        self._set_result_for(role, version, result)

        self.role_rows[role].set_state("done", "Completed")
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self._set_result_pill("done", "COMPLETED")
        self.status_title.setText(f"{self.ROLE_INFO[role]} training completed")
        self._show_result(result)
        self._set_controls_enabled(True)
        self.trainingSaved.emit(role, dict(result))

        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.running_role = None

        version_name = self.VERSION_INFO.get(version, {}).get("display", version)
        QMessageBox.information(
            self,
            "Training Completed",
            f"{self.ROLE_INFO[role]} {version_name} completed successfully.\n\n"
            f"Model / memory bank:\n{result.get('model_path', '')}",
        )

    def _on_training_error(self, role: str, message: str) -> None:
        self.role_rows[role].set_state("failed", "Failed")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_result_pill("failed", "FAILED")
        self.status_title.setText("Training failed")
        self.log_box.appendPlainText(str(message))
        self._set_controls_enabled(True)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.running_role = None
        QMessageBox.critical(self, "Local Training Error", str(message))

    def _show_result(self, result: Dict[str, Any]) -> None:
        if not result:
            self.result_summary.setText("No local model has been trained for this view and version.")
            self._set_result_pill("waiting", "NOT TRAINED")
            return

        version = str(result.get("training_version") or "v1")
        version_name = self.VERSION_INFO.get(version, {}).get("display", version)
        memory_shape = result.get("memory_bank_shape") or []
        extra = ""
        if version == "v2":
            extra = (
                f"\nTile Size: {result.get('tile_size', 672)}    |    "
                f"DINO Grid: {result.get('grid_size', '')} × {result.get('grid_size', '')}    |    "
                f"Model: {result.get('model_name', 'facebook/dinov2-small')}"
            )

        self.result_summary.setText(
            f"Version: {version_name}\n"
            f"Artifact: {result.get('model_path', '')}\n"
            f"Patch folder: {result.get('patch_folder', '')}\n"
            f"Patch images: {result.get('generated_training_patch_count', 0)}    |    "
            f"Successful: {result.get('successful_input_count', 0)}    |    "
            f"Failed: {result.get('failed_input_count', 0)}    |    "
            f"Memory bank: {memory_shape}    |    "
            f"Total time: {float(result.get('total_pipeline_time', 0.0) or 0.0):.2f}s"
            f"{extra}"
        )
        self._set_result_pill("done", "COMPLETED")

    def _show_cloud_placeholder(self) -> None:
        QMessageBox.information(
            self,
            "Cloud Training",
            "Cloud Training is reserved in the UI. The cloud upload, remote job, "
            "status polling and model-download logic will be connected later.",
        )

    def open_output_folder(self) -> None:
        self._store_widget_values()
        path_text = str(self.states[self.active_role].get(self._output_key()) or "")
        folder = Path(path_text).expanduser().resolve().parent if path_text else self.media_path
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            QMessageBox.warning(self, "Open Output Folder", str(exc))

    def _request_retrain(self) -> None:
        """Open the retraining workspace without validating model files here.

        Input validation belongs to the Retraining page when the user starts
        Inference (Before). This lets the user open the page, inspect/edit the
        expected paths, and then run the workflow.
        """
        if self.is_running:
            QMessageBox.warning(
                self,
                "Retraining",
                "Wait for the current training operation to finish.",
            )
            return

        # All versions use the same existing retraining page. The destination
        # page is responsible for validating architecture-specific operations.
        self._store_widget_values()
        role = self.active_role
        version = self.training_version
        state = self.states[role]

        result = self._result_for(role, version)
        model_path = Path(
            str(
                result.get("model_path")
                or state.get(self._output_key(version))
                or self._default_output_model(role, version)
            )
        ).expanduser().resolve()

        pipeline_names = {
            "v1": "patchcore_v1",
            "v2": "dinov2_memory_bank",
            "v3": "subpatch_v3",
            "v4": "resnet34_v4",
        }
        payload = {
            "sku_name": self._current_sku_name(),
            "role": role,
            "display_name": self.ROLE_INFO[role],
            "training_version": version,
            "pipeline": pipeline_names.get(version, version),
            "model_path": str(model_path),
            "model_exists": bool(model_path.is_file()),
            "training_patch_folder": str(
                result.get("patch_folder")
                or state.get("raw_train_folder")
                or ""
            ),
        }
        self.retrainRequested.emit(role, payload)

    def _request_continue(self) -> None:
        if self.is_running:
            QMessageBox.warning(
                self,
                "Training",
                "Wait for the current training to finish.",
            )
            return
        # Both PatchCore V1 and DINOv2 V2 threshold pipelines are integrated.
        self.continueRequested.emit()

    def get_training_assets(self) -> Dict[str, Dict[str, Any]]:
        """Return the latest trained version for each role for recipe persistence."""
        assets: Dict[str, Dict[str, Any]] = {}
        for role, state in self.states.items():
            version = str(state.get("last_result_version") or "")
            if version not in self.VERSION_INFO:
                version = self.training_version
            result = self._result_for(role, version)
            if result.get("model_path"):
                assets[role] = result
        return assets
