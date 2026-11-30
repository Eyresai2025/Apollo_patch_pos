"""Apollo-themed PyQt5 page for the PatchCore V1 retraining loop.

This page intentionally keeps UI concerns separate from the backend:
- retrain_backend.py : AI / inference / augmentation / memory-bank logic
- retrain_workers.py : QThread wrappers
- retrain_page.py    : Apollo UI and workflow state

The approved workflow is:
1. Inference (Before)
2. Review Patches
3. Save False & Augment
4. Retrain Model
5. Inference (After)
6. Compare Results
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .retrain_backend import (
    AUG_TAGS,
    BRIGHTNESS_DOWN_FACTOR,
    BRIGHTNESS_UP_FACTOR,
    GAMMA_DOWN,
    GAMMA_UP,
    PatchCoreRetrainSession,
    scipy_available,
)
from .retrain_workers import (
    InferenceWorker,
    RetrainWorker,
    SaveFalseWorker,
)


ROLES = ("sidewall1", "sidewall2", "innerwall", "tread", "bead")
ROLE_LABELS = {
    "sidewall1": "Sidewall 1",
    "sidewall2": "Sidewall 2",
    "innerwall": "Inner Side",
    "tread": "Tread",
    "bead": "Bead",
}


def _safe_name(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return "unknown_sku"
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text).strip("._")
    return text or "unknown_sku"


class ClickableImageLabel(QLabel):
    clicked = pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.clicked.emit()
        super().mousePressEvent(event)


class ImagePreviewDialog(QDialog):
    def __init__(self, image_path: str | Path, title: str = "Image Preview", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1180, 820)
        self._pixmap = QPixmap(str(image_path))
        self._scale_factor = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.path_label = QLabel(str(image_path))
        self.path_label.setStyleSheet(
            "font:600 8.6pt 'Segoe UI'; color:#6a5e74; border:none;"
        )
        self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.path_label, 1)

        self.zoom_out_btn = QPushButton("−")
        self.zoom_in_btn = QPushButton("+")
        self.reset_btn = QPushButton("100%")
        self.fit_btn = QPushButton("Fit")
        for button in (
            self.zoom_out_btn,
            self.zoom_in_btn,
            self.reset_btn,
            self.fit_btn,
        ):
            button.setMinimumHeight(34)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton{background:#fff;color:#571c86;"
                "border:1px solid #d7cae7;border-radius:16px;"
                "padding:0 14px;font:700 9pt 'Segoe UI';}"
                "QPushButton:hover{background:#faf7fd;}"
            )
            top.addWidget(button)

        layout.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setStyleSheet(
            "QScrollArea{background:#ffffff;border:1px solid #e2d8ea;border-radius:10px;}"
        )
        self.image_label = ClickableImageLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setCursor(Qt.PointingHandCursor)
        self.image_label.setToolTip("Click to open larger preview")
        self.image_label.setStyleSheet("background:#ffffff; border:none;")
        self.scroll.setWidget(self.image_label)
        layout.addWidget(self.scroll, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setMinimumHeight(36)
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.setStyleSheet(
            "QPushButton{background:#571c86;color:#fff;border:none;border-radius:18px;padding:0 18px;font:700 9pt 'Segoe UI';}"
            "QPushButton:hover{background:#6b2aa3;}"
        )
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

        self.zoom_out_btn.clicked.connect(lambda: self._zoom(0.85))
        self.zoom_in_btn.clicked.connect(lambda: self._zoom(1.15))
        self.reset_btn.clicked.connect(self._reset_zoom)
        self.fit_btn.clicked.connect(self._fit_to_window)

        self._update_view()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_to_window()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            self._zoom(1.1 if delta > 0 else 0.9)
            event.accept()
            return
        super().wheelEvent(event)

    def _reset_zoom(self):
        self._scale_factor = 1.0
        self._update_view()

    def _fit_to_window(self):
        if self._pixmap.isNull():
            return
        viewport = self.scroll.viewport().size()
        pw = max(1, self._pixmap.width())
        ph = max(1, self._pixmap.height())
        scale = min(max(1, viewport.width() - 20) / pw, max(1, viewport.height() - 20) / ph)
        self._scale_factor = max(0.05, scale)
        self._update_view()

    def _zoom(self, factor: float):
        if self._pixmap.isNull():
            return
        self._scale_factor = max(0.05, min(12.0, self._scale_factor * factor))
        self._update_view()

    def _update_view(self):
        if self._pixmap.isNull():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Preview unavailable")
            self.image_label.adjustSize()
            return

        self.image_label.setText("")
        scaled = self._pixmap.scaled(max(1, int(self._pixmap.width() * self._scale_factor)), max(1, int(self._pixmap.height() * self._scale_factor)), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())


class RetrainRoleRow(QFrame):
    selected = pyqtSignal(str)

    def __init__(self, role: str, parent=None):
        super().__init__(parent)
        self.role = role
        self._active = False
        self._state = "waiting"

        self.setObjectName("RetrainRoleRow")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(50)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 10, 6)
        layout.setSpacing(8)

        self.title = QLabel(ROLE_LABELS[role])
        layout.addWidget(self.title, 1)

        self.status = QLabel("Not started")
        self.status.setAlignment(Qt.AlignCenter)
        self.status.setMinimumWidth(84)
        self.status.setFixedHeight(23)
        layout.addWidget(self.status)

        self._refresh_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.selected.emit(self.role)
        super().mousePressEvent(event)

    def set_active(self, active: bool):
        self._active = bool(active)
        self._refresh_style()

    def set_state(self, state: str, text: str):
        self._state = state
        self.status.setText(text)
        self._refresh_style()

    def _open_preview(self):
        dialog = ImagePreviewDialog(
            self.path,
            title=self.path.name,
            parent=self,
        )
        dialog.exec_()

    def _refresh_style(self):
        if self._active:
            bg, border = "#f3eafa", "#6b2aa3"
        elif self._state == "done":
            bg, border = "#eff9f2", "#b8dec2"
        elif self._state == "running":
            bg, border = "#eef5ff", "#bfd4ef"
        elif self._state == "failed":
            bg, border = "#fff3f1", "#efc8c2"
        else:
            bg, border = "#ffffff", "#e3d9ec"

        self.setStyleSheet(
            f"""
            QFrame#RetrainRoleRow {{
                background:{bg};
                border:1px solid {border};
                border-radius:10px;
            }}
            QFrame#RetrainRoleRow:hover {{
                border:1px solid #8b53b4;
                background:#f8f3fc;
            }}
            QLabel {{
                border:none;
                background:transparent;
            }}
            """
        )
        self.title.setStyleSheet(
            "font:700 9.5pt 'Segoe UI'; color:#571c86;"
        )
        status_styles = {
            "done": ("#e8f6ed", "#26733a"),
            "running": ("#eaf3ff", "#246a9a"),
            "failed": ("#fff0ed", "#b43b2f"),
            "waiting": ("#f4eff8", "#7a6e86"),
        }
        status_bg, status_fg = status_styles.get(
            self._state,
            status_styles["waiting"],
        )
        self.status.setStyleSheet(
            f"background:{status_bg}; color:{status_fg}; "
            "border-radius:11px; padding:0 6px; "
            "font:700 7.5pt 'Segoe UI';"
        )


class WorkflowStepButton(QFrame):
    stepClicked = pyqtSignal(int)

    def __init__(self, index: int, text: str, parent=None):
        super().__init__(parent)
        self.index = index
        self.label_text = text
        self._active = False
        self._complete = False

        self.setObjectName("WorkflowStepButton")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(42)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(9)

        self.number_label = QLabel(str(index + 1))
        self.number_label.setAlignment(Qt.AlignCenter)
        self.number_label.setFixedSize(26, 26)

        self.text_label = QLabel(text)
        self.text_label.setWordWrap(False)

        layout.addWidget(self.number_label)
        layout.addWidget(self.text_label, 1)
        self._refresh()

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.LeftButton
            and self.isEnabled()
        ):
            self.stepClicked.emit(self.index)
        super().mousePressEvent(event)

    def set_state(self, *, active: bool, complete: bool):
        self._active = bool(active)
        self._complete = bool(complete)
        self._refresh()

    def _refresh(self):
        if self._active:
            bg = "#fbf7ff"
            border = "#7c3aed"
            fg = "#571c86"
            circle_bg = "#6b2aa3"
            circle_fg = "#ffffff"
        elif self._complete:
            bg = "#f4fbf6"
            border = "#c9e7d1"
            fg = "#3e624a"
            circle_bg = "#26935a"
            circle_fg = "#ffffff"
        else:
            bg = "#ffffff"
            border = "#e8e0ed"
            fg = "#786e80"
            circle_bg = "#e5d9f0"
            circle_fg = "#6b2aa3"

        self.setStyleSheet(
            f"""
            QFrame#WorkflowStepButton {{
                background:{bg};
                border:1px solid {border};
                border-radius:10px;
            }}
            QFrame#WorkflowStepButton:hover {{
                border:1px solid #8b53b4;
                background:#fbf7ff;
            }}
            """
        )
        self.number_label.setStyleSheet(
            f"background:{circle_bg}; color:{circle_fg}; "
            "border:none; border-radius:13px; "
            "font:700 8.5pt 'Segoe UI';"
        )
        self.text_label.setStyleSheet(
            f"background:transparent; color:{fg}; border:none; "
            "font:700 8.5pt 'Segoe UI';"
        )


class ReviewPatchCard(QFrame):
    changed = pyqtSignal(str, bool)

    def __init__(
        self,
        path: Path,
        score: float,
        thumb_size: int = 122,
        parent=None,
    ):
        super().__init__(parent)
        self.path = Path(path)
        self.score = float(score)
        self.thumb_size = int(thumb_size)

        self.setObjectName("ReviewPatchCard")
        self.setFixedWidth(self.thumb_size + 28)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 7, 7, 7)
        layout.setSpacing(5)

        self.image_label = ClickableImageLabel()
        self.image_label.setCursor(Qt.PointingHandCursor)
        self.image_label.setToolTip("Click to zoom / scroll")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(
            self.thumb_size,
            self.thumb_size,
        )
        self.image_label.setStyleSheet(
            "background:#19171c; border:1px solid #dcd3e4; "
            "border-radius:7px;"
        )

        pixmap = QPixmap(str(self.path))
        if not pixmap.isNull():
            self.image_label.setPixmap(
                pixmap.scaled(
                    self.thumb_size,
                    self.thumb_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        else:
            self.image_label.setText("Preview unavailable")
            self.image_label.setStyleSheet(
                "background:#f3eff6; color:#887d94; "
                "border:1px solid #dcd3e4; border-radius:7px; "
                "font:600 7pt 'Segoe UI';"
            )
        layout.addWidget(
            self.image_label,
            0,
            Qt.AlignHCenter,
        )

        name = QLabel(self.path.name)
        name.setWordWrap(True)
        name.setAlignment(Qt.AlignCenter)
        name.setToolTip(str(self.path))
        name.setStyleSheet(
            "font:600 7.4pt 'Segoe UI'; color:#5e5369; border:none;"
        )
        layout.addWidget(name)

        score_label = QLabel(f"Score: {self.score:.4f}")
        score_label.setAlignment(Qt.AlignCenter)
        score_label.setStyleSheet(
            "font:600 7.2pt 'Segoe UI'; color:#8b7e96; border:none;"
        )
        layout.addWidget(score_label)

        self.checkbox = QCheckBox("True defect (keep)")
        self.checkbox.setStyleSheet(
            "font:600 7.6pt 'Segoe UI'; color:#571c86; border:none;"
        )
        self.checkbox.stateChanged.connect(self._on_changed)
        layout.addWidget(self.checkbox)

        self.image_label.clicked.connect(self._open_preview)
        self._refresh_style()

    def is_true_defect(self) -> bool:
        return bool(self.checkbox.isChecked())

    def _on_changed(self):
        self._refresh_style()
        self.changed.emit(
            str(self.path),
            self.is_true_defect(),
        )

    def _open_preview(self):
        dialog = ImagePreviewDialog(
            self.path,
            title=self.path.name,
            parent=self,
        )
        dialog.exec_()

    def _refresh_style(self):
        if self.checkbox.isChecked():
            bg = "#eafcf1"
            border = "#34c36b"
            image_border = "#34c36b"
            check_color = "#208548"
        else:
            bg = "#ffffff"
            border = "#e2d8ea"
            image_border = "#dcd3e4"
            check_color = "#571c86"

        self.setStyleSheet(
            f"""
            QFrame#ReviewPatchCard {{
                background:{bg};
                border:1px solid {border};
                border-radius:10px;
            }}
            """
        )
        self.image_label.setStyleSheet(
            f"background:#19171c; border:2px solid {image_border}; border-radius:7px;"
        )
        self.checkbox.setStyleSheet(
            f"font:700 7.6pt 'Segoe UI'; color:{check_color}; border:none;"
        )


class AspectImageLabel(ClickableImageLabel):
    def __init__(self, placeholder: str, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._placeholder = placeholder
        self._image_path = ""
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to open larger preview")
        self.setMinimumHeight(280)
        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )
        self.setStyleSheet(
            "background:#ffffff; color:#8b7e96; border:1px solid #dcd3e4; border-radius:10px; font:600 9pt 'Segoe UI';"
        )
        self.setText(placeholder)
        self.clicked.connect(self._open_preview)

    def set_image_path(self, path: str | Path | None):
        self._image_path = str(path or "")
        self._pixmap = QPixmap(str(path)) if path else QPixmap()
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _open_preview(self):
        if not self._image_path:
            return
        dialog = ImagePreviewDialog(self._image_path, title=Path(self._image_path).name, parent=self)
        dialog.exec_()

    def _refresh(self):
        if self._pixmap.isNull():
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
            return

        self.setText("")
        self.setPixmap(
            self._pixmap.scaled(
                max(1, self.width() - 18),
                max(1, self.height() - 18),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )


class ModelRetrainPage(QWidget):
    """Apollo PatchCore V1 review -> false -> retrain -> compare workspace."""

    backRequested = pyqtSignal()
    retrainSaved = pyqtSignal(str, dict)

    STEP_LABELS = (
        "Inference (Before)",
        "Review Patches",
        "Save False & Augment",
        "Retrain Model",
        "Inference (After)",
        "Compare Results",
    )

    def __init__(
        self,
        media_path: str,
        project_root: str,
        sku_name_provider: Optional[Callable[[], str]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.media_path = Path(media_path).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.sku_name_provider = sku_name_provider

        self.active_role = "sidewall1"
        self._context_sku = ""
        self.states: Dict[str, Dict[str, Any]] = {
            role: self._empty_state(role)
            for role in ROLES
        }

        self.session = PatchCoreRetrainSession()
        self.worker = None
        self.running_action = ""
        self.role_rows: Dict[str, RetrainRoleRow] = {}
        self.step_buttons: list[WorkflowStepButton] = []
        self.review_cards: Dict[str, ReviewPatchCard] = {}

        self._loading_widgets = False
        self._build_ui()
        self.refresh_context()
        self.set_active_role("sidewall1")

    @property
    def is_running(self) -> bool:
        return (
            self.worker is not None
            and self.worker.isRunning()
        )

    def _sku(self) -> str:
        if callable(self.sku_name_provider):
            try:
                value = self.sku_name_provider()
                if value:
                    return _safe_name(str(value))
            except Exception:
                pass
        return "unknown_sku"

    def _default_model_path(self, role: str) -> Path:
        sku = self._sku()
        return (
            self.media_path
            / "training"
            / sku
            / role
            / f"{sku}_{role}_patchcore_model.pth"
        ).resolve()

    def _default_good_folder(self, role: str) -> Path:
        return (
            self.media_path
            / "patch_creation"
            / self._sku()
            / role
            / "patches_rtor1"
        ).resolve()

    def _default_result_root(self, role: str) -> Path:
        return (
            self.media_path
            / "retrain"
            / self._sku()
            / role
        ).resolve()

    def _default_output_model(self, role: str) -> Path:
        sku = self._sku()
        return (
            self._default_result_root(role)
            / "models"
            / f"{sku}_{role}_patchcore_retrained.pth"
        ).resolve()

    def _empty_state(self, role: str) -> Dict[str, Any]:
        return {
            "training_version": "v1",
            "model_path": "",
            "good_folder": "",
            "detection_folders": [],
            "result_root": "",
            "percentile": 99.0,
            "combination_mode": "AND",
            "area_filter": scipy_available(),
            "min_area_px": 9,
            "max_thumbnails": 300,
            "true_defect_paths": [],
            "output_model": "",
            "max_bank_size": "50000",
            "include_augmented": True,
            "before_result": None,
            "save_false_result": None,
            "retrain_result": None,
            "after_result": None,
            "step": 0,
        }

    def _apply_defaults(self):
        for role, state in self.states.items():
            if not state.get("model_path"):
                state["model_path"] = str(
                    self._default_model_path(role)
                )
            if not state.get("good_folder"):
                state["good_folder"] = str(
                    self._default_good_folder(role)
                )
            if not state.get("result_root"):
                state["result_root"] = str(
                    self._default_result_root(role)
                )
            if not state.get("output_model"):
                state["output_model"] = str(
                    self._default_output_model(role)
                )

    def refresh_context(self):
        sku = self._sku()
        if sku != self._context_sku:
            self._context_sku = sku
            self.states = {
                role: self._empty_state(role)
                for role in ROLES
            }
        self._apply_defaults()
        if hasattr(self, "model_edit"):
            self._load_active_state()
        self._refresh_role_rows()

    def open_context(
        self,
        *,
        role: str,
        training_version: str = "v1",
        model_path: str = "",
    ):
        """Called by NewSKUPage after Training -> Retrain Model."""
        self.refresh_context()

        role = role if role in ROLES else "sidewall1"
        self.active_role = role
        state = self.states[role]
        state["training_version"] = str(
            training_version or "v1"
        ).lower()

        if model_path:
            state["model_path"] = str(
                Path(model_path).expanduser().resolve()
            )

        state["step"] = 0
        self._load_active_state()
        self._refresh_role_rows()
        self._set_step(0, force=True)
        self.log_box.clear()

        selected_model = Path(
            str(state.get("model_path") or "")
        ).expanduser()
        if selected_model.is_file():
            self.status_label.setText(
                "Ready - current PatchCore model found."
            )
            self._set_status_pill("ready", "READY")
            self.log_box.appendPlainText(
                f"Retrain context opened for {ROLE_LABELS[role]}.\n"
                f"Current model: {selected_model}"
            )
        else:
            self.status_label.setText(
                "Select a V1 model before running Inference (Before)."
            )
            self._set_status_pill(
                "ready",
                "MODEL REQUIRED",
            )
            self.log_box.appendPlainText(
                f"Retrain context opened for {ROLE_LABELS[role]}.\n"
                f"Expected model path: {selected_model}\n"
                "You can still edit/browse the inputs. File validation happens "
                "when Run Inference (Before) is clicked."
            )

    def _make_button(
        self,
        text: str,
        variant: str = "secondary",
    ) -> QPushButton:
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.setMinimumHeight(38)

        if variant == "primary":
            bg, hover, fg, border = (
                "#571c86",
                "#6b2aa3",
                "#ffffff",
                "none",
            )
        elif variant == "success":
            bg, hover, fg, border = (
                "#1f9d55",
                "#18854a",
                "#ffffff",
                "none",
            )
        elif variant == "danger":
            bg, hover, fg, border = (
                "#ffffff",
                "#fff4f2",
                "#c34a3a",
                "1px solid #e8bcb5",
            )
        else:
            bg, hover, fg, border = (
                "#ffffff",
                "#faf7fd",
                "#571c86",
                "1px solid #d7cae7",
            )

        button.setStyleSheet(
            f"""
            QPushButton {{
                background:{bg};
                color:{fg};
                border:{border};
                border-radius:18px;
                padding:0 16px;
                font:700 9pt 'Segoe UI';
            }}
            QPushButton:hover {{
                background:{hover};
            }}
            QPushButton:disabled {{
                background:#ece7f1;
                color:#aaa0b1;
                border:1px solid #e3dce8;
            }}
            """
        )
        return button

    def _make_edit(
        self,
        read_only: bool = False,
    ) -> QLineEdit:
        edit = QLineEdit()
        edit.setReadOnly(read_only)
        edit.setMinimumHeight(36)
        edit.setStyleSheet(
            "QLineEdit{background:#fff;color:#4c4353;"
            "border:1px solid #ddd3e5;border-radius:8px;"
            "padding:0 10px;font:500 9pt 'Segoe UI';}"
            "QLineEdit:read-only{background:#fbfafc;color:#64596d;}"
        )
        return edit

    def _make_path_row(
        self,
        grid: QGridLayout,
        row: int,
        label_text: str,
        edit: QLineEdit,
        callback,
        button_text: str = "Browse",
    ):
        label = QLabel(label_text)
        label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        button = self._make_button(
            button_text,
            "secondary",
        )
        button.setFixedWidth(92)
        button.clicked.connect(callback)
        grid.addWidget(label, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(button, row, 2)
        return button

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        page_card = QFrame()
        page_card.setObjectName("RetrainPageCard")
        page_card.setStyleSheet(
            "QFrame#RetrainPageCard{background:#ffffff;"
            "border:1px solid #e5dcea;border-radius:14px;}"
        )
        layout = QVBoxLayout(page_card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)

        title = QLabel("Model Retraining")
        title.setStyleSheet(
            "font:700 16pt 'Segoe UI'; color:#571c86; border:none;"
        )
        header.addWidget(title)
        header.addStretch(1)

        self.help_button = self._make_button(
            "Help",
            "secondary",
        )
        self.help_button.setFixedWidth(78)
        self.help_button.clicked.connect(self._show_help)
        header.addWidget(
            self.help_button,
            0,
            Qt.AlignTop,
        )

        self.version_badge = QLabel("PATCHCORE V1 RETRAIN")
        self.version_badge.setAlignment(Qt.AlignCenter)
        self.version_badge.setFixedHeight(28)
        self.version_badge.setStyleSheet(
            "background:#f3e8ff;color:#571c86;"
            "border:1px solid #dfd2ec;border-radius:14px;"
            "padding:0 12px;font:700 8.2pt 'Segoe UI';"
        )
        header.addWidget(
            self.version_badge,
            0,
            Qt.AlignTop,
        )

        self.back_button = self._make_button(
            "← Back to Training",
            "secondary",
        )
        self.back_button.clicked.connect(
            self._request_back
        )
        header.addWidget(
            self.back_button,
            0,
            Qt.AlignTop,
        )
        layout.addLayout(header)

        step_row = QHBoxLayout()
        step_row.setSpacing(8)
        for index, text in enumerate(self.STEP_LABELS):
            button = WorkflowStepButton(
                index,
                text,
                self,
            )
            button.stepClicked.connect(
                self._on_step_clicked
            )
            self.step_buttons.append(button)
            step_row.addWidget(button, 1)
        layout.addLayout(step_row)

        content = QHBoxLayout()
        content.setSpacing(12)

        sidebar = QFrame()
        sidebar.setObjectName("RetrainSideCard")
        sidebar.setFixedWidth(225)
        sidebar.setStyleSheet(
            "QFrame#RetrainSideCard{background:#fbf9fc;"
            "border:1px solid #e7dfea;border-radius:12px;}"
        )
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(10, 10, 10, 10)
        side_layout.setSpacing(8)

        side_title = QLabel("Inspection Views")
        side_title.setStyleSheet(
            "font:700 9.7pt 'Segoe UI'; color:#571c86; border:none;"
        )
        side_layout.addWidget(side_title)

        for role in ROLES:
            row = RetrainRoleRow(role, self)
            row.selected.connect(self.set_active_role)
            self.role_rows[role] = row
            side_layout.addWidget(row)

        side_layout.addStretch(1)
        content.addWidget(sidebar)

        main = QFrame()
        main.setObjectName("RetrainMainCard")
        main.setStyleSheet(
            "QFrame#RetrainMainCard{background:#fbfafc;"
            "border:1px solid #e7dfea;border-radius:12px;}"
        )
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(10, 9, 10, 9)
        main_layout.setSpacing(6)

        active_header = QHBoxLayout()
        self.active_title = QLabel(
            "Sidewall 1"
        )
        self.active_title.setStyleSheet(
            "font:700 10.5pt 'Segoe UI'; color:#571c86; border:none;"
        )
        active_header.addWidget(self.active_title)
        active_header.addStretch(1)
        self.step_caption = QLabel(
            "1 / 6 · Inference (Before)"
        )
        self.step_caption.setStyleSheet(
            "font:700 8pt 'Segoe UI'; color:#7d7186; border:none;"
        )
        active_header.addWidget(self.step_caption)
        main_layout.addLayout(active_header)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_step_before())
        self.stack.addWidget(self._build_step_review())
        self.stack.addWidget(self._build_step_save_false())
        self.stack.addWidget(self._build_step_retrain())
        self.stack.addWidget(self._build_step_after())
        self.stack.addWidget(self._build_step_compare())
        main_layout.addWidget(self.stack, 1)

        self._build_status_area(main_layout)
        content.addWidget(main, 1)

        layout.addLayout(content, 1)
        root.addWidget(page_card, 1)

    def _section_header(
        self,
        title_text: str,
        subtitle_text: str = "",
    ) -> QWidget:
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 2)
        box_layout.setSpacing(0)

        title = QLabel(title_text)
        title.setStyleSheet(
            "font:700 10.5pt 'Segoe UI'; color:#571c86; border:none;"
        )
        box_layout.addWidget(title)
        return box

    def _build_step_before(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(9)

        layout.addWidget(
            self._section_header(
                "Inference (Before)",
                "Run detection using the current PatchCore V1 model and "
                "generate the flagged patches that will be reviewed.",
            )
        )

        form = QFrame()
        form.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        grid = QGridLayout(form)
        grid.setContentsMargins(11, 10, 11, 10)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        self.model_edit = self._make_edit()
        self.good_folder_edit = self._make_edit()
        self.result_root_edit = self._make_edit()

        self.model_browse_btn = self._make_path_row(
            grid,
            0,
            "Current Model (.pth)",
            self.model_edit,
            self._browse_model,
        )
        self.good_browse_btn = self._make_path_row(
            grid,
            1,
            "Good Patch Folder",
            self.good_folder_edit,
            self._browse_good_folder,
        )
        self.result_browse_btn = self._make_path_row(
            grid,
            2,
            "Output Folder",
            self.result_root_edit,
            self._browse_result_root,
        )

        det_label = QLabel("Detection Folder(s)")
        det_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        grid.addWidget(det_label, 3, 0, Qt.AlignTop)

        det_box = QWidget()
        det_layout = QHBoxLayout(det_box)
        det_layout.setContentsMargins(0, 0, 0, 0)
        det_layout.setSpacing(6)

        self.detection_list = QListWidget()
        self.detection_list.setFixedHeight(52)
        self.detection_list.setStyleSheet(
            "QListWidget{background:#fff;color:#4c4353;"
            "border:1px solid #ddd3e5;border-radius:8px;"
            "padding:3px;font:500 8.2pt 'Segoe UI';}"
        )
        det_layout.addWidget(self.detection_list, 1)

        self.add_detection_btn = self._make_button(
            "Add Folder",
            "secondary",
        )
        self.remove_detection_btn = self._make_button(
            "Remove",
            "secondary",
        )
        self.add_detection_btn.setFixedWidth(96)
        self.remove_detection_btn.setFixedWidth(82)
        self.add_detection_btn.clicked.connect(
            self._add_detection_folder
        )
        self.remove_detection_btn.clicked.connect(
            self._remove_detection_folder
        )
        det_layout.addWidget(self.add_detection_btn)
        det_layout.addWidget(self.remove_detection_btn)
        grid.addWidget(det_box, 3, 1, 1, 2)

        settings_label = QLabel("Detection Settings")
        settings_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        grid.addWidget(settings_label, 4, 0)

        settings = QWidget()
        settings_row = QHBoxLayout(settings)
        settings_row.setContentsMargins(0, 0, 0, 0)
        settings_row.setSpacing(7)

        self.percentile_spin = QDoubleSpinBox()
        self.percentile_spin.setRange(0.01, 99.999)
        self.percentile_spin.setDecimals(2)
        self.percentile_spin.setSingleStep(0.1)
        self.percentile_spin.setValue(99.0)
        self.percentile_spin.setSuffix(" %")
        self.percentile_spin.setFixedWidth(116)
        settings_row.addWidget(self.percentile_spin)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["AND", "OR"])
        self.mode_combo.setFixedWidth(94)
        settings_row.addWidget(self.mode_combo)

        self.area_filter_check = QCheckBox("Area filter")
        self.area_filter_check.setChecked(
            scipy_available()
        )
        self.area_filter_check.setEnabled(
            scipy_available()
        )
        self.area_filter_check.setToolTip(
            "Requires scipy. If disabled, the original score threshold "
            "decision is used without connected-component area filtering."
        )
        settings_row.addWidget(self.area_filter_check)

        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(0, 1_000_000)
        self.min_area_spin.setValue(9)
        self.min_area_spin.setPrefix("Min area: ")
        self.min_area_spin.setFixedWidth(132)
        settings_row.addWidget(self.min_area_spin)

        self.max_thumbs_spin = QSpinBox()
        self.max_thumbs_spin.setRange(1, 5000)
        self.max_thumbs_spin.setValue(300)
        self.max_thumbs_spin.setPrefix("Preview: ")
        self.max_thumbs_spin.setFixedWidth(132)
        settings_row.addWidget(self.max_thumbs_spin)
        settings_row.addStretch(1)

        grid.addWidget(settings, 4, 1, 1, 2)
        layout.addWidget(form)

        actions = QHBoxLayout()
        open_btn = self._make_button(
            "Open Output Folder",
            "secondary",
        )
        open_btn.clicked.connect(
            self.open_output_folder
        )
        actions.addWidget(open_btn)
        actions.addStretch(1)

        self.run_before_btn = self._make_button(
            "▶ Run Inference (Before)",
            "primary",
        )
        self.run_before_btn.clicked.connect(
            self._run_before
        )
        actions.addWidget(self.run_before_btn)
        layout.addLayout(actions)
        layout.addStretch(1)
        return page

    def _build_step_review(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(8)

        layout.addWidget(
            self._section_header(
                "Review Flagged Patches",
                "Check the patches that are GENUINE defects. Every flagged "
                "patch left unchecked will be treated as a false detection.",
            )
        )

        bar = QHBoxLayout()
        self.mark_all_btn = self._make_button(
            "Mark All True",
            "secondary",
        )
        self.mark_none_btn = self._make_button(
            "Mark None True",
            "secondary",
        )
        self.mark_all_btn.clicked.connect(
            lambda: self._set_all_review(True)
        )
        self.mark_none_btn.clicked.connect(
            lambda: self._set_all_review(False)
        )
        bar.addWidget(self.mark_all_btn)
        bar.addWidget(self.mark_none_btn)

        self.review_count_label = QLabel(
            "0 flagged patches"
        )
        self.review_count_label.setStyleSheet(
            "font:700 8.5pt 'Segoe UI'; color:#685d72; border:none;"
        )
        bar.addSpacing(10)
        bar.addWidget(self.review_count_label)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.review_scroll = QScrollArea()
        self.review_scroll.setWidgetResizable(True)
        self.review_scroll.setStyleSheet(
            "QScrollArea{background:#f9f7fb;"
            "border:1px solid #e7dfea;border-radius:10px;}"
        )

        self.review_content = QWidget()
        self.review_grid = QGridLayout(
            self.review_content
        )
        self.review_grid.setContentsMargins(
            10,
            10,
            10,
            10,
        )
        self.review_grid.setHorizontalSpacing(8)
        self.review_grid.setVerticalSpacing(8)
        self.review_scroll.setWidget(
            self.review_content
        )
        layout.addWidget(self.review_scroll, 1)

        actions = QHBoxLayout()
        back_btn = self._make_button(
            "← Inference Settings",
            "secondary",
        )
        back_btn.clicked.connect(
            lambda: self._set_step(0)
        )
        actions.addWidget(back_btn)
        actions.addStretch(1)

        continue_btn = self._make_button(
            "Continue: Save False + Augment →",
            "primary",
        )
        continue_btn.clicked.connect(
            lambda: self._set_step(2)
        )
        actions.addWidget(continue_btn)
        layout.addLayout(actions)
        return page

    def _build_step_save_false(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(9)

        layout.addWidget(
            self._section_header(
                "Save False Detections & Augment",
                "All flagged patches left unchecked in Review are copied to "
                "the false folder and receive the four illumination variants "
                "from the supplied workflow.",
            )
        )

        card = QFrame()
        card.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 11, 12, 11)
        card_layout.setSpacing(9)

        self.false_count_label = QLabel(
            "False detections selected: 0"
        )
        self.false_count_label.setStyleSheet(
            "font:700 9.5pt 'Segoe UI'; color:#571c86; border:none;"
        )
        card_layout.addWidget(self.false_count_label)

        path_row = QHBoxLayout()
        path_label = QLabel("False Folder")
        path_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        self.false_folder_edit = self._make_edit(
            read_only=True
        )
        path_row.addWidget(path_label)
        path_row.addWidget(self.false_folder_edit, 1)
        card_layout.addLayout(path_row)

        aug_title = QLabel("Augmentations per false patch")
        aug_title.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        card_layout.addWidget(aug_title)

        aug_grid = QGridLayout()
        aug_items = [
            "Brightness +4%",
            "Brightness -4%",
            "Gamma 1.2",
            "Gamma 0.8",
        ]
        for index, name in enumerate(aug_items):
            pill = QLabel(name)
            pill.setStyleSheet(
                "background:#f7f1fb;color:#685176;"
                "border:1px solid #e3d5ed;border-radius:8px;"
                "padding:7px 9px;font:600 8.2pt 'Segoe UI';"
            )
            aug_grid.addWidget(
                pill,
                index // 2,
                index % 2,
            )
        card_layout.addLayout(aug_grid)

        self.save_false_summary = QLabel(
            "Not saved yet."
        )
        self.save_false_summary.setWordWrap(True)
        self.save_false_summary.setStyleSheet(
            "background:#fbfafc;color:#6d6375;"
            "border:1px solid #eee7f4;border-radius:8px;"
            "padding:8px;font:600 8pt 'Segoe UI';"
        )
        card_layout.addWidget(self.save_false_summary)
        layout.addWidget(card)

        actions = QHBoxLayout()
        back_btn = self._make_button(
            "← Review Patches",
            "secondary",
        )
        back_btn.clicked.connect(
            lambda: self._set_step(1)
        )
        actions.addWidget(back_btn)
        actions.addStretch(1)

        self.save_false_btn = self._make_button(
            "Save Unchecked as False + Augment",
            "primary",
        )
        self.save_false_btn.clicked.connect(
            self._save_false
        )
        actions.addWidget(self.save_false_btn)
        layout.addLayout(actions)
        layout.addStretch(1)
        return page

    def _build_step_retrain(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(9)

        layout.addWidget(
            self._section_header(
                "Retrain PatchCore Memory Bank",
                "Extract features from the saved false detections and append "
                "them to the current PatchCore memory bank. The original model "
                "is not overwritten unless you explicitly choose the same path.",
            )
        )

        form = QFrame()
        form.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        grid = QGridLayout(form)
        grid.setContentsMargins(11, 10, 11, 10)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        self.retrain_source_model_edit = self._make_edit(
            read_only=True
        )
        self.retrain_false_edit = self._make_edit(
            read_only=True
        )
        self.output_model_edit = self._make_edit()

        source_label = QLabel("Current Memory Bank")
        source_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        false_label = QLabel("False Detection Folder")
        false_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        output_label = QLabel("Retrained Model Save Path")
        output_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )

        grid.addWidget(source_label, 0, 0)
        grid.addWidget(
            self.retrain_source_model_edit,
            0,
            1,
            1,
            2,
        )
        grid.addWidget(false_label, 1, 0)
        grid.addWidget(
            self.retrain_false_edit,
            1,
            1,
            1,
            2,
        )
        grid.addWidget(output_label, 2, 0)
        grid.addWidget(self.output_model_edit, 2, 1)

        self.output_model_browse_btn = self._make_button(
            "Browse",
            "secondary",
        )
        self.output_model_browse_btn.setFixedWidth(92)
        self.output_model_browse_btn.clicked.connect(
            self._browse_output_model
        )
        grid.addWidget(
            self.output_model_browse_btn,
            2,
            2,
        )

        settings_label = QLabel("Retrain Settings")
        settings_label.setStyleSheet(
            "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
        )
        grid.addWidget(settings_label, 3, 0)

        settings = QWidget()
        settings_row = QHBoxLayout(settings)
        settings_row.setContentsMargins(0, 0, 0, 0)
        settings_row.setSpacing(8)

        self.max_bank_edit = self._make_edit()
        self.max_bank_edit.setFixedWidth(180)
        self.max_bank_edit.setPlaceholderText(
            "Blank = keep all"
        )
        settings_row.addWidget(
            QLabel("Memory bank cap")
        )
        settings_row.addWidget(self.max_bank_edit)

        self.include_aug_check = QCheckBox(
            "Include the 4 augmented variants"
        )
        self.include_aug_check.setChecked(True)
        self.include_aug_check.setStyleSheet(
            "font:600 8.5pt 'Segoe UI'; color:#4f4658; border:none;"
        )
        settings_row.addWidget(self.include_aug_check)
        settings_row.addStretch(1)
        grid.addWidget(settings, 3, 1, 1, 2)

        self.retrain_summary = QLabel(
            "Retraining has not been run yet."
        )
        self.retrain_summary.setWordWrap(True)
        self.retrain_summary.setStyleSheet(
            "background:#fbfafc;color:#6d6375;"
            "border:1px solid #eee7f4;border-radius:8px;"
            "padding:8px;font:600 8pt 'Segoe UI';"
        )
        grid.addWidget(
            self.retrain_summary,
            4,
            0,
            1,
            3,
        )
        layout.addWidget(form)

        actions = QHBoxLayout()
        back_btn = self._make_button(
            "← Save False & Augment",
            "secondary",
        )
        back_btn.clicked.connect(
            lambda: self._set_step(2)
        )
        actions.addWidget(back_btn)
        actions.addStretch(1)

        self.retrain_btn = self._make_button(
            "Retrain & Save New Model",
            "success",
        )
        self.retrain_btn.clicked.connect(
            self._run_retrain
        )
        actions.addWidget(self.retrain_btn)
        layout.addLayout(actions)
        layout.addStretch(1)
        return page

    def _build_step_after(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(9)

        layout.addWidget(
            self._section_header(
                "Inference (After)",
                "Rerun the identical inference pipeline on the same calibration "
                "and detection data, but with the retrained memory bank.",
            )
        )

        card = QFrame()
        card.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        grid = QGridLayout(card)
        grid.setContentsMargins(11, 10, 11, 10)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        model_label = QLabel("Retrained Model")
        good_label = QLabel("Held-out Good Folder")
        detection_label = QLabel("Detection Folder(s)")
        output_label = QLabel("After Result Folder")
        for label in (
            model_label,
            good_label,
            detection_label,
            output_label,
        ):
            label.setStyleSheet(
                "font:700 8.8pt 'Segoe UI'; color:#571c86; border:none;"
            )

        self.after_model_edit = self._make_edit(
            read_only=True
        )
        self.after_good_edit = self._make_edit(
            read_only=True
        )
        self.after_detection_edit = self._make_edit(
            read_only=True
        )
        self.after_output_edit = self._make_edit(
            read_only=True
        )

        grid.addWidget(model_label, 0, 0)
        grid.addWidget(
            self.after_model_edit,
            0,
            1,
        )
        grid.addWidget(good_label, 1, 0)
        grid.addWidget(
            self.after_good_edit,
            1,
            1,
        )
        grid.addWidget(detection_label, 2, 0)
        grid.addWidget(
            self.after_detection_edit,
            2,
            1,
        )
        grid.addWidget(output_label, 3, 0)
        grid.addWidget(
            self.after_output_edit,
            3,
            1,
        )

        self.after_summary = QLabel(
            "Run AFTER inference after retraining."
        )
        self.after_summary.setWordWrap(True)
        self.after_summary.setStyleSheet(
            "background:#fbfafc;color:#6d6375;"
            "border:1px solid #eee7f4;border-radius:8px;"
            "padding:8px;font:600 8pt 'Segoe UI';"
        )
        grid.addWidget(
            self.after_summary,
            4,
            0,
            1,
            2,
        )

        layout.addWidget(card)

        actions = QHBoxLayout()
        back_btn = self._make_button(
            "← Retrain Model",
            "secondary",
        )
        back_btn.clicked.connect(
            lambda: self._set_step(3)
        )
        actions.addWidget(back_btn)
        actions.addStretch(1)

        self.run_after_btn = self._make_button(
            "▶ Run Inference (After)",
            "primary",
        )
        self.run_after_btn.clicked.connect(
            self._run_after
        )
        actions.addWidget(self.run_after_btn)
        layout.addLayout(actions)
        layout.addStretch(1)
        return page

    def _build_step_compare(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(8)

        layout.addWidget(
            self._section_header(
                "Compare Before / After",
                "Compare flagged-patch counts and inspect the stitched detection "
                "result for the same source image before and after retraining.",
            )
        )

        summary_row = QHBoxLayout()
        self.before_metric = self._metric_card(
            "BEFORE",
            "—",
        )
        self.after_metric = self._metric_card(
            "AFTER",
            "—",
        )
        self.delta_metric = self._metric_card(
            "CHANGE",
            "—",
        )
        summary_row.addWidget(self.before_metric, 1)
        summary_row.addWidget(self.after_metric, 1)
        summary_row.addWidget(self.delta_metric, 1)
        layout.addLayout(summary_row)

        source_row = QHBoxLayout()
        source_label = QLabel("Source image")
        source_label.setStyleSheet(
            "font:700 8.7pt 'Segoe UI'; color:#571c86; border:none;"
        )
        self.compare_source_combo = QComboBox()
        self.compare_source_combo.setMinimumWidth(320)
        self.compare_source_combo.currentIndexChanged.connect(
            self._refresh_compare_images
        )
        source_row.addWidget(source_label)
        source_row.addWidget(self.compare_source_combo)
        source_row.addStretch(1)
        layout.addLayout(source_row)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(10)

        before_box = QFrame()
        before_box.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        before_layout = QVBoxLayout(before_box)
        before_title = QLabel("BEFORE retrain")
        before_title.setStyleSheet(
            "font:700 9pt 'Segoe UI'; color:#571c86; border:none;"
        )
        self.before_image = AspectImageLabel(
            "No BEFORE image"
        )
        before_layout.addWidget(before_title)
        before_layout.addWidget(
            self.before_image,
            1,
        )

        after_box = QFrame()
        after_box.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        after_layout = QVBoxLayout(after_box)
        after_title = QLabel("AFTER retrain")
        after_title.setStyleSheet(
            "font:700 9pt 'Segoe UI'; color:#571c86; border:none;"
        )
        self.after_image = AspectImageLabel(
            "No AFTER image"
        )
        after_layout.addWidget(after_title)
        after_layout.addWidget(
            self.after_image,
            1,
        )

        preview_row.addWidget(before_box, 1)
        preview_row.addWidget(after_box, 1)
        layout.addLayout(preview_row, 1)

        actions = QHBoxLayout()
        back_btn = self._make_button(
            "← Inference (After)",
            "secondary",
        )
        back_btn.clicked.connect(
            lambda: self._set_step(4)
        )
        actions.addWidget(back_btn)
        actions.addStretch(1)

        done_btn = self._make_button(
            "Back to Training",
            "primary",
        )
        done_btn.clicked.connect(
            self._request_back
        )
        actions.addWidget(done_btn)
        layout.addLayout(actions)
        return page

    def _metric_card(
        self,
        title: str,
        value: str,
    ) -> QFrame:
        frame = QFrame()
        frame.setProperty("metric_title", title)
        frame.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e5dbea;"
            "border-radius:10px;}"
        )
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(2)

        title_label = QLabel(title)
        title_label.setStyleSheet(
            "font:700 8pt 'Segoe UI'; color:#8b7e96; border:none;"
        )
        value_label = QLabel(value)
        value_label.setObjectName("metricValue")
        value_label.setStyleSheet(
            "font:700 14pt 'Segoe UI'; color:#571c86; border:none;"
        )

        frame.value_label = value_label  # type: ignore[attr-defined]
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        return frame

    def _build_status_area(
        self,
        parent_layout: QVBoxLayout,
    ):
        card = QFrame()
        card.setStyleSheet(
            "QFrame{background:#fff;border:1px solid #e6deeb;"
            "border-radius:10px;}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(5)

        top = QHBoxLayout()
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(
            "font:700 8.6pt 'Segoe UI'; color:#571c86; border:none;"
        )
        top.addWidget(self.status_label, 1)

        self.log_toggle_btn = self._make_button(
            "Show Log",
            "secondary",
        )
        self.log_toggle_btn.setFixedWidth(88)
        self.log_toggle_btn.setFixedHeight(28)
        self.log_toggle_btn.clicked.connect(
            self._toggle_log
        )
        top.addWidget(self.log_toggle_btn)

        self.status_pill = QLabel("READY")
        self.status_pill.setAlignment(Qt.AlignCenter)
        self.status_pill.setFixedHeight(22)
        top.addWidget(self.status_pill)
        layout.addLayout(top)
        self._set_status_pill("ready", "READY")

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)
        self.progress.setStyleSheet(
            "QProgressBar{background:#eee9f5;border:none;border-radius:3px;}"
            "QProgressBar::chunk{background:#571c86;border-radius:3px;}"
        )
        layout.addWidget(self.progress)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(800)
        self.log_box.setFixedHeight(90)
        self.log_box.setVisible(False)
        self.log_box.setPlaceholderText(
            "Retraining workflow output..."
        )
        self.log_box.setStyleSheet(
            "QPlainTextEdit{background:#fbfafc;color:#4e4655;"
            "border:1px solid #eee7f4;border-radius:8px;"
            "padding:6px;font:8pt 'Consolas';}"
        )
        layout.addWidget(self.log_box)
        parent_layout.addWidget(card)

    def _toggle_log(self) -> None:
        visible = not self.log_box.isVisible()
        self.log_box.setVisible(visible)
        self.log_toggle_btn.setText(
            "Hide Log" if visible else "Show Log"
        )

    def _set_status_pill(
        self,
        state: str,
        text: str,
    ):
        styles = {
            "ready": ("#f4eff8", "#7a6e86"),
            "running": ("#eaf3ff", "#246a9a"),
            "done": ("#e8f6ed", "#26733a"),
            "failed": ("#fff0ed", "#b43b2f"),
        }
        bg, fg = styles.get(
            state,
            styles["ready"],
        )
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"background:{bg}; color:{fg}; "
            "border:none; border-radius:11px; "
            "padding:0 8px; font:700 7.5pt 'Segoe UI';"
        )

    def _show_help(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Model Retraining Help")
        box.setIcon(QMessageBox.Information)
        box.setTextFormat(Qt.RichText)
        box.setText(
            "<b>PatchCore V1 Retraining Workflow</b><br><br>"
            "<b>1. Inference (Before)</b><br>"
            "Select the current V1 model, good patch folder and one or more "
            "detection folders, then run inference.<br><br>"
            "<b>2. Review Patches</b><br>"
            "Check genuine defects. Unchecked flagged patches are treated as "
            "false detections.<br><br>"
            "<b>3. Save False & Augment</b><br>"
            "Unchecked patches are saved and four illumination variants are created.<br><br>"
            "<b>4. Retrain Model</b><br>"
            "False-detection features are appended to the existing PatchCore "
            "memory bank and saved as a new model.<br><br>"
            "<b>5. Inference (After)</b><br>"
            "Run the same data again using the retrained model.<br><br>"
            "<b>6. Compare Results</b><br>"
            "Compare the before/after flagged counts and stitched results.<br><br>"
            "<b>Note:</b> This page is for PatchCore Version 1. The original "
            "model is not replaced automatically."
        )
        box.setStandardButtons(QMessageBox.Close)
        box.exec_()

    def _request_back(self):
        if self.is_running:
            QMessageBox.warning(
                self,
                "Retraining",
                "Wait for the current operation to finish.",
            )
            return
        self._store_active_state()
        self.backRequested.emit()

    def set_active_role(self, role: str):
        if self.is_running or role not in ROLES:
            return
        self._store_active_state()
        self.active_role = role
        self._load_active_state()
        self._refresh_role_rows()

    def _store_active_state(self):
        if self._loading_widgets:
            return
        state = self.states[self.active_role]

        state["model_path"] = self.model_edit.text().strip()
        state["good_folder"] = (
            self.good_folder_edit.text().strip()
        )
        state["result_root"] = (
            self.result_root_edit.text().strip()
        )
        state["detection_folders"] = [
            self.detection_list.item(index).text()
            for index in range(
                self.detection_list.count()
            )
        ]
        state["percentile"] = float(
            self.percentile_spin.value()
        )
        state["combination_mode"] = str(
            self.mode_combo.currentText()
        )
        state["area_filter"] = bool(
            self.area_filter_check.isChecked()
        )
        state["min_area_px"] = int(
            self.min_area_spin.value()
        )
        state["max_thumbnails"] = int(
            self.max_thumbs_spin.value()
        )
        state["output_model"] = (
            self.output_model_edit.text().strip()
        )
        state["max_bank_size"] = (
            self.max_bank_edit.text().strip()
        )
        state["include_augmented"] = bool(
            self.include_aug_check.isChecked()
        )
        state["step"] = int(
            self.stack.currentIndex()
        )

    def _load_active_state(self):
        if not hasattr(self, "model_edit"):
            return

        state = self.states[self.active_role]
        self._loading_widgets = True
        try:
            self.active_title.setText(
                f"{ROLE_LABELS[self.active_role]}"
            )

            self.model_edit.setText(
                str(state.get("model_path") or "")
            )
            self.good_folder_edit.setText(
                str(state.get("good_folder") or "")
            )
            self.result_root_edit.setText(
                str(state.get("result_root") or "")
            )

            self.detection_list.clear()
            for path in list(
                state.get("detection_folders") or []
            ):
                self.detection_list.addItem(str(path))

            self.percentile_spin.setValue(
                float(state.get("percentile", 99.0))
            )
            mode = str(
                state.get("combination_mode") or "AND"
            )
            mode_index = self.mode_combo.findText(mode)
            self.mode_combo.setCurrentIndex(
                max(0, mode_index)
            )
            self.area_filter_check.setChecked(
                bool(state.get("area_filter", False))
                and scipy_available()
            )
            self.min_area_spin.setValue(
                int(state.get("min_area_px", 9))
            )
            self.max_thumbs_spin.setValue(
                int(state.get("max_thumbnails", 300))
            )

            self.output_model_edit.setText(
                str(state.get("output_model") or "")
            )
            self.max_bank_edit.setText(
                str(state.get("max_bank_size", "50000"))
            )
            self.include_aug_check.setChecked(
                bool(state.get("include_augmented", True))
            )

            self.false_folder_edit.setText(
                str(
                    Path(
                        state.get("result_root")
                        or self._default_result_root(
                            self.active_role
                        )
                    )
                    / "false"
                )
            )
            self.retrain_source_model_edit.setText(
                str(state.get("model_path") or "")
            )
            self.retrain_false_edit.setText(
                self.false_folder_edit.text()
            )

            self.after_model_edit.setText(
                str(state.get("output_model") or "")
            )
            self.after_good_edit.setText(
                str(state.get("good_folder") or "")
            )
            self.after_detection_edit.setText(
                "; ".join(
                    str(path)
                    for path in list(
                        state.get("detection_folders")
                        or []
                    )
                )
            )
            self.after_output_edit.setText(
                str(
                    Path(
                        state.get("result_root")
                        or self._default_result_root(
                            self.active_role
                        )
                    )
                    / "after"
                )
            )

            self._refresh_review()
            self._refresh_save_false_summary()
            self._refresh_retrain_summary()
            self._refresh_after_summary()
            self._refresh_compare()
            self._refresh_steps()

            target_step = int(state.get("step", 0))
            if not self._can_open_step(
                target_step,
                silent=True,
            ):
                target_step = self._highest_available_step()
            self._set_step(
                target_step,
                force=True,
            )
        finally:
            self._loading_widgets = False

    def _highest_available_step(self) -> int:
        state = self.states[self.active_role]
        if state.get("after_result") is not None:
            return 5
        output_model = Path(
            str(state.get("output_model") or "")
        )
        if output_model.is_file():
            return 4
        if state.get("save_false_result") is not None:
            return 3
        if state.get("before_result") is not None:
            return 1
        return 0

    def _refresh_role_rows(self):
        for role, row in self.role_rows.items():
            state = self.states[role]
            if state.get("after_result") is not None:
                row.set_state("done", "Compared")
            elif state.get("retrain_result") is not None:
                row.set_state("done", "Retrained")
            elif state.get("before_result") is not None:
                row.set_state("done", "In review")
            else:
                row.set_state("waiting", "Not started")
            row.set_active(role == self.active_role)

    def _refresh_steps(self):
        state = self.states[self.active_role]
        current = (
            self.stack.currentIndex()
            if hasattr(self, "stack")
            else 0
        )
        completion = [
            state.get("before_result") is not None,
            state.get("before_result") is not None,
            state.get("save_false_result") is not None,
            state.get("retrain_result") is not None,
            state.get("after_result") is not None,
            (
                state.get("before_result") is not None
                and state.get("after_result") is not None
            ),
        ]
        for index, button in enumerate(
            self.step_buttons
        ):
            button.set_state(
                active=index == current,
                complete=bool(completion[index]),
            )

    def _on_step_clicked(self, index: int):
        self._set_step(index)

    def _can_open_step(
        self,
        index: int,
        *,
        silent: bool = False,
    ) -> bool:
        state = self.states[self.active_role]
        message = ""

        if index <= 0:
            return True
        if index in (1, 2):
            if state.get("before_result") is None:
                message = "Run Inference (Before) first."
        elif index == 3:
            if state.get("save_false_result") is None:
                message = (
                    "Save the unchecked false detections first."
                )
        elif index == 4:
            output = Path(
                str(state.get("output_model") or "")
            )
            if not output.is_file():
                message = "Retrain and save the new model first."
        elif index == 5:
            if (
                state.get("before_result") is None
                or state.get("after_result") is None
            ):
                message = (
                    "Complete both BEFORE and AFTER inference first."
                )

        if message and not silent:
            QMessageBox.information(
                self,
                "Retraining Workflow",
                message,
            )
        return not bool(message)

    def _set_step(
        self,
        index: int,
        *,
        force: bool = False,
    ):
        index = max(
            0,
            min(
                int(index),
                len(self.STEP_LABELS) - 1,
            ),
        )
        if not force and not self._can_open_step(index):
            return

        self.stack.setCurrentIndex(index)
        self.states[self.active_role]["step"] = index
        self.step_caption.setText(
            f"{index + 1} / {len(self.STEP_LABELS)} · "
            f"{self.STEP_LABELS[index]}"
        )
        self._refresh_steps()

        if index == 1:
            self._refresh_review()
        elif index == 2:
            self._refresh_save_false_summary()
        elif index == 3:
            self._refresh_retrain_summary()
        elif index == 4:
            self._refresh_after_summary()
        elif index == 5:
            self._refresh_compare()

    def _browse_model(self):
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Existing PatchCore Memory Bank",
            self.model_edit.text()
            or str(
                self._default_model_path(
                    self.active_role
                ).parent
            ),
            "PatchCore Model (*.pth);;All Files (*)",
        )
        if selected:
            self.model_edit.setText(
                str(Path(selected).resolve())
            )

    def _browse_good_folder(self):
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Held-out Good Folder",
            self.good_folder_edit.text()
            or str(
                self._default_good_folder(
                    self.active_role
                ).parent
            ),
        )
        if selected:
            self.good_folder_edit.setText(
                str(Path(selected).resolve())
            )

    def _browse_result_root(self):
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select / Create Retrain Result Folder",
            self.result_root_edit.text()
            or str(
                self._default_result_root(
                    self.active_role
                )
            ),
        )
        if selected:
            self.result_root_edit.setText(
                str(Path(selected).resolve())
            )
            state = self.states[self.active_role]
            if not state.get("retrain_result"):
                self.output_model_edit.setText(
                    str(
                        Path(selected)
                        / "models"
                        / (
                            f"{self._sku()}_"
                            f"{self.active_role}_"
                            "patchcore_retrained.pth"
                        )
                    )
                )

    def _add_detection_folder(self):
        selected = QFileDialog.getExistingDirectory(
            self,
            "Add Detection Patch Folder",
            str(self.media_path),
        )
        if not selected:
            return
        resolved = str(
            Path(selected).resolve()
        )
        current = [
            self.detection_list.item(index).text()
            for index in range(
                self.detection_list.count()
            )
        ]
        if resolved not in current:
            self.detection_list.addItem(resolved)

    def _remove_detection_folder(self):
        rows = sorted(
            {
                index.row()
                for index in self.detection_list.selectedIndexes()
            },
            reverse=True,
        )
        for row in rows:
            self.detection_list.takeItem(row)

    def _browse_output_model(self):
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save Retrained PatchCore Model",
            self.output_model_edit.text()
            or str(
                self._default_output_model(
                    self.active_role
                )
            ),
            "PatchCore Model (*.pth);;All Files (*)",
        )
        if selected:
            path = Path(selected)
            if path.suffix.lower() != ".pth":
                path = path.with_suffix(".pth")
            self.output_model_edit.setText(
                str(path.resolve())
            )

    def _validate_before(self) -> Optional[Dict[str, Any]]:
        self._store_active_state()
        state = self.states[self.active_role]

        if str(state.get("training_version")) != "v1":
            QMessageBox.warning(
                self,
                "Retraining",
                "The supplied retraining backend is PatchCore V1 only. "
                "DINOv2 Version-2 retraining must use a separate V2 workflow.",
            )
            return None

        model_path = Path(
            str(state.get("model_path") or "")
        )
        good_folder = Path(
            str(state.get("good_folder") or "")
        )
        detection_folders = [
            Path(path)
            for path in list(
                state.get("detection_folders") or []
            )
        ]
        result_root = Path(
            str(state.get("result_root") or "")
        )

        if not model_path.is_file():
            QMessageBox.warning(
                self,
                "Retraining",
                f"Select a valid PatchCore .pth model:\n{model_path}",
            )
            return None
        if not good_folder.is_dir():
            QMessageBox.warning(
                self,
                "Retraining",
                f"Select a valid held-out good folder:\n{good_folder}",
            )
            return None
        if not detection_folders:
            QMessageBox.warning(
                self,
                "Retraining",
                "Add at least one detection patch folder.",
            )
            return None
        missing = [
            path
            for path in detection_folders
            if not path.is_dir()
        ]
        if missing:
            QMessageBox.warning(
                self,
                "Retraining",
                "These detection folders do not exist:\n\n"
                + "\n".join(str(path) for path in missing),
            )
            return None

        result_root.mkdir(
            parents=True,
            exist_ok=True,
        )
        return {
            "bank_path": str(model_path.resolve()),
            "good_folder": str(good_folder.resolve()),
            "detection_folders": [
                str(path.resolve())
                for path in detection_folders
            ],
            "result_root": str(result_root.resolve()),
            "percentile": float(
                state.get("percentile", 99.0)
            ),
            "combination_mode": str(
                state.get("combination_mode") or "AND"
            ),
            "area_filter_enabled": bool(
                state.get("area_filter", False)
            ),
            "min_area_px": int(
                state.get("min_area_px", 9)
            ),
        }

    def _run_before(self):
        if self.is_running:
            return
        config = self._validate_before()
        if config is None:
            return

        result_subdir = (
            Path(config["result_root"]) / "before"
        )
        worker = InferenceWorker(
            self.session,
            bank_path=config["bank_path"],
            good_folder=config["good_folder"],
            detection_folders=config[
                "detection_folders"
            ],
            result_subdir=str(result_subdir),
            percentile=config["percentile"],
            combination_mode=config[
                "combination_mode"
            ],
            area_filter_enabled=config[
                "area_filter_enabled"
            ],
            min_area_px=config["min_area_px"],
            parent=self,
        )
        worker.finishedSignal.connect(
            self._before_finished
        )
        self._start_worker(
            worker,
            "Inference BEFORE",
        )

    def _before_finished(self, result):
        state = self.states[self.active_role]
        state["before_result"] = result
        state["true_defect_paths"] = []
        state["save_false_result"] = None
        state["retrain_result"] = None
        state["after_result"] = None
        self._finish_worker(
            True,
            (
                f"BEFORE inference complete: "
                f"{result.defective_patches}/"
                f"{result.total_patches} flagged."
            ),
        )
        self._refresh_role_rows()
        self._refresh_review()
        self._set_step(1, force=True)

    def _clear_review_grid(self):
        while self.review_grid.count():
            item = self.review_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.review_cards.clear()

    def _refresh_review(self):
        if not hasattr(self, "review_grid"):
            return
        self._clear_review_grid()

        state = self.states[self.active_role]
        result = state.get("before_result")
        if result is None:
            self.review_count_label.setText(
                "Run BEFORE inference first."
            )
            return

        flagged = [
            row
            for row in result.results
            if row.is_defective
        ]
        flagged.sort(
            key=lambda row: (
                row.source_image_key,
                row.row or 0,
                row.col or 0,
            )
        )

        limit = int(
            state.get("max_thumbnails", 300)
        )
        displayed = flagged[:limit]
        columns = 5

        for index, row in enumerate(displayed):
            card = ReviewPatchCard(
                row.path,
                row.score,
                parent=self.review_content,
            )
            card.changed.connect(
                self._review_changed
            )
            if str(row.path) in set(
                state.get("true_defect_paths") or []
            ):
                card.checkbox.setChecked(True)
            self.review_cards[
                str(row.path)
            ] = card
            self.review_grid.addWidget(
                card,
                index // columns,
                index % columns,
                Qt.AlignTop,
            )

        self.review_grid.setRowStretch(
            max(1, (len(displayed) // columns) + 1),
            1,
        )

        if len(flagged) > limit:
            self.log_box.appendPlainText(
                f"{len(flagged)} flagged patches found; "
                f"showing the first {limit}. Increase Max thumbnails "
                "in step 1 to review more."
            )
        self._update_review_count()

    def _review_changed(
        self,
        path: str,
        checked: bool,
    ):
        state = self.states[self.active_role]
        selected = set(
            state.get("true_defect_paths") or []
        )
        if checked:
            selected.add(str(path))
        else:
            selected.discard(str(path))
        state["true_defect_paths"] = sorted(selected)
        self._update_review_count()

    def _set_all_review(self, value: bool):
        for card in self.review_cards.values():
            card.checkbox.setChecked(value)
        self._update_review_count()

    def _update_review_count(self):
        total = len(self.review_cards)
        true_count = sum(
            1
            for card in self.review_cards.values()
            if card.is_true_defect()
        )
        false_count = total - true_count
        self.review_count_label.setText(
            f"{total} flagged patches · "
            f"{true_count} marked genuine · "
            f"{false_count} will be false detections"
        )
        self.false_count_label.setText(
            f"False detections selected: {false_count}"
        )

    def _false_paths(self) -> list[str]:
        return [
            path
            for path, card in self.review_cards.items()
            if not card.is_true_defect()
        ]

    def _refresh_save_false_summary(self):
        if not hasattr(self, "false_folder_edit"):
            return
        state = self.states[self.active_role]
        false_folder = (
            Path(
                str(
                    state.get("result_root")
                    or self._default_result_root(
                        self.active_role
                    )
                )
            )
            / "false"
        )
        self.false_folder_edit.setText(
            str(false_folder)
        )
        self.retrain_false_edit.setText(
            str(false_folder)
        )

        self._update_review_count()
        result = state.get("save_false_result")
        if result is None:
            self.save_false_summary.setText(
                "Not saved yet."
            )
        else:
            self.save_false_summary.setText(
                f"Saved {result.originals_saved} false-detection "
                f"original(s) + {result.augmented_saved} augmented "
                f"variant(s) to:\n{result.false_folder}"
            )

    def _save_false(self):
        if self.is_running:
            return

        false_paths = self._false_paths()
        if not self.review_cards:
            QMessageBox.warning(
                self,
                "Retraining",
                "Run BEFORE inference and review the flagged patches first.",
            )
            return
        if not false_paths:
            QMessageBox.warning(
                self,
                "Retraining",
                "Every displayed flagged patch is marked as a genuine defect. "
                "There are no unchecked false detections to save.",
            )
            return

        state = self.states[self.active_role]
        false_dir = (
            Path(
                str(
                    state.get("result_root")
                    or self._default_result_root(
                        self.active_role
                    )
                )
            )
            / "false"
        )

        worker = SaveFalseWorker(
            false_paths,
            str(false_dir),
            parent=self,
        )
        worker.finishedSignal.connect(
            self._save_false_finished
        )
        self._start_worker(
            worker,
            "Save False + Augment",
        )

    def _save_false_finished(self, result):
        state = self.states[self.active_role]
        state["save_false_result"] = result
        self._finish_worker(
            True,
            (
                f"Saved {result.originals_saved} originals + "
                f"{result.augmented_saved} augmented variants."
            ),
        )
        self._refresh_save_false_summary()
        self._refresh_role_rows()
        self._set_step(3, force=True)

    def _refresh_retrain_summary(self):
        if not hasattr(self, "retrain_summary"):
            return
        state = self.states[self.active_role]
        self.retrain_source_model_edit.setText(
            str(state.get("model_path") or "")
        )
        self.retrain_false_edit.setText(
            str(
                Path(
                    str(
                        state.get("result_root")
                        or self._default_result_root(
                            self.active_role
                        )
                    )
                )
                / "false"
            )
        )
        self.output_model_edit.setText(
            str(state.get("output_model") or "")
        )

        result = state.get("retrain_result")
        if result is None:
            self.retrain_summary.setText(
                "Retraining has not been run yet."
            )
        else:
            self.retrain_summary.setText(
                f"Retrained model: {result.output_model}\n"
                f"Images used: {result.images_used}    |    "
                f"Existing bank: {result.existing_bank_shape}    |    "
                f"New vectors: {result.new_vector_shape}    |    "
                f"Merged bank: {result.merged_bank_shape}"
            )

    def _run_retrain(self):
        if self.is_running:
            return
        self._store_active_state()
        state = self.states[self.active_role]

        source_model = Path(
            str(state.get("model_path") or "")
        )
        false_dir = (
            Path(
                str(
                    state.get("result_root")
                    or self._default_result_root(
                        self.active_role
                    )
                )
            )
            / "false"
        )
        output_model = Path(
            str(state.get("output_model") or "")
        )

        if not source_model.is_file():
            QMessageBox.warning(
                self,
                "Retraining",
                f"Current PatchCore model not found:\n{source_model}",
            )
            return
        if (
            not false_dir.is_dir()
            or not any(false_dir.iterdir())
        ):
            QMessageBox.warning(
                self,
                "Retraining",
                "Save false detections in step 3 before retraining.",
            )
            return
        if not str(output_model):
            QMessageBox.warning(
                self,
                "Retraining",
                "Choose the retrained model output path.",
            )
            return

        cap_text = str(
            state.get("max_bank_size", "")
        ).strip()
        max_bank_size = None
        if cap_text:
            try:
                max_bank_size = int(cap_text)
                if max_bank_size <= 0:
                    raise ValueError
            except ValueError:
                QMessageBox.warning(
                    self,
                    "Retraining",
                    "Memory bank cap must be a positive integer or blank.",
                )
                return

        worker = RetrainWorker(
            self.session,
            bank_path=str(source_model),
            false_dir=str(false_dir),
            output_path=str(output_model),
            max_bank_size=max_bank_size,
            include_augmented=bool(
                state.get("include_augmented", True)
            ),
            parent=self,
        )
        worker.finishedSignal.connect(
            self._retrain_finished
        )
        self._start_worker(
            worker,
            "Retrain Model",
        )

    def _retrain_finished(self, result):
        state = self.states[self.active_role]
        state["retrain_result"] = result
        state["output_model"] = str(
            result.output_model
        )
        self._finish_worker(
            True,
            f"Retrained model saved: {result.output_model}",
        )

        payload = {
            "sku_name": self._sku(),
            "role": self.active_role,
            "display_name": ROLE_LABELS[
                self.active_role
            ],
            "training_version": "v1",
            "pipeline": "patchcore_false_detection_retrain",
            "source_model_path": str(
                state.get("model_path") or ""
            ),
            "model_path": str(result.output_model),
            "false_folder": str(
                Path(
                    str(
                        state.get("result_root")
                        or self._default_result_root(
                            self.active_role
                        )
                    )
                )
                / "false"
            ),
            "images_used": int(result.images_used),
            "existing_bank_shape": list(
                result.existing_bank_shape
            ),
            "new_vector_shape": list(
                result.new_vector_shape
            ),
            "merged_bank_shape": list(
                result.merged_bank_shape
            ),
            "result_root": str(
                state.get("result_root") or ""
            ),
        }
        self.retrainSaved.emit(
            self.active_role,
            payload,
        )

        self._refresh_retrain_summary()
        self._refresh_after_summary()
        self._refresh_role_rows()
        self._set_step(4, force=True)

    def _refresh_after_summary(self):
        if not hasattr(self, "after_summary"):
            return
        state = self.states[self.active_role]
        self.after_model_edit.setText(
            str(state.get("output_model") or "")
        )
        self.after_good_edit.setText(
            str(state.get("good_folder") or "")
        )
        self.after_detection_edit.setText(
            "; ".join(
                str(path)
                for path in list(
                    state.get("detection_folders")
                    or []
                )
            )
        )
        self.after_output_edit.setText(
            str(
                Path(
                    str(
                        state.get("result_root")
                        or self._default_result_root(
                            self.active_role
                        )
                    )
                )
                / "after"
            )
        )

        result = state.get("after_result")
        if result is None:
            self.after_summary.setText(
                "Run AFTER inference after retraining."
            )
        else:
            self.after_summary.setText(
                f"AFTER inference: {result.defective_patches}/"
                f"{result.total_patches} patches flagged defective.\n"
                f"Results: {result.result_folder}"
            )

    def _run_after(self):
        if self.is_running:
            return
        self._store_active_state()
        state = self.states[self.active_role]

        output_model = Path(
            str(state.get("output_model") or "")
        )
        if not output_model.is_file():
            QMessageBox.warning(
                self,
                "Retraining",
                "Retrain and save the new model first.",
            )
            return

        config = self._validate_before()
        if config is None:
            return

        result_subdir = (
            Path(config["result_root"]) / "after"
        )
        worker = InferenceWorker(
            self.session,
            bank_path=str(output_model),
            good_folder=config["good_folder"],
            detection_folders=config[
                "detection_folders"
            ],
            result_subdir=str(result_subdir),
            percentile=config["percentile"],
            combination_mode=config[
                "combination_mode"
            ],
            area_filter_enabled=config[
                "area_filter_enabled"
            ],
            min_area_px=config["min_area_px"],
            parent=self,
        )
        worker.finishedSignal.connect(
            self._after_finished
        )
        self._start_worker(
            worker,
            "Inference AFTER",
        )

    def _after_finished(self, result):
        state = self.states[self.active_role]
        state["after_result"] = result
        self._finish_worker(
            True,
            (
                f"AFTER inference complete: "
                f"{result.defective_patches}/"
                f"{result.total_patches} flagged."
            ),
        )
        self._refresh_after_summary()
        self._refresh_compare()
        self._refresh_role_rows()
        self._set_step(5, force=True)

    def _refresh_compare(self):
        if not hasattr(self, "compare_source_combo"):
            return
        state = self.states[self.active_role]
        before = state.get("before_result")
        after = state.get("after_result")

        if before is None:
            self.before_metric.value_label.setText("—")  # type: ignore[attr-defined]
        else:
            self.before_metric.value_label.setText(  # type: ignore[attr-defined]
                f"{before.defective_patches}/"
                f"{before.total_patches}"
            )

        if after is None:
            self.after_metric.value_label.setText("—")  # type: ignore[attr-defined]
        else:
            self.after_metric.value_label.setText(  # type: ignore[attr-defined]
                f"{after.defective_patches}/"
                f"{after.total_patches}"
            )

        if before is not None and after is not None:
            delta = (
                after.defective_patches
                - before.defective_patches
            )
            self.delta_metric.value_label.setText(  # type: ignore[attr-defined]
                f"{delta:+d}"
            )
        else:
            self.delta_metric.value_label.setText("—")  # type: ignore[attr-defined]

        previous_key = self.compare_source_combo.currentText()
        keys = set()
        if before is not None:
            keys.update(before.stitched_paths.keys())
        if after is not None:
            keys.update(after.stitched_paths.keys())

        self.compare_source_combo.blockSignals(True)
        self.compare_source_combo.clear()
        self.compare_source_combo.addItems(
            sorted(keys)
        )
        if previous_key:
            index = self.compare_source_combo.findText(
                previous_key
            )
            if index >= 0:
                self.compare_source_combo.setCurrentIndex(
                    index
                )
        self.compare_source_combo.blockSignals(False)
        self._refresh_compare_images()

    def _refresh_compare_images(self):
        state = self.states[self.active_role]
        before = state.get("before_result")
        after = state.get("after_result")
        key = self.compare_source_combo.currentText()

        before_path = None
        after_path = None
        if before is not None and key:
            before_path = before.stitched_paths.get(key)
        if after is not None and key:
            after_path = after.stitched_paths.get(key)

        self.before_image.set_image_path(before_path)
        self.after_image.set_image_path(after_path)

    def _start_worker(
        self,
        worker,
        action_name: str,
    ):
        if self.is_running:
            return
        self.worker = worker
        self.running_action = action_name

        worker.statusSignal.connect(
            self._on_worker_status
        )
        worker.errorSignal.connect(
            self._worker_error
        )

        self._set_busy(True)
        self.status_label.setText(
            f"{action_name}..."
        )
        self._set_status_pill(
            "running",
            "RUNNING",
        )
        self.progress.setRange(0, 0)
        self.log_box.appendPlainText(
            f"\n{'=' * 72}\n{action_name}\n{'=' * 72}"
        )
        self.role_rows[self.active_role].set_state(
            "running",
            "Running",
        )
        worker.start()

    def _finish_worker(
        self,
        success: bool,
        message: str,
    ):
        self.progress.setRange(0, 100)
        self.progress.setValue(
            100 if success else 0
        )
        self.status_label.setText(message)
        self._set_status_pill(
            "done" if success else "failed",
            "COMPLETED" if success else "FAILED",
        )
        self.log_box.appendPlainText(message)
        self._set_busy(False)

        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.running_action = ""
        self._refresh_role_rows()

    def _worker_error(self, message: str):
        self._finish_worker(
            False,
            str(message),
        )
        self.role_rows[
            self.active_role
        ].set_state(
            "failed",
            "Failed",
        )
        QMessageBox.critical(
            self,
            "Retraining Error",
            str(message),
        )

    def _on_worker_status(self, message: str):
        text = str(message or "").strip()
        if not text:
            return
        self.log_box.appendPlainText(text)
        scroll = self.log_box.verticalScrollBar()
        scroll.setValue(scroll.maximum())
        self.status_label.setText(text[:115])

    def _set_busy(self, busy: bool):
        enabled = not busy
        for row in self.role_rows.values():
            row.setEnabled(enabled)

        for button in self.step_buttons:
            button.setEnabled(enabled)

        for widget in (
            self.back_button,
            self.help_button,
            self.model_browse_btn,
            self.good_browse_btn,
            self.result_browse_btn,
            self.add_detection_btn,
            self.remove_detection_btn,
            self.run_before_btn,
            self.mark_all_btn,
            self.mark_none_btn,
            self.save_false_btn,
            self.output_model_browse_btn,
            self.retrain_btn,
            self.run_after_btn,
        ):
            widget.setEnabled(enabled)

        self.model_edit.setEnabled(enabled)
        self.good_folder_edit.setEnabled(enabled)
        self.result_root_edit.setEnabled(enabled)
        self.detection_list.setEnabled(enabled)
        self.percentile_spin.setEnabled(enabled)
        self.mode_combo.setEnabled(enabled)
        self.area_filter_check.setEnabled(
            enabled and scipy_available()
        )
        self.min_area_spin.setEnabled(enabled)
        self.max_thumbs_spin.setEnabled(enabled)
        self.output_model_edit.setEnabled(enabled)
        self.max_bank_edit.setEnabled(enabled)
        self.include_aug_check.setEnabled(enabled)

    def open_output_folder(self):
        self._store_active_state()
        state = self.states[self.active_role]
        folder = Path(
            str(
                state.get("result_root")
                or self._default_result_root(
                    self.active_role
                )
            )
        )
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(
                    ["open", str(folder)]
                )
            else:
                subprocess.Popen(
                    ["xdg-open", str(folder)]
                )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Open Output Folder",
                str(exc),
            )
