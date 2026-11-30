from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QImageReader, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import calibration_logic as logic
from .calibration_worker import CalibrationDetectionWorker


ROLES = ("sidewall1", "sidewall2", "innerwall", "tread", "bead")
ROLE_LABELS = {
    "sidewall1": "Sidewall 1",
    "sidewall2": "Sidewall 2",
    "innerwall": "Inner Side",
    "tread": "Tread",
    "bead": "Bead",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_DISP_DIM = 16000
GRAB_PX = 8


def _safe_name(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return "unknown_sku"
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text).strip("._")
    return text or "unknown_sku"


class RoleCard(QFrame):
    selected = pyqtSignal(str)

    def __init__(self, role: str, parent=None):
        super().__init__(parent)
        self.role = role
        self._active = False
        self._state = "waiting"
        self.setObjectName("PxMmRoleCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(56)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 10, 7)
        lay.setSpacing(8)

        self.title = QLabel(ROLE_LABELS[role])
        self.title.setStyleSheet("font:700 9.5pt 'Segoe UI'; color:#571c86; border:none;")
        lay.addWidget(self.title, 1)

        self.status = QLabel("Not saved")
        self.status.setAlignment(Qt.AlignCenter)
        self.status.setFixedHeight(23)
        self.status.setMinimumWidth(76)
        lay.addWidget(self.status)
        self._refresh()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.isEnabled():
            self.selected.emit(self.role)
        super().mousePressEvent(event)

    def set_active(self, value: bool):
        self._active = bool(value)
        self._refresh()

    def set_state(self, state: str, text: str):
        self._state = state
        self.status.setText(text)
        self._refresh()

    def _refresh(self):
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
            f"QFrame#PxMmRoleCard{{background:{bg};border:1px solid {border};border-radius:10px;}}"
            "QFrame#PxMmRoleCard:hover{border:1px solid #8b53b4;background:#f8f3fc;}"
        )
        pill = {
            "done": ("#e8f6ed", "#26733a"),
            "running": ("#eaf3ff", "#246a9a"),
            "failed": ("#fff0ed", "#b43b2f"),
            "waiting": ("#f4eff8", "#7a6e86"),
        }.get(self._state, ("#f4eff8", "#7a6e86"))
        self.status.setStyleSheet(
            f"background:{pill[0]};color:{pill[1]};border:none;border-radius:11px;"
            "padding:0 6px;font:700 7.5pt 'Segoe UI';"
        )


class CalibrationCanvas(QWidget):
    """Large-image editor without keeping the full source image in GUI memory."""

    status = pyqtSignal(str)
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.resize(900, 500)

        self.scroll_area: Optional[QScrollArea] = None
        self.image_path = ""
        self.image_width = 0
        self.image_height = 0
        self._disp_scale = 1.0
        self._pixmap: Optional[QPixmap] = None

        self.detections: List[Dict[str, Any]] = []
        self.boundaries: List[float] = []
        self.mode = "drag"

        self.zoom = 1.0
        self.min_zoom = 0.02
        self.max_zoom = 40.0
        self._drag_bound = None
        self._add_start = None
        self._add_cur = None

    def clear(self):
        self.image_path = ""
        self.image_width = 0
        self.image_height = 0
        self._pixmap = None
        self.detections = []
        self.boundaries = []
        self.resize(900, 500)
        self.update()

    def set_image_path(self, path: str):
        path = str(path or "")
        self.image_path = path
        self.detections = []
        self.boundaries = []
        self._pixmap = None

        if not path or not Path(path).is_file():
            self.update()
            return

        reader = QImageReader(path)
        reader.setAutoTransform(True)
        size = reader.size()
        if not size.isValid():
            self.update()
            return

        self.image_width = int(size.width())
        self.image_height = int(size.height())
        scale = max(1.0, max(self.image_width, self.image_height) / float(MAX_DISP_DIM))
        self._disp_scale = scale
        target_w = max(1, int(self.image_width / scale))
        target_h = max(1, int(self.image_height / scale))
        reader.setScaledSize(reader.size().scaled(target_w, target_h, Qt.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            self.update()
            return

        self._pixmap = QPixmap.fromImage(image)
        self.fit_to_window()

    def _base_size(self):
        if self._pixmap is None:
            return 1, 1
        return self._pixmap.width(), self._pixmap.height()

    def img_to_w(self, x, y):
        return x / self._disp_scale * self.zoom, y / self._disp_scale * self.zoom

    def w_to_img(self, wx, wy):
        return wx / self.zoom * self._disp_scale, wy / self.zoom * self._disp_scale

    def _apply_zoom(self):
        bw, bh = self._base_size()
        self.resize(max(1, int(bw * self.zoom)), max(1, int(bh * self.zoom)))
        self.update()

    def set_zoom(self, value):
        self.zoom = max(self.min_zoom, min(self.max_zoom, float(value)))
        self._apply_zoom()

    def fit_to_window(self):
        if self._pixmap is None:
            return
        bw, bh = self._base_size()
        if self.scroll_area is not None:
            vp = self.scroll_area.viewport().size()
            vw, vh = max(1, vp.width() - 12), max(1, vp.height() - 12)
        else:
            vw, vh = max(1, self.width()), max(1, self.height())
        self.set_zoom(min(vw / bw, vh / bh))

    def zoom_to_point(self, new_zoom, anchor):
        if self._pixmap is None:
            return
        old = self.zoom
        base_x, base_y = anchor.x() / old, anchor.y() / old
        sa = self.scroll_area
        if sa is not None:
            hbar, vbar = sa.horizontalScrollBar(), sa.verticalScrollBar()
            rel_x = anchor.x() - hbar.value()
            rel_y = anchor.y() - vbar.value()
        self.set_zoom(new_zoom)
        if sa is not None:
            hbar.setValue(int(round(base_x * self.zoom - rel_x)))
            vbar.setValue(int(round(base_y * self.zoom - rel_y)))

    def set_detections(self, detections: List[Dict[str, Any]]):
        self.detections = [dict(d, enabled=True, manual=False) for d in detections]
        self.recompute_boundaries()
        self.changed.emit()
        self.update()

    def enabled_dets_sorted(self):
        return sorted(
            [d for d in self.detections if d.get("enabled", True)],
            key=logic.detection_center_x,
        )

    def recompute_boundaries(self):
        centers = [logic.detection_center_x(d) for d in self.enabled_dets_sorted()]
        self.boundaries = [(centers[i] + centers[i + 1]) / 2.0 for i in range(len(centers) - 1)]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        if self._pixmap is None:
            painter.setPen(QColor("#8a8192"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(self.rect(), Qt.AlignCenter, "Select a cropped strip image")
            return

        rect = event.rect()
        src = QRectF(rect.x() / self.zoom, rect.y() / self.zoom, rect.width() / self.zoom, rect.height() / self.zoom)
        painter.drawPixmap(QRectF(rect), self._pixmap, src)
        H = self.height()

        for det in self.detections:
            x1, y1, x2, y2 = det["bbox"]
            sx1, sy1 = self.img_to_w(x1, y1)
            sx2, sy2 = self.img_to_w(x2, y2)
            if not det.get("enabled", True):
                painter.setPen(QPen(QColor(130, 130, 130), 2, Qt.DashLine))
                painter.drawRect(QRectF(sx1, sy1, sx2 - sx1, sy2 - sy1))
                continue

            painter.setPen(QPen(QColor(29, 157, 85), 2, Qt.DotLine))
            painter.drawRect(QRectF(sx1, sy1, sx2 - sx1, sy2 - sy1))
            if det.get("width_line") is not None:
                self._draw_caliper(painter, det["width_line"], det.get("width_px", 0.0), QColor(0, 155, 205), "W")
            if det.get("height_line") is not None:
                self._draw_caliper(painter, det["height_line"], det.get("height_px", 0.0), QColor(230, 110, 0), "H")

        if self._add_start is not None and self._add_cur is not None:
            ax1, ay1 = self.img_to_w(*self._add_start)
            ax2, ay2 = self.img_to_w(*self._add_cur)
            painter.setPen(QPen(QColor(65, 120, 225), 2, Qt.DashLine))
            painter.drawRect(QRectF(ax1, ay1, ax2 - ax1, ay2 - ay1))

        painter.setPen(QPen(QColor(205, 76, 138), 2))
        for bx in self.boundaries:
            sx = self.img_to_w(bx, 0)[0]
            painter.drawLine(int(sx), 0, int(sx), H)

    def _draw_caliper(self, painter, line, px_len, color, letter):
        (x1, y1), (x2, y2) = line
        sx1, sy1 = self.img_to_w(x1, y1)
        sx2, sy2 = self.img_to_w(x2, y2)
        painter.setPen(QPen(color, 2))
        painter.drawLine(int(sx1), int(sy1), int(sx2), int(sy2))
        dx, dy = sx2 - sx1, sy2 - sy1
        length = float(np.hypot(dx, dy)) or 1.0
        px_perp, py_perp = -dy / length, dx / length
        tick = 7
        for cx, cy in ((sx1, sy1), (sx2, sy2)):
            painter.drawLine(
                int(cx - px_perp * tick), int(cy - py_perp * tick),
                int(cx + px_perp * tick), int(cy + py_perp * tick),
            )
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        mx = (sx1 + sx2) / 2 + px_perp * 13
        my = (sy1 + sy2) / 2 + py_perp * 13
        painter.drawText(int(mx), int(my), f"{letter} {px_len:.0f}px")

    def wheelEvent(self, event):
        if self._pixmap is not None and (event.modifiers() & Qt.ControlModifier):
            factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
            self.zoom_to_point(self.zoom * factor, event.pos())
            event.accept()
            return
        event.ignore()

    def mouseDoubleClickEvent(self, _event):
        self.fit_to_window()

    def mousePressEvent(self, event):
        if self._pixmap is None or event.button() != Qt.LeftButton:
            return
        ix, iy = self.w_to_img(event.x(), event.y())
        if self.mode == "reject":
            self._toggle_detection_at(ix, iy)
        elif self.mode == "add":
            self._add_start = (ix, iy)
            self._add_cur = (ix, iy)
        elif self.mode == "drag":
            self._drag_bound = self._boundary_near(event.x())
        self.update()

    def mouseMoveEvent(self, event):
        if self._add_start is not None:
            self._add_cur = self.w_to_img(event.x(), event.y())
            self.update()
            return
        if self._drag_bound is not None:
            self._drag_boundary_to(event.x())
            self.update()
            return
        if self.mode == "drag" and self._pixmap is not None:
            self.setCursor(Qt.SizeHorCursor if self._boundary_near(event.x()) is not None else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if self._add_start is not None:
            self._finish_add()
            self._add_start = None
            self._add_cur = None
            self.update()
        if self._drag_bound is not None:
            self._drag_bound = None
            self.changed.emit()

    def _toggle_detection_at(self, ix, iy):
        for det in self.detections:
            x1, y1, x2, y2 = det["bbox"]
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                det["enabled"] = not det.get("enabled", True)
                self.recompute_boundaries()
                self.changed.emit()
                self.status.emit("Detection enabled" if det["enabled"] else "Detection rejected")
                return

    def _finish_add(self):
        (x1, y1), (x2, y2) = self._add_start, self._add_cur
        x1, x2 = sorted((max(0.0, x1), min(float(self.image_width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(self.image_height), y2)))
        w_px, h_px = x2 - x1, y2 - y1
        if w_px < 3 or h_px < 3:
            return
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        self.detections.append(
            {
                "bbox": [x1, y1, x2, y2],
                "score": 1.0,
                "class_id": 0,
                "class_name": "manual",
                "width_px": float(w_px),
                "height_px": float(h_px),
                "width_line": [[x1, cy], [x2, cy]],
                "height_line": [[cx, y1], [cx, y2]],
                "area_px": float(w_px * h_px),
                "enabled": True,
                "manual": True,
            }
        )
        self.recompute_boundaries()
        self.changed.emit()
        self.status.emit(f"Added manual sticker ({w_px:.0f} x {h_px:.0f}px)")

    def _boundary_near(self, widget_x):
        best, best_dist = None, GRAB_PX
        for i, bx in enumerate(self.boundaries):
            sx = self.img_to_w(bx, 0)[0]
            dist = abs(sx - widget_x)
            if dist < best_dist:
                best, best_dist = i, dist
        return best

    def _drag_boundary_to(self, widget_x):
        i = self._drag_bound
        if i is None:
            return
        centers = [logic.detection_center_x(d) for d in self.enabled_dets_sorted()]
        if i + 1 >= len(centers):
            return
        ix = self.w_to_img(widget_x, 0)[0]
        lo, hi = centers[i] + 1.0, centers[i + 1] - 1.0
        self.boundaries[i] = float(min(max(ix, lo), hi))


class PxMmCalibrationPage(QWidget):
    calibrationSaved = pyqtSignal(str, dict)
    continueRequested = pyqtSignal()

    def __init__(
        self,
        *,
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
        self.worker: Optional[CalibrationDetectionWorker] = None
        self.model_path = ""
        self._labels: List[str] = []
        self._suppress_table = False
        self.states: Dict[str, Dict[str, Any]] = {role: {} for role in ROLES}
        self.role_cards: Dict[str, RoleCard] = {}
        self._build_ui()
        self.refresh_context()

    @property
    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _sku(self) -> str:
        if callable(self.sku_name_provider):
            try:
                return _safe_name(self.sku_name_provider())
            except Exception:
                pass
        return "unknown_sku"

    def _output_path(self, role: str) -> Path:
        sku = self._sku()
        return (
            self.media_path
            / "px_mm_calibration"
            / sku
            / role
            / f"{sku}_{role}_px_mm_calibration.json"
        ).resolve()

    def _crop_summary_path(self, role: str) -> Path:
        return (
            self.media_path
            / "cropping"
            / self._sku()
            / role
            / f"{role}_crop_resize_summary.json"
        ).resolve()

    def _default_cropped_image(self, role: str) -> str:
        summary_path = self._crop_summary_path(role)
        folders: List[Path] = []
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                folder_text = str(payload.get("cropped_images_folder") or "").strip()
                if folder_text:
                    folders.append(Path(folder_text))
            except Exception:
                pass
        folders.append(summary_path.parent / "cropped_images")

        candidates: List[Path] = []
        for folder in folders:
            if not folder.is_dir():
                continue
            candidates.extend(
                path for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        if not candidates:
            return ""
        candidates.sort(key=lambda p: (p.stat().st_mtime, p.name.lower()), reverse=True)
        return str(candidates[0].resolve())

    def _make_button(self, text: str, variant: str = "secondary") -> QPushButton:
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.setMinimumHeight(36)
        if variant == "primary":
            bg, hover, fg, border = "#571c86", "#6b2aa3", "#ffffff", "none"
        elif variant == "success":
            bg, hover, fg, border = "#1f9d55", "#18854a", "#ffffff", "none"
        else:
            bg, hover, fg, border = "#ffffff", "#faf7fd", "#571c86", "1px solid #d7cae7"
        button.setStyleSheet(
            f"QPushButton{{background:{bg};color:{fg};border:{border};border-radius:18px;"
            "padding:0 15px;font:700 9pt 'Segoe UI';}"
            f"QPushButton:hover{{background:{hover};}}"
            "QPushButton:disabled{background:#ece7f1;color:#aaa0b1;border:1px solid #e3dce8;}"
        )
        return button

    def _make_edit(self, read_only=False) -> QLineEdit:
        edit = QLineEdit()
        edit.setReadOnly(read_only)
        edit.setMinimumHeight(34)
        edit.setStyleSheet(
            "QLineEdit{background:#fff;color:#4c4353;border:1px solid #ddd3e5;"
            "border-radius:8px;padding:0 10px;font:500 8.8pt 'Segoe UI';}"
            "QLineEdit:read-only{background:#fbfafc;color:#64596d;}"
        )
        return edit

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        card = QFrame()
        card.setObjectName("PxMmPageCard")
        card.setStyleSheet(
            "QFrame#PxMmPageCard{background:#ffffff;border:1px solid #e5dcea;border-radius:14px;}"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 13, 16, 13)
        lay.setSpacing(9)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("PX / MM Calibration")
        title.setStyleSheet("font:700 15pt 'Segoe UI';color:#571c86;border:none;")
        subtitle = QLabel("Detect reference stickers on the cropped strip and save side-wise pixel-to-mm calibration.")
        subtitle.setStyleSheet("font:500 8.6pt 'Segoe UI';color:#7d7186;border:none;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        self.help_btn = self._make_button("Help", "secondary")
        self.help_btn.clicked.connect(self._show_help)
        header.addWidget(self.help_btn, 0, Qt.AlignTop)
        lay.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(11)

        sidebar = QFrame()
        sidebar.setObjectName("PxMmSideCard")
        sidebar.setFixedWidth(230)
        sidebar.setStyleSheet(
            "QFrame#PxMmSideCard{background:#fbf9fc;border:1px solid #e7dfea;border-radius:12px;}"
        )
        side_l = QVBoxLayout(sidebar)
        side_l.setContentsMargins(9, 9, 9, 9)
        side_l.setSpacing(7)
        side_title = QLabel("Inspection Views")
        side_title.setStyleSheet("font:700 9.5pt 'Segoe UI';color:#571c86;border:none;")
        side_l.addWidget(side_title)
        for role in ROLES:
            role_card = RoleCard(role, self)
            role_card.selected.connect(self.set_active_role)
            self.role_cards[role] = role_card
            side_l.addWidget(role_card)
        side_l.addStretch(1)
        content.addWidget(sidebar)

        main = QFrame()
        main.setObjectName("PxMmMainCard")
        main.setStyleSheet(
            "QFrame#PxMmMainCard{background:#fbfafc;border:1px solid #e7dfea;border-radius:12px;}"
        )
        main_l = QVBoxLayout(main)
        main_l.setContentsMargins(11, 10, 11, 10)
        main_l.setSpacing(7)

        active_row = QHBoxLayout()
        self.active_title = QLabel("Sidewall 1 Calibration")
        self.active_title.setStyleSheet("font:700 10.5pt 'Segoe UI';color:#571c86;border:none;")
        active_row.addWidget(self.active_title)
        active_row.addStretch(1)
        self.status_pill = QLabel("READY")
        self.status_pill.setAlignment(Qt.AlignCenter)
        self.status_pill.setFixedHeight(24)
        self.status_pill.setStyleSheet(
            "background:#f4eff8;color:#7a6e86;border:none;border-radius:12px;"
            "padding:0 9px;font:700 7.6pt 'Segoe UI';"
        )
        active_row.addWidget(self.status_pill)
        main_l.addLayout(active_row)

        inputs = QFrame()
        inputs.setStyleSheet("QFrame{background:#fff;border:1px solid #e6deeb;border-radius:10px;}")
        grid = QGridLayout(inputs)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        self.image_edit = self._make_edit()
        self.model_edit = self._make_edit()
        self.output_edit = self._make_edit(read_only=True)
        self.image_browse = self._make_button("Browse", "secondary")
        self.model_browse = self._make_button("Browse", "secondary")
        self.image_browse.setFixedWidth(82)
        self.model_browse.setFixedWidth(82)
        self.image_browse.clicked.connect(self._browse_image)
        self.model_browse.clicked.connect(self._browse_model)

        for row, (label_text, edit, button) in enumerate(
            [
                ("Cropped Image", self.image_edit, self.image_browse),
                ("Sticker Model (.pt)", self.model_edit, self.model_browse),
                ("Output JSON", self.output_edit, None),
            ]
        ):
            label = QLabel(label_text)
            label.setStyleSheet("font:700 8.4pt 'Segoe UI';color:#571c86;border:none;")
            grid.addWidget(label, row, 0)
            grid.addWidget(edit, row, 1)
            if button is not None:
                grid.addWidget(button, row, 2)

        settings_label = QLabel("Calibration Settings")
        settings_label.setStyleSheet("font:700 8.4pt 'Segoe UI';color:#571c86;border:none;")
        grid.addWidget(settings_label, 3, 0)

        settings = QWidget()
        settings_l = QHBoxLayout(settings)
        settings_l.setContentsMargins(0, 0, 0, 0)
        settings_l.setSpacing(7)

        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.01, 1000.0)
        self.width_spin.setDecimals(3)
        self.width_spin.setValue(6.0)
        self.width_spin.setPrefix("W: ")
        self.width_spin.setSuffix(" mm")
        self.width_spin.setFixedWidth(120)

        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.01, 1000.0)
        self.height_spin.setDecimals(3)
        self.height_spin.setValue(6.0)
        self.height_spin.setPrefix("H: ")
        self.height_spin.setSuffix(" mm")
        self.height_spin.setFixedWidth(120)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setPrefix("Conf: ")
        self.conf_spin.setFixedWidth(112)

        self.basis_combo = QComboBox()
        self.basis_combo.addItem("Both", "both")
        self.basis_combo.addItem("Width", "width")
        self.basis_combo.addItem("Height", "height")
        self.basis_combo.setFixedWidth(105)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Drag Boundary", "drag")
        self.mode_combo.addItem("Reject Detection", "reject")
        self.mode_combo.addItem("Add Detection", "add")
        # Give the edit-mode selector enough space for the full option text plus
        # the combo-box arrow/padding used by the Apollo theme.
        self.mode_combo.setFixedWidth(185)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)

        for widget in (self.width_spin, self.height_spin, self.conf_spin, self.basis_combo, self.mode_combo):
            widget.setMinimumHeight(34)
            settings_l.addWidget(widget)
        settings_l.addStretch(1)
        grid.addWidget(settings, 3, 1, 1, 2)

        main_l.addWidget(inputs)

        tool_row = QHBoxLayout()
        self.zoom_out_btn = self._make_button("−", "secondary")
        self.zoom_in_btn = self._make_button("+", "secondary")
        self.fit_btn = self._make_button("Fit", "secondary")
        self.reset_btn = self._make_button("100%", "secondary")
        for button in (self.zoom_out_btn, self.zoom_in_btn, self.fit_btn, self.reset_btn):
            button.setFixedWidth(62)
            tool_row.addWidget(button)
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.zoom * 0.8))
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.set_zoom(self.canvas.zoom * 1.25))
        self.fit_btn.clicked.connect(self.canvas.fit_to_window if hasattr(self, "canvas") else lambda: None)
        self.reset_btn.clicked.connect(lambda: self.canvas.set_zoom(1.0))
        tool_row.addStretch(1)

        self.run_btn = self._make_button("Run Detection", "primary")
        self.run_all_btn = self._make_button("Calibrate All 5 Sides", "success")
        self.run_btn.clicked.connect(self.run_active)
        self.run_all_btn.clicked.connect(self.run_all)
        tool_row.addWidget(self.run_all_btn)
        tool_row.addWidget(self.run_btn)
        main_l.addLayout(tool_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setMinimumHeight(260)
        self.scroll.setStyleSheet(
            "QScrollArea{background:#ffffff;border:1px solid #dfd6e8;border-radius:10px;}"
        )
        self.canvas = CalibrationCanvas()
        self.canvas.scroll_area = self.scroll
        self.canvas.status.connect(self._set_status)
        self.canvas.changed.connect(self._refresh_table)
        self.scroll.setWidget(self.canvas)
        main_l.addWidget(self.scroll, 1)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Label", "X center", "W px", "H px", "mm/px W", "mm/px H"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(145)
        self.table.setMaximumHeight(190)
        self.table.setStyleSheet(
            "QTableWidget{background:#fff;border:1px solid #dfd6ea;border-radius:9px;gridline-color:#ece5f4;}"
            "QHeaderView::section{background:#f3edf9;color:#571c86;border:none;border-bottom:1px solid #ddd3ea;"
            "padding:6px;font:700 8.2pt 'Segoe UI';}"
        )
        self.table.itemChanged.connect(self._label_edited)
        main_l.addWidget(self.table)

        status_row = QHBoxLayout()
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("font:600 8.3pt 'Segoe UI';color:#6d6375;border:none;")
        status_row.addWidget(self.status_label, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setFixedHeight(9)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setStyleSheet(
            "QProgressBar{background:#eee9f5;border:none;border-radius:4px;}"
            "QProgressBar::chunk{background:#571c86;border-radius:4px;}"
        )
        status_row.addWidget(self.progress)
        main_l.addLayout(status_row)

        actions = QHBoxLayout()
        self.open_output_btn = self._make_button("Open Output Folder", "secondary")
        self.open_output_btn.clicked.connect(self.open_output_folder)
        actions.addWidget(self.open_output_btn)
        actions.addStretch(1)
        self.save_btn = self._make_button("Save Calibration", "primary")
        self.next_btn = self._make_button("Next: Patch Creation", "secondary")
        self.save_btn.clicked.connect(self.save_active)
        self.next_btn.clicked.connect(self.continueRequested.emit)
        actions.addWidget(self.save_btn)
        actions.addWidget(self.next_btn)
        main_l.addLayout(actions)

        content.addWidget(main, 1)
        lay.addLayout(content, 1)
        root.addWidget(card, 1)

        # Now that canvas exists, connect toolbar methods that reference it.
        try:
            self.fit_btn.clicked.disconnect()
        except Exception:
            pass
        self.fit_btn.clicked.connect(self.canvas.fit_to_window)

    def _show_help(self):
        QMessageBox.information(
            self,
            "PX / MM Calibration Help",
            "1. The latest cropped strip is selected automatically for each inspection view.\n"
            "2. Select the YOLO segmentation model used to detect the calibration stickers.\n"
            "3. Run Detection. Green boxes are accepted detections.\n"
            "4. Edit if required: Drag Boundary, Reject Detection, or Add Detection.\n"
            "5. Double-click a table label to rename a segment.\n"
            "6. Save Calibration to store width_mm_per_px and height_mm_per_px for the side.\n\n"
            "Ctrl + mouse wheel zooms to the cursor. Double-click the image to fit it.",
        )

    def _set_status(self, text: str, state: str = "ready"):
        self.status_label.setText(str(text))
        palettes = {
            "ready": ("#f4eff8", "#7a6e86", "READY"),
            "running": ("#eaf3ff", "#246a9a", "RUNNING"),
            "done": ("#e8f6ed", "#26733a", "SAVED"),
            "failed": ("#fff0ed", "#b43b2f", "FAILED"),
        }
        bg, fg, label = palettes.get(state, palettes["ready"])
        self.status_pill.setText(label)
        self.status_pill.setStyleSheet(
            f"background:{bg};color:{fg};border:none;border-radius:12px;padding:0 9px;"
            "font:700 7.6pt 'Segoe UI';"
        )

    def _mode_changed(self):
        self.canvas.mode = str(self.mode_combo.currentData() or "drag")

    def _browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Cropped Strip Image",
            self.image_edit.text() or str(self.media_path),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if path:
            self.image_edit.setText(str(Path(path).resolve()))
            self.canvas.set_image_path(path)
            self.states[self.active_role]["image_path"] = str(Path(path).resolve())

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Sticker Detection Model",
            self.model_edit.text() or str(self.project_root),
            "PyTorch Model (*.pt);;All Files (*)",
        )
        if path:
            self.model_path = str(Path(path).resolve())
            self.model_edit.setText(self.model_path)

    def set_active_role(self, role: str):
        if role not in ROLES or self.is_running:
            return
        self._store_active_state()
        self.active_role = role
        self._labels = []
        for key, card in self.role_cards.items():
            card.set_active(key == role)
        self._load_active_state()

    def _store_active_state(self):
        if not hasattr(self, "image_edit"):
            return
        state = self.states.setdefault(self.active_role, {})
        state["image_path"] = self.image_edit.text().strip()
        state["output_path"] = self.output_edit.text().strip()
        state["detections"] = [dict(d) for d in self.canvas.detections]
        state["boundaries"] = list(self.canvas.boundaries)
        state["labels"] = list(self._labels)
        self.model_path = self.model_edit.text().strip()

    def _load_active_state(self):
        role = self.active_role
        state = self.states.setdefault(role, {})
        image_path = str(state.get("image_path") or self._default_cropped_image(role))
        output_path = str(state.get("output_path") or self._output_path(role))
        state["image_path"] = image_path
        state["output_path"] = output_path

        self.active_title.setText(f"{ROLE_LABELS[role]} Calibration")
        self.image_edit.setText(image_path)
        self.model_edit.setText(self.model_path)
        self.output_edit.setText(output_path)
        self.canvas.set_image_path(image_path)
        if state.get("detections"):
            self.canvas.detections = [dict(d) for d in state["detections"]]
            self.canvas.boundaries = list(state.get("boundaries") or [])
            self._labels = list(state.get("labels") or [])
            self.canvas.update()
        else:
            self._labels = []
        self._refresh_table()

    def refresh_context(self):
        for role in ROLES:
            state = self.states.setdefault(role, {})
            default_image = self._default_cropped_image(role)
            if default_image and (not state.get("image_path") or not Path(str(state.get("image_path"))).is_file()):
                state["image_path"] = default_image
            state["output_path"] = str(self._output_path(role))
            self.role_cards[role].set_state(
                "done" if self._output_path(role).is_file() else "waiting",
                "Saved" if self._output_path(role).is_file() else "Not saved",
            )
            self.role_cards[role].set_active(role == self.active_role)
        self._load_active_state()

    def reset_for_sku(self, _sku_name: str = ""):
        self.states = {role: {} for role in ROLES}
        self._labels = []
        self.canvas.clear()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_status("Ready")
        self.refresh_context()

    def _validate_model_and_image(self, role: str, image_path: str) -> bool:
        model_path = Path(self.model_edit.text().strip())
        if not model_path.is_file():
            QMessageBox.warning(self, "PX / MM Calibration", "Select a valid sticker YOLO model (.pt).")
            return False
        if not Path(image_path).is_file():
            QMessageBox.warning(
                self,
                "PX / MM Calibration",
                f"Cropped image for {ROLE_LABELS[role]} was not found.\n\n{image_path}",
            )
            return False
        return True

    def _job(self, role: str) -> Dict[str, str]:
        state = self.states.setdefault(role, {})
        image_path = str(state.get("image_path") or self._default_cropped_image(role))
        return {
            "role": role,
            "image_path": image_path,
            "output_path": str(self._output_path(role)),
        }

    def run_active(self):
        if self.is_running:
            return
        self._store_active_state()
        role = self.active_role
        job = self._job(role)
        if not self._validate_model_and_image(role, job["image_path"]):
            return
        self._start_worker([job], auto_save=False)

    def run_all(self):
        if self.is_running:
            return
        self._store_active_state()
        model_path = Path(self.model_edit.text().strip())
        if not model_path.is_file():
            QMessageBox.warning(self, "PX / MM Calibration", "Select a valid sticker YOLO model (.pt).")
            return
        jobs = [self._job(role) for role in ROLES]
        missing = [ROLE_LABELS[job["role"]] for job in jobs if not Path(job["image_path"]).is_file()]
        if missing:
            QMessageBox.warning(
                self,
                "PX / MM Calibration",
                "Cropped images are missing for:\n\n" + "\n".join(missing),
            )
            return
        reply = QMessageBox.question(
            self,
            "Calibrate All 5 Sides",
            "Run automatic sticker detection and save calibration JSON for all five sides?\n\n"
            "You can still open any side afterwards, review detections, edit boundaries, and save it again.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return
        self._start_worker(jobs, auto_save=True)

    def _start_worker(self, jobs: List[Dict], auto_save: bool):
        self.model_path = self.model_edit.text().strip()
        self.worker = CalibrationDetectionWorker(
            jobs=jobs,
            model_path=self.model_path,
            confidence=self.conf_spin.value(),
            sticker_width_mm=self.width_spin.value(),
            sticker_height_mm=self.height_spin.value(),
            basis=str(self.basis_combo.currentData() or "both"),
            auto_save=auto_save,
            parent=self,
        )
        self.worker.statusSignal.connect(lambda msg: self._set_status(msg, "running"))
        self.worker.progressSignal.connect(self._on_progress)
        self.worker.roleFinished.connect(self._role_finished)
        self.worker.errorSignal.connect(self._worker_error)
        self.worker.allFinished.connect(self._all_finished)
        self.progress.setRange(0, 0)
        self._set_controls(False)
        for job in jobs:
            self.role_cards[job["role"]].set_state("running", "Running")
        self._set_status("Calibration running...", "running")
        self.worker.start()

    def _on_progress(self, role: str, n: int, total: int):
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(n)
        self._set_status(f"{ROLE_LABELS.get(role, role)}: tile {n}/{total}", "running")

    def _role_finished(self, role: str, payload: Dict[str, Any]):
        state = self.states.setdefault(role, {})
        state["image_path"] = str(payload.get("image_path") or state.get("image_path") or "")
        state["detections"] = [dict(d) for d in payload.get("detections") or []]
        state["boundaries"] = []
        state["labels"] = []

        if payload.get("saved"):
            asset = self._asset_payload(role, payload.get("calibration") or {})
            self.role_cards[role].set_state("done", "Saved")
            self.calibrationSaved.emit(role, asset)
        else:
            self.role_cards[role].set_state("waiting", f"{len(state['detections'])} found")

        if role == self.active_role:
            self.image_edit.setText(state["image_path"])
            self.canvas.set_image_path(state["image_path"])
            self.canvas.set_detections(state["detections"])
            self._labels = []
            self._refresh_table()

    def _worker_error(self, role: str, message: str):
        if role in self.role_cards:
            self.role_cards[role].set_state("failed", "Failed")
        self._set_status(message, "failed")

    def _all_finished(self, results: Dict[str, Dict]):
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self._set_controls(True)
        saved = sum(1 for item in results.values() if item.get("saved"))
        failed = sum(1 for item in results.values() if item.get("error"))
        self._set_status(f"Calibration complete: {saved} saved, {failed} failed", "done" if failed == 0 else "failed")
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.refresh_context()
        if len(results) > 1:
            QMessageBox.information(
                self,
                "PX / MM Calibration",
                f"All-side calibration finished.\n\nSaved: {saved}\nFailed: {failed}",
            )

    def _set_controls(self, enabled: bool):
        for widget in (
            self.image_edit,
            self.model_edit,
            self.image_browse,
            self.model_browse,
            self.width_spin,
            self.height_spin,
            self.conf_spin,
            self.basis_combo,
            self.mode_combo,
            self.run_btn,
            self.run_all_btn,
            self.save_btn,
            self.next_btn,
        ):
            widget.setEnabled(enabled)
        for card in self.role_cards.values():
            card.setEnabled(enabled)

    def _basis(self) -> str:
        return str(self.basis_combo.currentData() or "both")

    def _current_calibration(self) -> Optional[Dict[str, Any]]:
        detections = self.canvas.enabled_dets_sorted()
        if not detections or self.canvas.image_width <= 0:
            return None
        boundaries = self.canvas.boundaries if len(self.canvas.boundaries) == len(detections) - 1 else None
        labels = self._labels if self._labels and len(self._labels) == len(detections) else None
        try:
            calibration = logic.build_calibration(
                detections,
                image_width=self.canvas.image_width,
                sticker_width_mm=self.width_spin.value(),
                sticker_height_mm=self.height_spin.value(),
                basis=self._basis(),
                labels=labels,
                boundary_lines=boundaries,
            )
        except ValueError:
            return None
        calibration.update(
            {
                "sku_name": self._sku(),
                "role": self.active_role,
                "source_image": self.image_edit.text().strip(),
                "model_path": self.model_edit.text().strip(),
                "detection_confidence": self.conf_spin.value(),
            }
        )
        return calibration

    def _refresh_table(self):
        if not hasattr(self, "table"):
            return
        calibration = self._current_calibration()
        self._suppress_table = True
        self.table.setRowCount(0)
        if calibration:
            segments = calibration.get("segments") or []
            self.table.setRowCount(len(segments))
            for row, seg in enumerate(segments):
                values = [
                    str(seg.get("label") or f"Segment {row + 1}"),
                    f"{float(seg.get('sticker_center_x_px', 0.0)):.0f}",
                    f"{float(seg.get('sticker_width_px', 0.0)):.1f}",
                    f"{float(seg.get('sticker_height_px', 0.0)):.1f}",
                    f"{float(seg.get('width_mm_per_px', 0.0)):.6f}",
                    f"{float(seg.get('height_mm_per_px', 0.0)):.6f}",
                ]
                flagged = bool(seg.get("flags"))
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if col != 0:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if flagged:
                        item.setForeground(QColor("#c97908"))
                    self.table.setItem(row, col, item)
        self._suppress_table = False
        self.canvas.update()

    def _label_edited(self, item: QTableWidgetItem):
        if self._suppress_table or item.column() != 0:
            return
        n = len(self.canvas.enabled_dets_sorted())
        if not self._labels or len(self._labels) != n:
            self._labels = ["" for _ in range(n)]
        if item.row() < n:
            self._labels[item.row()] = item.text().strip()
        self.states[self.active_role]["labels"] = list(self._labels)

    def _asset_payload(self, role: str, calibration: Dict[str, Any]) -> Dict[str, Any]:
        path = self._output_path(role)
        return {
            "sku_name": self._sku(),
            "role": role,
            "display_name": ROLE_LABELS[role],
            "calibration_json_path": str(path),
            "source_image": str(calibration.get("source_image") or self.states.get(role, {}).get("image_path") or ""),
            "model_path": str(calibration.get("model_path") or self.model_path),
            "detection_count": int(calibration.get("detection_count", 0) or 0),
            "sticker_width_mm": float(calibration.get("sticker_width_mm", self.width_spin.value())),
            "sticker_height_mm": float(calibration.get("sticker_height_mm", self.height_spin.value())),
            "basis": str(calibration.get("basis") or self._basis()),
            "segments": list(calibration.get("segments") or []),
        }

    def save_active(self):
        calibration = self._current_calibration()
        if calibration is None:
            QMessageBox.warning(
                self,
                "PX / MM Calibration",
                "Run detection and keep at least one usable sticker before saving.",
            )
            return
        path = self._output_path(self.active_role)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            logic.save_calibration(calibration, str(path))
        except Exception as exc:
            QMessageBox.critical(self, "PX / MM Calibration", f"Unable to save calibration:\n\n{exc}")
            return
        asset = self._asset_payload(self.active_role, calibration)
        self.states[self.active_role]["output_path"] = str(path)
        self.role_cards[self.active_role].set_state("done", "Saved")
        self.calibrationSaved.emit(self.active_role, asset)
        self._set_status(f"Saved: {path}", "done")
        QMessageBox.information(self, "PX / MM Calibration", f"Calibration saved:\n\n{path}")

    def get_calibration_assets(self) -> Dict[str, Dict[str, Any]]:
        assets: Dict[str, Dict[str, Any]] = {}
        for role in ROLES:
            path = self._output_path(role)
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                payload = {}
            assets[role] = self._asset_payload(role, payload)
        return assets

    def open_output_folder(self):
        folder = self._output_path(self.active_role).parent
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif os.uname().sysname == "Darwin":
                os.system(f'open "{folder}"')
            else:
                os.system(f'xdg-open "{folder}" >/dev/null 2>&1 &')
        except Exception as exc:
            QMessageBox.warning(self, "Open Output Folder", str(exc))
