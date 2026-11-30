import os
import sys
import json
from pathlib import Path
from datetime import datetime
import math
import cv2
import numpy as np
from ultralytics import YOLO

from . import inference_utils

from PyQt5.QtCore import Qt, QPoint, QRect, QSize, pyqtSignal, QTimer
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QFont,
    QLinearGradient, QPalette, QBrush, QKeySequence, QIcon
)
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QScrollArea,
    QTextEdit, QMessageBox, QFrame, QDoubleSpinBox, QSpinBox,
    QGroupBox, QFormLayout, QLineEdit, QSizePolicy,
    QSplitter, QSpacerItem, QComboBox, QGridLayout, QShortcut
)

# Window icon (OS title bar + taskbar) -- same suite logo as launcher.py,
# a level up from this app's own folder. A multi-resolution .ico (not the
# raw .png) is what Windows' native title bar/taskbar HICON conversion
# renders reliably -- see launcher.py's LOGO_ICON_PATH comment for why.
LOGO_ICON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.ico")

# Anchor default output folders to this script's own location, not the
# process's current working directory -- so "Save"/"Save Inference" always
# write next to roi_circle.py regardless of where it was launched from.
SCRIPT_DIR = Path(__file__).resolve().parent


# ──────────────────── SCROLL-SAFE SPIN BOXES ─────────────────────
# Plain QDoubleSpinBox/QSpinBox default to Qt.WheelFocus, so merely
# scrolling the mouse wheel PAST one (e.g. while scrolling the sidebar)
# silently changes its value. These variants only respond to the wheel
# once the user has actually clicked (or tabbed) into the field.
class NoScrollDoubleSpinBox(QDoubleSpinBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollSpinBox(QSpinBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


# ─────────────────────────── STYLESHEET ─────────────────────────
DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #0f1117;
    color: #e2e8f0;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
}

QScrollArea {
    background-color: #0f1117;
    border: 1px solid #1e2535;
    border-radius: 6px;
}

QScrollBar:vertical {
    background: #1a1f2e;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #2d3a52;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover {
    background: #3d5a80;
}
QScrollBar:horizontal {
    background: #1a1f2e;
    height: 10px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background: #2d3a52;
    border-radius: 5px;
    min-width: 20px;
}
QScrollBar::handle:horizontal:hover {
    background: #3d5a80;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0; height: 0;
}

QPushButton {
    background-color: #1a2035;
    color: #93c5fd;
    border: 1px solid #2d3a52;
    border-radius: 6px;
    padding: 8px 16px;
    font-family: 'Consolas', monospace;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 0.5px;
}
QPushButton:hover {
    background-color: #1e3050;
    border-color: #3b82f6;
    color: #bfdbfe;
}
QPushButton:pressed {
    background-color: #1d4ed8;
    border-color: #60a5fa;
    color: #ffffff;
}
QPushButton:disabled {
    background-color: #141824;
    color: #3d4a60;
    border-color: #1e2535;
}

QPushButton#danger {
    background-color: #1f1520;
    color: #f87171;
    border-color: #3d1f2a;
}
QPushButton#danger:hover {
    background-color: #2d1b1b;
    border-color: #ef4444;
}

QPushButton#success {
    background-color: #0f2520;
    color: #34d399;
    border-color: #1e4a40;
}
QPushButton#success:hover {
    background-color: #123020;
    border-color: #10b981;
}

QPushButton#accent {
    background-color: #1a1040;
    color: #a78bfa;
    border-color: #2d1f5e;
}
QPushButton#accent:hover {
    background-color: #221550;
    border-color: #7c3aed;
}

QTextEdit {
    background-color: #0d1220;
    color: #7dd3fc;
    border: 1px solid #1e2d45;
    border-radius: 6px;
    padding: 10px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 12px;
    selection-background-color: #1e3a5f;
}

QGroupBox {
    background-color: #121826;
    border: 1px solid #1e2d45;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 8px 8px 8px;
    font-weight: bold;
    color: #64748b;
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    color: #475569;
    background: transparent;
}

QDoubleSpinBox, QLineEdit {
    background-color: #0d1220;
    color: #e2e8f0;
    border: 1px solid #1e2d45;
    border-radius: 5px;
    padding: 5px 8px;
    font-family: 'Consolas', monospace;
    font-size: 12px;
    selection-background-color: #1e3a5f;
}
QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #3b82f6;
    background-color: #0f1830;
}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background: #1a2035;
    border: none;
    width: 18px;
}
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background: #2d3a52;
}
QDoubleSpinBox::up-arrow {
    image: none;
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid #64748b;
}
QDoubleSpinBox::down-arrow {
    image: none;
}

QComboBox {
    background-color: #0d1220;
    color: #e2e8f0;
    border: 1px solid #1e2d45;
    border-radius: 5px;
    padding: 5px 8px;
    font-family: 'Consolas', monospace;
    font-size: 12px;
}
QComboBox:focus {
    border-color: #3b82f6;
    background-color: #0f1830;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox::down-arrow {
    image: none;
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #64748b;
    margin-right: 6px;
}
QComboBox QAbstractItemView {
    background-color: #0d1220;
    color: #e2e8f0;
    border: 1px solid #2d3a52;
    selection-background-color: #1e3a5f;
    outline: none;
}

QLabel#header {
    color: #38bdf8;
    font-size: 15px;
    font-weight: bold;
    letter-spacing: 2px;
    padding: 4px 0;
}
QLabel#subheader {
    color: #475569;
    font-size: 10px;
    letter-spacing: 3px;
}
QLabel#result_label {
    color: #22d3ee;
    font-size: 13px;
    font-weight: bold;
    padding: 6px;
    background: #0a1a2a;
    border: 1px solid #1e3a55;
    border-radius: 5px;
}
QLabel#section_title {
    color: #475569;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: bold;
}
QLabel#value_display {
    color: #34d399;
    font-size: 14px;
    font-family: 'Consolas', monospace;
    font-weight: bold;
    background: #071a10;
    border: 1px solid #1a4a30;
    border-radius: 5px;
    padding: 6px 10px;
}

QFrame#divider {
    color: #1e2d45;
    max-height: 1px;
    background-color: #1e2d45;
}
QFrame#sidebar {
    background-color: #0d1220;
    border-right: 1px solid #1e2d45;
}
QFrame#canvas_container {
    background-color: #0a0f1a;
    border: 1px solid #1a2540;
    border-radius: 6px;
}
QFrame#status_bar {
    background-color: #080e1a;
    border-top: 1px solid #1e2d45;
    padding: 4px 12px;
}
"""


# ──────────────────────────── CANVAS ───────────────────────────────
class ImageCanvas(QLabel):
    zoomChanged = pyqtSignal(float)
    cursorMoved = pyqtSignal(object)  # QPoint in original-image px, or None when mouse leaves

    def __init__(self):
        super().__init__()
        self.original_img = None
        self.display_img = None
        self.base_pixmap = None

        # Zoom is display-only. ROI/points are always stored in ORIGINAL IMAGE pixels.
        self.zoom_factor = 1.0
        self.min_zoom = 0.10
        self.max_zoom = 12.0
        self.scroll_area = None  # set by the owning window, used only for zoom_to_point

        # Multiple ROIs can coexist. Each entry:
        #   {"rect": QRect, "points": [QPoint, ...], "measure_mode": "4point" | "circle"}
        self.rois = []
        self.active_roi_index = None
        # "segment" (default, unchanged legacy behavior) or "master" (Defect LB
        # cross-segment mode) -- captured onto each ROI at creation time.
        self.pending_roi_scope = "segment"
        self.temp_rect = None
        self.temp_point_preview = None  # live cursor pos (image px) while a P1/P3 anchor awaits its pair

        # Chronological list of ("roi_created" | "point_added", roi_index) for Ctrl+Z.
        self.undo_stack = []

        # Direct user calibration: 1 pixel = N millimeters.
        # Example: if user enters 20, then 10 px = 200 mm.
        self.mm_per_px = 1.0

        # Movable vertical boundary lines (original-image px, sorted ascending).
        # N lines split the image into N+1 vertical segments, each with its own calibration.
        self.boundary_lines = []
        self.boundaries_locked = False
        self.segment_calibration = []   # list of {"label": str, "width_mm_per_px": float, "height_mm_per_px": float}
        self.dragging_line_index = None
        self.max_boundary_lines = 30
        self.boundary_drag_tolerance_view_px = 8
        self.boundary_min_gap_px = 2

        # YOLO inference detections (px-space only; mm computed live via segment lookup).
        self.detections = []

        self.mode = "idle"
        self.start_point = None

        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setStyleSheet("background-color: #070b14;")
        self.setCursor(Qt.CrossCursor)

    def load_image(self, image_path):
        self.original_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if self.original_img is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        if self.original_img.ndim == 3 and self.original_img.shape[2] == 1:
            # cv2.imread inconsistently returns (H,W) or (H,W,1) for single-
            # channel images depending on the file -- squeeze so downstream
            # shape checks (here and in get_pixel_value) see a plain 2D array.
            self.original_img = self.original_img[:, :, 0]

        self.display_img = self._make_display(self.original_img)
        self.base_pixmap = self._cv_to_pixmap(self.display_img)
        self.zoom_factor = 1.0
        self._refresh_pixmap()
        self.zoomChanged.emit(self.zoom_factor)

        self.rois = []
        self.active_roi_index = None
        self.temp_rect = None
        self.temp_point_preview = None
        self.undo_stack = []
        self.mode = "idle"

        self.boundary_lines = []
        self.boundaries_locked = False
        self.segment_calibration = []
        self.dragging_line_index = None

        self.detections = []

        self.update()

    def _make_display(self, img):
        if img.dtype == np.uint8:
            disp = img.copy()
        else:
            disp = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if disp.ndim == 3 and disp.shape[2] == 1:
            disp = disp[:, :, 0]
        if disp.ndim == 2:
            disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
        return disp

    def _cv_to_pixmap(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())

    # ───────────── Zoom helpers ─────────────
    def _refresh_pixmap(self):
        """Resize the widget's logical geometry only. Do NOT change measurement
        coordinates, and do NOT materialize a full-size scaled QPixmap here --
        that is what silently renders black on very large images at high zoom.
        paintEvent() instead blits only the currently-exposed region on demand."""
        if self.base_pixmap is None:
            return

        new_w = max(1, int(self.base_pixmap.width() * self.zoom_factor))
        new_h = max(1, int(self.base_pixmap.height() * self.zoom_factor))
        self.resize(new_w, new_h)
        self.update()

    def set_zoom(self, value: float):
        old_zoom = self.zoom_factor
        self.zoom_factor = max(self.min_zoom, min(self.max_zoom, float(value)))
        if abs(self.zoom_factor - old_zoom) > 1e-9:
            self._refresh_pixmap()
            self.zoomChanged.emit(self.zoom_factor)

    def reset_zoom(self):
        self.set_zoom(1.0)

    def zoom_to_point(self, new_zoom_factor, anchor_widget_pos):
        """Change zoom_factor while keeping the image point currently under
        anchor_widget_pos (canvas-local px, at the OLD zoom level) visually
        fixed on screen -- i.e. zoom in/out centered on that point rather
        than the canvas origin."""
        old_zoom = self.zoom_factor
        img_x = anchor_widget_pos.x() / old_zoom
        img_y = anchor_widget_pos.y() / old_zoom

        hbar = self.scroll_area.horizontalScrollBar() if self.scroll_area else None
        vbar = self.scroll_area.verticalScrollBar() if self.scroll_area else None
        if hbar is not None:
            viewport_rel_x = anchor_widget_pos.x() - hbar.value()
            viewport_rel_y = anchor_widget_pos.y() - vbar.value()

        self.set_zoom(new_zoom_factor)

        if hbar is not None:
            new_widget_x = img_x * self.zoom_factor
            new_widget_y = img_y * self.zoom_factor
            hbar.setValue(int(round(new_widget_x - viewport_rel_x)))
            vbar.setValue(int(round(new_widget_y - viewport_rel_y)))

    def widget_to_image_point(self, qpoint: QPoint) -> QPoint:
        """Convert clicked/scrolled widget coordinate to original image coordinate."""
        x = int(round(qpoint.x() / self.zoom_factor))
        y = int(round(qpoint.y() / self.zoom_factor))
        return QPoint(x, y)

    def image_to_widget_point(self, qpoint: QPoint) -> QPoint:
        """Convert original image coordinate to current zoomed widget coordinate."""
        x = int(round(qpoint.x() * self.zoom_factor))
        y = int(round(qpoint.y() * self.zoom_factor))
        return QPoint(x, y)

    def wheelEvent(self, event):
        # Ctrl + mouse wheel = zoom. Normal wheel still scrolls.
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_to_point(self.zoom_factor * 1.25, event.pos())
            elif delta < 0:
                self.zoom_to_point(self.zoom_factor / 1.25, event.pos())
            event.accept()
            return
        super().wheelEvent(event)

    def set_mm_per_px(self, value: float):
        """Update calibration used for all displayed measurements."""
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 1.0
        self.mm_per_px = max(value, 1e-12)
        self.update()

    def px_to_mm(self, px_value: float) -> float:
        return float(px_value) * self.mm_per_px

    # ───────────── Boundary / segment calibration ─────────────
    def add_boundary_line(self):
        """Add a new boundary line, placed to the right of the previous line."""
        if self.original_img is None or self.boundaries_locked:
            return
        if len(self.boundary_lines) >= self.max_boundary_lines:
            return

        img_w = self.original_img.shape[1]
        n = len(self.boundary_lines)
        default_x = img_w * (n + 1) / (self.max_boundary_lines + 1)

        if n > 0:
            default_x = max(default_x, self.boundary_lines[-1] + max(20, img_w * 0.02))
        default_x = min(default_x, img_w - 1)

        self.undo_stack.append(("boundary_line_added", list(self.boundary_lines)))
        self.boundary_lines.append(float(default_x))
        self.boundary_lines.sort()
        self.update()

    def reset_boundaries(self):
        self.boundary_lines = []
        self.boundaries_locked = False
        self.segment_calibration = []
        self.dragging_line_index = None
        self.update()

    def load_calibration(self, boundary_lines: list, segment_calibration: list):
        """Apply a previously-saved boundary/segment setup (e.g. loaded from a
        prior measurement or inference JSON) without any manual redrawing."""
        self.boundary_lines = sorted(float(x) for x in boundary_lines)
        self.boundaries_locked = True
        self.segment_calibration = segment_calibration
        self.dragging_line_index = None
        self.update()

    def lock_boundaries(self):
        self.boundaries_locked = True
        self.update()

    def unlock_boundaries(self):
        self.boundaries_locked = False
        self.update()

    def segment_count(self) -> int:
        return len(self.boundary_lines) + 1

    def get_segment_bounds(self):
        """List of (x_start, x_end) in original-image px, one per segment."""
        if self.original_img is None:
            return []
        img_w = self.original_img.shape[1]
        edges = [0.0] + list(self.boundary_lines) + [float(img_w)]
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def get_segment_index(self, x_img: float) -> int:
        for i, line_x in enumerate(self.boundary_lines):
            if x_img < line_x:
                return i
        return len(self.boundary_lines)

    def set_segment_calibration(self, segment_calibration: list):
        self.segment_calibration = segment_calibration
        self.update()

    def get_segment_mm_per_px(self, x_img: float, axis: str = "width") -> float:
        """Segment calibration if defined and complete, else the global mm_per_px.
        axis: "width" or "height" -- selects width_mm_per_px / height_mm_per_px
        from the segment's calibration dict."""
        key = "height_mm_per_px" if axis == "height" else "width_mm_per_px"
        idx = self.get_segment_index(x_img)
        if self.segment_calibration and idx < len(self.segment_calibration):
            val = self.segment_calibration[idx].get(key)
            if val:
                try:
                    return max(float(val), 1e-12)
                except (TypeError, ValueError):
                    pass
        return self.mm_per_px

    def segment_px_to_mm(self, px_value: float, x_img_ref: float, axis: str = "width") -> float:
        return float(px_value) * self.get_segment_mm_per_px(x_img_ref, axis=axis)

    def line_true_length_mm(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """True mm length of the segment (x1,y1)->(x2,y2), correctly handling
        lines that are neither horizontal nor vertical: the horizontal and
        vertical components are converted with their own axis calibration
        (which may differ per segment) and recombined via Pythagoras, instead
        of scaling the raw diagonal pixel length by a single axis's mm/px."""
        ref_x = (x1 + x2) / 2.0
        dx_mm = self.segment_px_to_mm(x2 - x1, ref_x, axis="width")
        dy_mm = self.segment_px_to_mm(y2 - y1, ref_x, axis="height")
        return math.hypot(dx_mm, dy_mm)

    def get_boundary_crossings(self, x1: float, y1: float, x2: float, y2: float) -> list:
        """Sorted (t, x, y) for every boundary_lines entry strictly between
        x1 and x2, parametrized along the line (t in (0,1)). Empty for
        vertical lines (a vertical line can't cross a vertical boundary)
        or when no boundary lies strictly between the two endpoints."""
        if not self.boundary_lines or x1 == x2:
            return []
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        crossings = [
            ((bx - x1) / (x2 - x1), bx, y1 + ((bx - x1) / (x2 - x1)) * (y2 - y1))
            for bx in self.boundary_lines if lo < bx < hi
        ]
        crossings.sort(key=lambda c: c[0])
        return crossings

    def line_true_length_mm_split(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Defect LB "Master ROI" variant of line_true_length_mm: split the
        line at every boundary it crosses, convert each sub-piece with its
        own segment's rate via the unmodified line_true_length_mm, then sum.
        With zero crossings this calls line_true_length_mm once with the
        original endpoints -- an exact passthrough, so it's a true superset
        rather than an approximation."""
        crossings = self.get_boundary_crossings(x1, y1, x2, y2)
        if not crossings:
            return self.line_true_length_mm(x1, y1, x2, y2)
        pts = [(x1, y1)] + [(cx, cy) for _, cx, cy in crossings] + [(x2, y2)]
        return sum(self.line_true_length_mm(ax, ay, bx, by)
                   for (ax, ay), (bx, by) in zip(pts, pts[1:]))

    def segments_touched_by_line(self, x1: float, y1: float, x2: float, y2: float) -> list:
        """1-based segment numbers touched by (x1,y1)->(x2,y2), in travel
        order -- used for the Defect LB JSON's crossing-report fields."""
        crossings = self.get_boundary_crossings(x1, y1, x2, y2)
        pts = [(x1, y1)] + [(cx, cy) for _, cx, cy in crossings] + [(x2, y2)]
        return [self.get_segment_index((ax + bx) / 2.0) + 1
                for (ax, ay), (bx, by) in zip(pts, pts[1:])]

    def _scoped_line_mm(self, x1: float, y1: float, x2: float, y2: float, scope: str) -> float:
        return self.line_true_length_mm_split(x1, y1, x2, y2) if scope == "master" \
            else self.line_true_length_mm(x1, y1, x2, y2)

    def set_pending_roi_scope(self, scope: str):
        self.pending_roi_scope = scope if scope in ("segment", "master") else "segment"

    def detection_true_mm(self, det: dict) -> dict:
        """True width_mm/height_mm/short_mm/long_mm for a detection, correctly
        handling both rotated boxes and stickers whose caliper line crosses
        one or more segment boundaries: width_line/height_line (set by
        inference_utils._classify_box_axes) are the actual caliper endpoints,
        so their real length is computed via line_true_length_mm_split, which
        splits the line at every boundary it crosses and sums each piece's
        own segment-calibrated length (per-axis decomposition per piece, via
        the unmodified line_true_length_mm), instead of scaling the raw
        (possibly tilted, possibly cross-segment) edge pixel length by a
        single segment's mm/px. For the common case -- a detection that sits
        entirely inside one segment -- this reduces to exactly the old
        single-segment result."""
        wl, hl = det["width_line"], det["height_line"]
        width_mm = self.line_true_length_mm_split(wl[0][0], wl[0][1], wl[1][0], wl[1][1])
        height_mm = self.line_true_length_mm_split(hl[0][0], hl[0][1], hl[1][0], hl[1][1])
        if det["short_axis"] == "width":
            short_mm, long_mm = width_mm, height_mm
        else:
            short_mm, long_mm = height_mm, width_mm
        return {"width_mm": width_mm, "height_mm": height_mm,
                "short_mm": short_mm, "long_mm": long_mm}

    # ───────────── Inference detections ─────────────
    def set_detections(self, detections: list):
        self.detections = detections
        self.update()

    def clear_detections(self):
        self.detections = []
        self.update()

    def get_detection_result(self) -> str:
        if not self.detections:
            return "[ NO DETECTIONS ]"

        result = []
        result.append("════════ INFERENCE RESULTS ════════")
        if self.boundary_lines:
            result.append(f"  Boundaries : {len(self.boundary_lines)}  "
                           f"({'locked' if self.boundaries_locked else 'editable'})  "
                           f"→ {self.segment_count()} segments")
        result.append(f"  Detections : {len(self.detections)}")
        result.append("")

        for i, det in enumerate(self.detections):
            cx, cy = det["rect_center"]
            seg_idx = self.get_segment_index(cx)
            short_axis, long_axis = det["short_axis"], det["long_axis"]
            short_mm_per_px = self.get_segment_mm_per_px(cx, axis=short_axis)
            long_mm_per_px = self.get_segment_mm_per_px(cx, axis=long_axis)
            true_mm = self.detection_true_mm(det)
            short_mm, long_mm = true_mm["short_mm"], true_mm["long_mm"]

            result.append(f"╔══ Detection {i + 1}: {det['class_name']} (conf={det['score']:.2f}) ══")
            result.append(f"  Center  : ({cx:.1f}, {cy:.1f}) px")
            if self.boundary_lines:
                w_tag = short_axis[0].upper()
                h_tag = long_axis[0].upper()
                result.append(f"  Segment : {seg_idx + 1}  "
                               f"(short {w_tag}:{short_mm_per_px:.6f} / long {h_tag}:{long_mm_per_px:.6f} mm/px)")
            result.append(f"  Short   : {det['short_px']:.2f} px  /  {short_mm:.4f} mm  [{short_axis} cal]")
            result.append(f"  Long    : {det['long_px']:.2f} px  /  {long_mm:.4f} mm  [{long_axis} cal]")

            width_mm, height_mm = true_mm["width_mm"], true_mm["height_mm"]
            result.append(f"  Width   : {det['width_px']:.2f} px  /  {width_mm:.4f} mm")
            result.append(f"  Height  : {det['height_px']:.2f} px  /  {height_mm:.4f} mm")
            result.append("")

        return "\n".join(result).rstrip()

    def _build_detection_result(self, det_index: int, det: dict, image_info: dict) -> dict:
        cx, cy = det["rect_center"]
        seg_idx = self.get_segment_index(cx)
        short_axis, long_axis = det["short_axis"], det["long_axis"]
        true_mm = self.detection_true_mm(det)

        return {
            "detection_index": det_index + 1,

            "tyre_name": image_info.get("tyre_name", ""),
            "diameter_in": image_info.get("diameter_in", ""),
            "surface_type": image_info.get("surface_type", ""),
            "actual_length_mm": image_info.get("actual_length_mm", ""),
            "actual_breadth_mm": image_info.get("actual_breadth_mm", ""),

            "class_name": det["class_name"],
            "score": det["score"],
            "bbox_x1": det["bbox"][0], "bbox_y1": det["bbox"][1],
            "bbox_x2": det["bbox"][2], "bbox_y2": det["bbox"][3],
            "center_x": cx, "center_y": cy,
            "segment": seg_idx + 1,
            "short_axis": short_axis,
            "long_axis": long_axis,
            "short_mm_per_px": self.get_segment_mm_per_px(cx, axis=short_axis),
            "long_mm_per_px": self.get_segment_mm_per_px(cx, axis=long_axis),
            "short_px": det["short_px"], "long_px": det["long_px"],
            "short_mm": true_mm["short_mm"],
            "long_mm": true_mm["long_mm"],
            "width_px": det["width_px"], "height_px": det["height_px"],
            "width_mm": true_mm["width_mm"],
            "height_mm": true_mm["height_mm"],
            "area_px": det["area_px"],
            "angle": det["angle"],
        }

    def _draw_detection_overlay(self, overlay, det: dict):
        contour = det["contour"]
        box = det["box"]
        cx, cy = det["rect_center"]

        cv2.drawContours(overlay, [box], 0, (94, 197, 34), 2)
        cv2.drawContours(overlay, [contour], -1, (255, 0, 255), 1)

        true_mm = self.detection_true_mm(det)
        short_mm, long_mm = true_mm["short_mm"], true_mm["long_mm"]
        label = f"{det['class_name']} {det['score']:.2f} | {short_mm:.2f}x{long_mm:.2f}mm"
        cv2.putText(overlay, label, (int(cx) - 40, int(cy) - int(det["long_px"] / 2) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (94, 197, 34), 2)

        # Precise width/height calipers -- one line each, crossing through the
        # shape's center, mirroring the manual ROI's P1-P2/P3-P4 lines.
        wl, hl = det["width_line"], det["height_line"]
        wl_p1 = (int(round(wl[0][0])), int(round(wl[0][1])))
        wl_p2 = (int(round(wl[1][0])), int(round(wl[1][1])))
        hl_p1 = (int(round(hl[0][0])), int(round(hl[0][1])))
        hl_p2 = (int(round(hl[1][0])), int(round(hl[1][1])))

        cv2.line(overlay, wl_p1, wl_p2, (0, 0, 255), 2)
        cv2.line(overlay, hl_p1, hl_p2, (255, 255, 0), 2)

        width_mm, height_mm = true_mm["width_mm"], true_mm["height_mm"]
        cv2.putText(overlay, f"W:{width_mm:.2f}mm", (wl_p1[0] + 4, wl_p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.putText(overlay, f"H:{height_mm:.2f}mm", (hl_p1[0] + 4, hl_p1[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

    def save_inference_results(self, out_dir=None, image_info=None, image_path=None,
                                draw_segment_labels=True):
        if self.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        if not self.detections:
            QMessageBox.warning(self, "No Detections", "Run inference first.")
            return

        if image_info is None:
            image_info = {}

        if out_dir is None:
            out_dir = SCRIPT_DIR / "inference_results"

        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True)

        image_stem = Path(image_path).stem if image_path else "image"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = out_dir / f"{image_stem}_inference_{timestamp}.json"
        overlay_path = out_dir / f"{image_stem}_inference_overlay_{timestamp}.png"

        detections_export = [
            self._build_detection_result(i, det, image_info)
            for i, det in enumerate(self.detections)
        ]

        segment_bounds = self.get_segment_bounds()
        segments_export = []
        for i, (sx1, sx2) in enumerate(segment_bounds):
            entry = {
                "segment": i + 1,
                "x_start_px": sx1,
                "x_end_px": sx2,
            }
            if i < len(self.segment_calibration):
                entry["label"] = self.segment_calibration[i].get("label", f"Segment {i + 1}")
                entry["width_mm_per_px"] = self.segment_calibration[i].get("width_mm_per_px", "")
                entry["height_mm_per_px"] = self.segment_calibration[i].get("height_mm_per_px", "")
            else:
                entry["label"] = f"Segment {i + 1}"
                entry["width_mm_per_px"] = ""
                entry["height_mm_per_px"] = ""
            segments_export.append(entry)

        output_data = {
            "title": "YOLO Inference Results",
            "detection_count": len(self.detections),
            "detections": detections_export,
            "boundary_lines_px": list(self.boundary_lines),
            "boundaries_locked": self.boundaries_locked,
            "segments": segments_export,
        }
        with open(json_path, "w") as f:
            json.dump(output_data, f, indent=4)

        overlay = self.display_img.copy()

        img_h_ov = overlay.shape[0]
        for line_x in self.boundary_lines:
            lx = int(round(line_x))
            cv2.line(overlay, (lx, 0), (lx, img_h_ov), (180, 130, 250), 2)
        if draw_segment_labels:
            for i, (sx1, sx2) in enumerate(segment_bounds):
                seg_label = segments_export[i]["label"]
                w_val = segments_export[i]["width_mm_per_px"]
                h_val = segments_export[i]["height_mm_per_px"]
                parts = []
                if w_val != "":
                    parts.append(f"W:{float(w_val):.4f}")
                if h_val != "":
                    parts.append(f"H:{float(h_val):.4f}")
                text = seg_label + (f" ({' / '.join(parts)} mm/px)" if parts else "")
                tx = int((sx1 + sx2) / 2) - 10
                cv2.putText(overlay, text, (max(5, tx), img_h_ov - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 130, 250), 2)

        for det in self.detections:
            self._draw_detection_overlay(overlay, det)

        cv2.imwrite(str(overlay_path), overlay)
        QMessageBox.information(self, "Saved",
            f"JSON:\n{json_path}\n\nOverlay:\n{overlay_path}")

    def _hit_test_boundary_line(self, img_pos: QPoint):
        """Return the index of the boundary line near img_pos, or None."""
        if self.boundaries_locked or not self.boundary_lines:
            return None
        tolerance_img_px = self.boundary_drag_tolerance_view_px / max(self.zoom_factor, 1e-6)
        for i, line_x in enumerate(self.boundary_lines):
            if abs(img_pos.x() - line_x) <= tolerance_img_px:
                return i
        return None

    def _clamp_boundary_line(self, index: int, new_x: float) -> float:
        img_w = self.original_img.shape[1] if self.original_img is not None else 0
        left_limit = (self.boundary_lines[index - 1] + self.boundary_min_gap_px) if index > 0 else 0.0
        right_limit = (self.boundary_lines[index + 1] - self.boundary_min_gap_px) if index < len(self.boundary_lines) - 1 else float(img_w)
        return max(left_limit, min(right_limit, new_x))

    # ───────────── Multi-ROI helpers ─────────────
    def active_roi(self):
        if self.active_roi_index is None or not (0 <= self.active_roi_index < len(self.rois)):
            return None
        return self.rois[self.active_roi_index]

    def _hit_test_roi(self, img_pos: QPoint):
        """Return the index of the topmost ROI containing img_pos, or None."""
        for i in range(len(self.rois) - 1, -1, -1):
            if self.rois[i]["rect"].contains(img_pos):
                return i
        return None

    def set_draw_roi_mode(self):
        self.mode = "draw_roi"
        self.temp_rect = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def set_pick_points_mode(self):
        roi = self.active_roi()
        if roi is None:
            QMessageBox.warning(self, "ROI Missing", "Please draw or select an ROI first.")
            return
        roi["measure_mode"] = "4point"
        roi["points"] = []
        self.mode = "pick_points"
        self.setCursor(Qt.PointingHandCursor)
        self.update()

    def set_pick_circle_mode(self):
        roi = self.active_roi()
        if roi is None:
            QMessageBox.warning(self, "ROI Missing", "Please draw or select an ROI first.")
            return
        roi["measure_mode"] = "circle"
        roi["points"] = []
        self.mode = "pick_circle"
        self.setCursor(Qt.PointingHandCursor)
        self.update()

    def reset_all(self):
        self.rois = []
        self.active_roi_index = None
        self.temp_rect = None
        self.temp_point_preview = None
        self.undo_stack = []
        self.mode = "idle"
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def undo_last_action(self):
        if not self.undo_stack:
            return
        action, payload = self.undo_stack.pop()

        if action == "point_added":
            roi_index = payload
            if 0 <= roi_index < len(self.rois) and self.rois[roi_index]["points"]:
                roi = self.rois[roi_index]
                roi["points"].pop()
                self.active_roi_index = roi_index
                required = 4 if roi["measure_mode"] == "4point" else 2
                if len(roi["points"]) < required:
                    self.mode = "pick_points" if roi["measure_mode"] == "4point" else "pick_circle"
                    self.setCursor(Qt.PointingHandCursor)
                self.temp_point_preview = roi["points"][-1] if len(roi["points"]) % 2 == 1 else None

        elif action == "roi_created":
            roi_index = payload
            if self.rois and roi_index == len(self.rois) - 1:
                self.rois.pop()
                self.active_roi_index = (len(self.rois) - 1) if self.rois else None
                self.mode = "idle"
                self.setCursor(Qt.CrossCursor)

        elif action == "boundary_line_added":
            # payload is a snapshot of boundary_lines from just before this
            # line was added -- restoring it undoes exactly this add, even if
            # lines were since dragged/reordered. No-op if boundaries have
            # since been locked (SAVE BOUNDARY already committed the segment
            # split downstream, e.g. in segment_cal_panel).
            if not self.boundaries_locked:
                self.boundary_lines = payload

        self.update()

    def is_inside_image(self, x, y):
        if self.original_img is None:
            return False
        h, w = self.original_img.shape[:2]
        return 0 <= x < w and 0 <= y < h

    def get_pixel_value(self, x, y):
        val = self.original_img[y, x]
        return val.tolist() if isinstance(val, np.ndarray) else int(val)

    def mousePressEvent(self, event):
        if self.original_img is None:
            return
        img_pos = self.widget_to_image_point(event.pos())
        x, y = img_pos.x(), img_pos.y()
        if not self.is_inside_image(x, y):
            return

        if event.button() == Qt.LeftButton:
            if self.mode == "idle":
                hit_index = self._hit_test_boundary_line(img_pos)
                if hit_index is not None:
                    self.dragging_line_index = hit_index
                    return

                roi_hit = self._hit_test_roi(img_pos)
                if roi_hit is not None:
                    self.active_roi_index = roi_hit
                    self.update()
                return

            if self.mode == "draw_roi":
                self.start_point = QPoint(x, y)
                self.temp_rect = QRect(self.start_point, self.start_point)
            elif self.mode in ("pick_points", "pick_circle"):
                roi = self.active_roi()
                if roi is None:
                    return
                if not roi["rect"].contains(QPoint(x, y)):
                    QMessageBox.warning(self, "Outside ROI",
                        "Please click only inside the selected ROI.")
                    return

                required_points = 4 if self.mode == "pick_points" else 2
                if len(roi["points"]) < required_points:
                    roi["points"].append(QPoint(x, y))
                    self.undo_stack.append(("point_added", self.active_roi_index))
                    self.temp_point_preview = QPoint(x, y) if len(roi["points"]) % 2 == 1 else None
                    self.update()

                if len(roi["points"]) == required_points:
                    self.mode = "idle"
                    self.temp_point_preview = None
                    self.setCursor(Qt.ArrowCursor)

    def mouseMoveEvent(self, event):
        img_pos = self.widget_to_image_point(event.pos())
        self.cursorMoved.emit(img_pos if self.is_inside_image(img_pos.x(), img_pos.y()) else None)

        if self.dragging_line_index is not None:
            new_x = self._clamp_boundary_line(self.dragging_line_index, img_pos.x())
            self.boundary_lines[self.dragging_line_index] = new_x
            self.update()
            return

        if self.mode == "idle" and self._hit_test_boundary_line(img_pos) is not None:
            self.setCursor(Qt.SizeHorCursor)
        elif self.mode == "idle":
            self.setCursor(Qt.CrossCursor)

        if self.mode == "draw_roi" and self.start_point is not None:
            self.temp_rect = QRect(self.start_point, img_pos).normalized()
            self.update()

        if self.mode in ("pick_points", "pick_circle"):
            roi = self.active_roi()
            if roi is not None and len(roi["points"]) % 2 == 1:
                self.temp_point_preview = img_pos
                self.update()

    def leaveEvent(self, event):
        self.cursorMoved.emit(None)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.dragging_line_index is not None:
            self.dragging_line_index = None
            return

        if self.mode == "draw_roi" and self.start_point is not None:
            img_pos = self.widget_to_image_point(event.pos())
            rect = QRect(self.start_point, img_pos).normalized()
            if rect.width() > 5 and rect.height() > 5:
                self.rois.append({"rect": rect, "points": [], "measure_mode": "4point",
                                   "scope": self.pending_roi_scope})
                self.active_roi_index = len(self.rois) - 1
                self.undo_stack.append(("roi_created", self.active_roi_index))
            self.temp_rect = None
            self.start_point = None
            self.mode = "idle"
            self.setCursor(Qt.ArrowCursor)
            self.update()

    def get_circle_geometry(self, roi=None):
        """Return circle geometry from two opposite edge points: P1=edge A, P2=edge B."""
        if roi is None:
            roi = self.active_roi()
        if roi is None or roi["measure_mode"] != "circle" or len(roi["points"]) < 2:
            return None

        edge1 = roi["points"][0]
        edge2 = roi["points"][1]
        dx = edge2.x() - edge1.x()
        dy = edge2.y() - edge1.y()
        diameter_px = math.hypot(dx, dy)
        if diameter_px <= 1e-9:
            return None

        radius_px = diameter_px / 2.0
        center_x = (edge1.x() + edge2.x()) / 2.0
        center_y = (edge1.y() + edge2.y()) / 2.0
        center = QPoint(int(round(center_x)), int(round(center_y)))

        return {
            "center": center,
            "center_x": center_x,
            "center_y": center_y,
            "edge1": edge1,
            "edge2": edge2,
            "radius_px": radius_px,
            "diameter_px": diameter_px,
            "circumference_px": math.pi * diameter_px,
            "area_px2": math.pi * radius_px * radius_px,
        }

    @staticmethod
    def _segment_intersection(p1, p2, p3, p4):
        """Return (x, y) where segments p1-p2 and p3-p4 cross, or None if they
        don't cross (or are parallel/degenerate)."""
        x1, y1, x2, y2 = p1.x(), p1.y(), p2.x(), p2.y()
        x3, y3, x4, y4 = p3.x(), p3.y(), p4.x(), p4.y()
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-9:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        return None

    @staticmethod
    def _angle_between_lines(p1, p2, p3, p4):
        """Angle in degrees (0-180) between line p1-p2 and line p3-p4."""
        v1x, v1y = p2.x() - p1.x(), p2.y() - p1.y()
        v2x, v2y = p4.x() - p3.x(), p4.y() - p3.y()
        mag1 = math.hypot(v1x, v1y)
        mag2 = math.hypot(v2x, v2y)
        if mag1 < 1e-9 or mag2 < 1e-9:
            return None
        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (mag1 * mag2)))
        return math.degrees(math.acos(cos_a))

    def _format_roi_result(self, roi_index: int, roi: dict) -> list:
        result = []
        rect = roi["rect"]
        rx, ry = rect.x(), rect.y()
        rw, rh = rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        active_tag = "  [ACTIVE]" if roi_index == self.active_roi_index else ""
        result.append(f"╔══════ ROI {roi_index + 1}{active_tag} ══════")
        result.append(f"  Origin  : ({rx}, {ry}) px")
        result.append(f"  Size px : {rw} × {rh} px")
        rx_ref = rx + rw / 2.0
        result.append(f"  Size mm : {self.segment_px_to_mm(rw, rx_ref, axis='width'):.4f} × "
                       f"{self.segment_px_to_mm(rh, rx_ref, axis='height'):.4f} mm")

        if points:
            result.append("  ── Point values ──")
            for i, p in enumerate(points, 1):
                roi_x, roi_y = p.x() - rx, p.y() - ry
                pv = self.get_pixel_value(p.x(), p.y())
                result.append(f"  P{i}: ({p.x()},{p.y()}) roi({roi_x},{roi_y}) val={pv}")

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]
                c_px = circle["circumference_px"]
                a_px2 = circle["area_px2"]
                seg_idx = self.get_segment_index(circle["center_x"])
                seg_mm_per_px = self.get_segment_mm_per_px(circle["center_x"], axis="height")

                result.append("  ── Circle ──")
                result.append(f"  Center  : ({circle['center_x']:.2f}, {circle['center_y']:.2f}) px  [auto midpoint]")
                if self.boundary_lines:
                    result.append(f"  Segment : {seg_idx + 1}  ({seg_mm_per_px:.6f} mm/px)")
                result.append(f"  Radius  : {r_px:.2f} px  /  {self.segment_px_to_mm(r_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Diagonal/Diameter : {d_px:.2f} px  /  {self.segment_px_to_mm(d_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Circumference     : {c_px:.2f} px  /  {self.segment_px_to_mm(c_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Area              : {a_px2:.2f} px² /  {(a_px2 * seg_mm_per_px * seg_mm_per_px):.4f} mm²")
            else:
                result.append("  Pick 2 circle points: P1=edge A, P2=opposite edge B.")
            return result

        if len(points) >= 2:
            p1, p2 = points[0], points[1]
            w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
            w_ref_x = (p1.x() + p2.x()) / 2.0
            w_mm = self.line_true_length_mm(p1.x(), p1.y(), p2.x(), p2.y())
            w_seg_idx = self.get_segment_index(w_ref_x)
            result.append("  ── Width (P1→P2) ──")
            result.append(f"  {w_px:.2f} px  /  {w_mm:.4f} mm")
            if self.boundary_lines:
                result.append(f"  Segment : {w_seg_idx + 1}  ({self.get_segment_mm_per_px(w_ref_x, axis='width'):.6f} mm/px)")

        if len(points) == 4:
            p3, p4 = points[2], points[3]
            h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
            h_ref_x = (p3.x() + p4.x()) / 2.0
            h_mm = self.line_true_length_mm(p3.x(), p3.y(), p4.x(), p4.y())
            h_seg_idx = self.get_segment_index(h_ref_x)
            result.append("  ── Height (P3→P4) ──")
            result.append(f"  {h_px:.2f} px  /  {h_mm:.4f} mm")
            if self.boundary_lines:
                result.append(f"  Segment : {h_seg_idx + 1}  ({self.get_segment_mm_per_px(h_ref_x, axis='height'):.6f} mm/px)")

        return result

    def get_measurement_result(self):
        if not self.rois:
            return "[ NO ROI SELECTED ]"

        result = []
        result.append("════════ CALIBRATION ════════")
        result.append(f"  1 px = {self.mm_per_px:.6f} mm  (global fallback)")
        if self.boundary_lines:
            result.append(f"  Boundaries : {len(self.boundary_lines)}  "
                           f"({'locked' if self.boundaries_locked else 'editable'})  "
                           f"→ {self.segment_count()} segments")
        result.append("")

        for i, roi in enumerate(self.rois):
            result.extend(self._format_roi_result(i, roi))
            result.append("")

        return "\n".join(result).rstrip()

    def _build_roi_measurement(self, roi_index: int, roi: dict, image_info: dict) -> dict:
        rect = roi["rect"]
        rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        rows = []
        for i, p in enumerate(points, 1):
            rows.append({
                "point_id": i,
                "full_x": p.x(), "full_y": p.y(),
                "roi_x": p.x() - rx, "roi_y": p.y() - ry,
                "pixel_value": self.get_pixel_value(p.x(), p.y())
            })

        measurement = {
            "roi_index": roi_index + 1,

            "tyre_name": image_info.get("tyre_name", ""),
            "diameter_in": image_info.get("diameter_in", ""),
            "surface_type": image_info.get("surface_type", ""),
            "actual_length_mm": image_info.get("actual_length_mm", ""),
            "actual_breadth_mm": image_info.get("actual_breadth_mm", ""),

            "measurement_type": measure_mode,
            "mm_per_px": self.mm_per_px,
            "roi_x": rx, "roi_y": ry,
            "roi_width_px": rw, "roi_height_px": rh,
            "roi_width_mm": self.segment_px_to_mm(rw, rx + rw / 2.0, axis="width"),
            "roi_height_mm": self.segment_px_to_mm(rh, rx + rw / 2.0, axis="height"),
            "points": rows,
            "line_width_px": "", "line_width_mm": "", "line_width_segment": "",
            "line_height_px": "", "line_height_mm": "", "line_height_segment": "",
            "circle_center_x": "", "circle_center_y": "", "circle_segment": "",
            "circle_edge1_x": "", "circle_edge1_y": "",
            "circle_edge2_x": "", "circle_edge2_y": "",
            "circle_radius_px": "", "circle_radius_mm": "",
            "circle_diameter_px": "", "circle_diameter_mm": "",
            "circle_circumference_px": "", "circle_circumference_mm": "",
            "circle_area_px2": "", "circle_area_mm2": "",
            "axis_width_px": "", "axis_height_px": "",
            "axis_width_mm": "", "axis_height_mm": "",
            "rotated_width_px": "", "rotated_height_px": "",
            "rotated_width_mm": "", "rotated_height_mm": ""
        }

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                edge1 = circle["edge1"]
                edge2 = circle["edge2"]
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]
                c_px = circle["circumference_px"]
                a_px2 = circle["area_px2"]

                measurement["circle_center_x"] = circle["center_x"]
                measurement["circle_center_y"] = circle["center_y"]
                measurement["circle_segment"] = self.get_segment_index(circle["center_x"]) + 1
                measurement["circle_edge1_x"] = edge1.x()
                measurement["circle_edge1_y"] = edge1.y()
                measurement["circle_edge2_x"] = edge2.x()
                measurement["circle_edge2_y"] = edge2.y()
                measurement["circle_radius_px"] = r_px
                measurement["circle_radius_mm"] = self.segment_px_to_mm(r_px, circle["center_x"], axis="height")
                measurement["circle_diameter_px"] = d_px
                measurement["circle_diameter_mm"] = self.segment_px_to_mm(d_px, circle["center_x"], axis="height")
                measurement["circle_circumference_px"] = c_px
                measurement["circle_circumference_mm"] = self.segment_px_to_mm(c_px, circle["center_x"], axis="height")
                measurement["circle_area_px2"] = a_px2
                seg_mm_per_px = self.get_segment_mm_per_px(circle["center_x"], axis="height")
                measurement["circle_area_mm2"] = a_px2 * seg_mm_per_px * seg_mm_per_px

        else:
            if len(points) >= 2:
                p1, p2 = points[0], points[1]
                line_w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                w_ref_x = (p1.x() + p2.x()) / 2.0
                measurement["line_width_px"] = line_w_px
                measurement["line_width_mm"] = self.line_true_length_mm(p1.x(), p1.y(), p2.x(), p2.y())
                measurement["line_width_segment"] = self.get_segment_index(w_ref_x) + 1

            if len(points) == 4:
                p3, p4 = points[2], points[3]
                line_h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
                h_ref_x = (p3.x() + p4.x()) / 2.0
                measurement["line_height_px"] = line_h_px
                measurement["line_height_mm"] = self.line_true_length_mm(p3.x(), p3.y(), p4.x(), p4.y())
                measurement["line_height_segment"] = self.get_segment_index(h_ref_x) + 1

                pts = np.array([[p.x(), p.y()] for p in points], dtype=np.float32)
                axis_w_px = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                axis_h_px = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                pts_ref_x = float(np.mean(pts[:, 0]))
                measurement["axis_width_px"] = axis_w_px
                measurement["axis_height_px"] = axis_h_px
                measurement["axis_width_mm"] = self.segment_px_to_mm(axis_w_px, pts_ref_x, axis="width")
                measurement["axis_height_mm"] = self.segment_px_to_mm(axis_h_px, pts_ref_x, axis="height")
                rr = cv2.minAreaRect(pts)
                box = cv2.boxPoints(rr)
                edge_a_px = float(np.hypot(*(box[1] - box[0])))
                edge_a_mm = self.line_true_length_mm(box[0][0], box[0][1], box[1][0], box[1][1])
                edge_b_mm = self.line_true_length_mm(box[1][0], box[1][1], box[2][0], box[2][1])
                measurement["rotated_width_px"] = float(rr[1][0])
                measurement["rotated_height_px"] = float(rr[1][1])
                # cv2.minAreaRect's (width, height) magnitudes correspond to
                # the box's two adjacent edges (edge_a, edge_b) in the same
                # order -- reuse that pairing so the mm values line up with
                # the px values already reported above.
                if abs(edge_a_px - float(rr[1][0])) <= abs(edge_a_px - float(rr[1][1])):
                    measurement["rotated_width_mm"] = edge_a_mm
                    measurement["rotated_height_mm"] = edge_b_mm
                else:
                    measurement["rotated_width_mm"] = edge_b_mm
                    measurement["rotated_height_mm"] = edge_a_mm

        return measurement

    def _draw_roi_overlay(self, overlay, roi: dict):
        rect = roi["rect"]
        rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)

        for i, p in enumerate(points, 1):
            cv2.circle(overlay, (p.x(), p.y()), 5, (0, 0, 255), -1)
            cv2.putText(overlay, f"P{i}", (p.x() + 8, p.y() - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                center = circle["center"]
                edge1 = circle["edge1"]
                edge2 = circle["edge2"]
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]

                cv2.circle(overlay, (center.x(), center.y()), int(round(r_px)), (0, 255, 0), 2)
                cv2.line(overlay, (edge1.x(), edge1.y()), (edge2.x(), edge2.y()), (255, 255, 0), 2)
                cv2.drawMarker(overlay, (center.x(), center.y()), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)

                mx, my = center.x(), center.y()
                cv2.putText(overlay, f"D: {d_px:.1f}px / {self.segment_px_to_mm(d_px, circle['center_x'], axis='height'):.2f}mm",
                            (mx + 8, my - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                cv2.putText(overlay, f"R: {r_px:.1f}px / {self.segment_px_to_mm(r_px, circle['center_x'], axis='height'):.2f}mm",
                            (center.x() + 8, center.y() + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        else:
            if len(points) >= 2:
                p1, p2 = points[0], points[1]
                w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                mx, my = int((p1.x() + p2.x()) / 2), int((p1.y() + p2.y()) / 2)
                cv2.line(overlay, (p1.x(), p1.y()), (p2.x(), p2.y()), (0, 255, 0), 2)
                w_mm = self.line_true_length_mm(p1.x(), p1.y(), p2.x(), p2.y())
                cv2.putText(overlay, f"W: {w_px:.1f}px / {w_mm:.2f}mm", (mx + 8, my - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            if len(points) == 4:
                p3, p4 = points[2], points[3]
                h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
                mx, my = int((p3.x() + p4.x()) / 2), int((p3.y() + p4.y()) / 2)
                cv2.line(overlay, (p3.x(), p3.y()), (p4.x(), p4.y()), (255, 255, 0), 2)
                h_mm = self.line_true_length_mm(p3.x(), p3.y(), p4.x(), p4.y())
                cv2.putText(overlay, f"H: {h_px:.1f}px / {h_mm:.2f}mm", (mx + 8, my - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

                pts_i = np.array([[p.x(), p.y()] for p in points], dtype=np.int32)
                cv2.polylines(overlay, [pts_i], True, (0, 255, 0), 2)
                box = cv2.boxPoints(cv2.minAreaRect(pts_i.astype(np.float32)))
                cv2.polylines(overlay, [box.astype(np.int32)], True, (255, 0, 0), 2)

    def save_results(self, out_dir=None, image_info=None, image_path=None):
        if self.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        if image_info is None:
            image_info = {}

        if out_dir is None:
            out_dir = SCRIPT_DIR / "roi_measurement_results"

        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True)

        image_stem = Path(image_path).stem if image_path else "image"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = out_dir / f"{image_stem}_measurement_{timestamp}.json"
        overlay_path = out_dir / f"{image_stem}_overlay_{timestamp}.png"

        measurements = [
            self._build_roi_measurement(i, roi, image_info)
            for i, roi in enumerate(self.rois)
        ]

        segment_bounds = self.get_segment_bounds()
        segments_export = []
        for i, (sx1, sx2) in enumerate(segment_bounds):
            entry = {
                "segment": i + 1,
                "x_start_px": sx1,
                "x_end_px": sx2,
            }
            if i < len(self.segment_calibration):
                entry["label"] = self.segment_calibration[i].get("label", f"Segment {i + 1}")
                entry["width_mm_per_px"] = self.segment_calibration[i].get("width_mm_per_px", "")
                entry["height_mm_per_px"] = self.segment_calibration[i].get("height_mm_per_px", "")
            else:
                entry["label"] = f"Segment {i + 1}"
                entry["width_mm_per_px"] = ""
                entry["height_mm_per_px"] = ""
            segments_export.append(entry)

        output_data = {
            "title": "ROI Measurements (multi-ROI)" if self.rois else "Segment Calibration (no ROIs)",
            "roi_count": len(self.rois),
            "active_roi_index": (self.active_roi_index + 1) if self.active_roi_index is not None else "",
            "measurements": measurements,
            "boundary_lines_px": list(self.boundary_lines),
            "boundaries_locked": self.boundaries_locked,
            "segments": segments_export,
        }
        with open(json_path, "w") as f:
            json.dump(output_data, f, indent=4)

        overlay = self.display_img.copy()

        img_h_ov = overlay.shape[0]
        for line_x in self.boundary_lines:
            lx = int(round(line_x))
            cv2.line(overlay, (lx, 0), (lx, img_h_ov), (180, 130, 250), 2)
        for i, (sx1, sx2) in enumerate(segment_bounds):
            seg_label = segments_export[i]["label"]
            w_val = segments_export[i]["width_mm_per_px"]
            h_val = segments_export[i]["height_mm_per_px"]
            parts = []
            if w_val != "":
                parts.append(f"W:{float(w_val):.4f}")
            if h_val != "":
                parts.append(f"H:{float(h_val):.4f}")
            text = seg_label + (f" ({' / '.join(parts)} mm/px)" if parts else "")
            tx = int((sx1 + sx2) / 2) - 10
            cv2.putText(overlay, text, (max(5, tx), img_h_ov - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 130, 250), 2)

        for roi in self.rois:
            self._draw_roi_overlay(overlay, roi)

        cv2.imwrite(str(overlay_path), overlay)
        QMessageBox.information(self, "Saved",
            f"JSON:\n{json_path}\n\nOverlay:\n{overlay_path}")

    # ───────────── Defect LB (cross-segment "Master ROI" measurement) ─────────────
    # Parallel to _build_roi_measurement/_draw_roi_overlay/save_results above --
    # those are left untouched so MainWindow/InferenceWindow's existing export
    # paths are unaffected. Every mm value here is scope-aware: "segment" scope
    # degenerates to byte-identical results to the functions above; "master"
    # scope uses line_true_length_mm_split to correctly handle a line/extent
    # that physically crosses one or more segment boundaries.

    def _format_defect_roi_result(self, roi_index: int, roi: dict) -> list:
        result = []
        scope = roi.get("scope", "segment")
        rect = roi["rect"]
        rx, ry = rect.x(), rect.y()
        rw, rh = rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        active_tag = "  [ACTIVE]" if roi_index == self.active_roi_index else ""
        result.append(f"╔══════ ROI {roi_index + 1}{active_tag}  [{scope.upper()}] ══════")
        result.append(f"  Origin  : ({rx}, {ry}) px")
        result.append(f"  Size px : {rw} × {rh} px")
        result.append(f"  Size mm : {self._scoped_line_mm(rx, ry, rx + rw, ry, scope):.4f} × "
                       f"{self._scoped_line_mm(rx + rw / 2.0, ry, rx + rw / 2.0, ry + rh, scope):.4f} mm")

        if points:
            result.append("  ── Point values ──")
            for i, p in enumerate(points, 1):
                roi_x, roi_y = p.x() - rx, p.y() - ry
                pv = self.get_pixel_value(p.x(), p.y())
                result.append(f"  P{i}: ({p.x()},{p.y()}) roi({roi_x},{roi_y}) val={pv}")

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]
                c_px = circle["circumference_px"]
                a_px2 = circle["area_px2"]
                seg_idx = self.get_segment_index(circle["center_x"])
                seg_mm_per_px = self.get_segment_mm_per_px(circle["center_x"], axis="height")

                result.append("  ── Circle ──")
                result.append(f"  Center  : ({circle['center_x']:.2f}, {circle['center_y']:.2f}) px  [auto midpoint]")
                if self.boundary_lines:
                    result.append(f"  Segment : {seg_idx + 1}  ({seg_mm_per_px:.6f} mm/px)")
                result.append(f"  Radius  : {r_px:.2f} px  /  {self.segment_px_to_mm(r_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Diagonal/Diameter : {d_px:.2f} px  /  {self.segment_px_to_mm(d_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Circumference     : {c_px:.2f} px  /  {self.segment_px_to_mm(c_px, circle['center_x'], axis='height'):.4f} mm")
                result.append(f"  Area              : {a_px2:.2f} px² /  {(a_px2 * seg_mm_per_px * seg_mm_per_px):.4f} mm²")
            else:
                result.append("  Pick 2 circle points: P1=edge A, P2=opposite edge B.")
            return result

        if len(points) >= 2:
            p1, p2 = points[0], points[1]
            w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
            w_mm = self._scoped_line_mm(p1.x(), p1.y(), p2.x(), p2.y(), scope)
            segs_w = self.segments_touched_by_line(p1.x(), p1.y(), p2.x(), p2.y())
            result.append("  ── Width (P1→P2) ──")
            result.append(f"  {w_px:.2f} px  /  {w_mm:.4f} mm")
            if self.boundary_lines:
                if len(segs_w) > 1:
                    result.append(f"  Segments crossed : {segs_w}")
                else:
                    w_ref_x = (p1.x() + p2.x()) / 2.0
                    result.append(f"  Segment : {self.get_segment_index(w_ref_x) + 1}  "
                                   f"({self.get_segment_mm_per_px(w_ref_x, axis='width'):.6f} mm/px)")

        if len(points) == 4:
            p3, p4 = points[2], points[3]
            h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
            h_mm = self._scoped_line_mm(p3.x(), p3.y(), p4.x(), p4.y(), scope)
            segs_h = self.segments_touched_by_line(p3.x(), p3.y(), p4.x(), p4.y())
            result.append("  ── Height (P3→P4) ──")
            result.append(f"  {h_px:.2f} px  /  {h_mm:.4f} mm")
            if self.boundary_lines:
                if len(segs_h) > 1:
                    result.append(f"  Segments crossed : {segs_h}")
                else:
                    h_ref_x = (p3.x() + p4.x()) / 2.0
                    result.append(f"  Segment : {self.get_segment_index(h_ref_x) + 1}  "
                                   f"({self.get_segment_mm_per_px(h_ref_x, axis='height'):.6f} mm/px)")

        return result

    def get_defect_measurement_result(self):
        if not self.rois:
            return "[ NO ROI SELECTED ]"

        result = []
        result.append("════════ DEFECT LB ════════")
        if self.boundary_lines:
            result.append(f"  Boundaries : {len(self.boundary_lines)}  "
                           f"({'locked' if self.boundaries_locked else 'editable'})  "
                           f"→ {self.segment_count()} segments")
        result.append("")

        for i, roi in enumerate(self.rois):
            result.extend(self._format_defect_roi_result(i, roi))
            result.append("")

        return "\n".join(result).rstrip()

    def _build_defect_measurement(self, roi_index: int, roi: dict, image_info: dict) -> dict:
        scope = roi.get("scope", "segment")
        rect = roi["rect"]
        rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        rows = []
        for i, p in enumerate(points, 1):
            rows.append({
                "point_id": i,
                "full_x": p.x(), "full_y": p.y(),
                "roi_x": p.x() - rx, "roi_y": p.y() - ry,
                "pixel_value": self.get_pixel_value(p.x(), p.y())
            })

        measurement = {
            "roi_index": roi_index + 1,
            "roi_scope": scope,

            "tyre_name": image_info.get("tyre_name", ""),
            "diameter_in": image_info.get("diameter_in", ""),
            "surface_type": image_info.get("surface_type", ""),
            "actual_length_mm": image_info.get("actual_length_mm", ""),
            "actual_breadth_mm": image_info.get("actual_breadth_mm", ""),

            "measurement_type": measure_mode,
            "mm_per_px": self.mm_per_px,
            "roi_x": rx, "roi_y": ry,
            "roi_width_px": rw, "roi_height_px": rh,
            "roi_width_mm": self._scoped_line_mm(rx, ry, rx + rw, ry, scope),
            "roi_height_mm": self._scoped_line_mm(rx + rw / 2.0, ry, rx + rw / 2.0, ry + rh, scope),
            "points": rows,
            "line_width_px": "", "line_width_mm": "", "line_width_segment": "", "line_width_segments": [],
            "line_height_px": "", "line_height_mm": "", "line_height_segment": "", "line_height_segments": [],
            "circle_center_x": "", "circle_center_y": "", "circle_segment": "",
            "circle_edge1_x": "", "circle_edge1_y": "",
            "circle_edge2_x": "", "circle_edge2_y": "",
            "circle_radius_px": "", "circle_radius_mm": "",
            "circle_diameter_px": "", "circle_diameter_mm": "",
            "circle_circumference_px": "", "circle_circumference_mm": "",
            "circle_area_px2": "", "circle_area_mm2": "",
            "axis_width_px": "", "axis_height_px": "",
            "axis_width_mm": "", "axis_height_mm": "",
            "rotated_width_px": "", "rotated_height_px": "",
            "rotated_width_mm": "", "rotated_height_mm": ""
        }

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                edge1 = circle["edge1"]
                edge2 = circle["edge2"]
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]
                c_px = circle["circumference_px"]
                a_px2 = circle["area_px2"]

                measurement["circle_center_x"] = circle["center_x"]
                measurement["circle_center_y"] = circle["center_y"]
                measurement["circle_segment"] = self.get_segment_index(circle["center_x"]) + 1
                measurement["circle_edge1_x"] = edge1.x()
                measurement["circle_edge1_y"] = edge1.y()
                measurement["circle_edge2_x"] = edge2.x()
                measurement["circle_edge2_y"] = edge2.y()
                measurement["circle_radius_px"] = r_px
                measurement["circle_radius_mm"] = self.segment_px_to_mm(r_px, circle["center_x"], axis="height")
                measurement["circle_diameter_px"] = d_px
                measurement["circle_diameter_mm"] = self.segment_px_to_mm(d_px, circle["center_x"], axis="height")
                measurement["circle_circumference_px"] = c_px
                measurement["circle_circumference_mm"] = self.segment_px_to_mm(c_px, circle["center_x"], axis="height")
                measurement["circle_area_px2"] = a_px2
                seg_mm_per_px = self.get_segment_mm_per_px(circle["center_x"], axis="height")
                measurement["circle_area_mm2"] = a_px2 * seg_mm_per_px * seg_mm_per_px

        else:
            if len(points) >= 2:
                p1, p2 = points[0], points[1]
                line_w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                w_ref_x = (p1.x() + p2.x()) / 2.0
                measurement["line_width_px"] = line_w_px
                measurement["line_width_mm"] = self._scoped_line_mm(p1.x(), p1.y(), p2.x(), p2.y(), scope)
                measurement["line_width_segment"] = self.get_segment_index(w_ref_x) + 1
                measurement["line_width_segments"] = self.segments_touched_by_line(p1.x(), p1.y(), p2.x(), p2.y())

            if len(points) == 4:
                p3, p4 = points[2], points[3]
                line_h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
                h_ref_x = (p3.x() + p4.x()) / 2.0
                measurement["line_height_px"] = line_h_px
                measurement["line_height_mm"] = self._scoped_line_mm(p3.x(), p3.y(), p4.x(), p4.y(), scope)
                measurement["line_height_segment"] = self.get_segment_index(h_ref_x) + 1
                measurement["line_height_segments"] = self.segments_touched_by_line(p3.x(), p3.y(), p4.x(), p4.y())

                pts = np.array([[p.x(), p.y()] for p in points], dtype=np.float32)
                axis_w_px = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                axis_h_px = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                pts_ref_x = float(np.mean(pts[:, 0]))
                min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
                measurement["axis_width_px"] = axis_w_px
                measurement["axis_height_px"] = axis_h_px
                if scope == "master":
                    measurement["axis_width_mm"] = self.line_true_length_mm_split(min_x, ry, max_x, ry)
                else:
                    # Preserve the exact original reference point (mean of all 4
                    # picked points' x, not a min/max midpoint) so Segment ROI
                    # stays identical to the legacy calibration/measurement flow.
                    measurement["axis_width_mm"] = self.segment_px_to_mm(axis_w_px, pts_ref_x, axis="width")
                measurement["axis_height_mm"] = self.segment_px_to_mm(axis_h_px, pts_ref_x, axis="height")
                rr = cv2.minAreaRect(pts)
                box = cv2.boxPoints(rr)
                edge_a_px = float(np.hypot(*(box[1] - box[0])))
                edge_a_mm = self._scoped_line_mm(box[0][0], box[0][1], box[1][0], box[1][1], scope)
                edge_b_mm = self._scoped_line_mm(box[1][0], box[1][1], box[2][0], box[2][1], scope)
                measurement["rotated_width_px"] = float(rr[1][0])
                measurement["rotated_height_px"] = float(rr[1][1])
                if abs(edge_a_px - float(rr[1][0])) <= abs(edge_a_px - float(rr[1][1])):
                    measurement["rotated_width_mm"] = edge_a_mm
                    measurement["rotated_height_mm"] = edge_b_mm
                else:
                    measurement["rotated_width_mm"] = edge_b_mm
                    measurement["rotated_height_mm"] = edge_a_mm

        return measurement

    def _draw_defect_roi_overlay(self, overlay, roi: dict):
        scope = roi.get("scope", "segment")
        rect = roi["rect"]
        rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)
        roi_w_mm = self._scoped_line_mm(rx, ry, rx + rw, ry, scope)
        roi_h_mm = self._scoped_line_mm(rx + rw / 2.0, ry, rx + rw / 2.0, ry + rh, scope)
        cv2.putText(overlay, f"ROI: {rw}x{rh}px / {roi_w_mm:.2f}x{roi_h_mm:.2f}mm",
                    (rx + 4, max(20, ry - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        for i, p in enumerate(points, 1):
            cv2.circle(overlay, (p.x(), p.y()), 5, (0, 0, 255), -1)
            cv2.putText(overlay, f"P{i}", (p.x() + 8, p.y() - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                center = circle["center"]
                edge1 = circle["edge1"]
                edge2 = circle["edge2"]
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]

                cv2.circle(overlay, (center.x(), center.y()), int(round(r_px)), (0, 255, 0), 2)
                cv2.line(overlay, (edge1.x(), edge1.y()), (edge2.x(), edge2.y()), (255, 255, 0), 2)
                cv2.drawMarker(overlay, (center.x(), center.y()), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)

                mx, my = center.x(), center.y()
                cv2.putText(overlay, f"D: {d_px:.1f}px / {self.segment_px_to_mm(d_px, circle['center_x'], axis='height'):.2f}mm",
                            (mx + 8, my - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                cv2.putText(overlay, f"R: {r_px:.1f}px / {self.segment_px_to_mm(r_px, circle['center_x'], axis='height'):.2f}mm",
                            (center.x() + 8, center.y() + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        else:
            if len(points) >= 2:
                p1, p2 = points[0], points[1]
                w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                mx, my = int((p1.x() + p2.x()) / 2), int((p1.y() + p2.y()) / 2)
                cv2.line(overlay, (p1.x(), p1.y()), (p2.x(), p2.y()), (0, 255, 0), 2)
                w_mm = self._scoped_line_mm(p1.x(), p1.y(), p2.x(), p2.y(), scope)
                cv2.putText(overlay, f"W: {w_px:.1f}px / {w_mm:.2f}mm", (mx + 8, my - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            if len(points) == 4:
                p3, p4 = points[2], points[3]
                h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
                mx, my = int((p3.x() + p4.x()) / 2), int((p3.y() + p4.y()) / 2)
                cv2.line(overlay, (p3.x(), p3.y()), (p4.x(), p4.y()), (255, 255, 0), 2)
                h_mm = self._scoped_line_mm(p3.x(), p3.y(), p4.x(), p4.y(), scope)
                cv2.putText(overlay, f"H: {h_px:.1f}px / {h_mm:.2f}mm", (mx + 8, my - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    def save_defect_lb_results(self, out_dir=None, image_info=None, image_path=None):
        if self.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        if image_info is None:
            image_info = {}

        if out_dir is None:
            out_dir = SCRIPT_DIR / "Defect LB"

        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True)

        image_stem = Path(image_path).stem if image_path else "image"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = out_dir / f"{image_stem}_defect_lb_{timestamp}.json"
        overlay_path = out_dir / f"{image_stem}_defect_lb_overlay_{timestamp}.png"

        measurements = [
            self._build_defect_measurement(i, roi, image_info)
            for i, roi in enumerate(self.rois)
        ]

        segment_bounds = self.get_segment_bounds()
        segments_export = []
        for i, (sx1, sx2) in enumerate(segment_bounds):
            entry = {
                "segment": i + 1,
                "x_start_px": sx1,
                "x_end_px": sx2,
            }
            if i < len(self.segment_calibration):
                entry["label"] = self.segment_calibration[i].get("label", f"Segment {i + 1}")
                entry["width_mm_per_px"] = self.segment_calibration[i].get("width_mm_per_px", "")
                entry["height_mm_per_px"] = self.segment_calibration[i].get("height_mm_per_px", "")
            else:
                entry["label"] = f"Segment {i + 1}"
                entry["width_mm_per_px"] = ""
                entry["height_mm_per_px"] = ""
            segments_export.append(entry)

        output_data = {
            "title": "Defect LB Measurements" if self.rois else "Segment Calibration (no ROIs)",
            "roi_count": len(self.rois),
            "active_roi_index": (self.active_roi_index + 1) if self.active_roi_index is not None else "",
            "measurements": measurements,
            "boundary_lines_px": list(self.boundary_lines),
            "boundaries_locked": self.boundaries_locked,
            "segments": segments_export,
        }
        with open(json_path, "w") as f:
            json.dump(output_data, f, indent=4)

        overlay = self.display_img.copy()

        for roi in self.rois:
            self._draw_defect_roi_overlay(overlay, roi)

        cv2.imwrite(str(overlay_path), overlay)
        QMessageBox.information(self, "Saved",
            f"JSON:\n{json_path}\n\nOverlay:\n{overlay_path}")

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.base_pixmap is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setFont(QFont("Consolas", 10, QFont.Bold))

        z = self.zoom_factor

        def s(v):
            return int(round(v * z))

        # Lazily blit only the exposed region of the base image -- never ask
        # Qt to scale/composite a full-size pixmap, regardless of zoomed
        # widget size (materializing one is what silently rendered black on
        # very large images at high zoom).
        exposed = event.rect().intersected(self.rect())
        if not exposed.isEmpty():
            src_w = self.base_pixmap.width()
            src_h = self.base_pixmap.height()

            src_x0 = max(0, int(exposed.left() / z))
            src_y0 = max(0, int(exposed.top() / z))
            src_x1 = min(src_w, int(math.ceil((exposed.right() + 1) / z)))
            src_y1 = min(src_h, int(math.ceil((exposed.bottom() + 1) / z)))

            if src_x1 > src_x0 and src_y1 > src_y0:
                source_rect = QRect(src_x0, src_y0, src_x1 - src_x0, src_y1 - src_y0)
                painter.drawPixmap(exposed, self.base_pixmap, source_rect)

        def pt_img_to_view(p: QPoint) -> QPoint:
            return QPoint(s(p.x()), s(p.y()))

        def make_pen(color, width=2, style=Qt.SolidLine):
            pen = QPen(color, width, style)
            pen.setCosmetic(True)  # keep overlay line width same at all zoom levels
            return pen

        # Boundary lines + segment labels
        if self.original_img is not None:
            img_h = self.original_img.shape[0]
            view_h = s(img_h)

            line_color = QColor(148, 163, 184) if self.boundaries_locked else QColor(168, 139, 250)

            for i, line_x in enumerate(self.boundary_lines):
                vx = s(line_x)
                painter.setPen(make_pen(line_color, 2, Qt.SolidLine if self.boundaries_locked else Qt.DashLine))
                painter.drawLine(vx, 0, vx, view_h)

                if not self.boundaries_locked:
                    handle_w = 10
                    painter.setBrush(line_color)
                    painter.setPen(Qt.NoPen)
                    painter.drawRect(vx - handle_w // 2, 0, handle_w, 14)

                painter.setPen(line_color)
                painter.setFont(QFont("Consolas", 8, QFont.Bold))
                label = f" {line_x:.0f}px "
                painter.fillRect(vx + 3, 2, len(label) * 6 + 4, 14, QColor(0, 0, 0, 160))
                painter.drawText(vx + 5, 13, label)

            # Segment labels centered in each segment, only meaningful once >=1 boundary exists
            if self.boundary_lines:
                segment_bounds = self.get_segment_bounds()
                painter.setFont(QFont("Consolas", 9, QFont.Bold))
                for i, (sx1, sx2) in enumerate(segment_bounds):
                    cx = s((sx1 + sx2) / 2.0)
                    seg_label = f"SEG {i + 1}"
                    if i < len(self.segment_calibration):
                        w_val = self.segment_calibration[i].get("width_mm_per_px")
                        h_val = self.segment_calibration[i].get("height_mm_per_px")
                        if w_val or h_val:
                            w_str = f"{float(w_val):.4f}" if w_val else "—"
                            h_str = f"{float(h_val):.4f}" if h_val else "—"
                            seg_label += f"  (W:{w_str} / H:{h_str} mm/px)"
                    text_w = len(seg_label) * 7 + 8
                    label_x = max(0, cx - text_w // 2)
                    painter.fillRect(label_x, view_h - 22, text_w, 18, QColor(0, 0, 0, 160))
                    painter.setPen(QColor(52, 211, 153) if self.boundaries_locked else QColor(168, 139, 250))
                    painter.drawText(label_x + 4, view_h - 9, seg_label)

        # All ROIs (inactive ones dimmed, active one in full color)
        for roi_index, roi in enumerate(self.rois):
            is_active = (roi_index == self.active_roi_index)
            self._paint_roi(painter, s, pt_img_to_view, make_pen, roi_index, roi, is_active)

        # Inference detections
        for det_index, det in enumerate(self.detections):
            self._paint_detection(painter, s, make_pen, det_index, det)

        # Temp drawing rect (ROI currently being dragged out)
        if self.temp_rect is not None:
            tx, ty = self.temp_rect.x(), self.temp_rect.y()
            tw, th = self.temp_rect.width(), self.temp_rect.height()
            temp_view_rect = QRect(s(tx), s(ty), s(tw), s(th))
            painter.setPen(make_pen(QColor(0, 200, 255), 1, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(temp_view_rect)
            self._paint_edge_midpoints(painter, make_pen, temp_view_rect, QColor(236, 72, 153))

    def _paint_edge_midpoints(self, painter, make_pen, view_rect, color):
        """Small dot markers at the midpoint of each of a rectangle's 4 edges."""
        edge_midpoints = [
            QPoint(view_rect.center().x(), view_rect.top()),
            QPoint(view_rect.center().x(), view_rect.bottom()),
            QPoint(view_rect.left(), view_rect.center().y()),
            QPoint(view_rect.right(), view_rect.center().y()),
        ]
        for mp in edge_midpoints:
            painter.setPen(make_pen(color, 2))
            painter.setBrush(QColor(0, 0, 0, 0))
            painter.drawEllipse(mp, 5, 5)
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(mp, 2, 2)

    def _paint_roi(self, painter, s, pt_img_to_view, make_pen, roi_index, roi, is_active):
        rect = roi["rect"]
        points = roi["points"]
        measure_mode = roi["measure_mode"]

        rx, ry = rect.x(), rect.y()
        rw, rh = rect.width(), rect.height()
        view_rect = QRect(s(rx), s(ry), s(rw), s(rh))

        box_color = QColor(255, 220, 0) if is_active else QColor(120, 130, 150)
        primary_color = QColor(74, 222, 128) if is_active else QColor(120, 150, 135)
        secondary_color = QColor(56, 189, 248) if is_active else QColor(110, 140, 160)

        painter.setPen(make_pen(box_color, 2 if is_active else 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(view_rect)

        corner_len = 12
        for cx, cy, dx, dy in [
            (view_rect.left(), view_rect.top(), 1, 1),
            (view_rect.right(), view_rect.top(), -1, 1),
            (view_rect.left(), view_rect.bottom(), 1, -1),
            (view_rect.right(), view_rect.bottom(), -1, -1)
        ]:
            painter.setPen(make_pen(box_color, 3 if is_active else 2))
            painter.drawLine(cx, cy, cx + dx * corner_len, cy)
            painter.drawLine(cx, cy, cx, cy + dy * corner_len)

        self._paint_edge_midpoints(painter, make_pen, view_rect, QColor(236, 72, 153))

        painter.setPen(QPen(box_color, 1))
        painter.setFont(QFont("Consolas", 10, QFont.Bold))
        active_tag = " •ACTIVE" if is_active else ""
        label = f" ROI{roi_index + 1} {rw}×{rh}px{active_tag} "
        label_x = view_rect.left()
        label_y = max(0, view_rect.top() - 20)
        painter.fillRect(label_x, label_y, len(label) * 7 + 4, 18, QColor(0, 0, 0, 160))
        painter.drawText(label_x + 2, label_y + 14, label)

        if measure_mode == "circle":
            circle = self.get_circle_geometry(roi)
            if circle is not None:
                center = circle["center"]
                edge1 = circle["edge1"]
                edge2 = circle["edge2"]
                r_px = circle["radius_px"]
                d_px = circle["diameter_px"]

                center_v = pt_img_to_view(center)
                edge1_v = pt_img_to_view(edge1)
                edge2_v = pt_img_to_view(edge2)
                r_view = s(r_px)

                painter.setPen(make_pen(primary_color, 2 if is_active else 1))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(center_v, r_view, r_view)

                painter.setPen(make_pen(secondary_color, 2 if is_active else 1))
                painter.drawLine(edge1_v, edge2_v)

                painter.setPen(make_pen(primary_color, 2 if is_active else 1))
                painter.drawLine(center_v.x() - 7, center_v.y(), center_v.x() + 7, center_v.y())
                painter.drawLine(center_v.x(), center_v.y() - 7, center_v.x(), center_v.y() + 7)

                if is_active:
                    mx, my = center_v.x(), center_v.y()
                    label = f" D:{d_px:.1f}px / {self.segment_px_to_mm(d_px, circle['center_x'], axis='height'):.2f}mm "
                    painter.fillRect(mx, my - 16, len(label) * 7, 16, QColor(0, 0, 0, 160))
                    painter.setPen(secondary_color)
                    painter.drawText(mx, my - 3, label)

                    r_label = f" R:{r_px:.1f}px / {self.segment_px_to_mm(r_px, circle['center_x'], axis='height'):.2f}mm "
                    painter.fillRect(center_v.x() + 10, center_v.y() + 6, len(r_label) * 7, 16,
                                     QColor(0, 0, 0, 160))
                    painter.setPen(primary_color)
                    painter.drawText(center_v.x() + 10, center_v.y() + 19, r_label)

        else:
            if len(points) >= 2:
                p1, p2 = points[0], points[1]
                p1v, p2v = pt_img_to_view(p1), pt_img_to_view(p2)
                painter.setPen(make_pen(primary_color, 2 if is_active else 1))
                painter.drawLine(p1v, p2v)
                if is_active:
                    w_px = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                    mx, my = (p1v.x() + p2v.x()) // 2, (p1v.y() + p2v.y()) // 2
                    w_mm = self.line_true_length_mm(p1.x(), p1.y(), p2.x(), p2.y())
                    label = f" W:{w_px:.1f}px / {w_mm:.2f}mm "
                    painter.fillRect(mx, my - 16, len(label) * 7, 16, QColor(0, 0, 0, 160))
                    painter.setPen(primary_color)
                    painter.drawText(mx, my - 3, label)

            if len(points) == 4:
                p3, p4 = points[2], points[3]
                p3v, p4v = pt_img_to_view(p3), pt_img_to_view(p4)
                painter.setPen(make_pen(secondary_color, 2 if is_active else 1))
                painter.drawLine(p3v, p4v)
                if is_active:
                    h_px = math.hypot(p4.x() - p3.x(), p4.y() - p3.y())
                    mx, my = (p3v.x() + p4v.x()) // 2, (p3v.y() + p4v.y()) // 2
                    h_mm = self.line_true_length_mm(p3.x(), p3.y(), p4.x(), p4.y())
                    label = f" H:{h_px:.1f}px / {h_mm:.2f}mm "
                    painter.fillRect(mx, my - 16, len(label) * 7, 16, QColor(0, 0, 0, 160))
                    painter.setPen(secondary_color)
                    painter.drawText(mx, my - 3, label)

        # Live rubber-band preview line from the pending pair's anchor (P1/P3
        # or circle edge1) to the current cursor, until its pair point is clicked.
        if is_active and self.mode in ("pick_points", "pick_circle") and self.temp_point_preview is not None:
            n = len(points)
            if n % 2 == 1:
                anchor = points[-1]
                anchor_v = pt_img_to_view(anchor)
                preview_v = pt_img_to_view(self.temp_point_preview)
                preview_color = primary_color if n == 1 else secondary_color
                painter.setPen(make_pen(preview_color, 2, Qt.DashLine))
                painter.drawLine(anchor_v, preview_v)

                live_px = math.hypot(self.temp_point_preview.x() - anchor.x(),
                                      self.temp_point_preview.y() - anchor.y())
                live_ref_x = (anchor.x() + self.temp_point_preview.x()) / 2.0
                if measure_mode == "circle":
                    live_mm = self.segment_px_to_mm(live_px, live_ref_x, axis="height")
                else:
                    live_mm = self.line_true_length_mm(
                        anchor.x(), anchor.y(),
                        self.temp_point_preview.x(), self.temp_point_preview.y())
                prefix = "D" if measure_mode == "circle" else ("W" if n == 1 else "H")
                label = f" {prefix}:{live_px:.1f}px / {live_mm:.2f}mm "
                mx = (anchor_v.x() + preview_v.x()) // 2
                my = (anchor_v.y() + preview_v.y()) // 2
                painter.fillRect(mx, my - 16, len(label) * 7, 16, QColor(0, 0, 0, 160))
                painter.setPen(preview_color)
                painter.drawText(mx, my - 3, label)

                # While placing the height line (P3->P4), flag the moment it
                # crosses the width line (P1-P2) at a right angle -- shown
                # only for as long as that ~90 deg crossing holds.
                if n == 3 and measure_mode != "circle":
                    intersection = self._segment_intersection(
                        points[0], points[1], anchor, self.temp_point_preview)
                    if intersection is not None:
                        angle = self._angle_between_lines(
                            points[0], points[1], anchor, self.temp_point_preview)
                        if angle is not None and abs(angle - 90.0) <= 2.0:
                            ix, iy = intersection
                            ix_v, iy_v = s(ix), s(iy)
                            highlight = QColor(250, 204, 21)  # gold
                            painter.setPen(make_pen(highlight, 3, Qt.SolidLine))
                            painter.setBrush(Qt.NoBrush)
                            painter.drawRect(ix_v - 6, iy_v - 6, 12, 12)
                            angle_label = f" ⊥ {angle:.1f}° "
                            painter.fillRect(ix_v + 10, iy_v - 8, len(angle_label) * 7, 16,
                                             QColor(0, 0, 0, 180))
                            painter.setPen(highlight)
                            painter.drawText(ix_v + 12, iy_v + 4, angle_label)

        if measure_mode == "circle":
            colors = [primary_color, secondary_color]
        else:
            colors = [primary_color, primary_color, secondary_color, secondary_color]

        for i, p in enumerate(points):
            pv = pt_img_to_view(p)
            c = colors[i] if i < len(colors) else QColor(255, 100, 100)

            painter.setPen(make_pen(c, 2 if is_active else 1))
            painter.setBrush(QColor(0, 0, 0, 0))
            painter.drawEllipse(pv, 8, 8)

            painter.setBrush(c)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(pv, 3, 3)

            if is_active:
                point_label = f"P{i+1}"
                painter.setPen(c)
                painter.setFont(QFont("Consolas", 9, QFont.Bold))
                painter.fillRect(pv.x() + 10, pv.y() - 18, 28, 16, QColor(0, 0, 0, 180))
                painter.drawText(pv.x() + 11, pv.y() - 5, point_label)

    def _paint_detection(self, painter, s, make_pen, det_index, det):
        box = det["box"]
        cx, cy = det["rect_center"]

        color = QColor(34, 197, 94)  # green

        view_pts = [QPoint(s(int(p[0])), s(int(p[1]))) for p in box]

        painter.setPen(make_pen(color, 2))
        painter.setBrush(Qt.NoBrush)
        for i in range(4):
            painter.drawLine(view_pts[i], view_pts[(i + 1) % 4])

        true_mm = self.detection_true_mm(det)
        short_mm, long_mm = true_mm["short_mm"], true_mm["long_mm"]
        label = f" D{det_index + 1} {det['class_name']} {det['score']:.2f} | {short_mm:.2f}×{long_mm:.2f}mm "

        label_x = s(int(cx)) - (len(label) * 7) // 2
        label_y = s(int(cy)) - int(s(det["long_px"]) / 2) - 8

        painter.setFont(QFont("Consolas", 9, QFont.Bold))
        painter.fillRect(label_x, label_y - 14, len(label) * 7, 16, QColor(0, 0, 0, 180))
        painter.setPen(color)
        painter.drawText(label_x, label_y, label)

        # Precise width/height calipers -- one line each, crossing through the
        # shape's center, mirroring the manual ROI's P1-P2 (width, green) and
        # P3-P4 (height, cyan) lines.
        width_color = QColor(74, 222, 128)
        height_color = QColor(56, 189, 248)
        wl, hl = det["width_line"], det["height_line"]
        wl_p1 = QPoint(s(int(round(wl[0][0]))), s(int(round(wl[0][1]))))
        wl_p2 = QPoint(s(int(round(wl[1][0]))), s(int(round(wl[1][1]))))
        hl_p1 = QPoint(s(int(round(hl[0][0]))), s(int(round(hl[0][1]))))
        hl_p2 = QPoint(s(int(round(hl[1][0]))), s(int(round(hl[1][1]))))

        painter.setPen(make_pen(width_color, 2))
        painter.drawLine(wl_p1, wl_p2)
        painter.setPen(make_pen(height_color, 2))
        painter.drawLine(hl_p1, hl_p2)

        width_mm, height_mm = true_mm["width_mm"], true_mm["height_mm"]
        w_label = f" W:{width_mm:.2f}mm "
        h_label = f" H:{height_mm:.2f}mm "

        painter.setFont(QFont("Consolas", 8, QFont.Bold))
        painter.fillRect(wl_p1.x() + 4, wl_p1.y() - 16, len(w_label) * 6, 14, QColor(0, 0, 0, 180))
        painter.setPen(width_color)
        painter.drawText(wl_p1.x() + 6, wl_p1.y() - 5, w_label)

        painter.fillRect(hl_p1.x() + 4, hl_p1.y() + 4, len(h_label) * 6, 14, QColor(0, 0, 0, 180))
        painter.setPen(height_color)
        painter.drawText(hl_p1.x() + 6, hl_p1.y() + 15, h_label)



# ──────────────────────────── RULER ────────────────────────────────
class RulerWidget(QWidget):
    """Shows original-image pixel coordinates along one edge of the canvas.
    Stays in sync with the canvas zoom level and the scroll area's scrollbar."""

    THICKNESS = 24

    def __init__(self, orientation="horizontal"):
        super().__init__()
        self.orientation = orientation
        self.zoom_factor = 1.0
        self.scroll_offset = 0
        self.image_length = 0
        self.cursor_img_pos = None  # current mouse position in image px, or None

        if orientation == "horizontal":
            self.setFixedHeight(self.THICKNESS)
        else:
            self.setFixedWidth(self.THICKNESS)

        self.setStyleSheet("background-color: #f6f3fa;")

    def set_zoom(self, zoom_factor: float):
        self.zoom_factor = max(float(zoom_factor), 1e-6)
        self.update()

    def set_scroll_offset(self, offset: int):
        self.scroll_offset = int(offset)
        self.update()

    def set_image_length(self, length: int):
        self.image_length = max(0, int(length))
        self.update()

    def set_cursor_pos(self, img_pos):
        """img_pos: QPoint in original-image pixels, or None to hide the marker."""
        self.cursor_img_pos = img_pos
        self.update()

    def _pick_tick_interval(self):
        target_view_px = 60.0
        raw_interval = target_view_px / self.zoom_factor
        nice_steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250,
                      500, 1000, 2000, 2500, 5000, 10000, 20000, 50000]
        for step in nice_steps:
            if step >= raw_interval:
                return step
        return nice_steps[-1]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(246, 243, 250))
        painter.setPen(QColor(111, 93, 137))
        painter.setFont(QFont("Segoe UI", 8))

        if self.image_length <= 0:
            return

        interval = self._pick_tick_interval()
        start_img_px = int(self.scroll_offset / self.zoom_factor)
        first_tick = (start_img_px // interval) * interval

        widget_len = self.width() if self.orientation == "horizontal" else self.height()

        img_px = max(0, first_tick)
        while img_px <= self.image_length:
            view_px = int(round(img_px * self.zoom_factor)) - self.scroll_offset

            if 0 <= view_px <= widget_len:
                if self.orientation == "horizontal":
                    painter.drawLine(view_px, self.THICKNESS - 8, view_px, self.THICKNESS)
                    painter.drawText(view_px + 3, self.THICKNESS - 10, str(img_px))
                else:
                    painter.drawLine(self.THICKNESS - 8, view_px, self.THICKNESS, view_px)
                    painter.save()
                    painter.translate(self.THICKNESS - 10, view_px - 3)
                    painter.rotate(-90)
                    painter.drawText(0, 0, str(img_px))
                    painter.restore()
            elif view_px > widget_len:
                break

            img_px += interval

        # live cursor position marker (orange)
        if self.cursor_img_pos is not None:
            coord = self.cursor_img_pos.x() if self.orientation == "horizontal" else self.cursor_img_pos.y()
            view_px = int(round(coord * self.zoom_factor)) - self.scroll_offset
            if 0 <= view_px <= widget_len:
                painter.setPen(QColor(251, 191, 36))
                if self.orientation == "horizontal":
                    painter.drawLine(view_px, 0, view_px, self.THICKNESS)
                else:
                    painter.drawLine(0, view_px, self.THICKNESS, view_px)



# ─────────────────────────── IMAGE INFO PANEL ──────────────────────
class ImageInfoPanel(QFrame):
    """Sidebar widget capturing per-image metadata entered manually by the user."""

    SURFACE_TYPES = ["Inner", "Bead", "Sidewall", "Tread"]

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title = QLabel("IMAGE INFO")
        title.setObjectName("header")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        sub = QLabel("TYRE & STICKER METADATA")
        sub.setObjectName("subheader")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(sub)

        div = QFrame()
        div.setObjectName("divider")
        div.setFrameShape(QFrame.HLine)
        layout.addWidget(div)

        info_group = QGroupBox("DETAILS")
        info_layout = QFormLayout(info_group)
        info_layout.setLabelAlignment(Qt.AlignRight)
        info_layout.setSpacing(8)

        lbl_style = "color: #64748b; font-size: 11px;"

        lbl_tyre = QLabel("Tyre Name:")
        lbl_tyre.setStyleSheet(lbl_style)
        self.tyre_name_input = QLineEdit()
        self.tyre_name_input.setPlaceholderText("e.g. Amazer4G")
        info_layout.addRow(lbl_tyre, self.tyre_name_input)

        lbl_dia = QLabel("Tyre Diameter:")
        lbl_dia.setStyleSheet(lbl_style)
        self.diameter_input = NoScrollDoubleSpinBox()
        self.diameter_input.setRange(0, 200)
        self.diameter_input.setDecimals(2)
        self.diameter_input.setSuffix("  in")
        info_layout.addRow(lbl_dia, self.diameter_input)

        lbl_surface = QLabel("Surface Type:")
        lbl_surface.setStyleSheet(lbl_style)
        self.surface_type_input = QComboBox()
        self.surface_type_input.setEditable(True)
        self.surface_type_input.addItems(self.SURFACE_TYPES)
        self.surface_type_input.setCurrentIndex(-1)
        info_layout.addRow(lbl_surface, self.surface_type_input)

        lbl_length = QLabel("Manual Length (Sticker):")
        lbl_length.setStyleSheet(lbl_style)
        self.actual_length_input = NoScrollDoubleSpinBox()
        self.actual_length_input.setRange(0, 1000)
        self.actual_length_input.setDecimals(3)
        self.actual_length_input.setSuffix("  mm")
        info_layout.addRow(lbl_length, self.actual_length_input)

        lbl_breadth = QLabel("Manual Breadth (Sticker):")
        lbl_breadth.setStyleSheet(lbl_style)
        self.actual_breadth_input = NoScrollDoubleSpinBox()
        self.actual_breadth_input.setRange(0, 1000)
        self.actual_breadth_input.setDecimals(3)
        self.actual_breadth_input.setSuffix("  mm")
        info_layout.addRow(lbl_breadth, self.actual_breadth_input)

        hint = QLabel("Manual L/B = physically measured sticker size, used as ground truth for calibration.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 10px; padding-top: 4px;")
        info_layout.addRow("", hint)

        layout.addWidget(info_group)
        layout.addStretch()

    def reset(self):
        self.tyre_name_input.clear()
        self.diameter_input.setValue(0)
        self.surface_type_input.setCurrentIndex(-1)
        self.surface_type_input.clearEditText()
        self.actual_length_input.setValue(0)
        self.actual_breadth_input.setValue(0)

    def get_data(self) -> dict:
        return {
            "tyre_name": self.tyre_name_input.text().strip(),
            "diameter_in": self.diameter_input.value(),
            "surface_type": self.surface_type_input.currentText().strip(),
            "actual_length_mm": self.actual_length_input.value(),
            "actual_breadth_mm": self.actual_breadth_input.value(),
        }



# ──────────────────── SEGMENT CALIBRATION PANEL ─────────────────────
class SegmentCalibrationPanel(QFrame):
    """Sidebar widget for entering a px->mm calibration value per boundary segment."""

    calibrationPreviewChanged = pyqtSignal(list)  # any live edit — applies instantly, no disk write

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self.row_widgets = []
        self._build_ui()

    def _build_ui(self):
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(14, 14, 14, 14)
        self.layout_.setSpacing(10)

        title = QLabel("SEGMENT CALIBRATION")
        title.setObjectName("header")
        title.setAlignment(Qt.AlignCenter)
        self.layout_.addWidget(title)

        sub = QLabel("PER-BOUNDARY PX → MM")
        sub.setObjectName("subheader")
        sub.setAlignment(Qt.AlignCenter)
        self.layout_.addWidget(sub)

        div = QFrame()
        div.setObjectName("divider")
        div.setFrameShape(QFrame.HLine)
        self.layout_.addWidget(div)

        self.rows_group = QGroupBox("SEGMENTS")
        self.rows_layout = QVBoxLayout(self.rows_group)
        self.rows_layout.setSpacing(10)

        self.placeholder = QLabel(
            "Add boundary lines on the canvas, position them, "
            "then click SAVE BOUNDARY to configure calibration per segment.")
        self.placeholder.setWordWrap(True)
        self.placeholder.setStyleSheet("color: #64748b; font-size: 10px;")
        self.rows_layout.addWidget(self.placeholder)

        self.layout_.addWidget(self.rows_group)

        save_hint = QLabel(
            "Values apply to the canvas instantly as you type. "
            "Click the main SAVE button (toolbar) to export everything — "
            "boundaries, segments, and any ROI measurements — to one JSON.")
        save_hint.setWordWrap(True)
        save_hint.setStyleSheet("color: #64748b; font-size: 10px; padding-top: 4px;")
        self.layout_.addWidget(save_hint)

        self.layout_.addStretch()

    def _clear_rows(self):
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            w = item.widget()
            # self.placeholder is reused across rebuild() calls — never destroy it,
            # only remove it from the layout, or re-adding it later crashes PyQt.
            if w is not None and w is not self.placeholder:
                w.deleteLater()
        self.row_widgets = []

    def rebuild(self, segment_bounds, existing_calibration=None):
        self._clear_rows()

        if not segment_bounds:
            self.rows_layout.addWidget(self.placeholder)
            return

        for i, (x1, x2) in enumerate(segment_bounds):
            row_frame = QFrame()
            row_layout = QFormLayout(row_frame)
            row_layout.setLabelAlignment(Qt.AlignRight)
            row_layout.setSpacing(6)

            range_lbl = QLabel(f"[{x1:.0f} px → {x2:.0f} px]")
            range_lbl.setStyleSheet("color: #4b6080; font-size: 10px;")
            row_layout.addRow(range_lbl)

            label_edit = QLineEdit(f"Segment {i + 1}")
            lbl_style = "color: #64748b; font-size: 11px;"
            l1 = QLabel("Label:")
            l1.setStyleSheet(lbl_style)
            row_layout.addRow(l1, label_edit)

            width_mm_spin = NoScrollDoubleSpinBox()
            width_mm_spin.setRange(0.000001, 1e9)
            width_mm_spin.setDecimals(6)
            width_mm_spin.setValue(1.0)
            width_mm_spin.setSuffix("  mm/px")
            l2 = QLabel("Width cal:")
            l2.setStyleSheet(lbl_style)
            row_layout.addRow(l2, width_mm_spin)

            height_mm_spin = NoScrollDoubleSpinBox()
            height_mm_spin.setRange(0.000001, 1e9)
            height_mm_spin.setDecimals(6)
            height_mm_spin.setValue(1.0)
            height_mm_spin.setSuffix("  mm/px")
            l3 = QLabel("Height cal:")
            l3.setStyleSheet(lbl_style)
            row_layout.addRow(l3, height_mm_spin)

            if existing_calibration and i < len(existing_calibration):
                seg = existing_calibration[i]
                label_edit.setText(seg.get("label", f"Segment {i + 1}"))
                legacy_val = seg.get("mm_per_px")  # old single-value JSON fallback
                w_val = seg.get("width_mm_per_px", legacy_val)
                h_val = seg.get("height_mm_per_px", legacy_val)
                if w_val:
                    width_mm_spin.setValue(float(w_val))
                if h_val:
                    height_mm_spin.setValue(float(h_val))

            self.rows_layout.addWidget(row_frame)

            if i < len(segment_bounds) - 1:
                seg_div = QFrame()
                seg_div.setObjectName("divider")
                seg_div.setFrameShape(QFrame.HLine)
                self.rows_layout.addWidget(seg_div)

            self.row_widgets.append((label_edit, width_mm_spin, height_mm_spin))

            # Live preview: any edit updates the canvas immediately, no save needed.
            width_mm_spin.valueChanged.connect(self._emit_preview)
            height_mm_spin.valueChanged.connect(self._emit_preview)
            label_edit.textChanged.connect(self._emit_preview)

    def _emit_preview(self, *_args):
        if self.row_widgets:
            self.calibrationPreviewChanged.emit(self.get_calibration_data())

    def get_calibration_data(self) -> list:
        return [
            {
                "label": label_edit.text().strip() or f"Segment {i + 1}",
                "width_mm_per_px": width_mm_spin.value(),
                "height_mm_per_px": height_mm_spin.value(),
            }
            for i, (label_edit, width_mm_spin, height_mm_spin) in enumerate(self.row_widgets)
        ]



# ─────────────────────────── PX/MM PANEL ───────────────────────────
class PxMmPanel(QFrame):
    """Sidebar widget for direct conversion using user input: 1 px = N mm."""

    calibrationChanged = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self._roi_line_width_px = None
        self._roi_line_height_px = None
        self._roi_width_mm_per_px = 0.0
        self._roi_height_mm_per_px = 0.0
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # ── Header ──
        title = QLabel("PX → MM")
        title.setObjectName("header")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        sub = QLabel("USER SCALE CALIBRATION")
        sub.setObjectName("subheader")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(sub)

        div = QFrame()
        div.setObjectName("divider")
        div.setFrameShape(QFrame.HLine)
        layout.addWidget(div)

        # ── Direct scale group ──
        scale_group = QGroupBox("CALIBRATION")
        scale_layout = QFormLayout(scale_group)
        scale_layout.setLabelAlignment(Qt.AlignRight)
        scale_layout.setSpacing(8)

        lbl_direct = QLabel("1 px =")
        lbl_direct.setStyleSheet("color: #64748b; font-size: 11px;")
        self.mm_per_px_input = NoScrollDoubleSpinBox()
        self.mm_per_px_input.setRange(0.000001, 1e9)
        self.mm_per_px_input.setValue(1.0)
        self.mm_per_px_input.setDecimals(6)
        self.mm_per_px_input.setSuffix("  mm")
        self.mm_per_px_input.setToolTip("Enter how many millimeters one pixel represents. Example: 20 means 1 px = 20 mm.")
        self.mm_per_px_input.valueChanged.connect(self._update_all)
        scale_layout.addRow(lbl_direct, self.mm_per_px_input)

        self.scale_hint = QLabel("Example: 1 px = 20 mm → 10 px = 200 mm")
        self.scale_hint.setWordWrap(True)
        self.scale_hint.setStyleSheet("color: #64748b; font-size: 10px; padding-top: 4px;")
        scale_layout.addRow("", self.scale_hint)

        layout.addWidget(scale_group)

        # ── Derive calibration from a known distance ──
        derive_group = QGroupBox("DERIVE FROM KNOWN DISTANCE")
        derive_layout = QFormLayout(derive_group)
        derive_layout.setLabelAlignment(Qt.AlignRight)
        derive_layout.setSpacing(8)

        lbl_known_mm = QLabel("Known:")
        lbl_known_mm.setStyleSheet("color: #64748b; font-size: 11px;")
        self.known_mm_input = NoScrollDoubleSpinBox()
        self.known_mm_input.setRange(0.000001, 1e9)
        self.known_mm_input.setValue(10.0)
        self.known_mm_input.setDecimals(4)
        self.known_mm_input.setSuffix("  mm")
        self.known_mm_input.valueChanged.connect(self._update_derived)
        derive_layout.addRow(lbl_known_mm, self.known_mm_input)

        lbl_known_px = QLabel("Measured:")
        lbl_known_px.setStyleSheet("color: #64748b; font-size: 11px;")
        self.known_px_input = NoScrollDoubleSpinBox()
        self.known_px_input.setRange(0.000001, 1e9)
        self.known_px_input.setValue(600.0)
        self.known_px_input.setDecimals(3)
        self.known_px_input.setSuffix("  px")
        self.known_px_input.valueChanged.connect(self._update_derived)
        derive_layout.addRow(lbl_known_px, self.known_px_input)

        copy_btn_style = "padding: 0px; font-size: 13px;"

        lbl_derived_mm_per_px = QLabel("1 px =")
        lbl_derived_mm_per_px.setStyleSheet("color: #64748b; font-size: 11px;")
        self.derived_mm_per_px_result = QLabel("0.000000 mm")
        self.derived_mm_per_px_result.setObjectName("value_display")
        self.derived_mm_per_px_result.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        btn_copy_mm_per_px = QPushButton("⧉")
        btn_copy_mm_per_px.setFixedSize(26, 26)
        btn_copy_mm_per_px.setToolTip("Copy value")
        btn_copy_mm_per_px.setStyleSheet(copy_btn_style)
        btn_copy_mm_per_px.clicked.connect(
            lambda: self._copy_to_clipboard(f"{self._derived_mm_per_px:.6f}"))
        row_mm_per_px = QHBoxLayout()
        row_mm_per_px.addWidget(self.derived_mm_per_px_result, 1)
        row_mm_per_px.addWidget(btn_copy_mm_per_px)
        row_mm_per_px_widget = QWidget()
        row_mm_per_px_widget.setLayout(row_mm_per_px)
        derive_layout.addRow(lbl_derived_mm_per_px, row_mm_per_px_widget)

        lbl_derived_px_per_mm = QLabel("1 mm =")
        lbl_derived_px_per_mm.setStyleSheet("color: #64748b; font-size: 11px;")
        self.derived_px_per_mm_result = QLabel("0.000 px")
        self.derived_px_per_mm_result.setObjectName("value_display")
        self.derived_px_per_mm_result.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        btn_copy_px_per_mm = QPushButton("⧉")
        btn_copy_px_per_mm.setFixedSize(26, 26)
        btn_copy_px_per_mm.setToolTip("Copy value")
        btn_copy_px_per_mm.setStyleSheet(copy_btn_style)
        btn_copy_px_per_mm.clicked.connect(
            lambda: self._copy_to_clipboard(f"{self._derived_px_per_mm:.3f}"))
        row_px_per_mm = QHBoxLayout()
        row_px_per_mm.addWidget(self.derived_px_per_mm_result, 1)
        row_px_per_mm.addWidget(btn_copy_px_per_mm)
        row_px_per_mm_widget = QWidget()
        row_px_per_mm_widget.setLayout(row_px_per_mm)
        derive_layout.addRow(lbl_derived_px_per_mm, row_px_per_mm_widget)

        derive_hint = QLabel(
            "Example: a known 20mm feature measures 400px → 1 px = 0.05 mm.")
        derive_hint.setWordWrap(True)
        derive_hint.setStyleSheet("color: #64748b; font-size: 10px; padding-top: 4px;")
        derive_layout.addRow("", derive_hint)

        layout.addWidget(derive_group)

        # ── Derive width/height mm-per-px directly from the last CALCULATE'd
        # ROI's width/height line, reusing the same "Known" mm value above --
        # no need to retype the measured px by hand. ──
        roi_derive_group = QGroupBox("FROM ROI WIDTH/HEIGHT LINE")
        roi_derive_layout = QFormLayout(roi_derive_group)
        roi_derive_layout.setLabelAlignment(Qt.AlignRight)
        roi_derive_layout.setSpacing(8)

        lbl_roi_width_derived = QLabel("Width 1px =")
        lbl_roi_width_derived.setStyleSheet("color: #64748b; font-size: 11px;")
        self.roi_width_mm_per_px_result = QLabel("—")
        self.roi_width_mm_per_px_result.setObjectName("value_display")
        self.roi_width_mm_per_px_result.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        btn_copy_roi_width = QPushButton("⧉")
        btn_copy_roi_width.setFixedSize(26, 26)
        btn_copy_roi_width.setToolTip("Copy value")
        btn_copy_roi_width.setStyleSheet(copy_btn_style)
        btn_copy_roi_width.clicked.connect(
            lambda: self._copy_to_clipboard(f"{self._roi_width_mm_per_px:.6f}"))
        row_roi_width = QHBoxLayout()
        row_roi_width.addWidget(self.roi_width_mm_per_px_result, 1)
        row_roi_width.addWidget(btn_copy_roi_width)
        row_roi_width_widget = QWidget()
        row_roi_width_widget.setLayout(row_roi_width)
        roi_derive_layout.addRow(lbl_roi_width_derived, row_roi_width_widget)

        lbl_roi_height_derived = QLabel("Height 1px =")
        lbl_roi_height_derived.setStyleSheet("color: #64748b; font-size: 11px;")
        self.roi_height_mm_per_px_result = QLabel("—")
        self.roi_height_mm_per_px_result.setObjectName("value_display")
        self.roi_height_mm_per_px_result.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        btn_copy_roi_height = QPushButton("⧉")
        btn_copy_roi_height.setFixedSize(26, 26)
        btn_copy_roi_height.setToolTip("Copy value")
        btn_copy_roi_height.setStyleSheet(copy_btn_style)
        btn_copy_roi_height.clicked.connect(
            lambda: self._copy_to_clipboard(f"{self._roi_height_mm_per_px:.6f}"))
        row_roi_height = QHBoxLayout()
        row_roi_height.addWidget(self.roi_height_mm_per_px_result, 1)
        row_roi_height.addWidget(btn_copy_roi_height)
        row_roi_height_widget = QWidget()
        row_roi_height_widget.setLayout(row_roi_height)
        roi_derive_layout.addRow(lbl_roi_height_derived, row_roi_height_widget)

        roi_derive_hint = QLabel(
            "Uses the \"Known\" mm value above. Updates automatically each "
            "time you press CALCULATE on a width/height line ROI.")
        roi_derive_hint.setWordWrap(True)
        roi_derive_hint.setStyleSheet("color: #64748b; font-size: 10px; padding-top: 4px;")
        roi_derive_layout.addRow("", roi_derive_hint)

        layout.addWidget(roi_derive_group)

        layout.addStretch()
        self._update_all()
        self._update_derived()

    def mm_per_px(self) -> float:
        return max(float(self.mm_per_px_input.value()), 1e-12)

    def _update_all(self):
        self.calibrationChanged.emit(self.mm_per_px())

    def inject_px(self, px_value: float):
        """Call from main window to auto-fill the "Measured" px value in the
        Derive-from-known-distance section."""
        self.known_px_input.setValue(px_value)

    def _update_derived(self):
        known_mm = self.known_mm_input.value()
        known_px = self.known_px_input.value()

        self._derived_mm_per_px = known_mm / known_px if known_px > 0 else 0.0
        self._derived_px_per_mm = known_px / known_mm if known_mm > 0 else 0.0

        self.derived_mm_per_px_result.setText(f"{self._derived_mm_per_px:.6f} mm")
        self.derived_px_per_mm_result.setText(f"{self._derived_px_per_mm:.3f} px")

        self._update_roi_derived()

    def set_roi_line_lengths(self, width_px, height_px):
        """Call from the main window (after CALCULATE) with the active ROI's
        line_width_px/line_height_px, so the width/height mm-per-px below can
        be derived automatically from the fixed "Known" mm value instead of
        retyping the measured px by hand each time."""
        self._roi_line_width_px = width_px
        self._roi_line_height_px = height_px
        self._update_roi_derived()

    def _update_roi_derived(self):
        known_mm = self.known_mm_input.value()

        if self._roi_line_width_px:
            self._roi_width_mm_per_px = known_mm / self._roi_line_width_px
            self.roi_width_mm_per_px_result.setText(f"{self._roi_width_mm_per_px:.6f} mm")
        else:
            self._roi_width_mm_per_px = 0.0
            self.roi_width_mm_per_px_result.setText("—")

        if self._roi_line_height_px:
            self._roi_height_mm_per_px = known_mm / self._roi_line_height_px
            self.roi_height_mm_per_px_result.setText(f"{self._roi_height_mm_per_px:.6f} mm")
        else:
            self._roi_height_mm_per_px = 0.0
            self.roi_height_mm_per_px_result.setText("—")

    def _copy_to_clipboard(self, text: str):
        QApplication.clipboard().setText(text)


# ──────────────────────────── INFERENCE WINDOW ─────────────────────
class InferenceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Measure — YOLO Inference")
        if os.path.isfile(LOGO_ICON_PATH):
            self.setWindowIcon(QIcon(LOGO_ICON_PATH))
        self.resize(1200, 800)
        self.setMinimumSize(800, 560)
        self.current_image_path = None
        self.model = None
        self.model_path = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ──
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "background: #070c18; border-bottom: 1px solid #1a2540;")
        top_bar.setFixedHeight(52)
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(18, 0, 18, 0)
        top_bar_layout.setSpacing(8)

        app_title = QLabel("◈  YOLO INFERENCE")
        app_title.setStyleSheet(
            "color: #38bdf8; font-size: 16px; font-weight: bold; "
            "letter-spacing: 3px; font-family: Consolas;")
        top_bar_layout.addWidget(app_title)
        top_bar_layout.addStretch()

        self.status_label = QLabel("● READY")
        self.status_label.setStyleSheet(
            "color: #22c55e; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        top_bar_layout.addWidget(self.status_label)
        root.addWidget(top_bar)

        # ── Toolbar ──
        toolbar = QFrame()
        toolbar.setStyleSheet("background: #0a0f1a; border-bottom: 1px solid #141e30;")
        toolbar.setFixedHeight(52)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 0, 12, 0)
        tb_layout.setSpacing(6)

        self.btn_load = QPushButton("⊕  LOAD IMAGE")
        self.btn_load.setFixedHeight(34)
        tb_layout.addWidget(self.btn_load)

        zoom_div = QFrame()
        zoom_div.setObjectName("divider")
        zoom_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(zoom_div)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_in = QPushButton("+")
        zoom_btn_style = "padding: 0px; font-size: 16px;"
        for btn in (self.btn_zoom_out, self.btn_zoom_in):
            btn.setFixedSize(34, 34)
            btn.setStyleSheet(zoom_btn_style)

        self.zoom_input = NoScrollSpinBox()
        self.zoom_input.setRange(10, 1200)  # mirrors ImageCanvas.min_zoom/max_zoom (0.10-12.0)
        self.zoom_input.setValue(100)
        self.zoom_input.setSuffix("%")
        self.zoom_input.setFixedWidth(70)
        self.zoom_input.setAlignment(Qt.AlignCenter)
        self.zoom_input.setToolTip("Type an exact zoom percentage")
        self.zoom_input.setStyleSheet(
            "color: #93c5fd; font-size: 12px; font-family: Consolas; font-weight: bold;")

        tb_layout.addWidget(self.btn_zoom_out)
        tb_layout.addWidget(self.zoom_input)
        tb_layout.addWidget(self.btn_zoom_in)

        cal_div = QFrame()
        cal_div.setObjectName("divider")
        cal_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(cal_div)

        self.btn_load_calibration = QPushButton("📂 LOAD CALIBRATION")
        self.btn_load_calibration.setObjectName("accent")
        self.btn_load_calibration.setFixedHeight(34)
        tb_layout.addWidget(self.btn_load_calibration)

        model_div = QFrame()
        model_div.setObjectName("divider")
        model_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(model_div)

        self.btn_load_model = QPushButton("⚙ LOAD MODEL")
        self.btn_load_model.setFixedHeight(34)
        tb_layout.addWidget(self.btn_load_model)

        self.conf_threshold_input = NoScrollDoubleSpinBox()
        self.conf_threshold_input.setRange(0.01, 1.0)
        self.conf_threshold_input.setValue(0.25)
        self.conf_threshold_input.setDecimals(2)
        self.conf_threshold_input.setSingleStep(0.05)
        self.conf_threshold_input.setToolTip("YOLO confidence threshold")
        self.conf_threshold_input.setFixedWidth(70)
        tb_layout.addWidget(self.conf_threshold_input)

        self.btn_run_inference = QPushButton("▶ RUN INFERENCE")
        self.btn_run_inference.setObjectName("success")
        self.btn_save_inference = QPushButton("⊞ SAVE INFERENCE")
        self.btn_save_inference.setObjectName("success")
        for btn in (self.btn_run_inference, self.btn_save_inference):
            btn.setFixedHeight(34)
            tb_layout.addWidget(btn)

        tb_layout.addStretch()
        root.addWidget(toolbar)

        # ── Main area (2-pane: canvas | results) ──
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(2)
        main_splitter.setStyleSheet("QSplitter::handle { background: #1e2d45; }")

        canvas_container = QFrame()
        canvas_container.setObjectName("canvas_container")
        canvas_grid = QGridLayout(canvas_container)
        canvas_grid.setContentsMargins(0, 0, 0, 0)
        canvas_grid.setSpacing(0)

        self.canvas = ImageCanvas()
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.canvas.scroll_area = self.scroll_area

        self.h_ruler = RulerWidget("horizontal")
        self.v_ruler = RulerWidget("vertical")

        ruler_corner = QWidget()
        ruler_corner.setFixedSize(RulerWidget.THICKNESS, RulerWidget.THICKNESS)
        ruler_corner.setStyleSheet(
            "background-color: #f6f3fa; border-right: 1px solid #e9e1f1; "
            "border-bottom: 1px solid #e9e1f1;")

        canvas_grid.addWidget(ruler_corner, 0, 0)
        canvas_grid.addWidget(self.h_ruler, 0, 1)
        canvas_grid.addWidget(self.v_ruler, 1, 0)
        canvas_grid.addWidget(self.scroll_area, 1, 1)

        main_splitter.addWidget(canvas_container)

        # Right: results
        right_panel = QFrame()
        right_panel.setFixedWidth(300)
        right_panel.setStyleSheet("background: #0a0f1a; border-left: 1px solid #141e30;")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        res_title = QLabel("INFERENCE RESULTS")
        res_title.setObjectName("section_title")
        res_title.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(res_title)

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        right_layout.addWidget(self.result_box)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([900, 300])

        root.addWidget(main_splitter, 1)

        # ── Connect buttons ──
        self.btn_load.clicked.connect(self.load_image)
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.zoom_input.valueChanged.connect(self._on_zoom_input_changed)
        self.btn_load_calibration.clicked.connect(self.load_calibration)
        self.btn_load_model.clicked.connect(self.load_model)
        self.btn_run_inference.clicked.connect(self.run_inference)
        self.btn_save_inference.clicked.connect(self.save_inference)

        self.scroll_area.horizontalScrollBar().valueChanged.connect(self.h_ruler.set_scroll_offset)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self.v_ruler.set_scroll_offset)
        self.canvas.zoomChanged.connect(self.h_ruler.set_zoom)
        self.canvas.zoomChanged.connect(self.v_ruler.set_zoom)
        self.canvas.cursorMoved.connect(self._on_canvas_cursor_moved)

    # ── Helpers ──
    def _set_status(self, text, color="#22c55e"):
        self.status_label.setStyleSheet(
            f"color: {color}; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        self.status_label.setText(f"● {text}")

    def _viewport_center_widget_pos(self):
        vp = self.scroll_area.viewport()
        hbar = self.scroll_area.horizontalScrollBar()
        vbar = self.scroll_area.verticalScrollBar()
        return QPoint(hbar.value() + vp.width() // 2, vbar.value() + vp.height() // 2)

    def zoom_in(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor * 1.25, self._viewport_center_widget_pos())

    def zoom_out(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor / 1.25, self._viewport_center_widget_pos())

    def _on_zoom_changed(self, zoom_factor: float):
        self.zoom_input.blockSignals(True)
        self.zoom_input.setValue(round(zoom_factor * 100))
        self.zoom_input.blockSignals(False)

    def _on_zoom_input_changed(self, value):
        self.canvas.zoom_to_point(value / 100.0, self._viewport_center_widget_pos())

    def _on_canvas_cursor_moved(self, img_pos):
        self.h_ruler.set_cursor_pos(img_pos)
        self.v_ruler.set_cursor_pos(img_pos)

    # ── Slots ──
    def load_image(self, selected_path=None):
        path = selected_path
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Image", "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        try:
            self.canvas.load_image(path)
            self.current_image_path = path
            h, w = self.canvas.original_img.shape[:2]
            dtype = self.canvas.original_img.dtype

            self.h_ruler.set_image_length(w)
            self.v_ruler.set_image_length(h)
            self.h_ruler.set_zoom(self.canvas.zoom_factor)
            self.v_ruler.set_zoom(self.canvas.zoom_factor)
            self.h_ruler.set_scroll_offset(self.scroll_area.horizontalScrollBar().value())
            self.v_ruler.set_scroll_offset(self.scroll_area.verticalScrollBar().value())

            self.result_box.setText(
                f"Image loaded ✓\n\n"
                f"  Width  : {w} px\n"
                f"  Height : {h} px\n"
                f"  Dtype  : {dtype}\n\n"
                f"Next → Load calibration (optional), then Load model, then Run inference.")
            self._set_status("IMAGE LOADED")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def load_calibration(self, selected_path=None):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        path = selected_path
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Calibration JSON", "",
                "JSON Files (*.json)")
        if not path:
            return

        try:
            with open(path, "r") as f:
                data = json.load(f)

            boundary_lines = data.get("boundary_lines_px", [])
            segments = data.get("segments", [])
            segment_calibration = [
                {
                    "label": seg.get("label", f"Segment {i + 1}"),
                    "width_mm_per_px": seg.get("width_mm_per_px", seg.get("mm_per_px")) or 1.0,
                    "height_mm_per_px": seg.get("height_mm_per_px", seg.get("mm_per_px")) or 1.0,
                }
                for i, seg in enumerate(segments)
            ]

            self.canvas.load_calibration(boundary_lines, segment_calibration)
            self._set_status(f"CALIBRATION LOADED: {Path(path).name}", "#34d399")
        except Exception as e:
            QMessageBox.critical(self, "Calibration Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def load_model(self, selected_path=None):
        path = selected_path
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select YOLO Model", "",
                "PyTorch Model (*.pt)")
        if not path:
            return
        try:
            self._set_status("LOADING MODEL...", "#fbbf24")
            QApplication.processEvents()
            self.model = YOLO(path)
            self.model_path = path
            self._set_status(f"MODEL LOADED: {Path(path).name}", "#34d399")
        except Exception as e:
            QMessageBox.critical(self, "Model Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def run_inference(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        if self.model is None:
            QMessageBox.warning(self, "No Model", "Load a YOLO model first.")
            return

        self._set_status("RUNNING INFERENCE...", "#fbbf24")
        QApplication.processEvents()
        try:
            detections = inference_utils.run_sticker_inference(
                self.model,
                self.canvas.original_img,
                conf_threshold=self.conf_threshold_input.value(),
            )
            self.canvas.set_detections(detections)
            self.result_box.setText(self.canvas.get_detection_result())
            self._set_status(f"{len(detections)} DETECTED", "#38bdf8")
        except Exception as e:
            QMessageBox.critical(self, "Inference Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def save_inference(self):
        self.canvas.save_inference_results(image_path=self.current_image_path)


# ──────────────────────────── DEFECT LB WINDOW ──────────────────────────
class DefectLBWindow(QMainWindow):
    """Load an already-calibrated image and measure defects that may span
    multiple calibration segments. Segment ROI = identical math to the
    existing calibration/measurement flow; Master ROI = split-and-sum
    correction for lines/extents that cross a segment boundary."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Measure — Defect LB")
        if os.path.isfile(LOGO_ICON_PATH):
            self.setWindowIcon(QIcon(LOGO_ICON_PATH))
        self.resize(1200, 800)
        self.setMinimumSize(800, 560)
        self.current_image_path = None
        self._results_dirty_sig = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ──
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "background: #070c18; border-bottom: 1px solid #1a2540;")
        top_bar.setFixedHeight(52)
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(18, 0, 18, 0)
        top_bar_layout.setSpacing(8)

        app_title = QLabel("◈  DEFECT LB")
        app_title.setStyleSheet(
            "color: #38bdf8; font-size: 16px; font-weight: bold; "
            "letter-spacing: 3px; font-family: Consolas;")
        top_bar_layout.addWidget(app_title)
        top_bar_layout.addStretch()

        self.status_label = QLabel("● READY")
        self.status_label.setStyleSheet(
            "color: #22c55e; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        top_bar_layout.addWidget(self.status_label)
        root.addWidget(top_bar)

        # ── Toolbar ──
        toolbar = QFrame()
        toolbar.setStyleSheet("background: #0a0f1a; border-bottom: 1px solid #141e30;")
        toolbar.setFixedHeight(52)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 0, 12, 0)
        tb_layout.setSpacing(6)

        self.btn_load = QPushButton("⊕  LOAD IMAGE")
        self.btn_load.setFixedHeight(34)
        tb_layout.addWidget(self.btn_load)

        zoom_div = QFrame()
        zoom_div.setObjectName("divider")
        zoom_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(zoom_div)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_in = QPushButton("+")
        zoom_btn_style = "padding: 0px; font-size: 16px;"
        for btn in (self.btn_zoom_out, self.btn_zoom_in):
            btn.setFixedSize(34, 34)
            btn.setStyleSheet(zoom_btn_style)

        self.zoom_input = NoScrollSpinBox()
        self.zoom_input.setRange(10, 1200)  # mirrors ImageCanvas.min_zoom/max_zoom (0.10-12.0)
        self.zoom_input.setValue(100)
        self.zoom_input.setSuffix("%")
        self.zoom_input.setFixedWidth(70)
        self.zoom_input.setAlignment(Qt.AlignCenter)
        self.zoom_input.setToolTip("Type an exact zoom percentage")
        self.zoom_input.setStyleSheet(
            "color: #93c5fd; font-size: 12px; font-family: Consolas; font-weight: bold;")

        tb_layout.addWidget(self.btn_zoom_out)
        tb_layout.addWidget(self.zoom_input)
        tb_layout.addWidget(self.btn_zoom_in)

        cal_div = QFrame()
        cal_div.setObjectName("divider")
        cal_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(cal_div)

        self.btn_load_calibration = QPushButton("📂 LOAD CALIBRATION")
        self.btn_load_calibration.setObjectName("accent")
        self.btn_load_calibration.setFixedHeight(34)
        tb_layout.addWidget(self.btn_load_calibration)

        roi_div = QFrame()
        roi_div.setObjectName("divider")
        roi_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(roi_div)

        self.btn_draw_segment_roi = QPushButton("⬜ DRAW SEGMENT ROI")
        self.btn_draw_master_roi = QPushButton("⬛ DRAW MASTER ROI")
        self.btn_draw_master_roi.setToolTip(
            "Defect crosses more than one calibration segment — uses the "
            "split-and-sum correction instead of a single segment's rate.")
        self.btn_draw_master_roi.setStyleSheet(
            "QPushButton { border: 1px solid #f59e0b; color: #fbbf24; } "
            "QPushButton:hover { background: #4a2e0a; }")
        self.btn_pick_points = QPushButton("⊙ PICK 4 PTS")
        self.btn_undo = QPushButton("↺ UNDO")
        for btn in (self.btn_draw_segment_roi, self.btn_draw_master_roi,
                    self.btn_pick_points, self.btn_undo):
            btn.setFixedHeight(34)
            tb_layout.addWidget(btn)

        save_div = QFrame()
        save_div.setObjectName("divider")
        save_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(save_div)

        self.btn_save_defect_lb = QPushButton("⊞ SAVE DEFECT LB")
        self.btn_save_defect_lb.setObjectName("success")
        self.btn_save_defect_lb.setFixedHeight(34)
        tb_layout.addWidget(self.btn_save_defect_lb)

        self.btn_reset = QPushButton("↺ RESET")
        self.btn_reset.setObjectName("danger")
        self.btn_reset.setFixedHeight(34)
        tb_layout.addWidget(self.btn_reset)

        tb_layout.addStretch()

        self.mode_indicator = QLabel("MODE: IDLE")
        self.mode_indicator.setStyleSheet(
            "color: #3d4a60; font-size: 10px; font-family: Consolas; letter-spacing: 2px;")
        tb_layout.addWidget(self.mode_indicator)

        root.addWidget(toolbar)

        # ── Main area (2-pane: canvas | results) ──
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(2)
        main_splitter.setStyleSheet("QSplitter::handle { background: #1e2d45; }")

        canvas_container = QFrame()
        canvas_container.setObjectName("canvas_container")
        canvas_grid = QGridLayout(canvas_container)
        canvas_grid.setContentsMargins(0, 0, 0, 0)
        canvas_grid.setSpacing(0)

        self.canvas = ImageCanvas()
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.canvas.scroll_area = self.scroll_area

        self.h_ruler = RulerWidget("horizontal")
        self.v_ruler = RulerWidget("vertical")

        ruler_corner = QWidget()
        ruler_corner.setFixedSize(RulerWidget.THICKNESS, RulerWidget.THICKNESS)
        ruler_corner.setStyleSheet(
            "background-color: #f6f3fa; border-right: 1px solid #e9e1f1; "
            "border-bottom: 1px solid #e9e1f1;")

        canvas_grid.addWidget(ruler_corner, 0, 0)
        canvas_grid.addWidget(self.h_ruler, 0, 1)
        canvas_grid.addWidget(self.v_ruler, 1, 0)
        canvas_grid.addWidget(self.scroll_area, 1, 1)

        main_splitter.addWidget(canvas_container)

        # Right: results
        right_panel = QFrame()
        right_panel.setFixedWidth(300)
        right_panel.setStyleSheet("background: #0a0f1a; border-left: 1px solid #141e30;")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        res_title = QLabel("DEFECT LB RESULTS")
        res_title.setObjectName("section_title")
        res_title.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(res_title)

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        right_layout.addWidget(self.result_box)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([900, 300])

        root.addWidget(main_splitter, 1)

        # ── Connect buttons ──
        self.btn_load.clicked.connect(self.load_image)
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.zoom_input.valueChanged.connect(self._on_zoom_input_changed)
        self.btn_load_calibration.clicked.connect(self.load_calibration)
        self.btn_draw_segment_roi.clicked.connect(self.draw_segment_roi)
        self.btn_draw_master_roi.clicked.connect(self.draw_master_roi)
        self.btn_pick_points.clicked.connect(self.pick_points)
        self.btn_undo.clicked.connect(self.undo_last_action)
        self.btn_save_defect_lb.clicked.connect(self.save_defect_lb)
        self.btn_reset.clicked.connect(self.reset)

        undo_shortcut = QShortcut(QKeySequence.Undo, self)
        undo_shortcut.activated.connect(self.undo_last_action)

        self.scroll_area.horizontalScrollBar().valueChanged.connect(self.h_ruler.set_scroll_offset)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self.v_ruler.set_scroll_offset)
        self.canvas.zoomChanged.connect(self.h_ruler.set_zoom)
        self.canvas.zoomChanged.connect(self.v_ruler.set_zoom)
        self.canvas.cursorMoved.connect(self._on_canvas_cursor_moved)

        # Live results panel: mouse handlers on ImageCanvas aren't touched by
        # this window, so a lightweight poll (cheap dirty-check signature)
        # picks up new/updated ROIs instead.
        self._results_timer = QTimer(self)
        self._results_timer.setInterval(300)
        self._results_timer.timeout.connect(self._refresh_results)
        self._results_timer.start()

    # ── Helpers ──
    def _set_status(self, text, color="#22c55e"):
        self.status_label.setStyleSheet(
            f"color: {color}; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        self.status_label.setText(f"● {text}")

    def _set_mode_indicator(self, text):
        self.mode_indicator.setText(f"MODE: {text}")

    def _viewport_center_widget_pos(self):
        vp = self.scroll_area.viewport()
        hbar = self.scroll_area.horizontalScrollBar()
        vbar = self.scroll_area.verticalScrollBar()
        return QPoint(hbar.value() + vp.width() // 2, vbar.value() + vp.height() // 2)

    def zoom_in(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor * 1.25, self._viewport_center_widget_pos())

    def zoom_out(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor / 1.25, self._viewport_center_widget_pos())

    def _on_zoom_changed(self, zoom_factor: float):
        self.zoom_input.blockSignals(True)
        self.zoom_input.setValue(round(zoom_factor * 100))
        self.zoom_input.blockSignals(False)

    def _on_zoom_input_changed(self, value):
        self.canvas.zoom_to_point(value / 100.0, self._viewport_center_widget_pos())

    def _on_canvas_cursor_moved(self, img_pos):
        self.h_ruler.set_cursor_pos(img_pos)
        self.v_ruler.set_cursor_pos(img_pos)

    def _refresh_results(self):
        sig = (len(self.canvas.rois),
               tuple(len(r["points"]) for r in self.canvas.rois),
               self.canvas.active_roi_index)
        if sig != self._results_dirty_sig:
            self._results_dirty_sig = sig
            self.result_box.setText(self.canvas.get_defect_measurement_result())

    # ── Slots ──
    def load_image(self, selected_path=None):
        path = selected_path
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Image", "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        try:
            self.canvas.load_image(path)
            self.current_image_path = path
            h, w = self.canvas.original_img.shape[:2]

            self.h_ruler.set_image_length(w)
            self.v_ruler.set_image_length(h)
            self.h_ruler.set_zoom(self.canvas.zoom_factor)
            self.v_ruler.set_zoom(self.canvas.zoom_factor)
            self.h_ruler.set_scroll_offset(self.scroll_area.horizontalScrollBar().value())
            self.v_ruler.set_scroll_offset(self.scroll_area.verticalScrollBar().value())

            self._results_dirty_sig = None
            self.result_box.setText(
                f"Image loaded ✓\n\n"
                f"  Width  : {w} px\n"
                f"  Height : {h} px\n\n"
                f"Next → Load calibration, then DRAW SEGMENT ROI or DRAW MASTER ROI.")
            self._set_status("IMAGE LOADED")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def load_calibration(self, selected_path=None):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        path = selected_path
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Calibration JSON", "",
                "JSON Files (*.json)")
        if not path:
            return

        try:
            with open(path, "r") as f:
                data = json.load(f)

            boundary_lines = data.get("boundary_lines_px", [])
            segments = data.get("segments", [])
            segment_calibration = [
                {
                    "label": seg.get("label", f"Segment {i + 1}"),
                    "width_mm_per_px": seg.get("width_mm_per_px", seg.get("mm_per_px")) or 1.0,
                    "height_mm_per_px": seg.get("height_mm_per_px", seg.get("mm_per_px")) or 1.0,
                }
                for i, seg in enumerate(segments)
            ]

            self.canvas.load_calibration(boundary_lines, segment_calibration)
            self._set_status(f"CALIBRATION LOADED: {Path(path).name}", "#34d399")
        except Exception as e:
            QMessageBox.critical(self, "Calibration Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def draw_segment_roi(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        self.canvas.set_pending_roi_scope("segment")
        self.canvas.set_draw_roi_mode()
        self._set_mode_indicator("DRAW SEGMENT ROI")
        self._set_status("DRAW SEGMENT ROI", "#fbbf24")

    def draw_master_roi(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        self.canvas.set_pending_roi_scope("master")
        self.canvas.set_draw_roi_mode()
        self._set_mode_indicator("DRAW MASTER ROI")
        self._set_status("DRAW MASTER ROI", "#fbbf24")

    def pick_points(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        self.canvas.set_pick_points_mode()
        self._set_mode_indicator("PICK POINTS")
        self._set_status("PICK 4 POINTS", "#34d399")

    def save_defect_lb(self):
        self.canvas.save_defect_lb_results(image_path=self.current_image_path)

    def reset(self):
        self.canvas.reset_all()
        self._results_dirty_sig = None
        self.result_box.setText("[ RESET ]\n\nReady for a new measurement.")
        self._set_mode_indicator("IDLE")
        self._set_status("READY")

    def undo_last_action(self):
        if not self.canvas.undo_stack:
            return
        self.canvas.undo_last_action()
        self._results_dirty_sig = None
        self._refresh_results()


# ──────────────────────────── MAIN WINDOW ──────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ROI · 4-Point + 2-Edge Circle Measurement  //  direct px→mm")
        if os.path.isfile(LOGO_ICON_PATH):
            self.setWindowIcon(QIcon(LOGO_ICON_PATH))
        self.resize(1440, 860)
        self.setMinimumSize(900, 600)
        self.current_image_path = None
        self.inference_window = None
        self.defect_lb_window = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ──
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "background: #070c18; border-bottom: 1px solid #1a2540;")
        top_bar.setFixedHeight(52)
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(18, 0, 18, 0)
        top_bar_layout.setSpacing(8)

        app_title = QLabel("◈  VISION MEASURE")
        app_title.setStyleSheet(
            "color: #38bdf8; font-size: 16px; font-weight: bold; "
            "letter-spacing: 3px; font-family: Consolas;")
        top_bar_layout.addWidget(app_title)

        app_sub = QLabel("ROI + 4-POINT + 2-EDGE CIRCLE PIXEL TOOL")
        app_sub.setStyleSheet(
            "color: #2d3a52; font-size: 10px; letter-spacing: 2px; "
            "font-family: Consolas; padding-top: 4px;")
        top_bar_layout.addWidget(app_sub)
        top_bar_layout.addStretch()

        self.status_label = QLabel("● READY")
        self.status_label.setStyleSheet(
            "color: #22c55e; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        top_bar_layout.addWidget(self.status_label)
        root.addWidget(top_bar)

        # ── Toolbar ──
        toolbar = QFrame()
        toolbar.setStyleSheet(
            "background: #0a0f1a; border-bottom: 1px solid #141e30;")
        toolbar.setFixedHeight(52)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 0, 12, 0)
        tb_layout.setSpacing(6)

        self.btn_load = QPushButton("⊕  LOAD IMAGE")
        self.btn_draw_roi = QPushButton("⬜  DRAW ROI")
        self.btn_pick_points = QPushButton("⊙  PICK 4 PTS")
        self.btn_pick_circle = QPushButton("○  CIRCLE")
        self.btn_measure = QPushButton("◎  CALCULATE")
        self.btn_save = QPushButton("⊞  SAVE")
        self.btn_reset = QPushButton("↺  RESET")

        self.btn_draw_roi.setObjectName("accent")
        self.btn_measure.setObjectName("success")
        self.btn_save.setObjectName("success")
        self.btn_reset.setObjectName("danger")

        for btn in [self.btn_load, self.btn_draw_roi, self.btn_pick_points,
                    self.btn_pick_circle, self.btn_measure, self.btn_save, self.btn_reset]:
            btn.setFixedHeight(34)
            tb_layout.addWidget(btn)

        zoom_div = QFrame()
        zoom_div.setObjectName("divider")
        zoom_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(zoom_div)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_in = QPushButton("+")
        zoom_btn_style = "padding: 0px; font-size: 16px;"
        for btn in (self.btn_zoom_out, self.btn_zoom_in):
            btn.setFixedSize(34, 34)
            btn.setStyleSheet(zoom_btn_style)

        self.zoom_input = NoScrollSpinBox()
        self.zoom_input.setRange(10, 1200)  # mirrors ImageCanvas.min_zoom/max_zoom (0.10-12.0)
        self.zoom_input.setValue(100)
        self.zoom_input.setSuffix("%")
        self.zoom_input.setFixedWidth(70)
        self.zoom_input.setAlignment(Qt.AlignCenter)
        self.zoom_input.setToolTip("Type an exact zoom percentage")
        self.zoom_input.setStyleSheet(
            "color: #93c5fd; font-size: 12px; font-family: Consolas; font-weight: bold;")

        tb_layout.addWidget(self.btn_zoom_out)
        tb_layout.addWidget(self.zoom_input)
        tb_layout.addWidget(self.btn_zoom_in)

        boundary_div = QFrame()
        boundary_div.setObjectName("divider")
        boundary_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(boundary_div)

        self.btn_load_calibration = QPushButton("📂 LOAD CALIBRATION")
        self.btn_add_line = QPushButton("┆+ ADD LINE")
        self.btn_save_boundary = QPushButton("⛓ SAVE BOUNDARY")
        self.btn_reset_boundary = QPushButton("↺ RESET BOUNDARY")

        self.btn_load_calibration.setObjectName("accent")
        self.btn_save_boundary.setObjectName("accent")
        self.btn_reset_boundary.setObjectName("danger")

        for btn in (self.btn_load_calibration, self.btn_add_line, self.btn_save_boundary, self.btn_reset_boundary):
            btn.setFixedHeight(34)
            tb_layout.addWidget(btn)

        inference_div = QFrame()
        inference_div.setObjectName("divider")
        inference_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(inference_div)

        self.btn_open_inference = QPushButton("▶ RUN INFERENCE")
        self.btn_open_inference.setObjectName("success")
        self.btn_open_inference.setFixedHeight(34)
        self.btn_open_inference.setToolTip("Open the YOLO Inference window")
        tb_layout.addWidget(self.btn_open_inference)

        defect_div = QFrame()
        defect_div.setObjectName("divider")
        defect_div.setFrameShape(QFrame.VLine)
        tb_layout.addWidget(defect_div)

        self.btn_open_defect_lb = QPushButton("⛒ DEFECT LB")
        self.btn_open_defect_lb.setObjectName("accent")
        self.btn_open_defect_lb.setFixedHeight(34)
        self.btn_open_defect_lb.setToolTip("Open the Defect LB window")
        tb_layout.addWidget(self.btn_open_defect_lb)

        tb_layout.addStretch()

        self.mode_indicator = QLabel("MODE: IDLE")
        self.mode_indicator.setStyleSheet(
            "color: #3d4a60; font-size: 10px; font-family: Consolas; letter-spacing: 2px;")
        tb_layout.addWidget(self.mode_indicator)

        root.addWidget(toolbar)

        # ── Main area (3-pane) ──
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(2)
        main_splitter.setStyleSheet(
            "QSplitter::handle { background: #1e2d45; }")

        # Left: px→mm panel inside its own scroll area
        self.image_info_panel = ImageInfoPanel()

        self.px_mm_panel = PxMmPanel()
        self.px_mm_panel.calibrationChanged.connect(self._on_calibration_changed)

        self.segment_cal_panel = SegmentCalibrationPanel()
        self.segment_cal_panel.calibrationPreviewChanged.connect(self._on_segment_calibration_preview)

        sidebar_container = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_container)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)
        sidebar_layout.addWidget(self.image_info_panel)
        sidebar_layout.addWidget(self.px_mm_panel)
        sidebar_layout.addWidget(self.segment_cal_panel)

        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidget(sidebar_container)
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setFixedWidth(340)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sidebar_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        main_splitter.addWidget(self.sidebar_scroll)

        # Center: canvas
        canvas_container = QFrame()
        canvas_container.setObjectName("canvas_container")
        canvas_grid = QGridLayout(canvas_container)
        canvas_grid.setContentsMargins(0, 0, 0, 0)
        canvas_grid.setSpacing(0)

        self.canvas = ImageCanvas()
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.canvas.scroll_area = self.scroll_area

        self.h_ruler = RulerWidget("horizontal")
        self.v_ruler = RulerWidget("vertical")

        ruler_corner = QWidget()
        ruler_corner.setFixedSize(RulerWidget.THICKNESS, RulerWidget.THICKNESS)
        ruler_corner.setStyleSheet(
            "background-color: #f6f3fa; border-right: 1px solid #e9e1f1; "
            "border-bottom: 1px solid #e9e1f1;")

        canvas_grid.addWidget(ruler_corner, 0, 0)
        canvas_grid.addWidget(self.h_ruler, 0, 1)
        canvas_grid.addWidget(self.v_ruler, 1, 0)
        canvas_grid.addWidget(self.scroll_area, 1, 1)

        self.scroll_area.horizontalScrollBar().valueChanged.connect(self.h_ruler.set_scroll_offset)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self.v_ruler.set_scroll_offset)
        self.canvas.zoomChanged.connect(self.h_ruler.set_zoom)
        self.canvas.zoomChanged.connect(self.v_ruler.set_zoom)
        self.canvas.cursorMoved.connect(self._on_canvas_cursor_moved)

        main_splitter.addWidget(canvas_container)

        # Right: results
        right_panel = QFrame()
        right_panel.setFixedWidth(300)
        right_panel.setStyleSheet(
            "background: #0a0f1a; border-left: 1px solid #141e30;")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        res_title = QLabel("RESULTS")
        res_title.setObjectName("section_title")
        res_title.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(res_title)

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        right_layout.addWidget(self.result_box)

        # Send-to-converter button
        self.btn_send_width = QPushButton("↗  SEND WIDTH → KNOWN-DISTANCE")
        self.btn_send_width.setObjectName("accent")
        self.btn_send_width.setToolTip(
            "Send measured width in px to the \"Measured\" field under "
            "Derive From Known Distance")
        self.btn_send_width.clicked.connect(self._send_width_to_converter)
        right_layout.addWidget(self.btn_send_width)

        self.btn_send_height = QPushButton("↗  SEND HEIGHT → KNOWN-DISTANCE")
        self.btn_send_height.setObjectName("accent")
        self.btn_send_height.setToolTip(
            "Send measured height in px to the \"Measured\" field under "
            "Derive From Known Distance")
        self.btn_send_height.clicked.connect(self._send_height_to_converter)
        right_layout.addWidget(self.btn_send_height)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([340, 860, 300])

        root.addWidget(main_splitter, 1)

        # ── Bottom status bar ──
        status_bar = QFrame()
        status_bar.setObjectName("status_bar")
        status_bar.setFixedHeight(26)
        sb_layout = QHBoxLayout(status_bar)
        sb_layout.setContentsMargins(14, 0, 14, 0)
        sb_layout.setSpacing(20)

        self.lbl_img_info = QLabel("No image loaded")
        self.lbl_img_info.setStyleSheet(
            "color: #2d3a52; font-size: 10px; font-family: Consolas;")
        sb_layout.addWidget(self.lbl_img_info)

        self.lbl_point_count = QLabel("Points: 0 / 4")
        self.lbl_point_count.setStyleSheet(
            "color: #2d3a52; font-size: 10px; font-family: Consolas;")
        sb_layout.addWidget(self.lbl_point_count)

        sb_layout.addStretch()

        version_lbl = QLabel("v2.0 · VISION MEASURE")
        version_lbl.setStyleSheet(
            "color: #1a2535; font-size: 10px; font-family: Consolas;")
        sb_layout.addWidget(version_lbl)

        root.addWidget(status_bar)

        # ── Connect buttons ──
        self.btn_load.clicked.connect(self.load_image)
        self.btn_draw_roi.clicked.connect(self.draw_roi)
        self.btn_pick_points.clicked.connect(self.pick_points)
        self.btn_pick_circle.clicked.connect(self.pick_circle)
        self.btn_measure.clicked.connect(self.calculate)
        self.btn_save.clicked.connect(self.save)
        self.btn_reset.clicked.connect(self.reset)
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.zoom_input.valueChanged.connect(self._on_zoom_input_changed)
        self.btn_load_calibration.clicked.connect(self.load_calibration)
        self.btn_add_line.clicked.connect(self.add_boundary_line)
        self.btn_save_boundary.clicked.connect(self.save_boundary)
        self.btn_reset_boundary.clicked.connect(self.reset_boundary)
        self.btn_open_inference.clicked.connect(self.open_inference_window)
        self.btn_open_defect_lb.clicked.connect(self.open_defect_lb_window)

        undo_shortcut = QShortcut(QKeySequence.Undo, self)
        undo_shortcut.activated.connect(self.undo_last_action)

        self._set_mode_indicator("IDLE")

    # ── Helpers ──
    def _on_calibration_changed(self, mm_per_px: float):
        self.canvas.set_mm_per_px(mm_per_px)
        # Refresh the right result panel only after at least one ROI exists.
        if self.canvas.rois:
            self.result_box.setText(self.canvas.get_measurement_result())

    def _set_mode_indicator(self, text):
        colors = {
            "IDLE": "#3d4a60",
            "DRAW ROI": "#fbbf24",
            "PICK POINTS": "#34d399",
            "CIRCLE": "#a78bfa",
            "DONE": "#38bdf8",
        }
        c = colors.get(text, "#64748b")
        self.mode_indicator.setStyleSheet(
            f"color: {c}; font-size: 10px; font-family: Consolas; letter-spacing: 2px;")
        self.mode_indicator.setText(f"MODE: {text}")

    def _set_status(self, text, color="#22c55e"):
        self.status_label.setStyleSheet(
            f"color: {color}; font-size: 11px; font-family: Consolas; letter-spacing: 1px;")
        self.status_label.setText(f"● {text}")

    def _get_measured_width(self):
        roi = self.canvas.active_roi()
        if roi is None:
            return None

        if roi["measure_mode"] == "circle":
            circle = self.canvas.get_circle_geometry(roi)
            if circle is not None:
                return circle["diameter_px"]  # send circle diameter as width
            return None

        pts = roi["points"]
        if len(pts) >= 2:
            return math.hypot(pts[1].x() - pts[0].x(), pts[1].y() - pts[0].y())
        return None

    def _get_measured_height(self):
        roi = self.canvas.active_roi()
        if roi is None or roi["measure_mode"] == "circle":
            return None

        pts = roi["points"]
        if len(pts) == 4:
            return math.hypot(pts[3].x() - pts[2].x(), pts[3].y() - pts[2].y())
        return None

    def _send_width_to_converter(self):
        w = self._get_measured_width()
        if w is not None:
            self.px_mm_panel.inject_px(w)
            roi = self.canvas.active_roi()
            is_circle = roi is not None and roi["measure_mode"] == "circle"
            label = "Diameter" if is_circle else "Width"
            self._set_status(f"{label} {w:.2f}px → converter", "#a78bfa")
        else:
            QMessageBox.information(self, "No Width",
                "Pick at least 2 points and calculate first.")

    def _send_height_to_converter(self):
        h = self._get_measured_height()
        if h is not None:
            self.px_mm_panel.inject_px(h)
            self._set_status(f"Height {h:.2f}px → converter", "#a78bfa")
        else:
            QMessageBox.information(self, "No Height",
                "Pick all 4 points and calculate first.")

    # ── Slots ──
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        try:
            self.canvas.load_image(path)
            self.canvas.set_mm_per_px(self.px_mm_panel.mm_per_px())
            self.image_info_panel.reset()
            self.segment_cal_panel.rebuild([])
            self.current_image_path = path
            h, w = self.canvas.original_img.shape[:2]
            dtype = self.canvas.original_img.dtype

            self.h_ruler.set_image_length(w)
            self.v_ruler.set_image_length(h)
            self.h_ruler.set_zoom(self.canvas.zoom_factor)
            self.v_ruler.set_zoom(self.canvas.zoom_factor)
            self.h_ruler.set_scroll_offset(self.scroll_area.horizontalScrollBar().value())
            self.v_ruler.set_scroll_offset(self.scroll_area.verticalScrollBar().value())
            self.lbl_img_info.setText(
                f"{Path(path).name}  ·  {w}×{h}px  ·  {dtype}")
            self.result_box.setText(
                f"Image loaded ✓\n\n"
                f"  Width  : {w} px\n"
                f"  Height : {h} px\n"
                f"  Dtype  : {dtype}\n\n"
                f"Next → Draw ROI\n\n"
                f"Ctrl + mouse wheel → Zoom in/out")
            self.lbl_point_count.setText("Points: 0 / 4")
            self._set_status("IMAGE LOADED")
            self._set_mode_indicator("IDLE")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def draw_roi(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        if self.canvas.boundary_lines and not self.canvas.boundaries_locked:
            QMessageBox.warning(self, "Boundaries Not Saved",
                "You have unsaved boundary lines. Click SAVE BOUNDARY to lock their "
                "positions first — otherwise moving a line later could silently change "
                "which segment your measurements use.")
            return
        self.canvas.set_draw_roi_mode()
        self.result_box.setText(
            "[ DRAW ROI MODE ]\n\n"
            "Drag a rectangle on the image\nto define the region of interest.")
        self._set_mode_indicator("DRAW ROI")
        self._set_status("DRAW ROI MODE", "#fbbf24")

    def pick_points(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        self.canvas.set_pick_points_mode()
        self.result_box.setText(
            "[ PICK 4 POINTS MODE ]\n\n"
            "Click 4 points inside the ROI.\n\n"
            "  P1 + P2  →  WIDTH line\n"
            "  P3 + P4  →  HEIGHT line\n\n"
            "Then click CALCULATE.")
        self.lbl_point_count.setText("Points: 0 / 4")
        self._set_mode_indicator("PICK POINTS")
        self._set_status("PICK 4 POINTS", "#34d399")

    def pick_circle(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        self.canvas.set_pick_circle_mode()
        self.result_box.setText(
            "[ CIRCLE MODE ]\n\n"
            "Click 2 points inside the ROI.\n\n"
            "  P1  →  one edge of circle\n"
            "  P2  →  opposite edge of circle\n\n"
            "The tool will calculate center automatically as the midpoint.\n"
            "It will draw the circle and the full diagonal/diameter line.\n\n"
            "Then click CALCULATE.")
        self.lbl_point_count.setText("Points: 0 / 2")
        self._set_mode_indicator("CIRCLE")
        self._set_status("CIRCLE MODE", "#a78bfa")

    def calculate(self):
        self.canvas.set_mm_per_px(self.px_mm_panel.mm_per_px())
        result = self.canvas.get_measurement_result()
        self.result_box.setText(result)
        roi = self.canvas.active_roi()
        if roi is not None:
            need = 2 if roi["measure_mode"] == "circle" else 4
            self.lbl_point_count.setText(f"Points: {len(roi['points'])} / {need}")

        width_px = height_px = None
        if roi is not None and roi["measure_mode"] != "circle":
            points = roi["points"]
            if len(points) >= 2:
                width_px = math.hypot(points[1].x() - points[0].x(), points[1].y() - points[0].y())
            if len(points) == 4:
                height_px = math.hypot(points[3].x() - points[2].x(), points[3].y() - points[2].y())
        self.px_mm_panel.set_roi_line_lengths(width_px, height_px)

        self._set_mode_indicator("DONE")
        self._set_status("CALCULATED", "#38bdf8")

    def save(self):
        self.canvas.set_mm_per_px(self.px_mm_panel.mm_per_px())
        self.canvas.save_results(
            image_info=self.image_info_panel.get_data(),
            image_path=self.current_image_path
        )

    def reset(self):
        self.canvas.reset_all()
        self.result_box.setText("[ RESET ]\n\nReady for a new measurement.")
        self.lbl_point_count.setText("Points: 0 / 4")
        self._set_mode_indicator("IDLE")
        self._set_status("READY")

    def undo_last_action(self):
        if not self.canvas.undo_stack:
            return
        self.canvas.undo_last_action()

        if self.canvas.rois:
            self.result_box.setText(self.canvas.get_measurement_result())
        else:
            self.result_box.setText("[ UNDO ]\n\nNo ROIs remaining.")

        roi = self.canvas.active_roi()
        if roi is not None:
            need = 2 if roi["measure_mode"] == "circle" else 4
            self.lbl_point_count.setText(f"Points: {len(roi['points'])} / {need}")
        else:
            self.lbl_point_count.setText("Points: 0 / 4")

        self._set_mode_indicator("IDLE")
        self._set_status("UNDO", "#fbbf24")

    def _viewport_center_widget_pos(self):
        vp = self.scroll_area.viewport()
        hbar = self.scroll_area.horizontalScrollBar()
        vbar = self.scroll_area.verticalScrollBar()
        return QPoint(hbar.value() + vp.width() // 2, vbar.value() + vp.height() // 2)

    def zoom_in(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor * 1.25, self._viewport_center_widget_pos())

    def zoom_out(self):
        self.canvas.zoom_to_point(self.canvas.zoom_factor / 1.25, self._viewport_center_widget_pos())

    def _on_zoom_changed(self, zoom_factor: float):
        self.zoom_input.blockSignals(True)
        self.zoom_input.setValue(round(zoom_factor * 100))
        self.zoom_input.blockSignals(False)

    def _on_zoom_input_changed(self, value):
        self.canvas.zoom_to_point(value / 100.0, self._viewport_center_widget_pos())

    def _on_canvas_cursor_moved(self, img_pos):
        self.h_ruler.set_cursor_pos(img_pos)
        self.v_ruler.set_cursor_pos(img_pos)

    def add_boundary_line(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return
        if self.canvas.boundaries_locked:
            QMessageBox.information(self, "Boundaries Locked",
                "Boundaries are saved/locked. Click RESET BOUNDARY to edit line positions again.")
            return
        if len(self.canvas.boundary_lines) >= self.canvas.max_boundary_lines:
            QMessageBox.information(self, "Max Lines Reached",
                f"Maximum of {self.canvas.max_boundary_lines} boundary lines reached.")
            return

        self.canvas.add_boundary_line()
        n = len(self.canvas.boundary_lines)
        self._set_status(f"BOUNDARY LINE {n} ADDED", "#a78bfa")

    def load_calibration(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Select Calibration JSON", "", "JSON Files (*.json)")
        if not path:
            return

        try:
            with open(path, "r") as f:
                data = json.load(f)

            boundary_lines = data.get("boundary_lines_px", [])
            segments = data.get("segments", [])
            segment_calibration = [
                {
                    "label": seg.get("label", f"Segment {i + 1}"),
                    "width_mm_per_px": seg.get("width_mm_per_px", seg.get("mm_per_px")) or 1.0,
                    "height_mm_per_px": seg.get("height_mm_per_px", seg.get("mm_per_px")) or 1.0,
                }
                for i, seg in enumerate(segments)
            ]

            self.canvas.load_calibration(boundary_lines, segment_calibration)
            self.segment_cal_panel.rebuild(
                self.canvas.get_segment_bounds(),
                segment_calibration or None
            )
            self._set_status(f"CALIBRATION LOADED: {Path(path).name}", "#34d399")
        except Exception as e:
            QMessageBox.critical(self, "Calibration Load Error", str(e))
            self._set_status("ERROR", "#ef4444")

    def save_boundary(self):
        if self.canvas.original_img is None:
            QMessageBox.warning(self, "No Image", "Load an image first.")
            return

        # 0 boundary lines is valid too — it just means 1 segment spanning the whole image.
        self.canvas.lock_boundaries()
        self.segment_cal_panel.rebuild(
            self.canvas.get_segment_bounds(),
            self.canvas.segment_calibration or None
        )
        self._set_status("BOUNDARIES SAVED — SET CALIBRATION", "#38bdf8")

    def reset_boundary(self):
        self.canvas.reset_boundaries()
        self.segment_cal_panel.rebuild([])
        self._set_status("BOUNDARIES RESET")

    def _on_segment_calibration_preview(self, calibration_data: list):
        """Live update as the user edits segment mm/px values — no disk write."""
        self.canvas.set_segment_calibration(calibration_data)
        if self.canvas.rois:
            self.result_box.setText(self.canvas.get_measurement_result())

    def open_inference_window(self):
        if self.inference_window is None:
            self.inference_window = InferenceWindow()
        self.inference_window.show()
        self.inference_window.raise_()
        self.inference_window.activateWindow()

    def open_defect_lb_window(self):
        if self.defect_lb_window is None:
            self.defect_lb_window = DefectLBWindow()
        self.defect_lb_window.show()
        self.defect_lb_window.raise_()
        self.defect_lb_window.activateWindow()


# ──────────────────────────── ENTRY ────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    if os.path.isfile(LOGO_ICON_PATH):
        app.setWindowIcon(QIcon(LOGO_ICON_PATH))
    app.setStyleSheet(DARK_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())