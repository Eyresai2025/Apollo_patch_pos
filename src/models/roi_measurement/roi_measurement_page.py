"""Embedded Apollo New SKU ROI measurement stage. Maintains original canvas logic."""
from pathlib import Path
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame, QMessageBox, QScrollArea, QSizePolicy
from .roi_circle import MainWindow

class RoiMeasurementPage(QWidget):
    def __init__(self, media_path, sku_name_provider, parent=None):
        super().__init__(parent)
        self.media_path = Path(media_path)
        self.sku_name_provider = sku_name_provider
        self._sku = None
        self._tool = MainWindow()
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(5)
        self.setStyleSheet("QWidget#RoiMeasurementPage {background:#f7f5fa;} QLabel#RoiHeading {color:#571c86;font:700 18px 'Segoe UI';}")
        self.setObjectName('RoiMeasurementPage')
        header = QFrame(self)
        header.setStyleSheet('QFrame {background:white; border:1px solid #e7dff0; border-radius:10px;}')
        header.setFixedHeight(56)
        line = QHBoxLayout(header)
        line.setContentsMargins(12, 7, 12, 7)
        line.setSpacing(8)
        heading = QLabel('ROI Measurement')
        heading.setObjectName('RoiHeading')
        line.addWidget(heading)
        subtitle = QLabel('Calibration, dimensional measurement and ROI analysis')
        subtitle.setStyleSheet("color:#667085;font:12px 'Segoe UI';border:none;")
        line.addWidget(subtitle)
        line.addStretch()
        self.sku_label = QLabel('SKU: —')
        self.sku_label.setStyleSheet("color:#571c86;font:600 11px 'Segoe UI';border:none;")
        self.sku_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        line.addWidget(self.sku_label)
        self.btn_fit = QPushButton('Fit Image')
        self.btn_actual = QPushButton('Actual Size')
        self.btn_fit.clicked.connect(self.fit_image)
        self.btn_actual.clicked.connect(lambda: self._tool.canvas.zoom_to_point(1.0, self._tool._viewport_center_widget_pos()))
        for b, width in ((self.btn_fit, 102), (self.btn_actual, 116)):
            b.setFixedSize(width, 34)
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            b.setStyleSheet("QPushButton { background:#f3edf8; color:#571c86; border:1px solid #d9c7e8; border-radius:6px; padding:4px 9px; font:600 11px 'Segoe UI'; } QPushButton:hover { background:#e5d2f5; border-color:#ae86cb; }")
            line.addWidget(b)
        root.addWidget(header)
        self._tool_container = self._tool.takeCentralWidget()
        self._tool_container.setParent(self)
        self._tool_container.setMinimumHeight(400)
        root.addWidget(self._tool_container, 1)
        # Preserve the interactive, original QScrollArea canvas and rulers.
        self._tool.scroll_area.setWidgetResizable(False)
        self._tool.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._tool.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._tool.save = self.save_measurement
        try:
            self._tool.btn_save.clicked.disconnect()
        except (TypeError, RuntimeError):
            pass
        self._tool.btn_save.clicked.connect(self.save_measurement)
        self._tool.undo_shortcut.setEnabled(False)
        self._tool.redo_shortcut.setEnabled(False)
        self._page_undo_shortcut = QShortcut(QKeySequence.Undo, self)
        self._page_undo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._page_undo_shortcut.activated.connect(self._tool.undo_last_action)
        self._page_redo_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        self._page_redo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._page_redo_shortcut.activated.connect(self._tool.redo_last_action)
        self.refresh_context()

    def _active_sku(self):
        sku = str(self.sku_name_provider() or '').strip()
        if not sku or sku.lower() in ('unknown_sku', 'unknown'):
            return None
        # Restrict to a single safe folder name and prevent traversal.
        import re
        return re.sub(r'[^A-Za-z0-9_.-]+', '_', sku).strip('._') or None

    def refresh_context(self):
        sku = self._active_sku()
        self._sku = sku
        self.sku_label.setText('SKU: ' + (sku or 'Not selected'))
        if sku:
            self._tool.sku_output_dir = self.media_path / 'ROI_Measurement' / sku / 'Measurements'
        else:
            self._tool.sku_output_dir = None

    def save_measurement(self):
        self.refresh_context()
        if not self._sku:
            QMessageBox.warning(self, 'Select SKU', 'Enter and save the SKU name before saving measurements.')
            return
        folder = self._tool.sku_output_dir
        folder.mkdir(parents=True, exist_ok=True)
        self._tool.canvas.set_mm_per_px(self._tool.px_mm_panel.mm_per_px())
        self._tool.canvas.save_results(out_dir=folder, image_info=self._tool.image_info_panel.get_data(), image_path=self._tool.current_image_path)

    def fit_image(self):
        canvas = self._tool.canvas
        if canvas.original_img is None:
            return
        image = canvas.original_img
        viewport = self._tool.scroll_area.viewport().size()
        h, w = image.shape[:2]
        factor = min(viewport.width()/max(w,1), viewport.height()/max(h,1))
        canvas.zoom_to_point(max(0.01,min(10.0,factor)), self._tool._viewport_center_widget_pos())
