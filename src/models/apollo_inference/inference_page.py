"""Apollo-themed embedded YOLO inference and Defect LB page.

Original ImageCanvas, model inference, calibration and ROI measurement engines are
kept in inference_core.py; only the embedding, navigation and save routing change.
"""
from pathlib import Path
import re
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QTabWidget, QFrame, QMessageBox, QSizePolicy, QFileDialog,
    QVBoxLayout, QLayout, QSplitter, QScrollArea, QAbstractSpinBox)
from PyQt5.QtWidgets import QGridLayout

from src.UI.phase2a_ui import (
    bind_width,
    set_stacked,
    reflow_grid,
    ScopedWheelGuard,
    WheelSafeComboBox,
)

from src.UI.responsive_ui import scroll_container

from .inference_core import InferenceWindow, DefectLBWindow
from . import inference_utils

STYLE = """
QWidget#InferencePage {background:#f7f6fa; color:#344054; font:12px 'Segoe UI';}
QFrame#InferenceHeader {background:#fff; border:1px solid #e6dced; border-radius:11px;}
QLabel#InferenceTitle {color:#542080; font:700 18px 'Segoe UI'; border:none;}
QLabel#InferenceCaption {color:#667085; font:12px 'Segoe UI'; border:none;}
QLabel#SKUCaption {color:#542080; font:600 12px 'Segoe UI'; border:none;}
QComboBox#InferenceSKU {border:1px solid #cdb9dc; background:#fff; border-radius:7px;
  padding:6px 10px; min-width:110px; color:#35165f; font:600 12px 'Segoe UI'; min-height:23px;}
QTabWidget::pane {border:1px solid #e6dced; border-radius:9px; background:#fff;}
QTabBar::tab { background:#ffffff; color:#573282; border:1px solid #e1d7eb;
 border-bottom:1px solid #e1d7eb; border-top:3px solid transparent;
 padding:8px 19px; min-width:116px; min-height:21px; margin-right:4px;
 border-top-left-radius:7px; border-top-right-radius:7px; font:600 12px 'Segoe UI';}
QTabBar::tab:selected {background:#ffffff; color:#57248b; border:1px solid #d9c8e8;
 border-top:3px solid #712db0; border-bottom:1px solid #ffffff; font:700 12px 'Segoe UI';}
QTabBar::tab:hover:!selected {background:#f9f5fd; border-top:3px solid #d5b4eb;}
QTabBar {background:#f7f6fa;}
"""
TOOL_STYLE = """
QWidget#InferenceWorkspace {background:#ffffff; color:#344054; font:12px 'Segoe UI';}
QFrame#ApolloToolBar {background:#ffffff; border:1px solid #e3d8ec; border-radius:9px;}
QPushButton {background:#ffffff; border:1px solid #d9c9e6; color:#57248b;
 border-radius:7px; padding:5px 10px; font:600 11px 'Segoe UI'; min-height:26px;}
QPushButton:hover {background:#f6eefb; border-color:#9e6ac1;}
QPushButton#success {background:#6d2fa0; color:white; border-color:#6d2fa0;}
QPushButton#danger {color:#b42335; border-color:#f0c7ce; background:#fffafa;}
QSpinBox,QDoubleSpinBox {background:white; color:#344054; border:1px solid #d4c6df;
 border-radius:6px; padding:3px 6px; min-height:26px; font:600 12px 'Segoe UI';}
QTextEdit {background:#ffffff; color:#344054; font:12px 'Segoe UI'; border:1px solid #e2d7ec;
 border-radius:7px; padding:10px;}
"""


class _ApolloInferenceWorker(QThread):
    """Compute detections off the GUI thread. Never touch Qt widgets here."""
    detections_ready = pyqtSignal(object)
    inference_failed = pyqtSignal(str)

    def __init__(self, model, image, confidence, parent=None):
        super().__init__(parent)
        self._model = model
        self._image = image
        self._confidence = float(confidence)

    def run(self):
        try:
            detections = inference_utils.run_sticker_inference(
                self._model, self._image, conf_threshold=self._confidence
            )
            self.detections_ready.emit(detections)
        except Exception as exc:
            import traceback
            self.inference_failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class InferencePage(QWidget):
    def __init__(self, media_root, sku_provider=None, parent=None):
        super().__init__(parent)
        self.setObjectName('InferencePage')
        self.setStyleSheet(STYLE)
        self.media_root = Path(media_root)
        self.sku_provider = sku_provider
        self._embedded = []
        self._inference_worker = None
        self._build()

    def _build(self):
        root=QVBoxLayout(self)
        root.setContentsMargins(10,8,10,8)
        root.setSpacing(8)
        header=QFrame(self)
        header.setObjectName('InferenceHeader')
        head=QHBoxLayout(header)
        head.setContentsMargins(14,10,14,10)
        header.setMinimumHeight(61)
        header.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Preferred
        )
        titles=QVBoxLayout()
        title=QLabel('Inference & Defect LB')
        title.setObjectName('InferenceTitle')
        desc=QLabel('YOLO detection, segment calibration and dimensional measurement')
        desc.setObjectName('InferenceCaption')
        title.setWordWrap(True)
        desc.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(desc)
        head.addLayout(titles); head.addStretch()
        lbl=QLabel('Active SKU'); lbl.setObjectName('SKUCaption'); head.addWidget(lbl)
        self.sku_combo = WheelSafeComboBox()
        self.sku_combo.setObjectName('InferenceSKU')
        self.sku_combo.setMinimumWidth(120)
        self.sku_combo.setFixedHeight(35)
        self.sku_combo.setMinimumContentsLength(12)
        self.sku_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.sku_combo.setToolTip('All results are saved under this SKU in media/Inference')
        head.addWidget(self.sku_combo, 1)

        self.sku_combo.currentTextChanged.connect(
            self.sku_combo.setToolTip
        )
        refresh=QPushButton('Refresh SKUs')
        refresh.setObjectName('RefreshSKUs')
        refresh.setFixedSize(112, 35)
        refresh.setStyleSheet("QPushButton {background:#ffffff; color:#5b258e; border:1px solid #d9c8e8; border-radius:7px; font:600 11px 'Segoe UI'; padding:4px 8px;} QPushButton:hover {background:#f5eefb; border-color:#ad83cd;}")
        refresh.clicked.connect(self.refresh_skus)
        head.addWidget(refresh)
        root.addWidget(header)

        bind_width(
            self,
            lambda width: set_stacked(
                head, width < 740
            )
        )
        self.tabs=QTabWidget(self)
        root.addWidget(self.tabs,1)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setElideMode(Qt.ElideNone)
        self.inference_tool=InferenceWindow()
        self.defect_tool=DefectLBWindow()
        self._embed(self.inference_tool,'Run Inference')
        self._embed(self.defect_tool,'Defect LB')
        self.tabs.tabBar().setMinimumWidth(0)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setMinimumSize(0, 0)

        self.tabs.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Expanding
        )

        self._wheel_guard = ScopedWheelGuard(self)
        # Redirect the existing save button handlers. Underlying save/export
        # methods and calibration/measurement computations are unchanged.
        self.inference_tool.btn_save_inference.clicked.disconnect()
        self.inference_tool.btn_save_inference.clicked.connect(self.save_inference)
        self.defect_tool.btn_save_defect_lb.clicked.disconnect()
        self.defect_tool.btn_save_defect_lb.clicked.connect(self.save_defect_lb)
        # File pickers must belong to the visible Apollo page, not the hidden
        # standalone QMainWindow left behind after takeCentralWidget().
        self._connect_visible_file_dialogs()
        # Replace the original synchronous YOLO handler (which blocks Qt's GUI
        # event loop) with the background-thread controller.
        self.inference_tool.btn_run_inference.clicked.disconnect()
        self.inference_tool.btn_run_inference.clicked.connect(self.start_background_inference)
        self.refresh_skus()

    def _set_inference_busy(self, busy):
        tool = self.inference_tool
        for button in (tool.btn_run_inference, tool.btn_load, tool.btn_load_model,
                       tool.btn_load_calibration, tool.btn_save_inference):
            button.setEnabled(not busy)
        tool.conf_threshold_input.setEnabled(not busy)
        tool.btn_run_inference.setText('Running Inference...' if busy else 'Run Inference')

    def start_background_inference(self, checked=False):
        """Start one asynchronous inference run, preserving the existing YOLO logic."""
        tool = self.inference_tool
        if self._inference_worker is not None:
            QMessageBox.information(self, 'Inference', 'Inference is already running.')
            return
        if tool.canvas.original_img is None:
            QMessageBox.warning(self, 'No Image', 'Load an image first.')
            return
        if tool.model is None:
            QMessageBox.warning(self, 'No Model', 'Load a YOLO model first.')
            return

        # Freeze the inputs for this run. The worker owns a stable image copy;
        # UI updates (QPixmap/labels/canvas) remain on the main Qt thread.
        image = tool.canvas.original_img.copy()
        confidence = tool.conf_threshold_input.value()
        worker = _ApolloInferenceWorker(tool.model, image, confidence, self)
        self._inference_worker = worker
        worker.detections_ready.connect(self._on_inference_completed)
        worker.inference_failed.connect(self._on_inference_failed)
        worker.finished.connect(self._on_inference_thread_finished)
        self._set_inference_busy(True)
        tool._set_status('RUNNING INFERENCE...', '#d97706')
        tool.result_box.setPlainText('Inference running in background. You can continue using Apollo.')
        worker.start()

    def _on_inference_completed(self, detections):
        # Called via a queued Qt signal on the main GUI thread.
        tool = self.inference_tool
        tool.canvas.set_detections(detections)
        result = tool.canvas.get_detection_result()
        tool.result_box.setPlainText(
            f'INFERENCE COMPLETED \u2713\nDetections: {len(detections)}\n\n{result}'
        )
        tool._set_status(f'INFERENCE COMPLETED - {len(detections)} DETECTED', '#16a34a')
        QMessageBox.information(
            self, 'Inference Completed',
            f'Inference completed successfully.\n\nDetections: {len(detections)}\n'
            'You can now review and save the results.'
        )

    def _on_inference_failed(self, error):
        self.inference_tool.result_box.setPlainText(f'INFERENCE FAILED\n\n{error}')
        self.inference_tool._set_status('INFERENCE FAILED', '#dc2626')
        QMessageBox.critical(self, 'Inference Error', error)

    def _on_inference_thread_finished(self):
        self._set_inference_busy(False)
        worker = self._inference_worker
        self._inference_worker = None
        if worker is not None:
            worker.deleteLater()

    def _connect_visible_file_dialogs(self):
        def rewire(button, handler):
            try:
                button.clicked.disconnect()
            except (TypeError, RuntimeError):
                pass
            button.clicked.connect(handler)

        for tool in (self.inference_tool, self.defect_tool):
            rewire(tool.btn_load, lambda checked=False, t=tool: self._select_and_load(
                t, "load_image", "Select Image",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"))
            rewire(tool.btn_load_calibration, lambda checked=False, t=tool: self._select_and_load(
                t, "load_calibration", "Select Calibration JSON", "JSON Files (*.json)"))
        rewire(self.inference_tool.btn_load_model, lambda checked=False: self._select_and_load(
            self.inference_tool, "load_model", "Select YOLO Model", "PyTorch Model (*.pt)"))

    def _select_and_load(self, tool, method, caption, filter_text):
        # Parenting the dialog to this visible page avoids hidden-owner dialogs.
        path, _ = QFileDialog.getOpenFileName(self, caption, "", filter_text)
        if path:
            getattr(tool, method)(path)

    def _embed(self, tool, label):
        """Embed original canvas and calculations without hiding live controls."""
        content = tool.takeCentralWidget()
        content.setParent(self.tabs)
        content.setObjectName('InferenceWorkspace')
        content.setStyleSheet(TOOL_STYLE)
        layout = content.layout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        # Remove only the standalone title row from the layout.
        title_item = layout.takeAt(0)
        if title_item and title_item.widget():
            title_item.widget().hide()
        # Toolbar is now first item; preserve the original button instances,
        # connections and model/measurement callbacks.
        toolbar = layout.itemAt(0).widget()
        toolbar.setObjectName('ApolloToolBar')
        toolbar.setStyleSheet('')
        toolbar.setMinimumHeight(0)
        toolbar.setMaximumHeight(16777215)

        toolbar.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Preferred
        )
        old = toolbar.layout()
        # Detach widgets but never hide them. Hiding before reparent caused the
        # earlier blank toolbar after Qt's embedded-window transitions.
        while old.count():
            item = old.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        first = QGridLayout()
        second = QGridLayout()
        for row in (first, second):
            row.setSpacing(7)
            row.setContentsMargins(0, 0, 0, 0)
        def add(row, widget, label=None, width=None):
            widget.setParent(toolbar)
            if label is not None:
                widget.setText(label)
            if width:
                widget.setMinimumWidth(width)
            if isinstance(widget, QPushButton):
                widget.setFixedHeight(32)
            row.addWidget(widget, 0, row.count())
            widget.show()
        add(first, tool.btn_load, 'Load Image', 114)
        add(first, tool.btn_load_calibration, 'Load Calibration', 135)
        if label == 'Run Inference':
            add(first, tool.btn_load_model, 'Load Model', 110)
            add(first, tool.btn_run_inference, 'Run Inference', 170)
            add(first, tool.btn_save_inference, 'Save Inference', 126)
        else:
            add(first, tool.btn_draw_segment_roi, 'Draw Segment ROI', 128)
            add(first, tool.btn_draw_master_roi, 'Draw Master ROI', 128)
            add(first, tool.btn_pick_points, 'Pick 4 Points', 114)
            add(first, tool.btn_save_defect_lb, 'Save Defect LB', 126)

        second.addWidget(QLabel('Image zoom', toolbar), 0, 0)
        add(second, tool.btn_zoom_out, '−')
        add(second, tool.zoom_input)
        add(second, tool.btn_zoom_in, '+')
        tool.zoom_input.setStyleSheet('background:#fff; color:#45206d; font:600 12px "Segoe UI"; border:1px solid #d9c9e6; border-radius:6px; padding:3px;')
        if label == 'Run Inference':
            lbl = QLabel('Confidence', toolbar)
            lbl.setStyleSheet('color:#667085; font:600 11px "Segoe UI";')
            second.addWidget(lbl, 0, second.count())
            add(second, tool.conf_threshold_input)
            tool.conf_threshold_input.setStyleSheet('background:white; color:#344054; border:1px solid #d9c9e6; border-radius:6px; padding:3px;')
        else:
            add(second, tool.btn_undo, 'Undo', 70)
            add(second, tool.btn_reset, 'Reset', 70)
            add(second, tool.mode_indicator)

        old.setContentsMargins(12, 8, 12, 8)
        old.setSpacing(4)
        # Vertical stack: do not put both rows side-by-side in the original horizontal layout.
        stack = QVBoxLayout()
        stack.setSpacing(6)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addLayout(first)
        stack.addLayout(second)
        old.setSizeConstraint(
            QLayout.SetDefaultConstraint
        )
        old.addLayout(stack)

        first_widgets = [
            first.itemAt(i).widget()
            for i in range(first.count())
        ]

        second_widgets = [
            second.itemAt(i).widget()
            for i in range(second.count())
        ]

        def toolbar_columns(widgets, width):
            widest = max(
                max(
                    w.minimumWidth(),
                    w.minimumSizeHint().width(),
                    w.sizeHint().width(),
                    80
                )
                for w in widgets
            )

            return max(
                1,
                min(
                    len(widgets),
                    (max(1, width - 60) + 7)
                    // (widest + 7)
                )
            )

        reflow_grid(first, first_widgets, 2)
        reflow_grid(second, second_widgets, 2)
        # Style named containers only. Do not apply generic QWidget / QFrame
        # white backgrounds to the canvas or scroll-area internals.
        splitter = layout.itemAt(1).widget()
        splitter.setHandleWidth(6)
        splitter.setStyleSheet('QSplitter::handle {background:#f0eaf5;}')
        canvas_frame = splitter.widget(0)
        canvas_frame.setStyleSheet('QFrame#canvas_container {background:#ffffff; border:1px solid #e6ddec;}')
        tool.scroll_area.setStyleSheet('QScrollArea {border:0; background:#ffffff;}')
        tool.scroll_area.viewport().setStyleSheet('background:#fbfafc;')
        # Canvas keeps its original dark empty-image rendering and real pixels.
        right = splitter.widget(1)
        right.setMinimumWidth(220)
        right.setMaximumWidth(290)
        right.setStyleSheet('QFrame {background:#ffffff; border:1px solid #e7deef; border-radius:9px;}')
        for label_widget in right.findChildren(QLabel):
            if label_widget.objectName() == 'section_title':
                label_widget.setStyleSheet('color:#5b2489; font:700 12px "Segoe UI"; padding:6px 2px; border:none;')
        tool.result_box.setStyleSheet('QTextEdit {background:#fff; color:#344054; border:1px solid #e4dbea; border-radius:7px; padding:12px; font:12px "Segoe UI";}')
        splitter.setSizes([1100, 270])
        # IMPORTANT: the standalone QMainWindow is only a backend/controller now.
        # Its central widget has moved into the visible Apollo tab. Parenting the
        # QMainWindow to that central widget places a full-window child over the
        # controls, intercepting mouse presses (Load Image, zoom +/- and others).
        # Keep it hidden and retain a strong Python reference instead.
        tool.hide()
        self._embedded.append(tool)
        splitter.setChildrenCollapsible(False)

        canvas_frame.setMinimumWidth(0)
        canvas_frame.setMinimumHeight(220)

        canvas_frame.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Expanding
        )

        tool.scroll_area.setMinimumSize(0, 0)

        tool.scroll_area.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Expanding
        )

        tool.result_box.setMinimumSize(0, 110)

        workspace_scroll = scroll_container(
            content,
            "InferenceWorkspaceScroll"
        )

        self.tabs.addTab(
            workspace_scroll, label
        )

        # Keep test references to the existing controls.
        workspace_scroll._apollo_first_grid = first
        workspace_scroll._apollo_first_widgets = first_widgets
        workspace_scroll._apollo_second_grid = second
        workspace_scroll._apollo_second_widgets = second_widgets
        workspace_scroll._apollo_splitter = splitter

        def responsive_workspace(width):

            reflow_grid(
                first,
                first_widgets,
                toolbar_columns(
                    first_widgets, width
                )
            )

            reflow_grid(
                second,
                second_widgets,
                toolbar_columns(
                    second_widgets, width
                )
            )

            horizontal = width >= 1050

            orientation = (
                Qt.Horizontal
                if horizontal
                else Qt.Vertical
            )

            changed = (
                splitter.orientation() != orientation
            )

            splitter.setOrientation(orientation)

            if horizontal:

                right.setMinimumWidth(220)
                right.setMaximumWidth(310)
                right.setMinimumHeight(0)

                splitter.setMinimumHeight(360)

            else:

                right.setMinimumWidth(0)
                right.setMaximumWidth(16777215)
                right.setMinimumHeight(170)

                splitter.setMinimumHeight(500)

            if changed:

                splitter.setSizes(
                    [1000, 280]
                    if horizontal
                    else [330, 170]
                )

        bind_width(
            workspace_scroll.viewport(),
            responsive_workspace
        )

    def refresh_skus(self):
        current=self.sku_combo.currentText().strip()
        suggested=str(self.sku_provider() or '').strip() if callable(self.sku_provider) else ''
        names=[]
        for root in (self.media_root/'ROI_Measurement',self.media_root/'R_Recipe',self.media_root/'Inference'):
            if root.is_dir():
                names.extend(p.name for p in root.iterdir() if p.is_dir())
        for path in self.media_root.glob('SKU_*'):
            if path.is_dir(): names.append(path.name)
        names=sorted(set(n for n in names if n and n.lower() not in ('unknown_sku','unknown')))
        for s in (suggested,current):
            if s and s.lower() not in ('unknown_sku','unknown') and s not in names:
                names.append(s)
        self.sku_combo.clear()
        self.sku_combo.addItem('Select SKU...')
        self.sku_combo.addItems(names)
        selected=suggested if suggested in names else current
        if selected in names:
            self.sku_combo.setCurrentText(selected)

    def _target_folder(self, subfolder):
        sku=self.sku_combo.currentText().strip()
        if not sku or sku=='Select SKU...':
            QMessageBox.warning(self,'SKU Required','Select an SKU before saving results.')
            return None
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',sku) or sku in ('.','..'):
            QMessageBox.warning(self,'Invalid SKU','SKU must be a safe folder name.')
            return None
        folder=self.media_root/'Inference'/sku/subfolder
        folder.mkdir(parents=True,exist_ok=True)
        return folder

    def save_inference(self):
        folder=self._target_folder('Run_Inference')
        if folder is not None:
            self.inference_tool.canvas.save_inference_results(
                out_dir=folder, image_path=self.inference_tool.current_image_path)

    def save_defect_lb(self):
        folder=self._target_folder('Defect_LB')
        if folder is not None:
            self.defect_tool.canvas.save_defect_lb_results(
                out_dir=folder, image_path=self.defect_tool.current_image_path)
