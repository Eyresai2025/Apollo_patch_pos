"""Responsive Apollo offline Sidewall 1 laser measurement workspace (PyQt5)."""
from __future__ import annotations
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QRectF, QProcess, QProcessEnvironment, QTimer, QPointF
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QPixmap, QTextCursor, QPalette, QFont
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QScrollArea, QSplitter, QLabel, QPushButton, QLineEdit, QFileDialog, QComboBox,
    QDoubleSpinBox, QSpinBox, QCheckBox, QGroupBox, QPlainTextEdit, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QGraphicsView, QGraphicsScene,
    QSizePolicy, QAbstractItemView, QTabWidget, QFrame)
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtCore import QUrl
from PyQt5.QtWidgets import QGridLayout

from src.UI.phase2a_ui import (
    bind_width,
    set_stacked,
    reflow_grid,
    ScopedWheelGuard,
)

from src.UI.phase2d_ui import (
    configure_combo,
    configure_tabs,
)

ROOT = Path(__file__).resolve().parents[1] / 'models' / 'laser_measurement'


class ScrollSafeComboBox(QComboBox):
    """Select with click or keyboard, never by scrolling the settings panel."""
    def wheelEvent(self, event):
        event.ignore()


class ScrollSafeSpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class ScrollSafeDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class NativeViewer(QGraphicsView):
    """Native image coordinates with bounded, on-demand display sampling."""
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setMinimumSize(120,140)
        self.setBackgroundBrush(QColor('#F7F8FC'))
        self.setObjectName('LaserViewer')
        self.viewport().setAutoFillBackground(True)
        vp=self.viewport().palette(); vp.setColor(QPalette.Window,QColor('#F7F8FC')); vp.setColor(QPalette.Base,QColor('#F7F8FC')); self.viewport().setPalette(vp)
        self.setAlignment(Qt.AlignLeft|Qt.AlignTop)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.data = None
        self.points = []
        self.saved = []
        self.drawing = False
        self.fit_mode = True

    def clear_image(self):
        self.data = None
        self.points = []; self.saved = []
        self.scene().setSceneRect(QRectF())
        self.viewport().update()

    def load_native(self,path):
        data = np.load(str(path), mmap_mode='r',allow_pickle=False)
        if data.ndim != 2 or data.dtype != np.uint8:
            raise ValueError('Invalid native display cache')
        self.data = data
        h,w = data.shape
        self.scene().setSceneRect(0,0,w,h)
        self.points = []; self.saved = []
        self.fit_width()

    def fit_width(self):
        if self.data is None: return
        self.fit_mode = True
        self.resetTransform()
        scale = min(1.,max(.001,(self.viewport().width()-20)/self.data.shape[1]))
        self.scale(scale,scale)
        self.horizontalScrollBar().setValue(0)
        self.verticalScrollBar().setValue(0)
        self.viewport().update()

    def zoom(self,factor):
        if self.data is None: return
        self.fit_mode = False
        cur = self.transform().m11()
        target = max(.001,min(8.,cur*factor))
        self.scale(target/cur,target/cur)
        self.viewport().update()

    def wheelEvent(self,event):
        if event.modifiers() & Qt.ControlModifier:
            self.zoom(1.25 if event.angleDelta().y()>0 else .8); event.accept()
        else: super().wheelEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fit_mode and self.data is not None:
            # Preserve current vertical position across viewport resizing.
            y = self.mapToScene(self.viewport().rect().center()).y()
            self.fit_width(); self.centerOn(self.data.shape[1]/2,y)

    def drawBackground(self,painter,rect):
        super().drawBackground(painter,rect)
        if self.data is None:
            # Draw the empty state in viewport coordinates, independent of image zoom.
            painter.save()
            painter.resetTransform()
            area = self.viewport().rect()
            painter.setPen(QColor('#572386'))
            font = QFont('Segoe UI', 13); font.setBold(True); painter.setFont(font)
            painter.drawText(QRectF(12, area.height()/2-38, max(1,area.width()-24), 30), Qt.AlignCenter, 'No image loaded')
            painter.setFont(QFont('Segoe UI', 10)); painter.setPen(QColor('#64748B'))
            painter.drawText(QRectF(12, area.height()/2-4, max(1,area.width()-24), 64), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, 'Select the input files and run a measurement or prepare a crop.')
            painter.restore()
            return
        h,w = self.data.shape
        x0=max(0,math.floor(rect.left())); y0=max(0,math.floor(rect.top()))
        x1=min(w,math.ceil(rect.right())); y1=min(h,math.ceil(rect.bottom()))
        if x1<=x0 or y1<=y0: return
        # At small zoom use a bounded strided view; at native zoom read actual pixels.
        step=max(1,int(1/max(.001,self.transform().m11())),math.ceil((x1-x0)/2048),math.ceil((y1-y0)/2048))
        a=np.ascontiguousarray(self.data[y0:y1:step,x0:x1:step])
        buffer=a.tobytes()
        im=QImage(buffer,a.shape[1],a.shape[0],a.shape[1],QImage.Format_Grayscale8)
        painter.setRenderHint(QPainter.SmoothPixmapTransform,False)
        painter.drawImage(QRectF(x0,y0,x1-x0,y1-y0),im)

    def drawForeground(self,painter,rect):
        super().drawForeground(painter,rect)
        for points,closed,color in [(p,True,'#36dd84') for p in self.saved]+[(self.points,False,'#f7c34e')]:
            if not points: continue
            pen=QPen(QColor(color),2); pen.setCosmetic(True); painter.setPen(pen)
            poly=QPolygonF([QPointF(x,y) for x,y in points])
            if len(points)>1:
                if closed: painter.drawPolygon(poly)
                else: painter.drawPolyline(poly)
            if not closed:
                r=3/max(.001,self.transform().m11())
                for x,y in points: painter.drawEllipse(QPointF(x,y),r,r)

    def set_drawing(self,enabled):
        self.drawing=enabled
        self.setDragMode(QGraphicsView.NoDrag if enabled else QGraphicsView.ScrollHandDrag)

    def mousePressEvent(self,event):
        if self.drawing and self.data is not None:
            if event.button()==Qt.RightButton:
                self.undo(); event.accept(); return
            if event.button()==Qt.LeftButton:
                p=self.mapToScene(event.pos()); h,w=self.data.shape
                if 0<=p.x()<w and 0<=p.y()<h:
                    self.points.append([min(w-1,int(p.x())),min(h-1,int(p.y()))]); self.viewport().update()
                event.accept(); return
        super().mousePressEvent(event)

    def undo(self):
        if self.points: self.points.pop(); self.viewport().update()

    def clear_polygon(self):
        self.points=[]; self.viewport().update()


class RepeatabilityPage(QWidget):
    def __init__(self,media_path:str,raw_dir:str,save_root_dir:str,on_close=None,parent=None):
        super().__init__(parent)
        self.media_path=media_path; self.raw_dir=raw_dir; self.save_root_dir=save_root_dir; self.on_close=on_close
        self.run_dir=None; self.config_path=None; self.stage=None; self.stats=[]; self.records=[]; self.cancelled=False
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        QApplication.instance().aboutToQuit.connect(self.shutdown)
        self.setMinimumSize(0,0)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self._build_ui()
        self._mode_changed()

    def _button(self,text,action,primary=False):
        b=QPushButton(text); b.clicked.connect(action)
        b.setProperty('primary',primary); b.setCursor(Qt.PointingHandCursor); return b

    def _scroll(self,content):
        s=QScrollArea(); s.setWidgetResizable(True); s.setFrameShape(QScrollArea.NoFrame)
        s.setObjectName('LaserScroll'); s.setWidget(content); s.setMinimumSize(0,0); s.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        return s

    def _group(self,title):
        g=QGroupBox(title); l=QFormLayout(g); l.setRowWrapPolicy(QFormLayout.WrapLongRows)
        l.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow); l.setContentsMargins(12,14,12,12); l.setHorizontalSpacing(10); l.setVerticalSpacing(8); return g,l

    def _path(self,form,label,filter='',folder=False):
        w=QWidget(); outer=QVBoxLayout(w); outer.setContentsMargins(0,0,0,0); outer.setSpacing(4); outer.addWidget(QLabel(label))
        l=QHBoxLayout(); l.setContentsMargins(0,0,0,0); l.setSpacing(5); outer.addLayout(l)
        e=QLineEdit(); e.setPlaceholderText('Select folder…' if folder else 'Select file…'); e.textChanged.connect(e.setToolTip); e.setMinimumWidth(0); e.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        def browse():
            start=e.text().strip() or str(self.raw_dir or self.media_path)
            result=QFileDialog.getExistingDirectory(self,label,start) if folder else QFileDialog.getOpenFileName(self,label,start,filter)[0]
            if result: e.setText(result)
        b = self._button('Browse', browse)

        l.addWidget(e, 1)
        l.addWidget(b)

        form.addRow(w)

        bind_width(
            w,
            lambda width: set_stacked(
                l, width < 230
            )
        )
        return e,w

    def _double(self,form,label,val,lo,hi,dec=2):
        w=ScrollSafeDoubleSpinBox(); w.setDecimals(dec); w.setRange(lo,hi); w.setValue(val); w.setMinimumWidth(0); form.addRow(label,w); return w

    def _int(self,form,label,val,lo,hi):
        w=ScrollSafeSpinBox(); w.setRange(lo,hi); w.setValue(val); w.setMinimumWidth(0); form.addRow(label,w); return w

    def _build_ui(self):
        self.setObjectName('LaserMeasurementPage')
        # Explicit palette plus local QSS: do not inherit black tab/viewport colors.
        pal=self.palette()
        for role,color in [(QPalette.Window,'#F3F5F9'),(QPalette.Base,'#FFFFFF'),(QPalette.AlternateBase,'#F8F9FC'),(QPalette.Text,'#253047'),(QPalette.WindowText,'#253047'),(QPalette.Button,'#FFFFFF'),(QPalette.ButtonText,'#572386'),(QPalette.Highlight,'#E9DDF8'),(QPalette.HighlightedText,'#45206A')]:
            pal.setColor(role,QColor(color))
        self.setPalette(pal)
        self.setStyleSheet("""
        QWidget#LaserMeasurementPage {background:#F3F5F9;color:#253047;font-family:'Segoe UI';font-size:12px;}
        QWidget#LaserSettings, QWidget#LaserWorkspace {background:#F3F5F9;}
        QFrame#LaserCard {background:#FFFFFF;border:1px solid #E0E5EE;border-radius:10px;}
        QFrame#LaserActionBar {background:#FFFFFF;border:1px solid #E0E5EE;border-radius:10px;}
        QLabel {color:#253047;background:transparent;border:none;font-size:12px;}
        QLabel#LaserTitle {font-size:23px;font-weight:700;color:#48206D;}
        QLabel#LaserSubtitle {font-size:12px;color:#64748B;}
        QLabel#LaserSection {font-size:15px;font-weight:700;color:#48206D;}
        QLabel#LaserStatus {background:#F2EBFA;color:#51247C;border-radius:6px;padding:6px 9px;font-weight:600;}
        QLabel#LaserNote {background:#F1EDF9;color:#59436E;border-radius:6px;padding:8px;}
        QLabel#LaserPreview {background:#F7F8FC;color:#64748B;border:1px solid #E1E5ED;border-radius:6px;padding:8px;}
        QGroupBox {background:#FFFFFF;border:1px solid #E0E5EE;border-radius:9px;margin-top:12px;padding:5px;}
        QGroupBox::title {subcontrol-origin:margin;left:10px;padding:0 5px;color:#572386;background:#F3F5F9;font-size:12px;font-weight:700;}
        QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {background:#FFFFFF;color:#253047;border:1px solid #D6DCE7;border-radius:6px;padding:5px 7px;min-height:22px;selection-background-color:#E9DDF8;selection-color:#48206D;}
        QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus {border:1px solid #8652C6;}
        QLineEdit:disabled,QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled {background:#F2F4F7;color:#7C8596;}
        QComboBox QAbstractItemView {background:#FFFFFF;color:#253047;border:1px solid #D6DCE7;selection-background-color:#E9DDF8;selection-color:#48206D;}
        QCheckBox {color:#253047;background:transparent;spacing:6px;}
        QCheckBox:disabled {color:#8791A1;}
        QPushButton {background:#FFFFFF;color:#572386;border:1px solid #D6C5E9;border-radius:6px;padding:6px 10px;min-height:20px;font-weight:600;}
        QPushButton:hover {background:#F3EDFC;border-color:#9E78CE;}
        QPushButton[primary="true"] {background:#6423A2;color:white;border-color:#6423A2;font-weight:700;}
        QPushButton[primary="true"]:hover {background:#7534B4;border-color:#7534B4;}
        QPushButton:disabled {color:#9299A6;background:#F1F3F7;border-color:#E1E5ED;}
        QGraphicsView#LaserViewer {background:#F7F8FC;border:1px solid #DDE3EE;border-radius:6px;}
        QScrollArea#LaserScroll, QScrollArea#LaserScroll > QWidget > QWidget {background:#F3F5F9;border:none;}
        QSplitter::handle {background:#DDE3EE;border-radius:2px;}
        QSplitter::handle:horizontal {width:5px;}
        QSplitter::handle:vertical {height:5px;}
        QTabWidget {background:#FFFFFF;}
        QTabWidget::pane {background:#FFFFFF;border:1px solid #E0E5EE;border-radius:6px;top:-1px;}
        QTabBar {background:#FFFFFF;border:none;}
        QTabBar::tab {background:#F2F4F8;color:#586579;border:1px solid #E0E5EE;border-bottom:none;padding:8px 16px;margin-right:4px;border-top-left-radius:6px;border-top-right-radius:6px;font-weight:600;min-width:118px;}
        QTabBar::tab:selected {background:#EDE4FA;color:#572386;border-color:#D9C6EE;}
        QTabBar::tab:hover {background:#F3EDFC;color:#572386;}
        QWidget#LaserDefectPanel {background:#FFFFFF;}
        QHeaderView {background:#F2EDF9;color:#572386;}
        QHeaderView::section {background:#F2EDF9;color:#572386;padding:7px 5px;border:none;border-bottom:1px solid #E0E5EE;font-weight:600;}
        QTableWidget,QPlainTextEdit {background:#FFFFFF;color:#253047;alternate-background-color:#F8FAFC;border:1px solid #E0E5EE;border-radius:5px;gridline-color:#EDF0F5;selection-background-color:#EDE4FA;selection-color:#48206D;}
        QPlainTextEdit {font-family:Consolas;font-size:11px;}
        QProgressBar {background:#EEF1F6;color:#475569;border:1px solid #E0E5EE;border-radius:5px;text-align:center;min-height:16px;}
        QProgressBar::chunk {background:#B894E4;border-radius:4px;}
        QScrollBar:vertical {background:#F1F3F7;width:11px;margin:0;border:none;}
        QScrollBar:horizontal {background:#F1F3F7;height:11px;margin:0;border:none;}
        QScrollBar::handle:vertical,QScrollBar::handle:horizontal {background:#C4CBD8;border-radius:5px;min-height:22px;min-width:22px;}
        QScrollBar::handle:vertical:hover,QScrollBar::handle:horizontal:hover {background:#A99ABE;}
        QScrollBar::add-line,QScrollBar::sub-line {height:0px;width:0px;}
        QScrollBar::add-page,QScrollBar::sub-page {background:transparent;}
        """)
        root=QVBoxLayout(self); root.setContentsMargins(12,10,12,10); root.setSpacing(9)
        title=QLabel('Laser Measurement'); title.setObjectName('LaserTitle'); title.setWordWrap(True); root.addWidget(title)
        subtitle=QLabel('Sidewall 1  |  Offline 3D defect analysis'); subtitle.setObjectName('LaserSubtitle'); subtitle.setWordWrap(True); root.addWidget(subtitle)
        self.status=QLabel('Ready • Offline engineering measurements'); self.status.setObjectName('LaserStatus'); self.status.setWordWrap(True); root.addWidget(self.status)
        self.splitter=QSplitter(Qt.Horizontal); self.splitter.setChildrenCollapsible(False); root.addWidget(self.splitter,1)
        settings=QWidget(); settings.setObjectName('LaserSettings'); sl=QVBoxLayout(settings); sl.setContentsMargins(2,2,7,2); sl.setSpacing(9)
        setup=QLabel('Measurement setup'); setup.setObjectName('LaserSection'); sl.addWidget(setup)
        mode_group,mf=self._group('Workflow'); self.mode=ScrollSafeComboBox(); self.mode.addItems(['Automatic (YOLO)','Manual polygon']); mf.addRow('Mode',self.mode); self.mode.currentIndexChanged.connect(self._mode_changed); sl.addWidget(mode_group)
        inp,f=self._group('Input files')
        self.image,_=self._path(f,'Reflectance image','Reflectance (*.png *.tif *.tiff);;All files (*)')
        self.ply,_=self._path(f,'Point cloud','PLY (*.ply)')
        self.recipe,_=self._path(f,'R crop recipe','JSON (*.json)')
        self.template,_=self._path(f,'R template (optional)','Images (*.png *.jpg *.tif *.bmp)')
        self.calibration,self.cal_row=self._path(f,'Radius calibration','JSON (*.json)')
        self.model,self.model_row=self._path(f,'YOLO weights','YOLO (*.pt)')
        self.output,_=self._path(f,'Output folder',folder=True); self.output.setText(str(Path(self.save_root_dir)/'Laser_Measurements')); sl.addWidget(inp)
        g,f=self._group('Capture / calibration')
        self.rate=self._double(f,'Profile rate (Hz)',7340,.01,1000000)
        self.rpm=self._double(f,'Tyre RPM',60,.01,10000)
        self.radius_mode=ScrollSafeComboBox(); self.radius_mode.addItems(['Calibration map','Manual radius']); f.addRow('Radius mode',self.radius_mode)
        self.radius=self._double(f,'Manual radius (mm)',241.696,.001,100000,3)
        self.auto_offset=QCheckBox('Infer X offset automatically'); self.auto_offset.setChecked(True); f.addRow(self.auto_offset)
        self.offset=self._int(f,'Manual X offset (columns)',0,0,1000000); self.auto_offset.toggled.connect(lambda on:self.offset.setEnabled(not on)); self.offset.setEnabled(False)
        self.radius_mode.currentIndexChanged.connect(self._radius_changed); sl.addWidget(g)
        self.yolo_group,f=self._group('YOLO settings')
        self.conf=self._double(f,'Confidence',.25,.01,.99)
        self.iou=self._double(f,'NMS IoU',.5,.01,.99)
        self.imgsz=self._int(f,'Inference size',640,64,4096)
        self.tw=self._int(f,'Tile width',640,64,8192); self.th=self._int(f,'Tile height',640,64,8192)
        self.overlap=self._double(f,'Tile overlap',.2,0,.89)
        self.mask=self._double(f,'Mask threshold',.5,.01,.99)
        self.refine=QCheckBox('Enable mask refinement'); f.addRow(self.refine)
        self.device=ScrollSafeComboBox(); self.device.addItems(['Auto','CPU','CUDA:0']); f.addRow('Device',self.device); sl.addWidget(self.yolo_group)
        note=QLabel('Image and PLY must come from the same capture. Verify RPM, profile rate and calibration before running. V2 laser crop is not validated.'); note.setObjectName('LaserNote'); note.setWordWrap(True); sl.addWidget(note); sl.addStretch(1)
        self.settings=settings; self.settings_scroll=self._scroll(settings); self.splitter.addWidget(self.settings_scroll)
        workspace=QWidget(); workspace.setObjectName('LaserWorkspace'); wl=QVBoxLayout(workspace); wl.setContentsMargins(4,2,2,2); wl.setSpacing(9)
        # Workspace cards keep their own light surfaces and resize independently.
        viewer_card=QFrame(); viewer_card.setObjectName('LaserCard'); vl=QVBoxLayout(viewer_card); vl.setContentsMargins(10,9,10,9); vl.setSpacing(7)
        heading=QLabel('Image workspace'); heading.setObjectName('LaserSection'); vl.addWidget(heading)
        self.viewer=NativeViewer(); self.viewer.setMinimumHeight(145)
        controls = QGridLayout()

        self.draw = QCheckBox('Draw polygon')
        self.draw.toggled.connect(
            self.viewer.set_drawing
        )
        viewer_buttons = [
            self.draw,
            self._button(
                'Fit width',
                self.viewer.fit_width
            ),
            self._button(
                '+',
                lambda: self.viewer.zoom(1.25)
            ),
            self._button(
                '−',
                lambda: self.viewer.zoom(.8)
            ),
        ]

        reflow_grid(
            controls,
            viewer_buttons,
            2
        )
        vl.addLayout(controls); vl.addWidget(self.viewer,1)
        self.poly_controls=QWidget(); poly=QGridLayout(self.poly_controls); poly.setContentsMargins(0,0,0,0); poly.setSpacing(6)
        self.undo_btn=self._button('Undo',self.viewer.undo); self.clear_btn=self._button('Clear',self.viewer.clear_polygon); self.save_btn=self._button('Save polygon',self._save_polygon,True)
        polygon_buttons = [
            self.undo_btn,
            self.clear_btn,
            self.save_btn,
        ]

        reflow_grid(poly, polygon_buttons, 2)

        def responsive_viewer(width):

            reflow_grid(
                controls,
                viewer_buttons,
                4 if width >= 480 else
                2 if width >= 260 else 1
            )

            reflow_grid(
                poly,
                polygon_buttons,
                3 if width >= 380 else
                2 if width >= 260 else 1
            )

        bind_width(
            viewer_card,
            responsive_viewer
        )
        vl.addWidget(self.poly_controls)
        self.hint=QLabel('Fit width or use Ctrl + wheel to zoom.'); self.hint.setObjectName('LaserSubtitle'); self.hint.setWordWrap(True); vl.addWidget(self.hint)
        results_card=QFrame(); results_card.setObjectName('LaserCard'); rl=QVBoxLayout(results_card); rl.setContentsMargins(10,9,10,9); rl.setSpacing(7)
        heading=QLabel('Measurement results'); heading.setObjectName('LaserSection'); rl.addWidget(heading)
        self.result_overview=QLabel('No measurements yet'); self.result_overview.setObjectName('LaserSubtitle'); self.result_overview.setWordWrap(True); rl.addWidget(self.result_overview)
        self.tabs=QTabWidget(); self.tabs.setMinimumHeight(145); configure_tabs(self.tabs); self.tabs.setDocumentMode(False); self.tabs.tabBar().setExpanding(False); self.tabs.tabBar().setElideMode(Qt.ElideNone); self.tabs.currentChanged.connect(lambda _: QTimer.singleShot(0,self._scale_preview) if hasattr(self,'preview_pixmap') else None)
        self.table=QTableWidget(0,7); self.table.setHorizontalHeaderLabels(['Defect','Source','Width (mm)','Length (mm)','Depth (mm)','Quality','Status']); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive); self.table.horizontalHeader().setStretchLastSection(True); self.table.horizontalHeader().setMinimumHeight(34); self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel); self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setAlternatingRowColors(True); self.table.setShowGrid(False); self.table.verticalHeader().hide(); self.table.verticalHeader().setDefaultSectionSize(30)
        for i,width in enumerate([84,98,114,118,112,138,230]): self.table.setColumnWidth(i,width)
        self.table.cellDoubleClicked.connect(self._open_result); self.table.currentCellChanged.connect(self._select_result); self.tabs.addTab(self.table,'Results')
        preview=QWidget(); preview.setObjectName('LaserDefectPanel'); pl=QVBoxLayout(preview); pl.setContentsMargins(7,7,7,7); self.preview_kind=ScrollSafeComboBox(); self.preview_kind.addItems(['Full defect crop','Defect zoom','Subpixel edge overlay','Depth map','YOLO overlay']); self.preview_kind.currentIndexChanged.connect(self._update_preview); pl.addWidget(self.preview_kind)
        self.preview_label=QLabel('Select a measured defect in Results.'); self.preview_label.setObjectName('LaserPreview'); self.preview_label.setAlignment(Qt.AlignCenter); self.preview_label.setWordWrap(True); self.preview_label.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored); pl.addWidget(self.preview_label,1); self.preview_pixmap=QPixmap(); self.tabs.addTab(preview,'Defect views')
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setPlaceholderText('Processing messages will appear here when a run starts.'); self.log.document().setMaximumBlockCount(5000); self.tabs.addTab(self.log,'Processing log')
        configure_combo(self.preview_kind)
        configure_combo(self.mode)
        configure_combo(self.radius_mode)
        configure_combo(self.device)

        self.table.setMinimumWidth(0)

        self.table.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Expanding
        )

        rl.addWidget(self.tabs, 1)
        self.result_splitter=QSplitter(Qt.Vertical); self.result_splitter.setChildrenCollapsible(False); self.result_splitter.addWidget(viewer_card); self.result_splitter.addWidget(results_card); self.result_splitter.setStretchFactor(0,3); self.result_splitter.setStretchFactor(1,2); wl.addWidget(self.result_splitter,1)
        self.workspace_scroll=self._scroll(workspace); self.splitter.addWidget(self.workspace_scroll); self.splitter.setStretchFactor(0,0); self.splitter.setStretchFactor(1,1)
        action_card=QFrame(); action_card.setObjectName('LaserActionBar'); action_layout=QVBoxLayout(action_card); action_layout.setContentsMargins(12,10,12,10); action_layout.setSpacing(8)
        self.progress=QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); self.progress.setFormat('Idle'); self.progress.setFixedHeight(18); action_layout.addWidget(self.progress)
        r=QGridLayout(); r.setSpacing(8); self.start=self._button('Run automatic',self._start,True); self.measure=self._button('Measure polygons',self._measure,True); self.cancel=self._button('Stop',self._cancel)
        self.start.setMinimumWidth(180); self.measure.setMinimumWidth(180); self.cancel.setMinimumWidth(110)
        self.start.setMaximumWidth(220); self.measure.setMaximumWidth(220); self.cancel.setMaximumWidth(140)
        action_buttons = [
            self.start,
            self.measure,
            self.cancel,
        ]

        reflow_grid(
            r,
            action_buttons,
            1
        )
        action_layout.addLayout(r); r2=QHBoxLayout(); r2.setSpacing(8); r2.addStretch(1); self.open_btn=self._button('Open outputs',self._open_outputs); self.close_btn=self._button('Close',self.close_page); self.open_btn.setMinimumWidth(130); self.close_btn.setMinimumWidth(100); self.open_btn.setMaximumWidth(160); self.close_btn.setMaximumWidth(120); r2.addWidget(self.open_btn); r2.addWidget(self.close_btn); action_layout.addLayout(r2)
        root.addWidget(action_card)

        self._phase2g_action_grid = r
        self._phase2g_action_buttons = action_buttons

        def responsive_actions(width):

            reflow_grid(
                r,
                action_buttons,
                3 if width >= 600 else
                2 if width >= 420 else 1
            )

            set_stacked(
                r2,
                width < 320
            )

        bind_width(
            action_card,
            responsive_actions
        )

        self._wheel_guard = ScopedWheelGuard(self)
        self._radius_changed(); self._sync(); QTimer.singleShot(0,self._responsive)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'splitter'): self._responsive()
        if hasattr(self,'preview_pixmap'): self._scale_preview()

    def _responsive(self):
        # Page width is the available content width after Apollo's sidebar.
        desired=Qt.Vertical if self.width()<740 else Qt.Horizontal
        if self.splitter.orientation()!=desired:
            self.splitter.setOrientation(desired)
        if not getattr(self,'_sized',False) or getattr(self,'_orientation',None)!=desired:
            self._orientation=desired; self._sized=True
            if desired==Qt.Horizontal: self.splitter.setSizes([min(405,max(285,self.width()//3)),max(240,self.width()-390)])
            else: self.splitter.setSizes([max(140,self.height()//3),max(200,self.height()//2)])

    def _radius_changed(self,*_):
        manual=self.radius_mode.currentIndex()==1
        self.radius.setEnabled(manual); self.cal_row.setEnabled(not manual)

    def _mode_changed(self,*_):
        if not hasattr(self,'start'): return
        auto=self.mode.currentIndex()==0
        self.yolo_group.setVisible(auto); self.model_row.setVisible(auto); self.poly_controls.setVisible(not auto); self.draw.setVisible(not auto)
        self.hint.setText('Fit width or use Ctrl + wheel to zoom.' if auto else 'Ctrl + wheel zooms; uncheck Draw polygon to pan. Right-click undoes the last point.')
        self.start.setText('Run automatic' if auto else 'Prepare crop')
        self.draw.setChecked(False); self._sync()

    def _sync(self):
        busy=self.process.state()!=QProcess.NotRunning or self.stage is not None
        manual=self.mode.currentIndex()==1
        ready=manual and not busy and self.viewer.data is not None and self.run_dir is not None and getattr(self,'run_mode',None)=='crop' and getattr(self,'crop_ready',False)
        self.settings.setEnabled(not busy); self.start.setEnabled(not busy); self.cancel.setEnabled(busy)
        self.draw.setEnabled(ready); self.undo_btn.setEnabled(ready); self.clear_btn.setEnabled(ready); self.save_btn.setEnabled(ready)
        self.measure.setVisible(manual); self.measure.setEnabled(ready and bool(self.stats)); self.open_btn.setEnabled(self.run_dir is not None)
        if not ready: self.draw.setChecked(False)

    def _config(self):
        cfg=json.loads((ROOT/'pipeline_config.json').read_text(encoding='utf-8'))
        paths={'input_reflectance':self.image,'input_ply':self.ply,'crop_recipe':self.recipe,'template_image':self.template,'radius_calibration':self.calibration,'segmentation_model':self.model}
        required={'input_reflectance','input_ply','crop_recipe'}
        if self.radius_mode.currentIndex()==0: required.add('radius_calibration')
        if self.mode.currentIndex()==0: required.add('segmentation_model')
        for key,e in paths.items():
            raw=e.text().strip(); active=key not in ('radius_calibration','segmentation_model') or key in required
            if key in required and not raw: raise ValueError(f'Select {key.replace("_"," ")}.')
            if raw and active and not Path(raw).expanduser().is_file(): raise FileNotFoundError(raw)
            cfg[key]=str(Path(raw).expanduser().resolve()) if raw and active else ''
        out=self.output.text().strip()
        if not out: raise ValueError('Select an output folder.')
        cfg.update(profile_rate_hz=self.rate.value(),tyre_rpm=self.rpm.value(),y_radius_mode='manual' if self.radius_mode.currentIndex()==1 else 'calibration_map',manual_radius_mm=self.radius.value(),manual_x_left_offset_cols=None if self.auto_offset.isChecked() else self.offset.value())
        seg=cfg['segmentation']; seg.update(confidence=self.conf.value(),nms_iou=self.iou.value(),imgsz=self.imgsz.value(),tile_width=self.tw.value(),tile_height=self.th.value(),tile_overlap=self.overlap.value(),mask_threshold=self.mask.value(),device=[None,'cpu','0'][self.device.currentIndex()]); seg['refinement']['enabled']=self.refine.isChecked()
        cfg['output_dir']=str(Path(out).expanduser().resolve())
        return cfg

    def _start(self):
        if self.stage: return
        try:
            cfg=self._config(); self.config_snapshot=json.dumps(cfg,sort_keys=True); run=Path(cfg['output_dir'])/('laser_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]); run.mkdir(parents=True,exist_ok=False); cfg['output_dir']=str(run); path=run/'apollo_config.json'; path.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
            self.viewer.clear_image(); self.stats=[]; self.records=[]; self.result_overview.setText('No measurements yet'); self.table.setRowCount(0); self.log.clear(); self.preview_pixmap=QPixmap(); self.preview_label.setText('Select a measured defect in Results.'); self.preview_label.setPixmap(QPixmap())
            self.crop_ready=False; self.run_dir=run; self.config_path=path; self.run_mode='all' if self.mode.currentIndex()==0 else 'crop'; self._launch(self.run_mode)
        except Exception as exc: QMessageBox.warning(self,'Laser input error',str(exc))

    def _launch(self,stage):
        if self.stage or self.process.state()!=QProcess.NotRunning: return
        if getattr(sys,'frozen',False):
            QMessageBox.warning(self,'Python worker','Run Apollo from its Python environment. A frozen EXE needs a separately packaged laser worker.'); return
        self.stage=stage; self.cancelled=False
        args=['-u',str(ROOT/'laser_service.py'),'--config',str(self.config_path),'--mode',stage]
        if stage=='measure':
            for p in self.stats: args+=['--stats',str(p)]
        env=QProcessEnvironment.systemEnvironment(); env.insert('PYTHONUNBUFFERED','1'); env.insert('MPLBACKEND','Agg'); env.insert('PYTHONIOENCODING','utf-8'); self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(ROOT)); self.progress.setRange(0,0); self.progress.setFormat('Processing…'); self.status.setText(f'Running {stage} • {self.run_dir.name}'); self._sync()
        self.tabs.setCurrentWidget(self.log)
        self.process.start(sys.executable,args)

    def _read_output(self):
        s=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        if not s:return
        self.log.moveCursor(QTextCursor.End); self.log.insertPlainText(s); self.log.ensureCursorVisible()
        if self.run_dir:
            try:
                with (self.run_dir/'apollo_console.log').open('a',encoding='utf-8') as f:f.write(s)
            except OSError: pass

    def _process_error(self,error):
        if error==QProcess.FailedToStart:
            self.stage=None; self.status.setText('Unable to start Python worker: '+self.process.errorString()); self.progress.setRange(0,1); self.progress.setValue(0); self.progress.setFormat('Failed'); self._sync()

    def _finished(self,code,exit_status):
        self._read_output(); stage=self.stage; self.stage=None
        self.progress.setRange(0,1); self.progress.setValue(1 if code==0 and not self.cancelled else 0)
        if self.cancelled:
            self.status.setText('Stopped • incomplete output retained for diagnostics'); self.progress.setFormat('Stopped'); self._sync(); return
        try:
            if stage in ('crop','all') and (self.run_dir/'display.npy').is_file(): self.viewer.load_native(self.run_dir/'display.npy')
            summary=self.run_dir/'pipeline_summary.json'
            if stage=='crop' and code==0 and self.viewer.data is not None:
                self.crop_ready=True; self.status.setText('Crop prepared • draw polygons, save each, then measure.'); self.draw.setChecked(True)
            elif stage in ('measure','all') and summary.is_file():
                self._show_summary(json.loads(summary.read_text(encoding='utf-8')))
                if stage=='measure': self.crop_ready=False
            else: self.status.setText(f'Worker failed (exit {code}). See Processing log and output folder.')
        except Exception as exc: self.status.setText('Output loading failed: '+str(exc))
        self.progress.setFormat('Finished' if code==0 else 'Review errors'); self._sync()
        if stage=='crop' and code==0 and self.viewer.data is not None: self.draw.setChecked(True)

    def _save_polygon(self):
        pts=self.viewer.points
        if len(pts)<3 or len({tuple(p) for p in pts})<3 or max(p[0] for p in pts)-min(p[0] for p in pts)<2 or max(p[1] for p in pts)-min(p[1] for p in pts)<2:
            QMessageBox.warning(self,'Polygon','Draw at least 3 distinct points covering a defect.');return
        if abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(pts,pts[1:]+pts[:1])))<4:
            QMessageBox.warning(self,'Polygon','Polygon area is too small or invalid.');return
        try:
            cfg=json.loads(self.config_path.read_text(encoding='utf-8')); name=Path(cfg['input_reflectance']).stem+'_ROI_CROPPED.png'; h,w=self.viewer.data.shape
            folder=self.run_dir/'annotations'; folder.mkdir(exist_ok=True); defect_id=f'defect_{len(self.stats):03d}'; path=folder/f'{defect_id}_stats.json'
            payload={'format':'laser_manual_polygon_v1','coordinate_space':'cropped_original_pixels','source':'manual','image_file':name,'image_shape':[h,w],'defect_id':defect_id,'polygon_xy':pts,'annotated_at_utc':datetime.now(timezone.utc).isoformat()}
            with path.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2)
            self.stats.append(path); self.viewer.saved.append([p[:] for p in pts]); self.viewer.clear_polygon(); self.status.setText(f'{len(self.stats)} polygon(s) saved.'); self._sync()
        except Exception as exc: QMessageBox.warning(self,'Save polygon',str(exc))

    def _measure(self):
        if self.viewer.points:
            QMessageBox.warning(self,'Unsaved polygon','Save or clear the current polygon before measuring.');return
        if self.stats:
            try:
                if json.dumps(self._config(),sort_keys=True)!=self.config_snapshot:
                    raise ValueError('Settings changed after cropping. Prepare a new crop before measuring.')
                old=self.run_dir/'pipeline_summary.json'
                if old.exists(): old.unlink()
                self.table.setRowCount(0); self.records=[]; self._launch('measure')
            except Exception as exc: QMessageBox.warning(self,'Measurement settings',str(exc))

    def _show_summary(self,summary):
        good=summary.get('successful_defects',[]); bad=summary.get('failed_defects',[]); self.records=good+bad; self.table.setRowCount(len(self.records))
        def fmt(v): return '—' if v is None else f'{v:.3f}' if isinstance(v,(int,float)) else str(v)
        for i,r in enumerate(self.records):
            approx=r.get('approximate_measurement',False); quality='APPROXIMATE' if approx else r.get('measurement_quality','Unreviewed')
            if 'error' in r: values=[Path(r.get('stats_file','')).stem,'—','—','—','—','Not measured',r['error']]
            else: values=[r.get('defect_id'),r.get('source'),fmt(r.get('width_xz_mm')),fmt(r.get('length_y_arc_mm')),fmt(r.get('depth_normal_mm')),quality,'Measured • unreviewed']
            for j,v in enumerate(values):
                item=QTableWidgetItem(str(v if v is not None else '—')); item.setToolTip(item.text()); self.table.setItem(i,j,item)
        self.result_overview.setText(f'{len(self.records)} defects  |  {len(good)} measured  |  {len(bad)} failed')
        self.status.setText(f"{summary.get('status','Unknown')} • {len(good)} measured, {len(bad)} failed • engineering results, not production validated")
        self.tabs.setCurrentWidget(self.table)
        if self.records:self.table.selectRow(0); self._update_preview()

    def _select_result(self,*_):
        if hasattr(self,'preview_kind'): self._update_preview()

    def _update_preview(self,*_):
        if not hasattr(self,'preview_label'):return
        names=['defect_full_preview','defect_zoom_preview','subpixel_edge_overlay','depth_normal_residual_map','detection_overlay']
        idx=self.preview_kind.currentIndex(); row=self.table.currentRow(); path=None
        if self.run_dir and idx==4: path=self.run_dir/'ui_previews'/'detection_overlay.jpg'
        elif 0<=row<len(self.records) and self.records[row].get('diagnostics_dir'):
            path=self.run_dir/'ui_previews'/(Path(self.records[row]['diagnostics_dir']).name+'_'+names[idx]+'.jpg')
        self.preview_pixmap=QPixmap(str(path)) if path and path.is_file() else QPixmap()
        self._scale_preview()

    def _scale_preview(self):
        if self.preview_pixmap.isNull():
            self.preview_label.setPixmap(QPixmap()); self.preview_label.setText('Select a measured defect in Results.' if not self.records else 'Preview unavailable for this result. Open outputs for original files.'); return
        self.preview_label.setPixmap(self.preview_pixmap.scaled(self.preview_label.contentsRect().size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def _open_result(self,row,_col):
        if row>=len(self.records):return
        r=self.records[row]; p=r.get('diagnostics_dir')
        if p: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        elif r.get('error'): QMessageBox.warning(self,'Measurement failed',r['error'])

    def _open_outputs(self):
        if self.run_dir: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    def _cancel(self):
        if not self.stage:return
        self.cancelled=True; self.status.setText('Stopping worker…')
        # Kill descendants too: AI measurement pipeline spawns a Python bridge.
        pid=int(self.process.processId())
        if pid:
            try:
                import psutil
                parent=psutil.Process(pid); children=parent.children(recursive=True)
                # Stop the launching parent first so no further bridge can start.
                try: parent.kill()
                except psutil.NoSuchProcess: pass
                for child in reversed(children):
                    try: child.kill()
                    except psutil.NoSuchProcess: pass
            except Exception as exc: self.log.appendPlainText(f'Process tree stop warning: {exc}')
        self.process.kill()

    def hideEvent(self,event):
        # Avoid orphaned compute workers on logout or switching Apollo pages.
        if getattr(self,'stage',None) and not self.window().isMinimized(): self._cancel()
        super().hideEvent(event)

    def shutdown(self):
        if self.stage:self._cancel(); self.process.waitForFinished(2000)
        self.viewer.clear_image()

    def reset_page(self,refresh_preview=True):
        # Keep completed results when navigating back to this page.
        self._sync(); self._responsive()

    def stop_repeatability(self): self._cancel()

    def close_page(self):
        if self.on_close:self.on_close()
