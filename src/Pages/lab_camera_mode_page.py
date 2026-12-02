"""Lab Camera Software Trigger page for Test Mode.

This page adds a non-production camera test path:
click one button -> capture selected cameras by software trigger -> run PatchCore.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.UI.phase2a_ui import (
    bind_width,
    set_stacked,
    reflow_grid,
    ScopedWheelGuard,
    WheelSafeComboBox,
    FitPixmapLabel,
)

from src.UI.responsive_ui import scroll_container

from src.UI.phase2d_ui import (
    field,
    configure_combo,
)


from typing import Any, Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFrame, QLabel, QPushButton,
    QPlainTextEdit, QMessageBox, QGridLayout, QSizePolicy, QComboBox, QFileDialog, QLineEdit, QCheckBox, QScrollArea
)

from src.COMMON.lab_camera_cycle import (read_lab_camera_config, run_lab_camera_cycle,
    load_env_file, read_saved_lab_camera_settings, save_lab_camera_settings,
    SIDE_ENV_NAMES, ALL_SIDES, scan_existing_lab_sides)


class LabCameraWorker(QThread):
    log_message = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        media_root=None,
        method="patchcore",
        capture_dir=None,
        parent=None,
        selected_sides=None,
    ):
        super().__init__(parent)
        self.method = method
        self.capture_dir = capture_dir
        self.selected_sides = (
            tuple(selected_sides)
            if selected_sides is not None else None
        )
        self.media_root = media_root

    def run(self):
        try:
            result = run_lab_camera_cycle(
                media_root=self.media_root,
                progress_callback=self.log_message.emit,
                inference_method=self.method,
                existing_capture_dir=self.capture_dir,
                selected_sides=self.selected_sides,
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def _card() -> QFrame:
    frame = QFrame()
    frame.setObjectName("LabCard")
    frame.setStyleSheet("""
        QFrame#LabCard {
            background: #FFFFFF;
            border-radius: 12px;
            border: 1px solid #E6DCF0;
        }
    """)
    return frame


def _small_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font: 800 11px 'Segoe UI'; color:#344054; border:none; background:transparent;")
    return label


def _value_label(text: str = "-") -> QLabel:
    label = QLabel(text)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    label.setStyleSheet("font: 700 11px 'Segoe UI'; color:#111827; border:none; background:#F8FAFC; padding:6px; border-radius:6px;")
    return label


class LabCameraModeTab(QWidget):
    def __init__(self, media_path: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.media_path = media_path
        self.worker: Optional[LabCameraWorker] = None
        self.result: Dict[str, Any] = {}
        self._side_context = None
        self._available_sides = set()
        self.inspection_checks = {}
        self._build_ui()
        self._load_camera_settings()

        for controls in self.camera_controls.values():
            controls["enabled"].toggled.connect(
                lambda _: self._sync_inspection_sides()
            )

        self.refresh_config()

    def _build_ui(self):
        self.setStyleSheet("QWidget#LabModeTab { background:#F5F3F9; }")
        self.setObjectName("LabModeTab")
        # Scroll the complete page rather than compressing the camera table and log.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.page_scroll = QScrollArea(self)
        self.page_scroll.setObjectName("LabPageScroll")
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QFrame.NoFrame)
        self.page_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )

        self.page_scroll.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Ignored
        )

        self.page_scroll.setMinimumSize(0, 0)
        self.page_scroll.setStyleSheet("QScrollArea#LabPageScroll {background:#F5F3F9; border:none;}")
        page_body = QWidget()
        page_body.setObjectName("LabPageBody")
        page_body.setStyleSheet("QWidget#LabPageBody {background:#F5F3F9;}")
        root = QVBoxLayout(page_body)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        self.page_scroll.setWidget(page_body)
        outer.addWidget(self.page_scroll)

        header = QFrame()
        header.setObjectName("LabHeader")
        header.setStyleSheet("QFrame#LabHeader { background:#571C86; border-radius:12px; border:none; }")
        h = QHBoxLayout(header)
        h.setContentsMargins(18, 12, 18, 12)
        title = QLabel("Lab Camera AI Cycle")
        title.setStyleSheet("font:800 15px 'Segoe UI'; color:white; border:none; background:transparent;")
        badge = QLabel("SOFTWARE TRIGGER · PLC DISABLED")
        badge.setStyleSheet("font:900 11px 'Segoe UI'; color:#FFDD57; border:none; background:transparent;")
        title.setWordWrap(True)
        badge.setWordWrap(True)
        h.addWidget(title)
        h.addStretch()
        h.addWidget(badge)
        root.addWidget(header)

        info = _card()
        grid = QGridLayout(info)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self.mode_value = _value_label("camera_software")
        self.sku_value = _value_label("-")
        self.tyre_value = _value_label("-")
        self.sides_value = _value_label("-")
        self.capture_value = _value_label("-")
        self.output_value = _value_label("-")
        self.status_value = _value_label("WAITING")

        rows = [
            ("Mode", self.mode_value),
            ("SKU", self.sku_value),
            ("Tyre", self.tyre_value),
            ("Inspection Sides", self.sides_value),
            ("Capture Root", self.capture_value),
            ("Output Root", self.output_value),
            ("Status", self.status_value),
        ]
        info_fields = []

        for name, widget in rows:

            widget.setWordWrap(True)

            group = QWidget()
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(4)

            group_layout.addWidget(
                _small_label(name)
            )
            group_layout.addWidget(widget)

            info_fields.append(group)

        reflow_grid(grid, info_fields, 1)
        root.addWidget(info)

        # Separate, named controls keep the Apollo theme from accidentally
        # recoloring the QComboBox arrow or the browse button black.
        settings = _card()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(16, 14, 16, 14)
        settings_layout.setSpacing(12)

        settings_header = QHBoxLayout()
        settings_title = QLabel("INFERENCE CONFIGURATION")
        settings_title.setStyleSheet(
            "color:#571C86; font:800 12px 'Segoe UI'; border:none; background:transparent;"
        )
        settings_hint = QLabel("Choose an AI method and image source")
        settings_hint.setStyleSheet(
            "color:#7B7190; font:500 11px 'Segoe UI'; border:none; background:transparent;"
        )
        settings_header.addWidget(settings_title)
        settings_header.addSpacing(12)
        settings_hint.setWordWrap(True)
        settings_header.addWidget(settings_hint)
        settings_header.addStretch()
        settings_layout.addLayout(settings_header)

        selector_row = QHBoxLayout()
        selector_row.setSpacing(16)
        chevron = (Path(__file__).resolve().parent / "lab_dropdown_chevron.svg").as_posix()
        combo_style = f"""
            QComboBox {{
                background:#FFFFFF; color:#3D195D;
                border:1.5px solid #A776D5; border-radius:9px;
                padding:0 48px 0 13px;
                min-height:38px;
                font:600 12px 'Segoe UI';
            }}
            QComboBox:hover {{border:1.5px solid #7627B3; background:#FCF9FF;}}
            QComboBox:focus, QComboBox:on {{border:2px solid #7127A6; background:#FFFFFF;}}
            QComboBox::drop-down {{
                subcontrol-origin:padding; subcontrol-position:top right;
                width:40px; border:none; border-left:1px solid #E4D3F1;
                border-top-right-radius:8px; border-bottom-right-radius:8px;
                background:#F2E8FB;
            }}
            QComboBox::drop-down:hover {{background:#E9D9F9;}}
            QComboBox::down-arrow {{image:url("{chevron}"); width:15px; height:11px;}}
            QComboBox QAbstractItemView {{
                background:#FFFFFF; color:#3D195D; border:1px solid #C9AEDF;
                selection-background-color:#EEE2FA; selection-color:#571C86;
                outline:0px; padding:5px;
                font:600 12px 'Segoe UI';
            }}
        """

        method_col = QVBoxLayout()
        method_col.setSpacing(7)
        method_col.addWidget(_small_label("Inference Method"))
        self.method_combo = WheelSafeComboBox()
        configure_combo(self.method_combo)
        self.method_combo.setObjectName("LabInferenceMethod")
        self.method_combo.addItem('PatchCore V1', 'patchcore')
        self.method_combo.addItem('DINOv2 V10', 'dinov2')
        self.method_combo.addItem('SubPatch V3', 'subpatch')
        self.method_combo.addItem('ResNet34 V4', 'resnet34')
        self.method_combo.addItem('Compare Both (same capture)', 'compare')
        self.method_combo.addItem('Compare All 3 (same capture)', 'compare_all')
        self.method_combo.addItem('Compare All 4 (same capture)', 'compare_four')
        self.method_combo.setStyleSheet(combo_style)
        self.method_combo.setMinimumHeight(40)
        method_col.addWidget(self.method_combo)
        selector_row.addLayout(method_col, 1)

        source_col = QVBoxLayout()
        source_col.setSpacing(7)
        source_col.addWidget(_small_label("Capture Source"))
        self.source_combo = WheelSafeComboBox()
        configure_combo(self.source_combo)
        self.source_combo.setObjectName("LabCaptureSource")
        self.source_combo.addItem('Capture cameras now', 'camera')
        self.source_combo.addItem('Reuse saved LabCapture', 'existing')
        self.source_combo.setStyleSheet(combo_style)
        self.source_combo.setMinimumHeight(40)
        source_col.addWidget(self.source_combo)
        selector_row.addLayout(source_col, 1)
        settings_layout.addLayout(selector_row)

        # Lab-only camera settings, independent of production .env.
        camera_card = _card()
        cam_layout = QVBoxLayout(camera_card)
        cam_layout.setContentsMargins(16, 15, 16, 15)
        cam_layout.setSpacing(12)
        cam_heading = QHBoxLayout()
        cam_title = QLabel("LAB CAMERA SETTINGS")
        cam_title.setStyleSheet("font:800 13px 'Segoe UI'; color:#571C86; background:transparent; border:none;")
        cam_heading.addWidget(cam_title)
        cam_heading.addStretch()
        cam_note = QLabel("Saved separately from production settings")
        cam_note.setStyleSheet("font:500 11px 'Segoe UI'; color:#667085; background:transparent; border:none;")
        cam_note.setWordWrap(True)
        cam_heading.addWidget(cam_note)
        cam_layout.addLayout(cam_heading)

        auto_row = QHBoxLayout()
        self.auto_line_rate = QCheckBox("Automatically use camera line rate for 2K cameras")
        self.auto_line_rate.setChecked(True)
        self.auto_line_rate.setStyleSheet("QCheckBox {color:#344054; font:600 11px 'Segoe UI'; spacing:8px; border:none; background:transparent;} QCheckBox::indicator {width:16px;height:16px;}")
        auto_row.addWidget(self.auto_line_rate)
        auto_row.addStretch()
        cam_layout.addLayout(auto_row)

        self.camera_controls = {}
        cam_scroll = QScrollArea()
        cam_scroll.setObjectName("LabCameraTableScroll")
        cam_scroll.setWidgetResizable(True)
        cam_scroll.setMinimumHeight(252)

        cam_scroll.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Preferred
        )
        cam_scroll.setFrameShape(QFrame.NoFrame)
        cam_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        cam_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        cam_scroll.setStyleSheet("QScrollArea#LabCameraTableScroll {border:1px solid #E5DBEE; border-radius:8px; background:white;}")
        cam_body = QWidget()
        cam_body.setObjectName("LabCameraTableBody")
        cam_body.setStyleSheet("QWidget#LabCameraTableBody {background:white;}")
        cam_body.setMinimumWidth(1130)
        cam_grid = QGridLayout(cam_body)
        cam_grid.setContentsMargins(12, 10, 12, 10)
        cam_grid.setHorizontalSpacing(10)
        cam_grid.setVerticalSpacing(8)
        headings = ("Use", "Camera role", "Serial number", "Width", "Frame H", "Final H", "Pixel format", "Exposure (µs)", "Gain", "FFC")
        for col, heading in enumerate(headings):
            label = QLabel(heading)
            label.setStyleSheet("font:700 10px 'Segoe UI'; color:#475467; background:transparent; border:none;")
            cam_grid.addWidget(label, 0, col)
        cam_grid.setColumnMinimumWidth(1, 104)
        cam_grid.setColumnMinimumWidth(2, 105)
        cam_grid.setColumnMinimumWidth(6, 112)
        for row, side in enumerate(ALL_SIDES, 1):
            enabled = QCheckBox()
            enabled.setStyleSheet("QCheckBox {border:none;background:transparent;} QCheckBox::indicator {width:16px;height:16px;}")
            cam_grid.addWidget(enabled, row, 0, Qt.AlignCenter)
            side_label = QLabel(side)
            side_label.setStyleSheet("font:600 11px 'Segoe UI'; color:#344054; border:none;background:transparent;")
            cam_grid.addWidget(side_label, row, 1)
            controls = {"enabled": enabled}
            for col, field, default, size in (
                (2, "SERIAL", "", 110),
                (3, "WIDTH", "2048", 72),
                (4, "CAMERA_HEIGHT", "15000", 86),
                (5, "FINAL_HEIGHT", "60000", 86),
                (7, "EXPOSURE_TIME", "158.0", 90),
                (8, "GAIN", "18.0", 72),
            ):
                widget = QLineEdit(default)
                widget.setMinimumWidth(size)
                widget.setFixedHeight(30)
                widget.setStyleSheet("QLineEdit {background:#FFFFFF; color:#1D2939; border:1px solid #D9D4E2; border-radius:6px; padding:0 7px; font:500 11px 'Segoe UI';} QLineEdit:focus {border:2px solid #8A3CBD;}")
                cam_grid.addWidget(widget, row, col)
                controls[field] = widget
            pixel = WheelSafeComboBox()
            pixel.addItems(["Mono8", "Mono16"])
            pixel.setMinimumWidth(112)
            pixel.setFixedHeight(30)
            pixel.setStyleSheet("""QComboBox {background:white;color:#1D2939;border:1px solid #D9D4E2;border-radius:6px;padding:0 22px 0 8px;font:600 11px "Segoe UI";}
                QComboBox::drop-down {subcontrol-origin:padding; subcontrol-position:top right; width:21px; border:none; background:#F4EDFA; border-top-right-radius:5px;border-bottom-right-radius:5px;}
                QComboBox::down-arrow {image:none; width:0px;}
                QComboBox QAbstractItemView {background:white;color:#1D2939;selection-background-color:#E9DBF6;selection-color:#371A54;}""")
            cam_grid.addWidget(pixel, row, 6)
            controls["PIXEL_FORMAT"] = pixel
            ffc = QCheckBox()
            ffc.setChecked(True)
            ffc.setStyleSheet("QCheckBox {border:none;background:transparent;} QCheckBox::indicator {width:16px;height:16px;}")
            cam_grid.addWidget(ffc, row, 9, Qt.AlignCenter)
            controls["SOFTWARE_FFC_ENABLED"] = ffc
            self.camera_controls[side] = controls
        cam_grid.setRowStretch(len(ALL_SIDES) + 1, 1)
        cam_scroll.setWidget(cam_body)
        cam_layout.addWidget(cam_scroll)

        camera_buttons = QHBoxLayout()
        camera_buttons.setSpacing(12)
        self.save_camera_btn = QPushButton("Save Lab Camera Settings")
        self.save_camera_btn.setFixedHeight(35)
        self.save_camera_btn.setMinimumWidth(218)
        self.save_camera_btn.setCursor(Qt.PointingHandCursor)
        self.save_camera_btn.setStyleSheet("QPushButton {background:#571C86;color:white;border:none;border-radius:7px;padding:0 17px;font:700 11px 'Segoe UI';} QPushButton:hover {background:#7229AA;}")
        self.save_camera_btn.clicked.connect(self.save_camera_settings)
        camera_buttons.addWidget(self.save_camera_btn)
        note = QLabel("These values apply only to Lab Camera capture")
        note.setStyleSheet("font:500 11px 'Segoe UI';color:#667085;border:none;background:transparent;")
        note.setWordWrap(True)
        camera_buttons.addWidget(note, 1)
        camera_buttons.addStretch()
        cam_layout.addLayout(camera_buttons)
        self._camera_panel = camera_card

        capture_label = _small_label("Saved capture folder")
        settings_layout.addWidget(capture_label)
        browse_row = QHBoxLayout()
        browse_row.setSpacing(10)
        self.capture_dir_edit = QLineEdit()
        self.capture_dir_edit.setPlaceholderText('Select a saved LabCapture cycle folder')
        self.capture_dir_edit.setMinimumHeight(38)
        self.capture_dir_edit.setStyleSheet("""
            QLineEdit {background:#FFFFFF;color:#344054;
                border:1px solid #D9C8E8;border-radius:8px;
                padding:0 12px;font:500 11px 'Segoe UI';}
            QLineEdit:focus {border:2px solid #8A3CBD;}
            QLineEdit:disabled {background:#F8F6FA;color:#9892A2;border-color:#ECE6F1;}
        """)
        browse_row.addWidget(self.capture_dir_edit, 1)
        self.browse_capture_btn = QPushButton('Browse Capture')
        self.browse_capture_btn.setObjectName("LabBrowseCapture")
        self.browse_capture_btn.setCursor(Qt.PointingHandCursor)
        self.browse_capture_btn.setMinimumWidth(146)
        self.browse_capture_btn.setMinimumHeight(38)
        self.browse_capture_btn.setStyleSheet("""
            QPushButton#LabBrowseCapture {background:#FFFFFF;color:#5B168B;
                border:1px solid #BFA8D8;border-radius:8px;
                padding:0 15px;font:700 11px 'Segoe UI';}
            QPushButton#LabBrowseCapture:hover {background:#F4EBFC;border-color:#8031B6;}
            QPushButton#LabBrowseCapture:pressed {background:#E8D9F7;}
            QPushButton#LabBrowseCapture:disabled {background:#F8F6FA;
                color:#9E93AB;border:1px solid #E8E1EF;}
        """)
        self.browse_capture_btn.clicked.connect(self.browse_capture)
        browse_row.addWidget(self.browse_capture_btn)
        settings_layout.addLayout(browse_row)
        self.source_combo.currentIndexChanged.connect(self._update_capture_controls)

        # Independent per-run inspection selection.
        side_title = QLabel("INSPECTION SIDES")
        side_title.setStyleSheet(
            "color:#571C86; font:800 12px 'Segoe UI';"
            "background:transparent; border:none;"
        )
        settings_layout.addWidget(side_title)

        side_actions = QHBoxLayout()

        self.select_all_btn = QPushButton("Select All Available")
        self.clear_sides_btn = QPushButton("Clear")
        self.detect_sides_btn = QPushButton("Detect Available")

        for button in (
            self.select_all_btn,
            self.clear_sides_btn,
            self.detect_sides_btn,
        ):
            button.setMinimumHeight(32)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton {background:white;color:#571C86;"
                "border:1px solid #BFA8D8;border-radius:6px;"
                "padding:5px 10px;font:600 11px 'Segoe UI';}"
                "QPushButton:hover {background:#F2E8FB;}"
                "QPushButton:disabled {color:#98A2B3;}"
            )
            side_actions.addWidget(button)

        side_actions.addStretch()
        settings_layout.addLayout(side_actions)

        side_grid = QGridLayout()
        side_grid.setHorizontalSpacing(12)
        side_grid.setVerticalSpacing(10)

        labels = {
            "sidewall1": "Sidewall 1",
            "sidewall2": "Sidewall 2",
            "innerwall": "Innerwall",
            "tread": "Tread",
            "bead": "Bead",
        }

        for side in ALL_SIDES:
            check = QCheckBox(labels[side])
            check.setStyleSheet(
                "QCheckBox {color:#344054;"
                "font:600 11px 'Segoe UI';spacing:7px;}"
                "QCheckBox:disabled {color:#98A2B3;}"
            )
            check.toggled.connect(
                self._update_inspection_summary
            )
            self.inspection_checks[side] = check

        side_widgets = list(self.inspection_checks.values())
        reflow_grid(side_grid, side_widgets, 2)
        settings_layout.addLayout(side_grid)

        self.side_hint = QLabel()
        self.side_hint.setWordWrap(True)
        self.side_hint.setStyleSheet(
            "color:#667085;font:500 11px 'Segoe UI';"
            "background:transparent;border:none;"
        )
        settings_layout.addWidget(self.side_hint)

        self.select_all_btn.clicked.connect(
            lambda: self._select_available_sides(True)
        )
        self.clear_sides_btn.clicked.connect(
            lambda: self._select_available_sides(False)
        )
        self.detect_sides_btn.clicked.connect(
            lambda: self._sync_inspection_sides(reset=True)
        )

        self.capture_dir_edit.editingFinished.connect(
            self._sync_inspection_sides
        )

        self._settings_panel = settings

        root.addWidget(settings)
        root.addWidget(camera_card)

        note = QLabel(
            "Use this only for lab testing with cameras. The button click itself captures the rotating tyre; "
            "there is no PLC trigger wait and no PLC result send."
        )
        note.setWordWrap(True)
        note.setStyleSheet("font:700 11px 'Segoe UI'; color:#475467; background:#FFF7E6; border:1px solid #FEDF89; border-radius:10px; padding:8px;")
        root.addWidget(note)

        log_panel = _card()
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(12, 11, 12, 12)
        log_layout.setSpacing(9)
        log_header = QHBoxLayout()
        log_title = QLabel("LIVE EXECUTION LOG")
        log_title.setStyleSheet("font:800 12px 'Segoe UI';color:#571C86;border:none;background:transparent;")
        log_caption = QLabel("Capture, AI processing and diagnostic messages")
        log_caption.setStyleSheet("font:500 11px 'Segoe UI';color:#7B7190;border:none;background:transparent;")
        log_header.addWidget(log_title)
        log_header.addSpacing(12)
        log_caption.setWordWrap(True)
        log_header.addWidget(log_caption)
        log_header.addStretch()
        log_layout.addLayout(log_header)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(150)
        self.log_box.setStyleSheet("""
            QPlainTextEdit {
                background:#0F172A;
                color:#E5E7EB;
                border-radius:12px;
                border:1px solid #1E293B;
                font: 10px 'Consolas';
                padding:8px;
            }
        """)
        self.log_box.setMaximumBlockCount(4000)
        log_layout.addWidget(self.log_box, 1)
        root.addWidget(log_panel)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.refresh_btn = QPushButton("Refresh Lab Config")
        self.start_btn = QPushButton("Capture / Run Selected AI")
        self.open_output_btn = QPushButton("Open Last Output")
        self.open_output_btn.setEnabled(False)

        for button, bg, hover in [
            (self.refresh_btn, "#667085", "#475467"),
            (self.start_btn, "#159947", "#0F7A38"),
            (self.open_output_btn, "#571C86", "#6B2AA3"),
        ]:
            button.setFixedHeight(38)
            button.setCursor(Qt.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            button.setStyleSheet(f"""
                QPushButton {{
                    background:{bg}; color:white; border:none; border-radius:10px;
                    font:900 12px 'Segoe UI'; padding:0 16px;
                }}
                QPushButton:hover {{ background:{hover}; }}
                QPushButton:disabled {{ background:#CBD5E1; color:#64748B; }}
            """)

        self.refresh_btn.clicked.connect(self.refresh_config)
        self.start_btn.clicked.connect(self.start_lab_cycle)
        self.open_output_btn.clicked.connect(self.open_last_output)
        self._update_capture_controls()

        btn_row.addWidget(self.refresh_btn)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.open_output_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        self._phase2f_info_grid = grid
        self._phase2f_info_fields = info_fields

        def responsive_lab(width):

            reflow_grid(
                grid,
                info_fields,
                3 if width >= 1200 else
                2 if width >= 650 else 1
            )

            set_stacked(h, width < 650)
            set_stacked(settings_header, width < 650)
            set_stacked(selector_row, width < 700)
            set_stacked(side_actions, width < 600)
            reflow_grid(
                side_grid,
                side_widgets,
                5 if width >= 900 else
                3 if width >= 550 else 2,
            )
            set_stacked(cam_heading, width < 650)
            set_stacked(camera_buttons, width < 650)
            set_stacked(browse_row, width < 500)
            set_stacked(log_header, width < 650)
            set_stacked(btn_row, width < 800)

        bind_width(
            self.page_scroll.viewport(),
            responsive_lab
        )

        self._wheel_guard = ScopedWheelGuard(self)


    def _update_capture_controls(self):
        existing = (
            self.source_combo.currentData() == "existing"
        )

        self.capture_dir_edit.setEnabled(existing)
        self.browse_capture_btn.setEnabled(existing)

        self.start_btn.setText(
            "Run Existing Capture"
            if existing else "Capture / Run Selected AI"
        )

        self._sync_inspection_sides()


    def _selected_inspection_sides(self):
        return [
            side for side in ALL_SIDES
            if self.inspection_checks[side].isEnabled()
            and self.inspection_checks[side].isChecked()
        ]

    def _update_inspection_summary(self, *_):
        selected = self._selected_inspection_sides()

        self.sides_value.setText(
            ", ".join(selected) if selected else "None selected"
        )

    def _select_available_sides(self, checked):
        for side, widget in self.inspection_checks.items():
            widget.setChecked(
                checked and side in self._available_sides
            )

        self._update_inspection_summary()

    def _sync_inspection_sides(self, reset=False):
        existing = (
            self.source_combo.currentData() == "existing"
        )

        folder = self.capture_dir_edit.text().strip()

        context = (
            "existing", folder
        ) if existing else ("camera", "")

        available = {}
        errors = {}

        if existing:
            if folder:
                try:
                    available, errors = scan_existing_lab_sides(
                        folder,
                        self.media_path,
                    )
                except Exception as exc:
                    errors = {
                        side: str(exc) for side in ALL_SIDES
                    }
        else:
            available = {
                side: "Enabled lab camera"
                for side, controls in self.camera_controls.items()
                if controls["enabled"].isChecked()
            }

        available_set = set(available)

        reset = reset or context != self._side_context

        for side, widget in self.inspection_checks.items():
            previous = widget.isChecked()

            should_check = (
                side in available_set
                and (
                    reset
                    or previous
                    or side not in self._available_sides
                )
            )

            blocked = widget.blockSignals(True)

            widget.setEnabled(side in available_set)
            widget.setChecked(should_check)

            widget.setToolTip(
                str(available.get(side)
                    or errors.get(side)
                    or "Side not available")
            )

            widget.blockSignals(blocked)

        self._side_context = context
        self._available_sides = available_set

        if existing and not folder:
            hint = "Choose a saved capture folder first."
        elif not available_set:
            hint = (
                "No valid sides available. "
                "Hover over a disabled side for details."
            )
        else:
            hint = (
                f"{len(available_set)} of 5 sides available. "
                "Select the required inspection sides. "
                "Offset sides require the configured R-anchor."
            )

        self.side_hint.setText(hint)
        self._update_inspection_summary()

    def _set_inspection_controls_enabled(self, enabled):
        self._settings_panel.setEnabled(enabled)
        self._camera_panel.setEnabled(enabled)

    def browse_capture(self):
        directory = QFileDialog.getExistingDirectory(self, 'Select Saved LabCapture Cycle',
                                                      str(Path(self.media_path or Path.cwd())))
        if directory:
            self.capture_dir_edit.setText(directory)
            self._sync_inspection_sides()

    def append_log(self, text: str):
        self.log_box.appendPlainText(text)
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _load_camera_settings(self):
        env = load_env_file()
        try:
            env.update(read_saved_lab_camera_settings(self.media_path))
        except Exception as exc:
            self.append_log(f"Lab camera settings read error: {exc}")
        active = {x.strip().lower() for x in env.get("LAB_ACTIVE_SIDES", "sidewall1,tread").split(",")}
        self.auto_line_rate.setChecked(env.get("LAB_2K_AUTO_LINE_RATE", "True").lower() in ("true", "1", "yes", "on"))
        for side, controls in self.camera_controls.items():
            prefix = f"LAB_CAM_{SIDE_ENV_NAMES[side]}_"
            controls["enabled"].setChecked(side in active)
            for field in ("SERIAL", "WIDTH", "CAMERA_HEIGHT", "FINAL_HEIGHT", "EXPOSURE_TIME", "GAIN"):
                fallback = env.get(f"CAM_{SIDE_ENV_NAMES[side]}_{field}", controls[field].text())
                controls[field].setText(env.get(prefix + field, fallback))
            pixel = env.get(prefix + "PIXEL_FORMAT", "Mono8")
            controls["PIXEL_FORMAT"].setCurrentText(pixel if pixel in ("Mono8", "Mono16") else "Mono8")
            controls["SOFTWARE_FFC_ENABLED"].setChecked(env.get(prefix + "SOFTWARE_FFC_ENABLED", "True").lower() in ("true", "1", "yes", "on"))

    def save_camera_settings(self):
        try:
            active = [side for side in ALL_SIDES if self.camera_controls[side]["enabled"].isChecked()]
            payload = {"LAB_ACTIVE_SIDES": ",".join(active),
                       "LAB_2K_AUTO_LINE_RATE": str(self.auto_line_rate.isChecked())}
            for side, widgets in self.camera_controls.items():
                prefix = f"LAB_CAM_{SIDE_ENV_NAMES[side]}_"
                for field in ("SERIAL", "WIDTH", "CAMERA_HEIGHT", "FINAL_HEIGHT", "EXPOSURE_TIME", "GAIN"):
                    payload[prefix + field] = widgets[field].text().strip()
                payload[prefix + "PIXEL_FORMAT"] = widgets["PIXEL_FORMAT"].currentText()
                payload[prefix + "SOFTWARE_FFC_ENABLED"] = str(widgets["SOFTWARE_FFC_ENABLED"].isChecked())
            path = save_lab_camera_settings(payload, self.media_path)
            self.append_log(f"Saved Lab-only camera settings: {path}")
            self.refresh_config()
            return True
        except Exception as exc:
            self.append_log(f"Camera settings not saved: {exc}")
            QMessageBox.warning(self, "Lab Camera Settings", str(exc))
            return False

    def refresh_config(self):
        try:
            self._sync_inspection_sides()

            # Load display metadata independently of selection.
            # Actual selected sides are validated before execution.
            cfg = read_lab_camera_config(
                self.media_path,
                selected_sides=("sidewall1",),
            )
            self.mode_value.setText("camera_software")
            self.sku_value.setText(cfg.sku_name)
            self.tyre_value.setText(cfg.tyre_name)
            self._update_inspection_summary()
            self.capture_value.setText(str(cfg.capture_root))
            self.output_value.setText(str(cfg.output_root))
            self.status_value.setText("READY" if cfg.enabled else "DISABLED")
            self.append_log("Lab config loaded successfully.")
        except Exception as exc:
            self.status_value.setText("CONFIG ERROR")
            self.append_log(f"CONFIG ERROR: {type(exc).__name__}: {exc}")
            QMessageBox.warning(self, "Lab Camera Config", str(exc))

    def start_lab_cycle(self):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Lab Camera Cycle",
                "Lab cycle is already running.",
            )
            return

        self._sync_inspection_sides()

        existing = (
            self.source_combo.currentData() == "existing"
        )

        capture_dir = (
            self.capture_dir_edit.text().strip()
            if existing else None
        )

        selected = self._selected_inspection_sides()

        try:
            if existing and not capture_dir:
                raise ValueError(
                    "Choose a saved capture folder first."
                )

            if not selected:
                raise ValueError(
                    "Select at least one available inspection side."
                )

            cfg = read_lab_camera_config(
                self.media_path,
                selected_sides=selected,
            )

            if not cfg.enabled:
                raise ValueError("Lab Camera AI is disabled.")

        except Exception as exc:
            QMessageBox.warning(
                self,
                "Inspection Side Validation",
                str(exc),
            )
            return

        if not existing and not self.save_camera_settings():
            return

        self.log_box.clear()
        self.status_value.setText("RUNNING")
        self.start_btn.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self.open_output_btn.setEnabled(False)
        self._set_inspection_controls_enabled(False)

        self.append_log(
            "Selected method: "
            + self.method_combo.currentText()
        )

        self.append_log(
            "Selected inspection sides: "
            + ", ".join(selected)
        )

        self.worker = LabCameraWorker(
            media_root=self.media_path,
            method=self.method_combo.currentData(),
            capture_dir=capture_dir,
            parent=self,
            selected_sides=selected,
        )

        self.worker.log_message.connect(self.append_log)
        self.worker.finished_ok.connect(self._cycle_finished_ok)
        self.worker.failed.connect(self._cycle_failed)

        self.worker.start()

    def _cycle_finished_ok(self, result: dict):
        self.result = result or {}
        final_label = str(self.result.get("final_label", "-")).upper()
        self.status_value.setText(f"COMPLETED - {final_label}")
        self._set_inspection_controls_enabled(True)
        self.start_btn.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.open_output_btn.setEnabled(True)
        self.append_log(f"DONE: final_label={final_label}")
        self.append_log(f"Output folder: {self.result.get('output_dir', '-')}")
        self.append_log(f"Algorithms: {', '.join(self.result.get('algorithms',{}))}")

    def _cycle_failed(self, error: str):
        self.status_value.setText("FAILED")
        self._set_inspection_controls_enabled(True)
        self.start_btn.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.open_output_btn.setEnabled(bool(self.result.get("output_dir")))
        self.append_log(f"FAILED: {error}")
        QMessageBox.critical(self, "Lab Camera Cycle Failed", error)

    def open_last_output(self):
        path = str(self.result.get("output_dir") or "")
        if not path or not os.path.isdir(path):
            QMessageBox.information(self, "Lab Output", "No output folder found yet.")
            return
        try:
            os.startfile(path)  # Windows
        except Exception:
            QMessageBox.information(self, "Lab Output", path)
