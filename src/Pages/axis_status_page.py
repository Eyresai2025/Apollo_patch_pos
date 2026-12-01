# src/Pages/axis_status_page.py

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFrame, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox
)

from PyQt5.QtWidgets import QGridLayout, QSizePolicy

from src.UI.responsive_ui import scroll_container
from src.UI.phase2a_ui import (
    bind_width,
    set_stacked,
    reflow_grid,
)

from src.COMMON.axis_status_service import AxisStatusService


class AxisStatusPage(QWidget):
    """
    Axis Status page.

    Read-only page:
    - Reads PostgreSQL active_recipe_state / last_loaded_recipe.
    - Does NOT read DB75.DBW288.
    - Shows DB74 live actual position.
    - Shows DB75 running servo recipe value.
    - Shows PostgreSQL saved recipe target value.
    - Shows delta comparisons.
    - Does not write to PLC.
    """

    def __init__(self, media_path, env_path=None, on_close=None, parent=None):
        super().__init__(parent)

        self.media_path = media_path
        self.env_path = env_path
        self.on_close = on_close

        self.service = AxisStatusService(
            media_path=self.media_path,
            env_path=self.env_path,
        )

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh_axis_status)

        self._build_ui()

    # ------------------------------------------------------------
    # UI
    # ------------------------------------------------------------
    def _build_ui(self):
        self.setStyleSheet("QWidget { background-color: #f5f5f5; }")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        content = QWidget()

        root = QVBoxLayout(content)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Header
        header = QFrame()
        header.setStyleSheet("""
            QFrame {
                background:#571c86;
                border-radius:12px;
            }
        """)
        h = QHBoxLayout(header)
        h.setContentsMargins(16, 10, 16, 10)
        h.setSpacing(10)

        title = QLabel("Axis Status Monitor")
        title.setStyleSheet("font: 900 15px 'Segoe UI'; color:white; border:none;")
        h.addWidget(title)

        h.addStretch()

        self.refresh_state_lbl = QLabel("Auto Refresh: OFF")
        self.refresh_state_lbl.setStyleSheet(
            "font: 900 11px 'Segoe UI'; color:#ffcc00; border:none;"
        )
        h.addWidget(self.refresh_state_lbl)

        root.addWidget(header)

        # Top info panel
        info_panel = QFrame()
        info_panel.setStyleSheet("""
            QFrame {
                background:white;
                border-radius:14px;
                border:1px solid #ececec;
            }
        """)
        info = QGridLayout(info_panel)
        info.setContentsMargins(14, 10, 14, 10)
        info.setSpacing(12)

        recipe_no_title = QLabel("Active Recipe:")
        recipe_no_title.setStyleSheet("font: 800 12px 'Segoe UI'; color:#222; border:none;")
        recipe_group = QWidget()
        recipe_group.setObjectName("AxisRecipeInfo")
        recipe_group.setStyleSheet(
            "QWidget#AxisRecipeInfo { background:transparent; }"
        )

        recipe_l = QHBoxLayout(recipe_group)
        recipe_l.setContentsMargins(0, 0, 0, 0)
        recipe_l.setSpacing(8)

        recipe_no_title.setWordWrap(True)
        recipe_l.addWidget(recipe_no_title)

        self.loaded_recipe_no_lbl = QLabel("UNKNOWN")
        self.loaded_recipe_no_lbl.setStyleSheet("""
            QLabel {
                background:#f1f3f5;
                color:#111;
                border-radius:8px;
                padding:6px 12px;
                font: 900 12px 'Segoe UI';
            }
        """)
        self.loaded_recipe_no_lbl.setWordWrap(True)
        recipe_l.addWidget(self.loaded_recipe_no_lbl)
        recipe_l.addStretch(1)

        info.addWidget(recipe_group, 0, 0)

        self.active_sku_lbl = QLabel("SKU: UNKNOWN")
        self.active_sku_lbl.setStyleSheet("font: 800 12px 'Segoe UI'; color:#333; border:none;")
        self.active_sku_lbl.setWordWrap(True)
        info.addWidget(self.active_sku_lbl, 0, 1)

        self.recipe_status_lbl = QLabel("PostgreSQL State: UNKNOWN")
        self.recipe_status_lbl.setStyleSheet("font: 800 12px 'Segoe UI'; color:#333; border:none;")
        self.recipe_status_lbl.setWordWrap(True)
        info.addWidget(self.recipe_status_lbl, 1, 0)

        self.overall_status_lbl = QLabel("Overall: UNKNOWN")
        self.overall_status_lbl.setAlignment(Qt.AlignCenter)
        self.overall_status_lbl.setStyleSheet("""
            QLabel {
                background:#eeeeee;
                color:#333;
                border-radius:10px;
                padding:6px 12px;
                font: 900 12px 'Segoe UI';
            }
        """)
        self.overall_status_lbl.setWordWrap(True)
        info.addWidget(self.overall_status_lbl, 1, 1)

        info_widgets = [
            recipe_group,
            self.active_sku_lbl,
            self.recipe_status_lbl,
            self.overall_status_lbl,
        ]

        for widget in info_widgets:
            widget.setSizePolicy(
                QSizePolicy.Expanding,
                QSizePolicy.Preferred
            )

        reflow_grid(info, info_widgets, 2)

        self._axis_info_grid = info
        self._axis_info_widgets = info_widgets
        root.addWidget(info_panel)

        # Table panel
        table_panel = QFrame()
        table_panel.setStyleSheet("""
            QFrame {
                background:white;
                border-radius:14px;
                border:1px solid #ececec;
            }
        """)
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(10, 10, 10, 10)

        self.table = QTableWidget()
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels([
            "Target",
            "Axis",
            "Position",
            "Current Live Value",
            "Active Recipe Value",
            "PostgreSQL Value",
            "Enabled",
            "Homed",
            "Fault",
            "Status",
        ])
        self.table.setRowCount(37)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setShowGrid(True)

        self.table.setStyleSheet("""
            QTableWidget {
                background:white;
                gridline-color:#dddddd;
                font: 700 10px 'Segoe UI';
                alternate-background-color:#fafafa;
                selection-background-color:#eee6f7;
                selection-color:#111;
            }
            QHeaderView::section {
                background:#571c86;
                color:white;
                font: 900 10px 'Segoe UI';
                padding:7px;
                border:none;
                border-right:1px solid #6f2aa1;
            }
        """)

        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.Fixed)
        header_view.setStretchLastSection(False)

        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setMinimumHeight(180)

        self.table.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded
        )

        self.table.setHorizontalScrollMode(
            QTableWidget.ScrollPerPixel
        )

        self.table.setVerticalScrollMode(
            QTableWidget.ScrollPerPixel
        )

        table_layout.addWidget(self.table)
        root.addWidget(table_panel, 1)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        def mkbtn(text, bg, hover, fn):
            b = QPushButton(text)
            b.setFixedHeight(40)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(f"""
                QPushButton {{
                    background:{bg};
                    color:white;
                    border:none;
                    border-radius:10px;
                    font: 800 12px 'Segoe UI';
                    padding: 0 16px;
                }}
                QPushButton:hover {{
                    background:{hover};
                }}
            """)
            b.clicked.connect(fn)
            return b

        btn_row.addWidget(
            mkbtn(
                "Refresh Now",
                "#7C19EE",
                "#873DDD",
                self.refresh_axis_status,
            )
        )

        btn_row.addStretch()

        btn_row.addWidget(
            mkbtn(
                "Close",
                "#130F0F",
                "#555555",
                self.close_page,
            )
        )

        root.addLayout(btn_row)

        self.status_msg_lbl = QLabel("Status: Waiting...")
        self.status_msg_lbl.setStyleSheet("font: 800 11px 'Segoe UI'; color:#444;")
        self.status_msg_lbl.setWordWrap(True)
        root.addWidget(self.status_msg_lbl)

        title.setWordWrap(True)
        self.refresh_state_lbl.setWordWrap(True)

        self._axis_scroll = scroll_container(
            content,
            "AxisStatusScroll"
        )

        outer.addWidget(self._axis_scroll, 1)

        def responsive_axis(width):

            columns = (
                4 if width >= 1350 else
                2 if width >= 600 else 1
            )

            reflow_grid(
                info,
                info_widgets,
                columns
            )

            set_stacked(h, width < 460)
            set_stacked(recipe_l, width < 400)
            set_stacked(btn_row, width < 360)

            self._resize_table_columns()

        bind_width(
            self._axis_scroll.viewport(),
            responsive_axis
        )

        bind_width(
            self.table.viewport(),
            lambda _width: self._resize_table_columns()
        )

        QTimer.singleShot(0, self._resize_table_columns)


    def _resize_table_columns(self):
        """Preserve readable columns at every available width."""

        header = self.table.horizontalHeader()

        minimum_widths = [
            95,    # Target
            180,   # Axis
            105,   # Position
            150,   # Current Live Value
            155,   # Active Recipe Value
            145,   # PostgreSQL Value
            80,    # Enabled
            80,    # Homed
            70,    # Fault
            255,   # Status
        ]

        base = [
            max(
                width,
                header.sectionSizeHint(col) + 12,
                header.minimumSectionSize()
            )
            for col, width in enumerate(minimum_widths)
        ]

        available = max(
            1,
            self.table.viewport().width()
        )

        required = sum(base)
        extra = max(0, available - required)

        widths = [
            width + (extra * width // required)
            for width in base
        ]

        if extra:
            widths[-1] += available - sum(widths)

        for column, width in enumerate(widths):
            if self.table.columnWidth(column) != width:
                self.table.setColumnWidth(
                    column, width
                )

    # ------------------------------------------------------------
    # REFRESH
    # ------------------------------------------------------------
    def start_refresh(self):
        interval = max(500, int(self.service.refresh_ms))
        self.refresh_timer.start(interval)
        self.refresh_state_lbl.setText(f"Auto Refresh: ON ({interval} ms)")
        self.refresh_axis_status()

    def stop_refresh(self):
        self.refresh_timer.stop()
        self.refresh_state_lbl.setText("Auto Refresh: OFF")

    def refresh_axis_status(self):
        try:
            result = self.service.get_axis_status()
            self._apply_result(result)

        except Exception as e:
            QMessageBox.warning(
                self,
                "Axis Status Error",
                f"Failed to refresh Axis Status:\n{e}",
            )

    # ------------------------------------------------------------
    # APPLY RESULT
    # ------------------------------------------------------------
    def _fmt(self, value):
        if value is None:
            return "UNKNOWN"

        if isinstance(value, bool):
            return "YES" if value else "NO"

        try:
            return f"{float(value):.3f}"
        except Exception:
            return str(value)

    def _set_item(self, row, col, text, status=None):
        item = QTableWidgetItem(str(text))
        item.setToolTip(str(text))
        item.setTextAlignment(Qt.AlignCenter)

        if status in ("OK", "LIVE ONLY"):
            item.setForeground(Qt.darkGreen)

        elif status in (
            "FAULT",
            "NOT HOMED",
            "OUT OF RANGE",
            "RUNNING/POSTGRES MISMATCH",
            "PLC/POSTGRES MISMATCH",
        ):
            item.setForeground(Qt.red)

        elif status in (
            "DISABLED",
            "UNKNOWN",
            "DB75 UNKNOWN",
            "POSTGRES MISSING",
            "LIVE UNKNOWN",
        ):
            item.setForeground(Qt.darkYellow)

        self.table.setItem(row, col, item)

    def _apply_result(self, result):
        loaded_recipe_number = result.get(
            "plc_active_recipe_number",
            result.get("loaded_recipe_number", result.get("active_recipe_number", "UNKNOWN"))
        )

        active_sku = result.get(
            "active_sku",
            result.get("loaded_sku", "UNKNOWN")
        )

        recipe_version = result.get(
            "recipe_version",
            result.get("loaded_recipe_version", "-")
        )

        plc_written = result.get("plc_written")
        plc_verified = result.get("plc_verified")

        sku_message = result.get("sku_message", "-")
        recipe_status = result.get("recipe_status", "UNKNOWN")
        overall_ok = bool(result.get("overall_ok", False))
        targets = result.get("targets", [])

        self.loaded_recipe_no_lbl.setText(str(loaded_recipe_number))
        self.active_sku_lbl.setText(
            f"SKU: {active_sku} | Version: {recipe_version} | "
            f"PLC Written: {plc_written} | PLC Verified: {plc_verified}"
        )
        self.recipe_status_lbl.setText(f"PostgreSQL State: {recipe_status}")
        self.status_msg_lbl.setText(f"Status: {sku_message}")

        if overall_ok:
            self.overall_status_lbl.setText("Overall: OK")
            self.overall_status_lbl.setStyleSheet("""
                QLabel {
                    background:#2f9e44;
                    color:white;
                    border-radius:10px;
                    padding:6px 12px;
                    font: 900 12px 'Segoe UI';
                }
            """)
        else:
            self.overall_status_lbl.setText("Overall: CHECK REQUIRED")
            self.overall_status_lbl.setStyleSheet("""
                QLabel {
                    background:#e03131;
                    color:white;
                    border-radius:10px;
                    padding:6px 12px;
                    font: 900 12px 'Segoe UI';
                }
            """)

        self.table.setRowCount(max(37, len(targets)))

        for row, target in enumerate(targets):
            status = target.get("status", "UNKNOWN")

            group = str(target.get("group", "-")).upper()
            axis_name = target.get("axis_name", f"Axis {target.get('axis_id', '-')}")

            running_db75 = target.get("running_db75", target.get("active_db75"))

            self._set_item(row, 0, group, status)
            self._set_item(row, 1, axis_name, status)
            self._set_item(row, 2, target.get("position", "-"), status)
            self._set_item(row, 3, self._fmt(target.get("live_db74")), status)
            self._set_item(row, 4, self._fmt(running_db75), status)
            self._set_item(row, 5, self._fmt(target.get("postgres_target", target.get("mongo_target"))), status)
            self._set_item(row, 6, self._fmt(target.get("enabled")), status)
            self._set_item(row, 7, self._fmt(target.get("homed")), status)
            self._set_item(row, 8, self._fmt(target.get("fault")), status)
            self._set_item(row, 9, status, status)

        for row in range(len(targets), self.table.rowCount()):
            for col in range(self.table.columnCount()):
                self._set_item(row, col, "", None)

        self.status_msg_lbl.setText(f"Status: {sku_message}")
        self._resize_table_columns()

    # ------------------------------------------------------------
    # CLOSE / EVENTS
    # ------------------------------------------------------------
    def close_page(self):
        self.stop_refresh()

        if callable(self.on_close):
            self.on_close()

    def showEvent(self, event):
        super().showEvent(event)
        self.start_refresh()
        QTimer.singleShot(100, self._resize_table_columns)

    def hideEvent(self, event):
        self.stop_refresh()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_table_columns()