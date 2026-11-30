from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import Qt, QUrl, pyqtSignal  # type: ignore
from PyQt5.QtGui import QDesktopServices  # type: ignore
from PyQt5.QtWidgets import (  # type: ignore
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
    QSpinBox, QDoubleSpinBox, QSizePolicy, QScrollArea, QComboBox,
)

from .r_recipe_service import FastRecipeWorker
from .r_recipe_v2_service import FastRecipeV2Worker


def _safe_name(value: str) -> str:
    value = re.sub(r'[<>:"/\\|?*]+', '_', str(value or '').strip())
    return re.sub(r'\s+', '_', value).strip('._') or 'unknown_sku'


class RRecipeCreationPage(QWidget):
    recipeSaved = pyqtSignal(str, dict)
    continueRequested = pyqtSignal()

    ROLE_LABELS = {'sidewall1': 'Sidewall 1', 'sidewall2': 'Sidewall 2'}

    def __init__(
        self,
        media_path: str,
        sku_name_provider: Optional[Callable[[], str]] = None,
        template_assets_provider: Optional[Callable[[], Dict[str, Dict[str, Any]]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.media_path = Path(media_path).expanduser().resolve()
        self.sku_name_provider = sku_name_provider
        self.template_assets_provider = template_assets_provider
        self.worker: Optional[FastRecipeWorker] = None
        self.edits: Dict[str, Dict[str, QLineEdit]] = {}
        self.status: Dict[str, QLabel] = {}
        self.buttons: Dict[str, QPushButton] = {}
        self.setting_widgets: Dict[str, Dict[str, QWidget]] = {}
        self.recipe_version_selector: Optional[QComboBox] = None
        self._busy = False
        self._active_sidewall1_version = 'V1'
        self._version_settings = {'V1': (6000, 4096, 0.50), 'V2': (7500, 4096, 0.40)}
        self._v2_widgets = []
        self._browse_buttons = []
        self._v2_diagnostics_path = None
        self._build_ui()
        self.recipe_version_selector.currentIndexChanged.connect(self._version_changed)
        self._version_changed()

    def _sku(self) -> str:
        return _safe_name(self.sku_name_provider() if self.sku_name_provider else '')

    def _default_paths(self, role: str):
        sku = self._sku()
        raw = self.media_path / 'new_sku_images' / sku / role
        template = self.media_path / 'template_extractor' / sku / role / f'{sku}_{role}_template.png'
        suffix = '_fast_recipe_v2.json' if role == 'sidewall1' and self._selected_version() == 'V2' else '_fast_recipe.json'
        output = self.media_path / 'R_Recipe' / sku / role / f'{sku}_{role}{suffix}'
        return raw, template, output

    def _make_button(self, text: str, variant: str = "secondary") -> QPushButton:
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        button.setFixedHeight(38)

        if variant == "primary":
            bg, hover, fg, border = "#571c86", "#6b2aa3", "#ffffff", "none"
        else:
            bg, hover, fg, border = "#ffffff", "#faf7fd", "#571c86", "1px solid #d7cae7"

        button.setStyleSheet(
            f"""
            QPushButton {{
                background:{bg};
                color:{fg};
                border:{border};
                border-radius:19px;
                padding:0 18px;
                font:700 10pt 'Segoe UI';
            }}
            QPushButton:hover {{ background:{hover}; }}
            QPushButton:pressed {{ background:#f3edf8; }}
            QPushButton:disabled {{
                background:#d6cce1;
                color:#f4f0f8;
                border:none;
            }}
            """
        )
        return button

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 10)
        root.setSpacing(10)

        title = QLabel('Recipe Creation')
        title.setStyleSheet(
            "font:700 16pt 'Segoe UI'; color:#571c86;"
        )
        root.addWidget(title)

        subtitle = QLabel(
            'Create one optimized fast R-locator recipe for each sidewall. '
            'The raw folder and ROI template are filled automatically for the active SKU.'
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(
            "font:500 9pt 'Segoe UI'; color:#766b80;"
        )
        root.addWidget(subtitle)

        version_row = QHBoxLayout()
        version_label = QLabel("Sidewall 1 Recipe Version")
        version_label.setStyleSheet("font:600 9pt 'Segoe UI'; color:#571c86;")
        self.recipe_version_selector = QComboBox()
        self.recipe_version_selector.addItem("V1 - Existing Fast R Recipe", "V1")
        self.recipe_version_selector.addItem("V2 - Phase-independent R Pair", "V2")
        self.recipe_version_selector.setMinimumWidth(270)
        self.recipe_version_selector.setFixedHeight(34)
        self.recipe_version_selector.setStyleSheet("QComboBox{background:#fff;color:#352343;border:1px solid #d6c9e2;border-radius:8px;padding:4px 10px;font:600 9pt 'Segoe UI';} QComboBox:focus{border:1px solid #7a39b3;}")
        version_hint = QLabel("V2 applies to Sidewall 1. Sidewall 2 continues using its existing recipe engine.")
        version_hint.setStyleSheet("font:500 8pt 'Segoe UI'; color:#81758a;")
        version_row.addWidget(version_label)
        version_row.addWidget(self.recipe_version_selector)
        version_row.addWidget(version_hint, 1)
        root.addLayout(version_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setStyleSheet(
            """
            QScrollArea {
                background:transparent;
                border:none;
            }
            QScrollBar:vertical {
                background:#f3edf8;
                width:10px;
                margin:2px;
                border-radius:5px;
            }
            QScrollBar::handle:vertical {
                background:#b996d4;
                min-height:36px;
                border-radius:5px;
            }
            QScrollBar::handle:vertical:hover {
                background:#9b6fc0;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height:0px;
            }
            """
        )

        scroll_content = QWidget()
        scroll_content.setStyleSheet(
            "background:transparent;border:none;"
        )
        cards_layout = QVBoxLayout(scroll_content)
        cards_layout.setContentsMargins(0, 0, 4, 0)
        cards_layout.setSpacing(14)

        for role, label in self.ROLE_LABELS.items():
            card = QFrame()
            card.setObjectName(f"recipeCard_{role}")
            card.setMinimumHeight(320)
            card.setSizePolicy(
                QSizePolicy.Expanding,
                QSizePolicy.Fixed,
            )
            card.setStyleSheet(
                f"""
                QFrame#recipeCard_{role} {{
                    background:#ffffff;
                    border:1px solid #ded3ea;
                    border-radius:12px;
                }}
                QFrame#recipeCard_{role} QLabel {{
                    border:none;
                    background:transparent;
                }}
                """
            )

            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(16, 14, 16, 14)
            card_layout.setSpacing(12)

            header_row = QHBoxLayout()
            header = QLabel(f'{label} Fast Recipe')
            header.setStyleSheet(
                "font:700 11pt 'Segoe UI'; color:#571c86;"
            )
            badge = QLabel('FAST R RECIPE')
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                """
                QLabel {
                    background:#f3edf8;
                    color:#571c86;
                    border:1px solid #dfd2e9;
                    border-radius:10px;
                    padding:3px 10px;
                    font:700 7pt 'Segoe UI';
                }
                """
            )
            header_row.addWidget(header)
            header_row.addStretch(1)
            header_row.addWidget(badge)
            card_layout.addLayout(header_row)

            form_grid = QGridLayout()
            form_grid.setHorizontalSpacing(12)
            form_grid.setVerticalSpacing(10)
            form_grid.setColumnStretch(1, 1)

            fields = {}
            for row, (key, caption, folder_mode) in enumerate((
                ('raw', 'GOOD Raw Image Folder', True),
                ('template', 'R Template ROI Image', False),
                ('recipe', 'Recipe JSON Output', False),
            )):
                field_label = QLabel(caption)
                field_label.setMinimumWidth(160)
                field_label.setStyleSheet(
                    "font:600 8.5pt 'Segoe UI'; color:#571c86;"
                )

                edit = QLineEdit()
                edit.setMinimumHeight(36)
                edit.setStyleSheet(
                    """
                    QLineEdit {
                        background:#ffffff;
                        color:#3c3245;
                        border:1px solid #d6c9e2;
                        border-radius:8px;
                        padding:0 11px;
                        font:500 8.5pt 'Segoe UI';
                    }
                    QLineEdit:focus {
                        border:1px solid #7a39b3;
                    }
                    """
                )

                browse_btn = QPushButton('Browse')
                browse_btn.setCursor(Qt.PointingHandCursor)
                browse_btn.setFixedSize(92, 36)
                browse_btn.setStyleSheet(
                    """
                    QPushButton {
                        background:#ffffff;
                        color:#571c86;
                        border:1px solid #d7cae7;
                        border-radius:18px;
                        padding:0 14px;
                        font:700 9pt 'Segoe UI';
                    }
                    QPushButton:hover {
                        background:#faf7fd;
                        border:1px solid #bfa7d4;
                    }
                    QPushButton:pressed {
                        background:#f0e8f6;
                    }
                    """
                )
                self._browse_buttons.append(browse_btn)
                browse_btn.clicked.connect(
                    lambda _=False, r=role, k=key, fm=folder_mode:
                    self._browse(r, k, fm)
                )

                form_grid.addWidget(field_label, row, 0)
                form_grid.addWidget(edit, row, 1)
                form_grid.addWidget(
                    browse_btn,
                    row,
                    2,
                    alignment=Qt.AlignRight,
                )
                fields[key] = edit

            self.edits[role] = fields
            card_layout.addLayout(form_grid)

            settings_panel = QFrame()
            settings_panel.setObjectName(
                f"detectionPanel_{role}"
            )
            settings_panel.setMinimumHeight(112)
            if role == 'sidewall1':
                self._sw1_settings_panel = settings_panel
            settings_panel.setMaximumHeight(112)
            settings_panel.setStyleSheet(
                f"""
                QFrame#detectionPanel_{role} {{
                    background:#faf7fd;
                    border:1px solid #ded3ea;
                    border-radius:10px;
                }}
                QFrame#detectionPanel_{role} QLabel {{
                    border:none;
                    background:transparent;
                }}
                QFrame#detectionPanel_{role} QSpinBox,
                QFrame#detectionPanel_{role} QDoubleSpinBox {{
                    min-height:36px;
                    max-height:36px;
                    background:#ffffff;
                    color:#31263b;
                    border:1px solid #cfc2dc;
                    border-radius:7px;
                    padding:0 10px;
                    font:600 9pt 'Segoe UI';
                }}
                QFrame#detectionPanel_{role} QSpinBox:focus,
                QFrame#detectionPanel_{role} QDoubleSpinBox:focus {{
                    border:1px solid #7a39b3;
                }}
                """
            )

            settings_layout = QVBoxLayout(settings_panel)
            settings_layout.setContentsMargins(14, 10, 14, 12)
            settings_layout.setSpacing(7)

            settings_header = QHBoxLayout()
            settings_title = QLabel('Detection Settings')
            settings_title.setStyleSheet(
                "font:700 9pt 'Segoe UI'; color:#571c86;"
            )
            settings_hint = QLabel(
                'Applied when creating this sidewall R recipe'
            )
            settings_hint.setStyleSheet(
                "font:500 7.7pt 'Segoe UI'; color:#8b7f95;"
            )
            settings_header.addWidget(settings_title)
            settings_header.addSpacing(8)
            settings_header.addWidget(settings_hint)
            settings_header.addStretch(1)
            settings_layout.addLayout(settings_header)

            settings_grid = QGridLayout()
            settings_grid.setHorizontalSpacing(14)
            settings_grid.setVerticalSpacing(4)

            patch_h = QSpinBox()
            patch_h.setRange(1, 100000)
            patch_h.setValue(7500 if role == 'sidewall2' else 6000)
            patch_h.setSuffix(' px')
            patch_h.setSingleStep(100)
            patch_h.setAlignment(Qt.AlignCenter)

            patch_w = QSpinBox()
            patch_w.setRange(1, 100000)
            patch_w.setValue(4096)
            patch_w.setSuffix(' px')
            patch_w.setSingleStep(128)
            patch_w.setAlignment(Qt.AlignCenter)

            threshold = QDoubleSpinBox()
            threshold.setRange(0.01, 1.00)
            threshold.setDecimals(2)
            threshold.setSingleStep(0.01)
            threshold.setValue(0.60 if role == 'sidewall2' else 0.50)
            threshold.setAlignment(Qt.AlignCenter)

            left_edge_inset = QSpinBox()
            left_edge_inset.setRange(0, 10000)
            left_edge_inset.setValue(0)
            left_edge_inset.setSuffix(' px')
            left_edge_inset.setSingleStep(10)
            left_edge_inset.setAlignment(Qt.AlignCenter)
            left_edge_inset.setToolTip(
                'SIDEWALL1 only: moves the detected left tyre boundary inward '
                'before the left/right half search split.'
            )

            left_edge_outset = QSpinBox()
            left_edge_outset.setRange(0, 10000)
            left_edge_outset.setValue(500)
            left_edge_outset.setSuffix(' px')
            left_edge_outset.setSingleStep(10)
            left_edge_outset.setAlignment(Qt.AlignCenter)
            left_edge_outset.setToolTip(
                'SIDEWALL2 only: moves the detected left red boundary outward '
                'toward the image border.'
            )

            right_edge_inset = QSpinBox()
            right_edge_inset.setRange(0, 10000)
            right_edge_inset.setValue(500)
            right_edge_inset.setSuffix(' px')
            right_edge_inset.setSingleStep(10)
            right_edge_inset.setAlignment(Qt.AlignCenter)
            right_edge_inset.setToolTip(
                'SIDEWALL2 only: moves the detected right red boundary inward '
                'toward the tyre centre.'
            )

            if role == 'sidewall2':
                setting_items = (
                    ('Patch Height', patch_h),
                    ('Patch Width', patch_w),
                    ('R Match Threshold', threshold),
                    ('Left Edge Outset', left_edge_outset),
                    ('Right Edge Inset', right_edge_inset),
                )
            else:
                setting_items = (
                    ('Patch Height', patch_h),
                    ('Patch Width', patch_w),
                    ('R Match Threshold', threshold),
                    ('Left Edge Inset', left_edge_inset),
                )

            for column, (caption, widget) in enumerate(
                setting_items
            ):
                label_widget = QLabel(caption)
                label_widget.setStyleSheet(
                    "font:600 8pt 'Segoe UI'; color:#62546c;"
                )
                if role == 'sidewall1' and caption == 'R Match Threshold':
                    self._bootstrap_label = label_widget
                widget.setSizePolicy(
                    QSizePolicy.Expanding,
                    QSizePolicy.Fixed,
                )
                settings_grid.addWidget(
                    label_widget,
                    0,
                    column,
                )
                settings_grid.addWidget(
                    widget,
                    1,
                    column,
                )
                settings_grid.setColumnStretch(column, 1)

            if role == 'sidewall1':
                fast_threshold = QDoubleSpinBox()
                fast_threshold.setRange(0.01, 1.00)
                fast_threshold.setDecimals(2)
                fast_threshold.setSingleStep(0.01)
                fast_threshold.setValue(0.40)
                fast_threshold.setAlignment(Qt.AlignCenter)
                fast_threshold.setToolTip('Score threshold for V2 fast pair matching; independent from bootstrap matching.')
                candidates = QSpinBox()
                candidates.setRange(1, 10)
                candidates.setValue(3)
                candidates.setAlignment(Qt.AlignCenter)
                candidates.setToolTip('Maximum number of GOOD golden images tried, in natural filename order.')
                fast_label = QLabel('Fast Recipe Threshold')
                candidate_label = QLabel('Golden Candidates')
                for col, lab, field in ((0, fast_label, fast_threshold), (2, candidate_label, candidates)):
                    lab.setStyleSheet("font:600 8pt 'Segoe UI'; color:#62546c;")
                    settings_grid.addWidget(lab, 2, col, 1, 2)
                    settings_grid.addWidget(field, 3, col, 1, 2)
                    self._v2_widgets.extend([lab, field])
            settings_layout.addLayout(settings_grid)
            card_layout.addWidget(settings_panel)

            self.setting_widgets[role] = {
                'patch_height': patch_h,
                'patch_width': patch_w,
                'match_threshold': threshold,
                'left_edge_inset_px': left_edge_inset,
                'left_edge_outset_px': left_edge_outset,
                'right_edge_inset_px': right_edge_inset,
            }

            if role == 'sidewall1':
                self.setting_widgets[role].update({
                    'fast_score_threshold': fast_threshold,
                    'max_golden_candidates': candidates,
                })
                self._v2_summary = QLabel('V2 verification: not run | Revolution height: —')
                self._v2_summary.setWordWrap(True)
                self._v2_summary.setStyleSheet("font:600 8.5pt 'Segoe UI'; color:#62546c;")
                self._v2_diagnostics_button = self._make_button('Open V2 Diagnostics')
                self._v2_diagnostics_button.clicked.connect(self._open_v2_diagnostics)
                self._v2_diagnostics_button.setEnabled(False)
                card_layout.addWidget(self._v2_summary)
                card_layout.addWidget(self._v2_diagnostics_button, 0, Qt.AlignLeft)
                self._v2_widgets.extend([self._v2_summary, self._v2_diagnostics_button])

            action_row = QHBoxLayout()
            action_row.setContentsMargins(0, 2, 0, 0)
            action_row.setSpacing(10)

            status = QLabel('Not created')
            status.setMinimumHeight(38)
            status.setAlignment(
                Qt.AlignLeft | Qt.AlignVCenter
            )
            status.setStyleSheet(
                "color:#7b7085;"
                "font:600 8.5pt 'Segoe UI';"
            )

            create_btn = self._make_button(
                f'Create {label} R Recipe',
                'primary',
            )
            create_btn.setMinimumWidth(205)
            create_btn.setFixedHeight(38)
            create_btn.clicked.connect(
                lambda _=False, r=role: self._create(r)
            )

            action_row.addWidget(status)
            action_row.addStretch(1)
            action_row.addWidget(create_btn)
            card_layout.addLayout(action_row)

            self.status[role] = status
            self.buttons[role] = create_btn
            cards_layout.addWidget(card)

        cards_layout.addStretch(1)
        scroll.setWidget(scroll_content)
        root.addWidget(scroll, 1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(62)
        self.log.setMaximumHeight(76)
        self.log.setPlaceholderText(
            'R recipe creation progress will appear here...'
        )
        self.log.setStyleSheet(
            """
            QPlainTextEdit {
                background:#ffffff;
                color:#50445a;
                border:1px solid #ded3ea;
                border-radius:8px;
                padding:7px;
                font:500 8pt 'Consolas';
            }
            """
        )
        root.addWidget(self.log)

        footer = QHBoxLayout()
        footer.addStretch(1)

        next_btn = self._make_button(
            'Next: Offset Calculation',
            'secondary',
        )
        self._next_btn = next_btn
        next_btn.clicked.connect(
            self.continueRequested.emit
        )
        footer.addWidget(next_btn)
        root.addLayout(footer)

    def _selected_version(self) -> str:
        return self.recipe_version_selector.currentData() if self.recipe_version_selector else 'V1'

    def _version_changed(self, *_):
        version = self._selected_version()
        settings = self.setting_widgets['sidewall1']
        fields = ('patch_height', 'patch_width', 'match_threshold')
        if version != self._active_sidewall1_version:
            self._version_settings[self._active_sidewall1_version] = tuple(settings[k].value() for k in fields)
            for key, value in zip(fields, self._version_settings[version]):
                settings[key].setValue(value)
            self._active_sidewall1_version = version
        is_v2 = version == 'V2'
        for widget in self._v2_widgets:
            widget.setVisible(is_v2)
        self._sw1_settings_panel.setMaximumHeight(185 if is_v2 else 112)
        self._sw1_settings_panel.setMinimumHeight(185 if is_v2 else 112)
        settings['left_edge_inset_px'].setEnabled(not is_v2)
        self._bootstrap_label.setText('Bootstrap Threshold' if is_v2 else 'R Match Threshold')
        settings['left_edge_inset_px'].setToolTip('Not used in V2.' if is_v2 else 'SIDEWALL1 only: moves the detected left tyre boundary inward before the left/right half search split.')
        # V2 and V1 publish different canonical filenames. Preserve the chosen directory.
        edit = self.edits['sidewall1']['recipe']
        default = self._default_paths('sidewall1')[2]
        previous = edit.text().strip()
        recipe = Path(previous).parent / default.name if previous else default
        edit.setText(str(recipe))
        edit.setReadOnly(is_v2)
        self._refresh_sidewall1_status(recipe)

    def _refresh_sidewall1_status(self, recipe: Path, restore_inset: bool = False):
        is_v2 = self._selected_version() == 'V2'
        status = self.status['sidewall1']
        payload = {}
        if recipe.is_file():
            try:
                payload = json.loads(recipe.read_text(encoding='utf-8'))
                if not isinstance(payload, dict):
                    payload = {}
            except (OSError, ValueError):
                pass
        if is_v2:
            valid = payload.get('recipe_version') == 'V2' and payload.get('schema') == 'sidewall1_new_2'
            verified = valid and payload.get('verification_passed') is True
            status.setText('Created (V2)' if valid else 'Not created (V2)')
            height = payload.get('one_rev_height', '—') if valid else '—'
            text = 'PASS (saved recipe)' if verified else ('Existing recipe; verification not recorded' if valid else 'Not run')
            self._v2_summary.setText(f'V2 verification: {text} | Revolution height: {height} px')
            diagnostics = recipe.parent / '_v2_diagnostics'
            self._set_v2_diagnostics(str(diagnostics) if diagnostics.is_dir() else '')
            status.setStyleSheet('color:#26733a;font:700 8.5pt Segoe UI;' if valid else 'color:#7b7085;font:600 8.5pt Segoe UI;')
        else:
            status.setText('Created' if recipe.is_file() else 'Not created')
            status.setStyleSheet('color:#26733a;font:700 8.5pt Segoe UI;' if recipe.is_file() else 'color:#7b7085;font:600 8.5pt Segoe UI;')
            if restore_inset:
                settings = self.setting_widgets['sidewall1']
                try:
                    settings['left_edge_inset_px'].setValue(max(0, int(payload.get('left_edge_inset_px', 0))))
                except (ValueError, TypeError):
                    settings['left_edge_inset_px'].setValue(0)

    def _set_v2_diagnostics(self, path: str):
        self._v2_diagnostics_path = Path(path) if path else None
        self._v2_diagnostics_button.setEnabled(bool(self._v2_diagnostics_path and self._v2_diagnostics_path.is_dir()))

    def _open_v2_diagnostics(self):
        path = self._v2_diagnostics_path
        if not path or not path.is_dir():
            QMessageBox.information(self, 'V2 Diagnostics', 'No V2 diagnostics folder is available yet.')
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            QMessageBox.warning(self, 'V2 Diagnostics', f'Unable to open folder:\n{path}')

    def _browse(self, role: str, key: str, folder_mode: bool):
        current = self.edits[role][key].text().strip()
        if folder_mode:
            value = QFileDialog.getExistingDirectory(self, 'Select folder', current)
        else:
            if key == 'recipe' and role == 'sidewall1' and self._selected_version() == 'V2':
                directory = QFileDialog.getExistingDirectory(self, 'Select V2 recipe output folder', str(Path(current).parent))
                value = str(Path(directory) / self._default_paths(role)[2].name) if directory else ''
            elif key == 'recipe':
                value, _ = QFileDialog.getSaveFileName(self, 'Recipe JSON output', current, 'JSON (*.json)')
            else:
                value, _ = QFileDialog.getOpenFileName(self, 'Select R template', current, 'Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)')
        if value:
            self.edits[role][key].setText(value)
            if role == 'sidewall1' and key == 'recipe':
                self._refresh_sidewall1_status(Path(value))

    def refresh_context(self):
        if self._busy:
            return
        assets = self.template_assets_provider() if self.template_assets_provider else {}
        for role in self.ROLE_LABELS:
            raw, template, recipe = self._default_paths(role)
            role_asset = assets.get(role, {}) if isinstance(assets, dict) else {}
            provided = role_asset.get('template_path') or role_asset.get('r_template_path')
            self.edits[role]['raw'].setText(str(raw))
            self.edits[role]['template'].setText(str(provided or template))
            self.edits[role]['recipe'].setText(str(recipe))
            if role == 'sidewall1':
                self._refresh_sidewall1_status(recipe, restore_inset=True)
                continue
            if recipe.is_file():
                try:
                    payload = json.loads(recipe.read_text(encoding='utf-8'))
                    if role == 'sidewall2':
                        self.setting_widgets[role]['left_edge_outset_px'].setValue(
                            max(0, int(payload.get('left_edge_outset_px', 500)))
                        )
                        self.setting_widgets[role]['right_edge_inset_px'].setValue(
                            max(0, int(payload.get('right_edge_inset_px', 500)))
                        )
                    else:
                        self.setting_widgets[role]['left_edge_inset_px'].setValue(
                            max(0, int(payload.get('left_edge_inset_px', 0)))
                        )
                except Exception:
                    if role == 'sidewall2':
                        self.setting_widgets[role]['left_edge_outset_px'].setValue(500)
                        self.setting_widgets[role]['right_edge_inset_px'].setValue(500)
                    else:
                        self.setting_widgets[role]['left_edge_inset_px'].setValue(0)
                self.status[role].setText('Created')
                self.status[role].setStyleSheet('color:#26733a;font:700 8.5pt Segoe UI;border:none;')
            else:
                if role == 'sidewall2':
                    self.setting_widgets[role]['left_edge_outset_px'].setValue(500)
                    self.setting_widgets[role]['right_edge_inset_px'].setValue(500)
                else:
                    self.setting_widgets[role]['left_edge_inset_px'].setValue(0)
                self.status[role].setText('Not created')

    def _set_busy(self, busy: bool):
        self._busy = busy
        for button in self.buttons.values():
            button.setEnabled(not busy)
        self.recipe_version_selector.setEnabled(not busy)
        self._next_btn.setEnabled(not busy)
        for button in self._browse_buttons:
            button.setEnabled(not busy)
        for fields in self.edits.values():
            for edit in fields.values():
                edit.setEnabled(not busy)
        for role, settings in self.setting_widgets.items():
            for key, widget in settings.items():
                disabled_in_v2 = role == 'sidewall1' and key == 'left_edge_inset_px' and self._selected_version() == 'V2'
                widget.setEnabled(not busy and not disabled_in_v2)

    def _create(self, role: str):
        if self._busy:
            return
        if not all(self.edits[role][key].text().strip() for key in ('raw', 'template', 'recipe')):
            QMessageBox.warning(self, 'R Recipe Creation', 'Select the raw folder, R template and recipe output first.')
            return
        raw = Path(self.edits[role]['raw'].text().strip())
        template = Path(self.edits[role]['template'].text().strip())
        recipe = Path(self.edits[role]['recipe'].text().strip())
        if not raw.is_dir():
            QMessageBox.warning(self, 'R Recipe Creation', f'Invalid raw folder:\n{raw}')
            return
        if not template.is_file():
            QMessageBox.warning(self, 'R Recipe Creation', f'Invalid R template:\n{template}')
            return
        self._set_busy(True)
        self.status[role].setText('Creating...')
        self.status[role].setStyleSheet('color:#7b7085;font:600 8.5pt Segoe UI;')
        selected_version = self.recipe_version_selector.currentData() if role == 'sidewall1' and self.recipe_version_selector else 'V1'
        self.log.appendPlainText(f'Creating {self.ROLE_LABELS[role]} fast R recipe {selected_version}...')
        settings = self.setting_widgets[role]
        worker_kwargs = {
            'sku': self._sku(),
            'role': role,
            'raw_folder': raw,
            'template_path': template,
            'output_dir': recipe.parent,
            'patch_height': int(settings['patch_height'].value()),
            'patch_width': int(settings['patch_width'].value()),
            'match_threshold': float(settings['match_threshold'].value()),
        }
        if role == 'sidewall2':
            worker_kwargs.update({
                'left_edge_outset_px': int(
                    settings['left_edge_outset_px'].value()
                ),
                'right_edge_inset_px': int(
                    settings['right_edge_inset_px'].value()
                ),
            })
        else:
            worker_kwargs['left_edge_inset_px'] = int(
                settings['left_edge_inset_px'].value()
            )

        if role == 'sidewall1' and selected_version == 'V2':
            worker_kwargs.pop('role', None)
            worker_kwargs.pop('left_edge_inset_px', None)
            worker_kwargs.update({
                'fast_score_threshold': float(settings['fast_score_threshold'].value()),
                'max_golden_candidates': int(settings['max_golden_candidates'].value()),
            })
            self._v2_summary.setText('V2 verification: running | Revolution height: —')
            self._set_v2_diagnostics('')
            self.log.appendPlainText(f"V2 settings: {worker_kwargs['patch_height']} x {worker_kwargs['patch_width']} px | bootstrap={worker_kwargs['match_threshold']:.2f} | fast={worker_kwargs['fast_score_threshold']:.2f} | candidates={worker_kwargs['max_golden_candidates']}")
            self.worker = FastRecipeV2Worker(**worker_kwargs)
            self.worker.diagnosticsReady.connect(self._set_v2_diagnostics)
        else:
            self.worker = FastRecipeWorker(**worker_kwargs)
        self.worker.progress.connect(self.log.appendPlainText)
        self.worker.succeeded.connect(lambda result, r=role: self._done(r, result))
        self.worker.failed.connect(lambda error, r=role: self._failed(r, error))
        self.worker.start()

    def _done(self, role: str, result: dict):
        self._set_busy(False)
        self.status[role].setText('Created')
        self.status[role].setStyleSheet('color:#26733a;font:700 8.5pt Segoe UI;border:none;')
        self.edits[role]['recipe'].setText(str(result.get('recipe_path', '')))
        if role == 'sidewall1' and result.get('recipe_version') == 'V2':
            anchor = result.get('r_anchor') or {}
            height = anchor.get('one_rev_height', '—')
            report = result.get('verification_report') or {}
            cases = report.get('cases', [])
            passed = sum(bool(c.get('ok')) for c in cases)
            self.status[role].setText('Created (V2)')
            self._v2_summary.setText(f'V2 verification: PASS ({passed}/{len(cases)}) | Revolution height: {height} px')
            self._set_v2_diagnostics(result.get('diagnostics_folder', ''))
            self.log.appendPlainText(f"Created: {result.get('recipe_path')} | V2 verification PASS ({passed}/{len(cases)}) | R1={anchor.get('R1_top_y')} | R2={anchor.get('R2_top_y')} | revolution={height} px")
            self.recipeSaved.emit(role, result)
            QMessageBox.information(self, 'R Recipe Creation', f"Sidewall 1 V2 recipe verified successfully.\nRevolution height: {height} px\n\n{result.get('recipe_path')}")
            return
        if role == 'sidewall2':
            edge_summary = (
                f"left outset={result.get('left_edge_outset_px', 0)} px | "
                f"right inset={result.get('right_edge_inset_px', 0)} px"
            )
        else:
            edge_summary = (
                f"left inset={result.get('left_edge_inset_px', 0)} px"
            )

        self.log.appendPlainText(
            f"Created: {result.get('recipe_path')} | "
            f"version={result.get('recipe_version', 'V1')} | "
            f"detector={result.get('detector_variant', result.get('recipe_engine', '-'))} | "
            f"verify score={result.get('verify_score', 0):.4f} | "
            f"production fast bands={result.get('runtime_fast_band_count', 0)} | "
            f"{edge_summary}"
        )
        self.recipeSaved.emit(role, result)
        QMessageBox.information(self, 'R Recipe Creation', f"{self.ROLE_LABELS[role]} recipe created successfully.\n\n{result.get('recipe_path')}")

    def _failed(self, role: str, error: str):
        self._set_busy(False)
        self.status[role].setText('Failed')
        if role == 'sidewall1' and self._selected_version() == 'V2':
            self._v2_summary.setText('V2 verification: FAILED / not accepted | Revolution height: —')
        self.status[role].setStyleSheet('color:#b43b2f;font:700 8.5pt Segoe UI;border:none;')
        self.log.appendPlainText(error)
        QMessageBox.critical(self, 'R Recipe Creation Error', error)