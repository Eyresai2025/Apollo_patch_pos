
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget, QLabel, QVBoxLayout,
    QSizePolicy, QHeaderView,
    QAbstractItemView, QComboBox,
)

from src.UI.phase2a_ui import (
    bind_width,
    set_stacked,
    reflow_grid,
    ScopedWheelGuard,
    FitPixmapLabel,
)

from src.UI.responsive_ui import scroll_container


def field(title, widget):
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)

    label = QLabel(title)
    label.setWordWrap(True)

    layout.addWidget(label)
    layout.addWidget(widget)

    return box


def summary_columns(width):
    return (
        6 if width >= 1450 else
        3 if width >= 790 else
        2 if width >= 480 else 1
    )


def filter_columns(width):
    return (
        4 if width >= 1100 else
        3 if width >= 800 else
        2 if width >= 480 else 1
    )


def configure_combo(combo):
    combo.setMinimumContentsLength(10)
    combo.setSizeAdjustPolicy(
        QComboBox.AdjustToMinimumContentsLengthWithIcon
    )
    combo.currentTextChanged.connect(combo.setToolTip)


def configure_table(table, widths):
    header = table.horizontalHeader()

    header.setSectionResizeMode(QHeaderView.Interactive)
    header.setStretchLastSection(False)

    for column, width in enumerate(widths):
        table.setColumnWidth(
            column,
            max(width, header.sectionSizeHint(column) + 12)
        )

    table.setMinimumWidth(0)

    table.setSizePolicy(
        QSizePolicy.Ignored,
        QSizePolicy.Expanding
    )

    table.setHorizontalScrollMode(
        QAbstractItemView.ScrollPerPixel
    )

    table.setVerticalScrollMode(
        QAbstractItemView.ScrollPerPixel
    )


def configure_tabs(tabs):
    tabs.setUsesScrollButtons(True)
    tabs.setElideMode(Qt.ElideNone)

    tabs.setMinimumWidth(0)

    tabs.setSizePolicy(
        QSizePolicy.Ignored,
        QSizePolicy.Expanding
    )


def configure_summary_label(label):
    label.setWordWrap(True)
    label.setMinimumWidth(0)
