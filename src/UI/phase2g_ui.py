
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QFormLayout,
)

from src.UI.responsive_ui import scroll_container


def fit_dialog(dialog, width, height):

    screen = dialog.screen() or QApplication.primaryScreen()
    available = screen.availableGeometry()

    dialog.setMinimumSize(
        min(300, max(1, available.width() - 40)),
        min(220, max(1, available.height() - 80))
    )

    dialog.resize(
        min(width, max(1, available.width() - 40)),
        min(height, max(1, available.height() - 80))
    )


def dialog_layout(dialog):

    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)

    content = QWidget()
    layout = QVBoxLayout(content)

    scroll = scroll_container(
        content,
        "ApolloFormDialogScroll"
    )

    outer.addWidget(scroll, 1)

    return layout


def configure_form(form):

    form.setRowWrapPolicy(
        QFormLayout.WrapLongRows
    )

    form.setFieldGrowthPolicy(
        QFormLayout.AllNonFixedFieldsGrow
    )
