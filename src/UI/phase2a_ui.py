
from PyQt5.QtCore import QObject, QEvent, QSize, Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QLabel, QSizePolicy, QBoxLayout
)


class FitPixmapLabel(QLabel):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source = QPixmap()
        self.setScaledContents(False)
        self.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Ignored
        )

    def sizeHint(self):
        return QSize(160, 200)

    def minimumSizeHint(self):
        return QSize(0, 0)

    def setPixmap(self, pixmap):
        self._source = QPixmap(pixmap)
        self._fit()

    def setText(self, text):
        self._source = QPixmap()
        super().setText(text)

    def clear(self):
        self._source = QPixmap()
        super().clear()

    def _fit(self):
        if self._source.isNull():
            return

        rect = self.contentsRect()
        w = max(1, rect.width() - 4)
        h = max(1, rect.height() - 4)

        super().setPixmap(
            self._source.scaled(
                w, h,
                Qt.KeepAspectRatio,
                Qt.FastTransformation
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class WidthWatcher(QObject):

    def __init__(self, widget, callback):
        super().__init__(widget)
        self.widget = widget
        self.callback = callback
        self.last_width = None

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)

        widget.installEventFilter(self)
        self.timer.start(0)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Resize, QEvent.Show):
            self.timer.start(0)
        return False

    def refresh(self):
        width = self.widget.width()
        if width > 0 and width != self.last_width:
            self.last_width = width
            self.callback(width)


def bind_width(widget, callback):
    watcher = WidthWatcher(widget, callback)
    if not hasattr(widget, "_width_watchers"):
        widget._width_watchers = []
    widget._width_watchers.append(watcher)


def set_stacked(layout, stacked):
    direction = (
        QBoxLayout.TopToBottom
        if stacked else QBoxLayout.LeftToRight
    )
    if layout.direction() != direction:
        layout.setDirection(direction)


def reflow_grid(layout, widgets, columns, equal_rows=False):
    columns = max(1, columns)

    if getattr(layout, "_responsive_columns", None) == columns:
        return

    for widget in widgets:
        layout.removeWidget(widget)

    for col in range(max(layout.columnCount(), columns)):
        layout.setColumnStretch(col, 0)

    for row in range(layout.rowCount()):
        layout.setRowStretch(row, 0)

    for index, widget in enumerate(widgets):
        row, col = divmod(index, columns)
        layout.addWidget(widget, row, col)

        if equal_rows:
            layout.setRowStretch(row, 1)

    for col in range(columns):
        layout.setColumnStretch(col, 1)

    layout._responsive_columns = columns
    layout.invalidate()


# Prevent accidental industrial configuration changes while scrolling.
from PyQt5.QtWidgets import QComboBox, QSpinBox, QDoubleSpinBox


class WheelSafeComboBox(QComboBox):

    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class WheelSafeSpinBox(QSpinBox):

    def wheelEvent(self, event):
        event.ignore()


class WheelSafeDoubleSpinBox(QDoubleSpinBox):

    def wheelEvent(self, event):
        event.ignore()



# ==========================================================
# Centralized configuration wheel protection
# ==========================================================

from PyQt5.QtCore import QObject, QEvent, QPointF
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QComboBox,
    QAbstractSpinBox,
    QAbstractSlider,
    QAbstractScrollArea,
    QScrollBar,
)


class ScopedWheelGuard(QObject):

    def __init__(self, root):
        super().__init__(root)

        self.root = root
        self._forwarding = False

        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):

        if self._forwarding:
            return False

        if event.type() != QEvent.Wheel:
            return False

        if not isinstance(watched, QWidget):
            return False

        control = None
        widget = watched
        inside_scope = False

        # Find a protected input belonging to this page.
        while widget is not None:

            if widget is self.root:
                inside_scope = True
                break

            if control is None:

                if isinstance(
                    widget, (QComboBox, QAbstractSpinBox)
                ):
                    control = widget

                elif (
                    isinstance(widget, QAbstractSlider)
                    and not isinstance(widget, QScrollBar)
                ):
                    control = widget

            widget = widget.parentWidget()

        if not inside_scope or control is None:
            return False

        # Allow normal scrolling inside an open dropdown.
        if isinstance(control, QComboBox):
            if control.view().isVisible():
                return False

        # Redirect the wheel event to a surrounding
        # scroll area instead of modifying the input.
        self._scroll_parent(control, event)

        event.accept()
        return True

    def _scroll_parent(self, control, event):

        pixel = event.pixelDelta()
        angle = event.angleDelta()

        delta = pixel if not pixel.isNull() else angle

        horizontal = abs(delta.x()) > abs(delta.y())
        amount = delta.x() if horizontal else delta.y()

        parent = control.parentWidget()

        while parent is not None:

            if isinstance(parent, QAbstractScrollArea):

                bar = (
                    parent.horizontalScrollBar()
                    if horizontal
                    else parent.verticalScrollBar()
                )

                can_scroll = (
                    amount < 0
                    and bar.value() < bar.maximum()
                ) or (
                    amount > 0
                    and bar.value() > bar.minimum()
                )

                if can_scroll:

                    viewport = parent.viewport()

                    forwarded = QWheelEvent(
                        QPointF(
                            viewport.mapFromGlobal(
                                event.globalPos()
                            )
                        ),
                        event.globalPosF(),
                        event.pixelDelta(),
                        event.angleDelta(),
                        event.buttons(),
                        event.modifiers(),
                        event.phase(),
                        event.inverted(),
                        event.source()
                    )

                    self._forwarding = True

                    try:
                        QApplication.sendEvent(
                            viewport, forwarded
                        )
                    finally:
                        self._forwarding = False

                    return

            parent = parent.parentWidget()
