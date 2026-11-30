"""Shared PyQt5 layout primitives. No hardware, database or worker dependencies."""
from PyQt5.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer
from PyQt5.QtGui import QFontMetrics
from PyQt5.QtWidgets import (
    QFrame, QLabel, QLayout, QScrollArea, QSizePolicy, QStackedWidget,
)


class FlowLayout(QLayout):
    """Wrap controls at their natural sizes; hidden permission-gated items stay hidden."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items = []
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)
        self.invalidate()

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self.invalidate()
            return item
        return None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, max(1, width), 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def _active(self):
        return [item for item in self._items if not item.isEmpty()]

    def minimumSize(self):
        size = QSize(0, 0)
        for item in self._active():
            size = size.expandedTo(item.minimumSize()).expandedTo(item.sizeHint())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def sizeHint(self):
        items = self._active()
        m = self.contentsMargins()
        w = sum(item.sizeHint().width() for item in items)
        w += max(0, len(items)-1) * max(0, self.spacing())
        return QSize(w+m.left()+m.right(), self.minimumSize().height())

    def _arrange(self, rect, apply):
        m = self.contentsMargins()
        left = rect.x() + m.left()
        right = max(left + 1, rect.x() + rect.width() - m.right())
        y = rect.y() + m.top()
        gap = max(0, self.spacing())
        rows = []
        row = []
        used = 0
        for item in self._active():
            size = item.sizeHint().expandedTo(item.minimumSize())
            size = size.boundedTo(item.maximumSize())
            width = max(1, size.width())
            height = max(1, size.height())
            extra = width + (gap if row else 0)
            if row and used + extra > right - left:
                rows.append(row)
                row, used = [], 0
                extra = width
            row.append((item, width, height))
            used += extra
        if row:
            rows.append(row)
        for row in rows:
            line_height = max(entry[2] for entry in row)
            x = left
            for item, width, height in row:
                if apply:
                    item.setGeometry(QRect(QPoint(x, y+(line_height-height)//2), QSize(width,height)))
                x += width + gap
            y += line_height + gap
        if rows:
            y -= gap
        return max(0, y-rect.y()+m.bottom())


class ResponsiveHeader(QFrame):
    """Expose the wrapping layout's height to the parent vertical layout."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self.flow = FlowLayout(self, spacing)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def heightForWidth(self, width):
        return self.flow.heightForWidth(width)

    def sizeHint(self):
        size = super().sizeHint()
        return QSize(size.width(), self.heightForWidth(max(self.width(), 1)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_height()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.LayoutRequest and hasattr(self, 'flow'):
            self._sync_height()
        return result

    def _sync_height(self):
        height = self.heightForWidth(self.width())
        if self.isVisible() and self.minimumHeight() != height:
            self.setMinimumHeight(height)
            self.updateGeometry()


class ActivePageStack(QStackedWidget):
    """Keep actual page identities; only the active page defines scrollable bounds."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout().setSizeConstraint(QLayout.SetNoConstraint)
        self._pending = False
        self._watched_page = None
        self.currentChanged.connect(self._active_changed)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _active_minimum(self):
        page = self.currentWidget()
        if page is None:
            return QSize(0, 0)
        hint = page.minimumSizeHint().expandedTo(QSize(0, 0))
        policy = page.sizePolicy()
        # Ignore nonbinding hints, but preserve explicitly set minimum dimensions.
        width = 0 if policy.horizontalPolicy() == QSizePolicy.Ignored else hint.width()
        height = 0 if policy.verticalPolicy() == QSizePolicy.Ignored else hint.height()
        return QSize(width, height).expandedTo(page.minimumSize())

    def minimumSizeHint(self):
        return self._active_minimum()

    def sizeHint(self):
        page = self.currentWidget()
        if page is None:
            return QSize(0, 0)
        return page.sizeHint().expandedTo(self._active_minimum())

    def _active_changed(self, _index):
        if self._watched_page is not None:
            try:
                self._watched_page.removeEventFilter(self)
            except RuntimeError:
                pass
        self._watched_page = self.currentWidget()
        if self._watched_page is not None:
            self._watched_page.installEventFilter(self)
        self.refresh_bounds()
        self._schedule_refresh()

    def refresh_bounds(self):
        size = self._active_minimum()
        if self.minimumSize() != size:
            self.setMinimumSize(size)
        self.updateGeometry()

    def _schedule_refresh(self):
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self._refresh_pending)

    def _refresh_pending(self):
        self._pending = False
        size = self._active_minimum()
        if self.minimumSize() != size:
            self.refresh_bounds()

    def eventFilter(self, watched, event):
        if watched is self._watched_page and event.type() in (QEvent.LayoutRequest, QEvent.Show, QEvent.FontChange, QEvent.StyleChange):
            self._schedule_refresh()
        return super().eventFilter(watched, event)

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.LayoutRequest and hasattr(self, '_pending'):
            self._schedule_refresh()
        return result


def scroll_container(widget, name):
    """Allow overflow without imposing the content's minimum on the main window."""
    area = QScrollArea()
    area.setObjectName(name)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    area.setMinimumSize(0, 0)
    area.setWidget(widget)
    return area


def scrollable_page_stack(stack):
    area = scroll_container(stack, 'ApolloPageScroll')
    area.setStyleSheet('QScrollArea#ApolloPageScroll { background: #F3F5F9; border: none; }')

    def reset_scroll(_index):
        area.horizontalScrollBar().setValue(0)
        area.verticalScrollBar().setValue(0)

    stack.currentChanged.connect(reset_scroll)
    return area


class ElidedFooterLabel(QLabel):
    """Keep full copyright text available without forcing a wide status bar."""

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self._full_text = str(text)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.setMaximumWidth(480)
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._refresh_text()

    def sizeHint(self):
        return QSize(min(420, QFontMetrics(self.font()).horizontalAdvance(self._full_text) + 24), super().sizeHint().height())

    def minimumSizeHint(self):
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_text()

    def _refresh_text(self):
        text = QFontMetrics(self.font()).elidedText(self._full_text, Qt.ElideRight, max(0, self.contentsRect().width()-24))
        if super().text() != text:
            super().setText(text)
