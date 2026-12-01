
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Match Apollo's startup import order.
import torch

from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtGui import QPixmap, QWheelEvent
from PyQt5.QtWidgets import QApplication, QWidget

from src.COMMON.security import Role
from src.Pages.inspection_history_page import InspectionHistoryPage
from src.Pages.barcode_recall_page import BarcodeRecallPage
from src.UI.phase2d_ui import summary_columns


class TestHistory(InspectionHistoryPage):
    def refresh_history(self, reset_page=False):
        # No production database query.
        pass


def make_session(role):
    return SimpleNamespace(
        user=SimpleNamespace(
            role=role,
            has_permission=lambda permission: False
        )
    )


def settle(app):
    for _ in range(15):
        app.processEvents()


def wheel(app, widget):
    widget.setFocus()

    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(widget.mapToGlobal(widget.rect().center())),
        QtCorePoint(),
        QtCorePoint(0, 120),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False
    )

    app.sendEvent(widget, event)


from PyQt5.QtCore import QPoint as QtCorePoint


def check_grid(page):
    width = page._phase2d_scroll.viewport().width()
    columns = summary_columns(width)

    grid = page._phase2d_summary_grid

    for index, card in enumerate(
        page._phase2d_summary_cards
    ):
        row, col, _, _ = grid.getItemPosition(
            grid.indexOf(card)
        )
        assert (row, col) == divmod(index, columns)

    return width


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    host = QWidget()
    host.show()

    history = TestHistory(
        session=make_session(Role.OPERATOR),
        service=object(),
        parent=host
    )

    recall = BarcodeRecallPage(
        media_root="media",
        session=make_session(Role.OPERATOR),
        service=object(),
        parent=host
    )

    image = QPixmap(800, 400)
    image.fill(Qt.darkGray)

    sizes = [
        (480, 360),
        (620, 420),
        (900, 540),
        (1300, 800),
        (1650, 900),
    ]

    for width, height in sizes:
        recall.hide()
        history.resize(width, height)
        history.show()
        settle(app)

        check_grid(history)

        assert history.tabs.count() == 4
        assert history.table.columnCount() == 10
        assert history.zone_table.columnCount() == 7

        assert not history.start_date.isEnabled()
        assert not history.end_date.isEnabled()
        assert history.recent_days == 7
        assert history.export_csv_btn.isHidden()

        history.tabs.setCurrentIndex(2)
        history.input_image_label.setPixmap(image)
        settle(app)

        pm = history.input_image_label.pixmap()

        assert pm is not None
        assert pm.width() <= history.input_image_label.width()
        assert pm.height() <= history.input_image_label.height()

        for index in range(history.tabs.count()):
            history.tabs.setCurrentIndex(index)
            settle(app)
            assert history.tabs.currentIndex() == index

        print(f"PASS Inspection History {width}x{height}")

        history.hide()
        recall.resize(width, height)
        recall.show()
        settle(app)

        available = check_grid(recall)

        expected = (
            Qt.Horizontal
            if available >= 1450
            else Qt.Vertical
        )

        assert recall._phase2d_splitter.orientation() == expected
        assert recall.tabs.count() == 6
        assert recall.cycle_table.columnCount() == 8
        assert recall.artifact_table.columnCount() == 5

        recall.tabs.setCurrentIndex(1)
        recall.input_image.set_full_pixmap(image)
        settle(app)

        pm = recall.input_image.pixmap()

        assert pm is not None
        assert pm.width() <= recall.input_image.width()
        assert pm.height() <= recall.input_image.height()

        for index in range(recall.tabs.count()):
            recall.tabs.setCurrentIndex(index)
            settle(app)
            assert recall.tabs.currentIndex() == index

        date_before = recall.start_date.date()
        wheel(app, recall.start_date)
        assert recall.start_date.date() == date_before

        print(f"PASS Data Recall {width}x{height}")

    maintenance = TestHistory(
        session=make_session(Role.MAINTENANCE),
        service=object(),
        parent=host
    )

    assert not maintenance.tabs.isTabEnabled(1)
    assert not maintenance.tabs.isTabEnabled(2)
    assert not maintenance.tabs.isTabEnabled(3)

    print("PASS Operator date restriction")
    print("PASS Maintenance tab restrictions")
    print("PASS Export visibility restriction")
    print("PASS Date field wheel protection")
    print("All Phase 2D layout checks completed.")

    host.close()


if __name__ == "__main__":
    main()
