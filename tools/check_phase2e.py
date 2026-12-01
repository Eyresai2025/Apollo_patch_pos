
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Preserve Apollo's startup import order.
import torch

from PyQt5.QtCore import Qt, QPoint, QPointF
from PyQt5.QtGui import QPixmap, QWheelEvent
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QBoxLayout,
    QAbstractSpinBox,
)

from src.models.apollo_inference.inference_page import (
    InferencePage,
)
from src.Pages.annotation_tool import AnnotationTool


def settle(app):
    for _ in range(20):
        app.processEvents()


def check_grid(grid, widgets):

    for widget in widgets:

        index = grid.indexOf(widget)

        assert index >= 0, "Missing toolbar control"
        assert not widget.isHidden(), "Hidden toolbar control"

        if widget.width() > 0:
            assert (
                widget.width() >= widget.minimumWidth()
            ), "Control below minimum width"


def check_wheel(app, widget):

    if not isinstance(widget, QAbstractSpinBox):
        return

    original = widget.value()
    widget.setFocus()

    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(
            widget.mapToGlobal(
                widget.rect().center()
            )
        ),
        QPoint(),
        QPoint(0, 120),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False
    )

    app.sendEvent(widget, event)

    assert widget.value() == original, (
        "Mouse wheel changed configuration value"
    )


def main():

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    host = QWidget()
    host.show()

    with TemporaryDirectory() as media_root:

        inference = InferencePage(
            media_root=media_root,
            sku_provider=lambda: "TEST_SKU",
            parent=host
        )

        annotation = AnnotationTool(
            media_path=str(ROOT / "media")
        )

        annotation.setParent(host, Qt.Widget)

        # Use an in-memory synthetic image.
        # No source images or annotation files are modified.
        pixmap = QPixmap(1000, 600)
        pixmap.fill(Qt.gray)

        annotation.canvas.load_image(pixmap)

        annotation.canvas.shapes = [
            (
                "rect",
                [
                    QPoint(100, 100),
                    QPoint(350, 300)
                ],
                "test_defect"
            ),
            (
                "polygon",
                [
                    QPoint(400, 100),
                    QPoint(550, 150),
                    QPoint(500, 280)
                ],
                "test_polygon"
            ),
        ]

        expected_annotations = (
            annotation.canvas.get_annotations()
        )

        sizes = [
            (480, 360),
            (620, 420),
            (900, 540),
            (1300, 800),
            (1650, 900),
        ]

        for width, height in sizes:

            annotation.hide()

            inference.resize(width, height)
            inference.show()
            settle(app)

            assert inference.tabs.count() == 2

            for index in range(2):

                inference.tabs.setCurrentIndex(index)
                settle(app)

                workspace = inference.tabs.widget(index)

                available = workspace.viewport().width()

                expected_orientation = (
                    Qt.Horizontal
                    if available >= 1050
                    else Qt.Vertical
                )

                assert (
                    workspace._apollo_splitter.orientation()
                    == expected_orientation
                )

                check_grid(
                    workspace._apollo_first_grid,
                    workspace._apollo_first_widgets
                )

                check_grid(
                    workspace._apollo_second_grid,
                    workspace._apollo_second_widgets
                )

            inference.tabs.setCurrentIndex(0)
            settle(app)

            check_wheel(
                app,
                inference.inference_tool.conf_threshold_input
            )

            check_wheel(
                app,
                inference.inference_tool.zoom_input
            )

            assert inference._inference_worker is None

            print(
                f"PASS Inference {width}x{height}"
            )

            inference.hide()

            annotation.resize(width, height)
            annotation.show()
            settle(app)

            available = annotation.centralWidget().width()

            expected_direction = (
                QBoxLayout.TopToBottom
                if available < 720
                else QBoxLayout.LeftToRight
            )

            assert (
                annotation._phase2e_layout.direction()
                == expected_direction
            )

            assert (
                annotation.canvas.get_annotations()
                == expected_annotations
            ), "Resize changed annotation coordinates"

            assert (
                annotation.canvas.original_pixmap.width()
                == 1000
            )

            assert (
                annotation.canvas.original_pixmap.height()
                == 600
            )

            print(
                f"PASS Annotation {width}x{height}"
            )

        print("PASS Annotation coordinates preserved")
        print("PASS Original image dimensions preserved")
        print("PASS No inference run started")
        print("All Phase 2E layout checks completed.")

        inference.hide()
        annotation.hide()

    host.close()


if __name__ == "__main__":
    main()
