
"""Axis Status responsive layout test without PLC or database access."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtWidgets import QApplication, QWidget


class MockAxisStatusService:

    refresh_ms = 10000

    def __init__(self, *args, **kwargs):
        pass

    def get_axis_status(self):
        return {
            "plc_active_recipe_number": 12,
            "active_sku": "APOLLO_TEST_SKU",
            "recipe_version": 3,
            "plc_written": True,
            "plc_verified": True,
            "recipe_status": "ACTIVE",
            "overall_ok": True,
            "sku_message": "Synthetic layout test",
            "targets": [
                {
                    "group": "camera",
                    "axis_name": "Sidewall 1",
                    "position": "Inspection",
                    "live_db74": 100.0,
                    "running_db75": 100.0,
                    "postgres_target": 100.0,
                    "enabled": True,
                    "homed": True,
                    "fault": False,
                    "status": "OK",
                }
            ]
        }


def load_axis_page():

    path = ROOT / "src/Pages/axis_status_page.py"

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    tree.body = [
        node for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module
            == "src.COMMON.axis_status_service"
        )
    ]

    namespace = {
        "__name__": "axis_layout_test",
        "__file__": str(path),
        "AxisStatusService": MockAxisStatusService,
    }

    exec(
        compile(tree, str(path), "exec"),
        namespace
    )

    return namespace["AxisStatusPage"]


def settle(app):

    for _ in range(15):
        app.processEvents()


def main():

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    host = QWidget()
    host.resize(500, 350)
    host.show()

    AxisStatusPage = load_axis_page()

    page = AxisStatusPage(
        media_path="media",
        parent=host
    )

    page.show()

    sizes = [
        (480, 360),
        (620, 420),
        (900, 540),
        (1300, 800),
        (1650, 900),
    ]

    for width, height in sizes:

        page.resize(width, height)
        settle(app)

        assert page.width() == width
        assert page.height() == height

        viewport_width = (
            page._axis_scroll.viewport().width()
        )

        expected = (
            4 if viewport_width >= 1350 else
            2 if viewport_width >= 600 else 1
        )

        grid = page._axis_info_grid

        for index, widget in enumerate(
            page._axis_info_widgets
        ):
            row, col, _, _ = grid.getItemPosition(
                grid.indexOf(widget)
            )

            assert (row, col) == divmod(
                index, expected
            ), "Incorrect information layout"

        assert page.table.columnCount() == 10
        assert page.table.rowCount() >= 37

        assert page.table.item(0, 3).text() == "100.000"
        assert page.table.item(0, 4).text() == "100.000"
        assert page.table.item(0, 5).text() == "100.000"

        assert page.table.item(0, 9).text() == "OK"

        header = page.table.horizontalHeader()

        for col in range(10):
            assert (
                page.table.columnWidth(col)
                >= header.sectionSizeHint(col)
            ), f"Column {col} heading clipped"

        total_width = sum(
            page.table.columnWidth(col)
            for col in range(10)
        )

        if total_width > page.table.viewport().width():
            assert (
                page.table.horizontalScrollBar().maximum() > 0
            ), "Missing horizontal scrollbar"

        assert page.table.item(0, 1).toolTip() == "Sidewall 1"

        print(
            f"PASS Axis Status {width}x{height} "
            f"({expected} information columns)"
        )

    assert page.refresh_timer.isActive()

    page.hide()
    settle(app)

    assert not page.refresh_timer.isActive()

    print("PASS: Live values preserved")
    print("PASS: Auto refresh lifecycle")
    print("All Phase 2C Axis layout checks completed.")

    host.close()


if __name__ == "__main__":
    main()
