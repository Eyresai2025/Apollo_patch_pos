
"""Laser layout test without starting PLC, laser or capture processes."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtWidgets import QApplication, QWidget, QBoxLayout
from PyQt5.QtGui import QImage
from src.UI.responsive_ui import scroll_container
from src.Pages.laser_capture_tab import LaserCaptureTab


class MockLaserManager:
    def __init__(self):
        self.connected_lasers = {}


class MockProfileStore:
    def list_laser_skus(self):
        return ["TEST_SKU"]


def load_device_class():
    """Load the real device UI with hardware dependencies stubbed."""

    path = ROOT / "src/Pages/device_laser_tab.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))

    blocked = {
        "src.device.sku_device_profile_store",
        "src.device.teledyne_laser_manager",
        "src.workers.laser_live_profile_worker",
    }

    tree.body = [
        node for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module in blocked
        )
    ]

    namespace = {
        "__name__": "laser_layout_test",
        "__file__": str(path),
        "SKUDeviceProfileStore": MockProfileStore,
        "TeledyneLaserManager": MockLaserManager,
        "LaserLiveProfileWorker": object,
    }

    exec(
        compile(tree, str(path), "exec"),
        namespace
    )

    return namespace["DeviceLaserTab"]


def settle(app):
    for _ in range(12):
        app.processEvents()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    host = QWidget()
    host.resize(500, 350)
    host.show()

    DeviceLaserTab = load_device_class()
    device = DeviceLaserTab(
        profile_store=MockProfileStore()
    )

    area = scroll_container(device, "TestLaserScroll")
    area.setParent(host)
    device.bind_responsive_viewport(area.viewport())

    capture = LaserCaptureTab(parent=host)

    capture_defaults = (
        capture.run_mode_combo.currentText(),
        capture.plc_db_spin.value(),
        capture.plc_byte_spin.value(),
        capture.plc_bit_spin.value(),
        capture.ply_format_combo.currentText(),
    )

    sizes = [
        (620, 420),
        (900, 540),
        (1300, 800),
        (1650, 900),
    ]

    image = QImage(800, 300, QImage.Format_RGB32)
    image.fill(0xff8060a0)

    for width, height in sizes:
        capture.hide()
        area.resize(width, height)
        area.show()
        settle(app)

        viewport_width = area.viewport().width()

        expected = (
            QBoxLayout.TopToBottom
            if viewport_width < 850
            else QBoxLayout.LeftToRight
        )

        assert device._responsive_body.direction() == expected

        device._on_preview_frame(
            image,
            {
                "decision": "TEST",
                "valid_points_percent": 100
            }
        )

        settle(app)

        pixmap = device.preview_label.pixmap()
        rect = device.preview_label.contentsRect()

        assert pixmap is not None and not pixmap.isNull()
        assert pixmap.width() <= rect.width()
        assert pixmap.height() <= rect.height()

        assert device.live_worker is None

        print(f"PASS Device Laser {width}x{height}")

        area.hide()
        capture.resize(width, height)
        capture.show()
        settle(app)

        available = capture._responsive_scroll.viewport().width()

        columns = (
            3 if available >= 1250 else
            2 if available >= 850 else 1
        )

        grid = capture._responsive_config_grid

        for index, widget in enumerate(
            capture._responsive_config_cards
        ):
            row, col, _, _ = grid.getItemPosition(
                grid.indexOf(widget)
            )
            assert (row, col) == divmod(index, columns)

        assert capture.laser_table.columnCount() == 15
        assert capture.process is None

        assert capture_defaults == (
            capture.run_mode_combo.currentText(),
            capture.plc_db_spin.value(),
            capture.plc_byte_spin.value(),
            capture.plc_bit_spin.value(),
            capture.ply_format_combo.currentText(),
        ), "Resizing changed capture settings"

        print(
            f"PASS Capture Laser {width}x{height} "
            f"({columns} columns)"
        )

    print("PASS capture defaults preserved")
    print("All Phase 2A Laser layout checks completed.")

    host.close()


if __name__ == "__main__":
    main()
