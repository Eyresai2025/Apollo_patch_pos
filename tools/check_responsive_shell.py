"""Test Phase 1 GUI layout without importing GUI.py or starting hardware/DB workers.

Uses the actual shell/header/sidebar methods extracted from GUI.py with inert callbacks.
Individual production page internals are deliberately not instantiated by this test.
"""
import ast
import os
import sys
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMenu, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget)
from src.UI.responsive_ui import (ActivePageStack, ElidedFooterLabel, ResponsiveHeader,
    scroll_container, scrollable_page_stack)

# Read source only. Importing the full GUI can initialize production services.
source = ast.parse((ROOT / 'GUI.py').read_text(encoding='utf-8-sig'))
main_class = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'MainWindow')
methods = {node.name: node for node in main_class.body if isinstance(node, ast.FunctionDef)}
perm_names = sorted({n.attr for name in ('setup_sidebar', 'setup_header_bar') for n in ast.walk(methods[name]) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'Permission'})
Permission = Enum('Permission', {name:name for name in perm_names})
RESOURCE_MEDIA_PATH = MEDIA_PATH = str(ROOT / 'media')

class Shell(QMainWindow):
    def __init__(self, parent):
        super().__init__(parent, Qt.Widget)
        self.ui_scale = 1.0
        self.session = SimpleNamespace(user=SimpleNamespace(full_name='Operator Example', username='operator', role=SimpleNamespace(value='admin')))
        self.plc_gui_command_service = SimpleNamespace(pulse_auto_start=self.noop, pulse_all_servo_reset=self.noop)
        self.setup_ui()
        self.footer = ElidedFooterLabel('Copyright © Eyres.AI Solutions Pvt Ltd | All Rights Reserved | www.eyresaisolutions.com | Version: v1.0')
        self.statusBar().addPermanentWidget(self.footer, 0)

    def s(self, value):
        return max(1, int(value * self.ui_scale))

    def noop(self, *_):
        pass

    def _has_permission(self, permission):
        return permission not in self.denied

    denied = set()

    def _guarded_slot(self, permission, callback, action):
        return self.noop

    def setup_main_content(self, layout):
        self.content_stack = ActivePageStack()
        self.small = QWidget()
        l = QVBoxLayout(self.small); l.addWidget(QLabel('Compact mock page'))
        self.large = QWidget(); self.large.setMinimumSize(1600, 1050)
        self.content_stack.addWidget(self.small)
        self.content_stack.addWidget(self.large)
        self.content_scroll = scrollable_page_stack(self.content_stack)
        layout.addWidget(self.content_scroll, 4)

# Bind exact latest GUI methods, without executing any module initialization.
for name in ('setup_ui', 'setup_sidebar', 'setup_header_bar', '_set_active_sidebar_button'):
    namespace = dict(globals())
    exec(compile(ast.Module(body=[methods[name]], type_ignores=[]), 'GUI.py', 'exec'), namespace)
    setattr(Shell, name, namespace[name])

# Only stub the navigation and action handlers; no PLC commands are run.
for name in ('open_test_popup','capture_image','open_device_page','open_capture_settings_page','open_axis_status_page','run_new_sku','open_recipe_management_page','open_repeatability_page','open_action_code_plan','open_dashboard','open_inspection_history_page','open_barcode_recall_page','open_annotation_tool','open_inference_page','open_user_management_page','open_alarm_center','handle_back_to_dashboard','request_stop_continuous_inspection','open_help_doc','logout_user','stop_server'):
    setattr(Shell, name, Shell.noop)


def settle(app, shell):
    for _ in range(5):
        app.processEvents()
        shell.centralWidget().layout().activate()
        app.processEvents()


def check_header(shell):
    header = shell.responsive_header
    visible = [header.flow.itemAt(i).widget() for i in range(header.flow.count()) if not header.flow.itemAt(i).isEmpty()]
    assert visible, 'Header is empty'
    for i, widget in enumerate(visible):
        r = widget.geometry()
        assert r.width() > 0 and r.height() > 0, widget.objectName()
        assert header.rect().contains(r), ('Header clipping', getattr(widget, 'text', lambda: '')(), r, header.rect())
        assert all(not r.intersects(other.geometry()) for other in visible[:i]), 'Overlapping header controls'


def run():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    host = QWidget(); host.resize(500, 350); host.show()
    shell = Shell(host); shell.show()
    # Use an embedded window so Windows does not clamp the simulated 2K/4K size.
    sizes = [(1280,720,100),(1366,768,100),(1366,768,125),(1366,768,150),
             (1920,1080,100),(1920,1080,150),(2560,1440,125),(3840,2160,200)]
    for width,height,scale in sizes:
        w,h = int(width*100/scale),int(height*100/scale)-65
        shell.resize(w,h)
        shell.date_label.setText('30/11/2026'); shell.time_label.setText('12:59 PM')
        shell.live_system_status_label.setText('System: INSPECTION RUNNING')
        shell.mode_indicator_label.setText('Mode: AUTO')
        shell.back_btn.show()
        settle(app, shell)
        assert (shell.width(),shell.height()) == (w,h), ('Shell minimum too large',shell.size(),w,h)
        check_header(shell)
        nav = shell.sidebar_scroll
        last = list(shell.sidebar_buttons.values())[-1]
        nav.ensureWidgetVisible(last, 0, 0); settle(app, shell)
        pos = last.mapTo(nav.viewport(), last.rect().center())
        assert nav.viewport().rect().contains(pos), 'Last navigation item inaccessible'
        assert all(b.width() >= b.minimumSizeHint().width() for b in shell.sidebar_buttons.values()), 'Navigation text clipped'
        nav.verticalScrollBar().setValue(0)
        shell.content_stack.setCurrentWidget(shell.large); settle(app, shell)
        assert shell.content_stack.currentWidget() is shell.large
        if shell.content_scroll.viewport().width()<1600:
            assert shell.content_scroll.horizontalScrollBar().maximum()>0, 'Missing horizontal fallback'
        if shell.content_scroll.viewport().height()<1050:
            assert shell.content_scroll.verticalScrollBar().maximum()>0, 'Missing vertical fallback'
        shell.content_stack.setCurrentWidget(shell.small); settle(app, shell)
        assert shell.content_stack.currentWidget() is shell.small
        assert shell.content_scroll.horizontalScrollBar().maximum()==0, 'Inactive large page still forces width'
        assert shell.content_scroll.verticalScrollBar().maximum()==0, 'Inactive large page still forces height'
        assert shell.footer.toolTip().startswith('Copyright'), 'Full footer text lost'
        print(f'PASS shell {w}x{h} logical px (target {width}x{height}, {scale}% simulation)')
    shell.close()
    # Verify permission-gated controls are not reintroduced by layout wrapping.
    Shell.denied = {Permission.PLC_AUTO_START, Permission.PLC_SERVO_RESET, Permission.ALARM_VIEW, Permission.INSPECTION_RUN, Permission.USER_MANAGE}
    limited = Shell(host); limited.resize(900, 600); limited.show(); settle(app, limited)
    for control in (limited.alarm_indicator_btn, limited.stop_inspection_btn, limited.auto_start_btn, limited.servo_reset_btn):
        assert control.isHidden(), 'Permission-gated control became visible'
    check_header(limited)
    print('PASS permission visibility with responsive header')
    limited.close(); host.close()
    print('Phase 1 shell checks complete. Actual page tabs, Windows DPI, and production hardware need separate testing.')

if __name__ == '__main__':
    run()
