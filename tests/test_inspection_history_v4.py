
from __future__ import annotations

import ast
import unittest
from pathlib import Path
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
LOGIN = ROOT / "src" / "Pages" / "login_window.py"
GUI = ROOT / "GUI.py"


class RBACUIHotfixTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.login_text = LOGIN.read_text(
            encoding="utf-8-sig"
        )

        cls.gui_text = GUI.read_text(
            encoding="utf-8-sig"
        )

        ast.parse(cls.login_text)
        cls.gui_tree = ast.parse(cls.gui_text)

        cls.main_window = next(
            node for node in cls.gui_tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MainWindow"
        )

    def get_method(self, name):
        return next(
            node for node in self.main_window.body
            if isinstance(node, ast.FunctionDef)
            and node.name == name
        )

    def execute_nodes(self, nodes, namespace):
        module = ast.Module(
            body=nodes,
            type_ignores=[],
        )

        ast.fix_missing_locations(module)

        exec(
            compile(module, str(GUI), "exec"),
            namespace,
        )

        return namespace

    def test_original_login_media_layout_is_preserved(self):
        self.assertIn("login_ai.gif", self.login_text)
        self.assertIn("showMaximized", self.login_text)

    def test_login_uses_rbac_service(self):
        self.assertIn(
            "self.service.authenticate",
            self.login_text,
        )

        self.assertIn(
            "must_change_password",
            self.login_text,
        )

    def test_public_signup_and_password_reset_are_blocked(self):
        self.assertIn(
            "self-sign-up is disabled",
            self.login_text,
        )

        self.assertIn(
            "Password resets are managed by an Administrator",
            self.login_text,
        )

    def test_qt_checked_argument_is_not_forwarded(self):
        sidebar = self.get_method("setup_sidebar")

        loop = next(
            node for node in ast.walk(sidebar)
            if isinstance(node, ast.For)
            and any(
                isinstance(child, ast.FunctionDef)
                and child.name == "invoke"
                for child in node.body
            )
        )

        invoke = next(
            node for node in loop.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "invoke"
        )

        connect = next(
            node for node in loop.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "connect"
            and ast.unparse(node.value.func.value)
            == "btn.clicked"
        )

        window = Mock()

        first_button = Mock()
        second_button = Mock()

        first_callback = Mock()
        second_callback = Mock()

        namespace = {
            "self": window,
            "btn": first_button,
            "slot": first_callback,
        }

        self.execute_nodes(
            [invoke, connect],
            namespace,
        )

        namespace.update({
            "btn": second_button,
            "slot": second_callback,
        })

        self.execute_nodes(
            [invoke, connect],
            namespace,
        )

        first_handler = (
            first_button.clicked.connect.call_args.args[0]
        )

        second_handler = (
            second_button.clicked.connect.call_args.args[0]
        )

        # Simulate Qt clicked(bool).
        first_handler(False)

        first_callback.assert_called_once_with()
        second_callback.assert_not_called()

        window._set_active_sidebar_button.assert_called_with(
            first_button
        )

        second_handler(True)

        second_callback.assert_called_once_with()

        window._set_active_sidebar_button.assert_called_with(
            second_button
        )

        self.assertEqual(first_callback.call_count, 1)

    def test_permission_decorator_enforces_authorization(self):
        decorator = next(
            node for node in self.gui_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "permission_required"
        )

        namespace = self.execute_nodes(
            [decorator],
            {"Permission": str},
        )

        permission_required = namespace[
            "permission_required"
        ]

        calls = Mock()

        @permission_required("test.permission")
        def protected_action(window):
            calls()
            return "OPENED"

        window = Mock()

        window._require_permission.return_value = True

        self.assertEqual(
            protected_action(window, False),
            "OPENED",
        )

        calls.assert_called_once_with()

        calls.reset_mock()

        self.assertEqual(
            protected_action(window, True),
            "OPENED",
        )

        calls.assert_called_once_with()

        calls.reset_mock()

        window._require_permission.return_value = False

        self.assertIsNone(
            protected_action(window, True)
        )

        calls.assert_not_called()

        window._require_permission.assert_called_with(
            "test.permission",
            "protected_action",
        )

    def test_guarded_slot_blocks_unauthorized_callbacks(self):
        method = self.get_method("_guarded_slot")

        namespace = self.execute_nodes(
            [method],
            {"Permission": str},
        )

        guarded_slot = namespace["_guarded_slot"]

        window = Mock()
        callback = Mock()

        handler = guarded_slot(
            window,
            "plc.test",
            callback,
            "Test PLC Action",
        )

        window._require_permission.return_value = False

        handler(True)

        callback.assert_not_called()

        window._require_permission.return_value = True

        handler(False)

        callback.assert_called_once_with()

        window._require_permission.assert_called_with(
            "plc.test",
            "Test PLC Action",
        )


if __name__ == "__main__":
    unittest.main()
