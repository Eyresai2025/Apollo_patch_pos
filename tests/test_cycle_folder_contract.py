from __future__ import annotations

import ast
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.COMMON.barcode_context import build_barcode_context, existing_barcode_cycles

ROOT = Path(__file__).resolve().parents[1]
CYCLE_SOURCE_PATH = ROOT / "src" / "COMMON" / "cycle_engine.py"
RECALL_SOURCE_PATH = ROOT / "src" / "COMMON" / "barcode_recall_service.py"
CYCLE_SOURCE = CYCLE_SOURCE_PATH.read_text(encoding="utf-8")
RECALL_SOURCE = RECALL_SOURCE_PATH.read_text(encoding="utf-8")


def _load_real_cycle_path_functions():
    """Load only the real folder-allocation functions from cycle_engine.py.

    This intentionally avoids importing cycle_engine itself because that module imports
    Torch/AI dependencies which are unrelated to the folder contract under test.
    The function bodies compiled here are the actual production source AST nodes.
    """

    wanted = {
        "_get_today_capture_root",
        "_cycle_numbers_from_root",
        "_next_cycle_number",
        "_ensure_barcode_identity",
        "build_cycle_capture_dir",
    }
    tree = ast.parse(CYCLE_SOURCE, filename=str(CYCLE_SOURCE_PATH))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    ]
    found = {node.name for node in selected}
    missing = wanted - found
    if missing:
        raise AssertionError(f"Missing cycle path function(s) in production source: {sorted(missing)}")

    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "os": os,
        "json": json,
        "threading": threading,
        "datetime": datetime,
        "List": List,
        "Optional": Optional,
        "build_barcode_context": build_barcode_context,
        "_CYCLE_DIRECTORY_LOCK": threading.Lock(),
    }
    exec(compile(module, str(CYCLE_SOURCE_PATH), "exec"), namespace)
    return namespace


PATHS = _load_real_cycle_path_functions()
build_cycle_capture_dir = PATHS["build_cycle_capture_dir"]
_next_cycle_number = PATHS["_next_cycle_number"]


class CycleFolderRuntimeContractTests(unittest.TestCase):
    SKU = "SKU_005"
    BARCODE = "BC/2026:0001"

    def _parts(self, root: Path, category: str, barcode: str, cycle: str) -> Path:
        date_value = datetime.now().strftime("%d-%m-%Y")
        folder = build_barcode_context(barcode).folder_name
        return root / category / self.SKU / date_value / folder / cycle

    def test_first_cycle_uses_date_barcode_and_cycle_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cycle_dir, cycle_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            expected = self._parts(root, "Capture_Input", self.BARCODE, "Cycle_1")
            self.assertEqual(cycle_id, "Cycle_1")
            self.assertEqual(Path(cycle_dir).resolve(), expected.resolve())
            self.assertTrue(expected.is_dir())

    def test_second_same_barcode_creates_cycle_2_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, first_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            marker_file = Path(first) / "sentinel.txt"
            marker_file.write_text("do-not-overwrite", encoding="utf-8")
            second, second_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            self.assertEqual(first_id, "Cycle_1")
            self.assertEqual(second_id, "Cycle_2")
            self.assertNotEqual(Path(first), Path(second))
            self.assertEqual(marker_file.read_text(encoding="utf-8"), "do-not-overwrite")

    def test_different_barcode_starts_its_own_cycle_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, first_id = build_cycle_capture_dir(str(root), self.SKU, "BC-001")
            _, second_id = build_cycle_capture_dir(str(root), self.SKU, "BC-002")
            self.assertEqual(first_id, "Cycle_1")
            self.assertEqual(second_id, "Cycle_1")

    def test_existing_output_cycle_reserves_same_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._parts(root, "Output", self.BARCODE, "Cycle_1").mkdir(parents=True)
            _, cycle_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            self.assertEqual(cycle_id, "Cycle_2")

    def test_existing_laser_cycle_reserves_same_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._parts(root, "Laser_Capture", self.BARCODE, "Cycle_3").mkdir(parents=True)
            _, cycle_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            self.assertEqual(cycle_id, "Cycle_4")

    def test_existing_timing_cycle_reserves_same_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._parts(root, "cycle_time_breakdown", self.BARCODE, "Cycle_7").mkdir(parents=True)
            _, cycle_id = build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            self.assertEqual(cycle_id, "Cycle_8")

    def test_next_cycle_scans_all_four_artifact_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category, number in {
                "Capture_Input": 2,
                "Output": 4,
                "Laser_Capture": 5,
                "cycle_time_breakdown": 9,
            }.items():
                self._parts(root, category, self.BARCODE, f"Cycle_{number}").mkdir(parents=True)
            date_value = datetime.now().strftime("%d-%m-%Y")
            self.assertEqual(
                _next_cycle_number(str(root), self.SKU, date_value, self.BARCODE),
                10,
            )

    def test_barcode_identity_marker_preserves_raw_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_cycle_capture_dir(str(root), self.SKU, self.BARCODE)
            date_value = datetime.now().strftime("%d-%m-%Y")
            context = build_barcode_context(self.BARCODE)
            marker = root / "Capture_Input" / self.SKU / date_value / context.folder_name / "barcode_identity.json"
            payload = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(payload["barcode"], context.raw)
            self.assertEqual(payload["barcode_folder"], context.folder_name)
            self.assertEqual(payload["sku_name"], self.SKU)
            self.assertEqual(payload["date"], date_value)

    def test_sanitized_folder_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_cycle_capture_dir(str(root), self.SKU, "A/B")
            with self.assertRaisesRegex(RuntimeError, "collision"):
                build_cycle_capture_dir(str(root), self.SKU, "A:B")

    def test_existing_cycle_api_reports_union_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category, numbers in {
                "Capture_Input": (1, 3),
                "Output": (2, 3),
                "Laser_Capture": (4,),
                "cycle_time_breakdown": (4, 5),
            }.items():
                for number in numbers:
                    self._parts(root, category, self.BARCODE, f"Cycle_{number}").mkdir(parents=True)
            date_value = datetime.now().strftime("%d-%m-%Y")
            self.assertEqual(
                existing_barcode_cycles(root, self.SKU, self.BARCODE, date_folder=date_value),
                [1, 2, 3, 4, 5],
            )


class CycleFolderStaticContractTests(unittest.TestCase):
    def test_production_allocator_uses_all_four_artifact_categories(self):
        section = CYCLE_SOURCE[
            CYCLE_SOURCE.index("def _next_cycle_number"):
            CYCLE_SOURCE.index("def _ensure_barcode_identity")
        ]
        for category in ("Capture_Input", "Output", "Laser_Capture", "cycle_time_breakdown"):
            with self.subTest(category=category):
                self.assertIn(f'"{category}"', section)

    def test_recall_uses_same_barcode_cycle_folder_for_all_artifact_roots(self):
        section = RECALL_SOURCE[
            RECALL_SOURCE.index("def _filesystem_cycles"):
            RECALL_SOURCE.index("def _normalize_database_row")
        ]
        for category in ("Capture_Input", "Output", "Laser_Capture", "cycle_time_breakdown"):
            with self.subTest(category=category):
                self.assertIn(f'"{category}"', section)
        self.assertIn("context.folder_name", section)
        self.assertIn("cycle_dir.name", section)

    def test_cycle_date_folder_format_is_dd_mm_yyyy(self):
        section = CYCLE_SOURCE[
            CYCLE_SOURCE.index("def build_cycle_capture_dir"):
            CYCLE_SOURCE.index("def _camera_serial_folder")
        ]
        self.assertIn('strftime("%d-%m-%Y")', section)


if __name__ == "__main__":
    unittest.main()
