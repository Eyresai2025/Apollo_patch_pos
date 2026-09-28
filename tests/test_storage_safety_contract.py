from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from src.COMMON import storage_safety


class TestStorageAdmission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "media"
        self.root.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def usage(free_gb: float, total_gb: float = 100.0):
        gb = 1024 ** 3
        free = int(free_gb * gb)
        total = int(total_gb * gb)
        return shutil._ntuple_diskusage(total, total - free, free)

    def test_01_admission_passes_when_space_and_write_are_safe(self):
        with mock.patch.object(storage_safety.shutil, "disk_usage", return_value=self.usage(50)), \
             mock.patch.object(storage_safety, "_probe_writable", return_value=(True, None)):
            result = storage_safety.check_storage_admission(self.root, min_free_gb=20)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "PASS")

    def test_02_admission_holds_below_threshold(self):
        with mock.patch.object(storage_safety.shutil, "disk_usage", return_value=self.usage(19.9)), \
             mock.patch.object(storage_safety, "_probe_writable", return_value=(True, None)):
            result = storage_safety.check_storage_admission(self.root, min_free_gb=20)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("below required", result["reason"])

    def test_03_exact_threshold_passes(self):
        with mock.patch.object(storage_safety.shutil, "disk_usage", return_value=self.usage(20)), \
             mock.patch.object(storage_safety, "_probe_writable", return_value=(True, None)):
            result = storage_safety.check_storage_admission(self.root, min_free_gb=20)
        self.assertTrue(result["ok"])

    def test_04_unwritable_media_holds_even_with_free_space(self):
        with mock.patch.object(storage_safety.shutil, "disk_usage", return_value=self.usage(80)), \
             mock.patch.object(storage_safety, "_probe_writable", return_value=(False, "permission denied")):
            result = storage_safety.check_storage_admission(self.root, min_free_gb=20)
        self.assertFalse(result["ok"])
        self.assertFalse(result["writable"])
        self.assertIn("not writable", result["reason"])

    def test_05_disk_usage_failure_is_hold(self):
        with mock.patch.object(storage_safety.shutil, "disk_usage", side_effect=OSError("disk missing")):
            result = storage_safety.check_storage_admission(self.root, min_free_gb=20)
        self.assertFalse(result["ok"])
        self.assertIn("Unable to read", result["reason"])

    def test_06_negative_threshold_fails_closed(self):
        result = storage_safety.check_storage_admission(self.root, min_free_gb=-1)
        self.assertFalse(result["ok"])
        self.assertIn("cannot be negative", result["reason"])

    def test_07_assert_raises_structured_error(self):
        with mock.patch.object(storage_safety, "check_storage_admission", return_value={"ok": False, "status": "HOLD", "reason": "low"}):
            with self.assertRaises(storage_safety.StorageAdmissionError) as ctx:
                storage_safety.assert_storage_admission_ready(self.root, min_free_gb=20)
        self.assertEqual(ctx.exception.report["reason"], "low")

    def test_08_format_contains_capacity_and_path(self):
        text = storage_safety.format_storage_admission({
            "ok": True, "status": "PASS", "free_gb": 42.5,
            "min_required_gb": 20, "path": "D:/Apollo_Runtime/media", "reason": "Storage admission PASS",
        })
        self.assertIn("42.5 GB", text)
        self.assertIn("20.0 GB", text)
        self.assertIn("Apollo_Runtime", text)

    def test_09_write_probe_cleans_temp_file(self):
        ok, error = storage_safety._probe_writable(self.root)
        self.assertTrue(ok, error)
        self.assertFalse(any(p.name.startswith(".apollo_storage_probe_") for p in self.root.iterdir()))


class TestRetentionSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runtime = Path(self.tmp.name) / "runtime"
        self.media = self.runtime / "media"
        self.media.mkdir(parents=True)
        self.today = date(2026, 9, 4)

    def tearDown(self):
        self.tmp.cleanup()

    def make_cycle(self, state="FINALIZED", date_folder="01-07-2026", active=False, valid_date=True):
        if not valid_date:
            date_folder = "BAD_DATE"
        rel = Path("SKU_005") / date_folder / "BAR123" / "Cycle_1"
        capture = self.media / "Capture_Input" / rel
        capture.mkdir(parents=True, exist_ok=True)
        journal = capture / "cycle_journal.json"
        journal.write_text(json.dumps({
            "state": state,
            "cycle_id": "Cycle_1",
            "sku_name": "SKU_005",
            "barcode": "BAR123",
        }), encoding="utf-8")
        (capture / "sidewall1.png").write_bytes(b"camera-data")
        output = self.media / "Output" / rel
        output.mkdir(parents=True, exist_ok=True)
        (output / "tire_summary.json").write_text('{"ok":true}', encoding="utf-8")
        if active:
            index = storage_safety.active_index_path(self.media)
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text(json.dumps({"journals": [{"journal_path": str(journal.resolve())}]}), encoding="utf-8")
        return rel, journal

    def test_10_old_finalized_cycle_is_candidate(self):
        rel, _ = self.make_cycle()
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(len(plan["candidates"]), 1)
        self.assertEqual(plan["candidates"][0]["relative_cycle"], rel.as_posix())

    def test_11_current_day_cycle_is_protected(self):
        self.make_cycle(date_folder="04-09-2026")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "current_or_future_date")

    def test_12_recent_cycle_is_protected(self):
        self.make_cycle(date_folder="20-08-2026")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "retention_age_not_reached")

    def test_13_non_finalized_cycle_is_protected(self):
        self.make_cycle(state="AI_STARTED")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "journal_not_finalized")

    def test_14_failed_cycle_is_protected(self):
        self.make_cycle(state="FAILED")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["state"], "FAILED")

    def test_15_interrupted_acknowledged_cycle_is_still_protected(self):
        self.make_cycle(state="INTERRUPTED_ACKNOWLEDGED")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])

    def test_16_active_index_entry_is_protected(self):
        self.make_cycle(active=True)
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "active_cycle")

    def test_17_corrupt_active_index_protects_everything(self):
        self.make_cycle()
        index = storage_safety.active_index_path(self.media)
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text("{bad json", encoding="utf-8")
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "active_index_unreadable")

    def test_18_invalid_date_folder_is_protected(self):
        self.make_cycle(valid_date=False)
        plan = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["protected"][0]["reason"], "invalid_date_folder")

    def test_19_retention_age_must_be_explicit_positive(self):
        with self.assertRaises(ValueError):
            storage_safety.build_retention_plan(self.media, older_than_days=0, today=self.today)

    def test_20_archive_copies_and_verifies_hashes(self):
        self.make_cycle()
        candidate = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)["candidates"][0]
        archive = Path(self.tmp.name) / "archive"
        result = storage_safety.archive_retention_candidate(candidate, archive_root=archive)
        self.assertTrue(result["verified"])
        self.assertTrue(Path(result["manifest_path"]).is_file())
        self.assertTrue((self.media / "Capture_Input" / Path(candidate["relative_cycle"])).exists())

    def test_21_source_delete_only_after_verified_archive(self):
        self.make_cycle()
        candidate = storage_safety.build_retention_plan(self.media, older_than_days=30, today=self.today)["candidates"][0]
        archive = Path(self.tmp.name) / "archive"
        result = storage_safety.archive_retention_candidate(
            candidate, archive_root=archive, delete_source_after_verify=True
        )
        self.assertTrue(result["verified"])
        self.assertGreaterEqual(len(result["deleted_sources"]), 2)
        self.assertFalse(Path(candidate["artifact_paths"]["Capture_Input"]).exists())

    def test_22_non_finalized_archive_is_rejected(self):
        with self.assertRaises(ValueError):
            storage_safety.archive_retention_candidate(
                {"state": "FAILED", "relative_cycle": "SKU/01-01-2020/BAR/Cycle_1"},
                archive_root=Path(self.tmp.name) / "archive",
            )

    def test_23_archive_requires_existing_artifacts(self):
        with self.assertRaises(FileNotFoundError):
            storage_safety.archive_retention_candidate(
                {"state": "FINALIZED", "relative_cycle": "SKU/01-01-2020/BAR/Cycle_1", "artifact_paths": {}},
                archive_root=Path(self.tmp.name) / "archive",
            )


class TestSourceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.main_cam = (root / "src" / "Main_cam.py").read_text(encoding="utf-8")
        cls.health = (root / "src" / "COMMON" / "component_health_service.py").read_text(encoding="utf-8")
        cls.helper = (root / "src" / "COMMON" / "storage_safety.py").read_text(encoding="utf-8")
        cls.tool = (root / "tools" / "storage_retention.py").read_text(encoding="utf-8")

    def test_24_live_start_storage_gate_precedes_ai_and_hardware(self):
        gate = self.main_cam.index('_require_storage_admission("LIVE_START")')
        ai = self.main_cam.index('if not self._runtimes_preloaded:')
        stream = self.main_cam.index('start_all_streams()')
        self.assertLess(gate, ai)
        self.assertLess(gate, stream)

    def test_25_pre_cycle_gate_precedes_barcode_and_cycle_reservation(self):
        gate = self.main_cam.index('_require_storage_admission("PRE_CYCLE")')
        barcode = self.main_cam.index('barcode_context = self._wait_for_barcode(previous_result)')
        self.assertLess(gate, barcode)
        self.assertIn('build_cycle_capture_dir(', self.main_cam)

    def test_26_component_health_reuses_storage_admission_contract(self):
        self.assertIn('from src.COMMON.storage_safety import check_storage_admission', self.health)
        self.assertIn('admission = check_storage_admission(', self.health)
        self.assertIn('"writable": admission.get("writable")', self.health)

    def test_27_no_new_storage_threshold_key_is_invented(self):
        self.assertIn('STORAGE_MIN_FREE_GB', self.helper)
        self.assertNotIn('STORAGE_WARN_FREE_GB', self.helper)
        self.assertNotIn('STORAGE_CRITICAL_FREE_GB', self.helper)

    def test_28_retention_tool_is_dry_run_by_default(self):
        self.assertIn('if not args.execute:', self.tool)
        self.assertIn('DRY RUN ONLY', self.tool)
        self.assertIn('delete_source_after_verify=args.delete_source', self.tool)


if __name__ == "__main__":
    unittest.main()
