from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.COMMON.cycle_journal import (
    STATE_AI_COMPLETED,
    STATE_AI_STARTED,
    STATE_CAPTURED,
    STATE_FINALIZED,
    STATE_IMAGES_SAVED,
    STATE_INTERRUPTED,
    STATE_INTERRUPTED_ACKNOWLEDGED,
    STATE_RESERVED,
    STATE_RESULT_DISPATCHED,
    STATE_TRIGGERED,
    acknowledge_interrupted_cycles,
    active_index_path,
    create_cycle_journal,
    discard_cycle_journal,
    discover_interrupted_cycles,
    format_interrupted_cycles,
    load_cycle_journal,
    mark_cycle_failed,
    mark_finalized_from_result,
    record_result_dispatch,
    update_cycle_journal,
)


class CycleJournalContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.media = self.root / "media"
        self.media.mkdir(parents=True, exist_ok=True)
        self.cycle_dir = (
            self.media
            / "Capture_Input"
            / "SKU_005"
            / "04-09-2026"
            / "BC001"
            / "Cycle_1"
        )
        self.cycle_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _create(self, cycle_dir=None, cycle_id="Cycle_1", barcode="BC001"):
        cycle_dir = Path(cycle_dir or self.cycle_dir)
        cycle_dir.mkdir(parents=True, exist_ok=True)
        return create_cycle_journal(
            media_root=str(self.media),
            cycle_capture_dir=str(cycle_dir),
            cycle_id=cycle_id,
            sku_name="SKU_005",
            tyre_name="SKU_005",
            barcode=barcode,
            barcode_folder=barcode,
            date_folder="04-09-2026",
            capture_count=1,
        )

    def _index_entries(self):
        path = active_index_path(self.media)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8")).get("journals", [])

    def test_01_create_reserved_journal(self):
        path = self._create()
        payload = load_cycle_journal(path)
        self.assertEqual(payload["state"], STATE_RESERVED)
        self.assertFalse(payload["terminal"])
        self.assertEqual(payload["cycle_id"], "Cycle_1")

    def test_02_create_registers_active_index(self):
        path = self._create()
        entries = self._index_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(Path(entries[0]["journal_path"]), Path(path))

    def test_03_atomic_write_leaves_no_temp_file(self):
        path = Path(self._create())
        self.assertFalse(list(path.parent.glob("cycle_journal.json.tmp-*")))

    def test_04_trigger_update_records_trigger(self):
        path = self._create()
        payload = update_cycle_journal(
            path,
            STATE_TRIGGERED,
            fields={"trigger_received": True, "trigger_source": "PLC"},
        )
        self.assertTrue(payload["trigger_received"])
        self.assertEqual(payload["state"], STATE_TRIGGERED)

    def test_05_capture_update_records_sides(self):
        path = self._create()
        payload = update_cycle_journal(
            path,
            STATE_CAPTURED,
            fields={"captured_sides": ["sidewall1", "bead"]},
        )
        self.assertEqual(payload["captured_sides"], ["sidewall1", "bead"])

    def test_06_image_save_update_records_paths(self):
        path = self._create()
        payload = update_cycle_journal(
            path,
            STATE_IMAGES_SAVED,
            fields={"images_saved": True, "image_map": {"bead": "x.png"}},
        )
        self.assertTrue(payload["images_saved"])
        self.assertEqual(payload["image_map"]["bead"], "x.png")

    def test_07_ai_stage_updates(self):
        path = self._create()
        update_cycle_journal(path, STATE_AI_STARTED, fields={"ai_started": True})
        payload = update_cycle_journal(
            path,
            STATE_AI_COMPLETED,
            fields={"ai_completed": True, "ai_final_label": "OK"},
        )
        self.assertTrue(payload["ai_started"])
        self.assertTrue(payload["ai_completed"])
        self.assertEqual(payload["ai_final_label"], "OK")

    def test_08_normal_result_dispatch_records_verified_plc_send(self):
        path = self._create()
        result = {"cycle_journal_path": path}
        payload = record_result_dispatch(
            result,
            {"final_result": "OK"},
            {"sent": True, "decision": "ACCEPT", "display": "ACCEPT Pulse Verified"},
            inspection_hold=False,
        )
        self.assertEqual(payload["state"], STATE_RESULT_DISPATCHED)
        self.assertTrue(payload["plc_result_sent"])
        self.assertFalse(payload["inspection_hold"])

    def test_09_hold_result_dispatch_records_no_normal_pulse(self):
        path = self._create()
        result = {"cycle_journal_path": path}
        payload = record_result_dispatch(
            result,
            {"final_result": "INSPECTION_ERROR", "inspection_state": "HOLD"},
            {"sent": False, "display": "HOLD - Not Sent"},
            inspection_hold=True,
        )
        self.assertTrue(payload["inspection_hold"])
        self.assertFalse(payload["plc_result_sent"])
        self.assertEqual(payload["inspection_state"], "HOLD")

    def test_10_finalization_is_terminal_and_unregisters(self):
        path = self._create()
        result = {"cycle_journal_path": path}
        payload = mark_finalized_from_result(
            result,
            db_status="SAVED",
            final_result="OK",
            plc_status={"sent": True},
        )
        self.assertEqual(payload["state"], STATE_FINALIZED)
        self.assertTrue(payload["db_finalized"])
        self.assertEqual(self._index_entries(), [])

    def test_11_handled_failure_is_terminal_and_unregisters(self):
        path = self._create()
        payload = mark_cycle_failed(path, "camera timeout", failure_stage="CAMERA_CAPTURE")
        self.assertEqual(payload["state"], "FAILED")
        self.assertEqual(payload["error"], "camera timeout")
        self.assertEqual(self._index_entries(), [])

    def test_12_no_trigger_discard_removes_file_and_index(self):
        path = self._create()
        discard_cycle_journal(path)
        self.assertFalse(Path(path).exists())
        self.assertEqual(self._index_entries(), [])

    def test_13_restart_marks_unfinished_cycle_interrupted(self):
        path = self._create()
        update_cycle_journal(path, STATE_IMAGES_SAVED, fields={"images_saved": True})
        records = discover_interrupted_cycles(str(self.media))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["state"], STATE_INTERRUPTED)
        self.assertEqual(records[0]["last_state_before_interruption"], STATE_IMAGES_SAVED)

    def test_14_interrupted_cycle_remains_active_until_acknowledged(self):
        path = self._create()
        discover_interrupted_cycles(str(self.media))
        self.assertEqual(len(self._index_entries()), 1)
        self.assertEqual(load_cycle_journal(path)["state"], STATE_INTERRUPTED)

    def test_15_acknowledgement_is_terminal_and_unregisters(self):
        self._create()
        records = discover_interrupted_cycles(str(self.media))
        count = acknowledge_interrupted_cycles(records, operator="operator1")
        self.assertEqual(count, 1)
        payload = load_cycle_journal(records[0]["journal_path"])
        self.assertEqual(payload["state"], STATE_INTERRUPTED_ACKNOWLEDGED)
        self.assertEqual(payload["recovery_acknowledged_by"], "operator1")
        self.assertEqual(self._index_entries(), [])

    def test_16_finalized_cycle_is_not_reported_on_restart(self):
        path = self._create()
        mark_finalized_from_result(
            {"cycle_journal_path": path},
            db_status="SAVED",
            final_result="OK",
            plc_status={"sent": True},
        )
        self.assertEqual(discover_interrupted_cycles(str(self.media)), [])

    def test_17_stale_index_entry_is_cleaned(self):
        path = self._create()
        Path(path).unlink()
        self.assertEqual(discover_interrupted_cycles(str(self.media)), [])
        self.assertEqual(self._index_entries(), [])

    def test_18_corrupt_active_journal_is_surfaced_not_deleted(self):
        path = Path(self._create())
        path.write_text("{not valid json", encoding="utf-8")
        records = discover_interrupted_cycles(str(self.media))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["state"], "CORRUPT_JOURNAL")
        self.assertTrue(path.exists())
        self.assertEqual(len(self._index_entries()), 1)

    def test_19_terminal_journal_cannot_regress(self):
        path = self._create()
        terminal = mark_cycle_failed(path, "failure", failure_stage="AI")
        after = update_cycle_journal(path, STATE_AI_STARTED, fields={"ai_started": True})
        self.assertEqual(terminal["state"], after["state"])
        self.assertEqual(after["state"], "FAILED")

    def test_20_history_preserves_stage_order(self):
        path = self._create()
        for state in (STATE_TRIGGERED, STATE_CAPTURED, STATE_IMAGES_SAVED, STATE_AI_STARTED, STATE_AI_COMPLETED):
            update_cycle_journal(path, state)
        states = [item["state"] for item in load_cycle_journal(path)["history"]]
        self.assertEqual(states[:6], [
            STATE_RESERVED,
            STATE_TRIGGERED,
            STATE_CAPTURED,
            STATE_IMAGES_SAVED,
            STATE_AI_STARTED,
            STATE_AI_COMPLETED,
        ])

    def test_21_multiple_active_cycles_are_all_discovered(self):
        self._create()
        second = self.cycle_dir.parent / "Cycle_2"
        self._create(second, cycle_id="Cycle_2", barcode="BC001")
        records = discover_interrupted_cycles(str(self.media))
        self.assertEqual({r["cycle_id"] for r in records}, {"Cycle_1", "Cycle_2"})

    def test_22_recovery_summary_contains_traceability_and_plc_state(self):
        path = self._create()
        update_cycle_journal(path, STATE_AI_COMPLETED, fields={"ai_completed": True})
        records = discover_interrupted_cycles(str(self.media))
        text = format_interrupted_cycles(records)
        self.assertIn("SKU_005", text)
        self.assertIn("BC001", text)
        self.assertIn("Cycle_1", text)
        self.assertIn("AI_COMPLETED", text)
        self.assertIn("PLC result sent: NO", text)

    def test_23_main_cam_contains_all_required_journal_boundaries(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        for marker in (
            "create_cycle_journal(",
            "STATE_TRIGGERED",
            "STATE_CAPTURED",
            "STATE_IMAGES_SAVED",
            "STATE_AI_STARTED",
            "STATE_AI_COMPLETED",
            'result["cycle_journal_path"]',
            "mark_cycle_failed(",
            "discard_cycle_journal(",
        ):
            self.assertIn(marker, source)

    def test_24_gui_records_dispatch_finalization_and_startup_recovery_without_auto_resume(self):
        source = (Path(__file__).resolve().parents[1] / "GUI.py").read_text(encoding="utf-8")
        self.assertIn("record_result_dispatch(", source)
        self.assertIn("mark_finalized_from_result(", source)
        self.assertIn("discover_interrupted_cycles(MEDIA_PATH)", source)
        self.assertIn("acknowledge_interrupted_cycles(", source)
        self.assertIn("Apollo will not automatically resume", (Path(__file__).resolve().parents[1] / "src" / "COMMON" / "cycle_journal.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
