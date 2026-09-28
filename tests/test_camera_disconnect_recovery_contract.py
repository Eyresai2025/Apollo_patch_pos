from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.COMMON.camera_failure_recovery import (
    LIVE_CAMERA_ALARM_CODE,
    LIVE_CAMERA_ALARM_SEVERITY,
    LIVE_CAMERA_ALARM_SOURCE,
    LIVE_CAMERA_ARRAY_COMPONENT,
    build_live_camera_failure_alarm,
    build_live_camera_recovery_targets,
    camera_alarm_component,
    format_live_camera_failure,
    normalize_camera_side,
)


ROOT = Path(__file__).resolve().parents[1]
MAIN_CAM = ROOT / "src" / "Main_cam.py"
ALARM_SERVICE = ROOT / "src" / "COMMON" / "alarm_service.py"


class CameraDisconnectRecoveryContractTests(unittest.TestCase):
    def test_01_alarm_contract_is_critical(self):
        self.assertEqual(LIVE_CAMERA_ALARM_CODE, "CAM-LIVE-001")
        self.assertEqual(LIVE_CAMERA_ALARM_SEVERITY, "CRITICAL")
        self.assertEqual(LIVE_CAMERA_ALARM_SOURCE, "LIVE_CAMERA")

    def test_02_side_alias_normalisation(self):
        self.assertEqual(normalize_camera_side("Side Wall 1"), "sidewall1")
        self.assertEqual(normalize_camera_side("inner"), "innerwall")
        self.assertEqual(normalize_camera_side("camera_array"), "array")

    def test_03_role_component_contains_physical_serial(self):
        self.assertEqual(
            camera_alarm_component("sidewall1", "254901432"),
            "CAMERA:SIDEWALL1:254901432",
        )

    def test_04_array_component_is_stable(self):
        self.assertEqual(camera_alarm_component("array", ""), LIVE_CAMERA_ARRAY_COMPONENT)

    def test_05_failure_payload_identifies_role_serial_cycle_and_sku(self):
        payload = build_live_camera_failure_alarm(
            side_name="sidewall2",
            serial="254901431",
            reason="buffer timeout",
            stage="camera_capture",
            cycle_id="Cycle_7",
            tyre_id="TYRE",
            sku_name="SKU_005",
            barcode="BC-001",
        )
        self.assertEqual(payload["component"], "CAMERA:SIDEWALL2:254901431")
        self.assertEqual(payload["cycle_id"], "Cycle_7")
        self.assertEqual(payload["sku_name"], "SKU_005")
        self.assertEqual(payload["zone"], "sidewall2")
        self.assertEqual(payload["context"]["barcode"], "BC-001")

    def test_06_failure_payload_is_fail_safe_for_incomplete_capture(self):
        payload = build_live_camera_failure_alarm(
            side_name="tread",
            serial="254901430",
            reason="disconnect",
            stage="camera_capture",
        )
        self.assertFalse(payload["context"]["ai_allowed_for_incomplete_capture"])
        self.assertIn("HOLD", payload["context"]["fail_safe_policy"])
        self.assertIn("Do not reuse the partial tyre result", payload["recommended_action"])

    def test_07_array_failure_payload_is_all_zones(self):
        payload = build_live_camera_failure_alarm(
            side_name="array",
            reason="not all streams ready",
            stage="live_start",
        )
        self.assertEqual(payload["zone"], "All Zones")
        self.assertEqual(payload["component"], LIVE_CAMERA_ARRAY_COMPONENT)

    def test_08_recovery_targets_include_array_and_each_role(self):
        targets = build_live_camera_recovery_targets({
            "sidewall1": "254901432",
            "sidewall2": "254901431",
            "innerwall": "254901428",
            "tread": "254901430",
            "bead": "254901428",
        })
        components = {item["component"] for item in targets}
        self.assertIn(LIVE_CAMERA_ARRAY_COMPONENT, components)
        self.assertIn("CAMERA:INNERWALL:254901428", components)
        self.assertIn("CAMERA:BEAD:254901428", components)
        self.assertEqual(len(components), 6)

    def test_09_shared_camera_roles_remain_distinct_alarm_identities(self):
        targets = build_live_camera_recovery_targets({
            "innerwall": "254901428",
            "bead": "254901428",
        })
        components = [item["component"] for item in targets]
        self.assertIn("CAMERA:INNERWALL:254901428", components)
        self.assertIn("CAMERA:BEAD:254901428", components)

    def test_10_format_summary_contains_code_component_and_zone(self):
        payload = build_live_camera_failure_alarm(
            side_name="bead",
            serial="254901428",
            reason="transport error",
            stage="camera_capture",
        )
        text = format_live_camera_failure(payload)
        self.assertIn("CAM-LIVE-001", text)
        self.assertIn("CAMERA:BEAD:254901428", text)
        self.assertIn("zone=bead", text)

    def test_11_alarm_service_already_has_generic_raise_and_recover_api(self):
        text = ALARM_SERVICE.read_text(encoding="utf-8")
        self.assertIn("def raise_alarm(", text)
        self.assertIn("def recover_alarm(", text)
        self.assertIn("self.repository.open_or_update(payload)", text)
        self.assertIn("recover_by_fingerprint", text)

    def test_12_main_cam_blocks_false_stream_start(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        self.assertIn("streams_ok = self.multi_camera_manager.start_all_streams()", text)
        self.assertIn("if streams_ok is False:", text)
        self.assertIn("Live start is blocked until every required camera is ready", text)

    def test_13_main_cam_raises_startup_camera_array_alarm(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        self.assertIn('side_name="array"', text)
        self.assertIn('stage="LIVE_START"', text)
        self.assertIn("Camera Live startup failed", text)

    def test_14_main_cam_recovers_prior_alarms_only_after_clean_start(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        start_pos = text.index("streams_ok = self.multi_camera_manager.start_all_streams()")
        recover_pos = text.index("self._recover_live_camera_alarms_after_clean_start()", start_pos)
        false_check_pos = text.index("if streams_ok is False:", start_pos)
        self.assertLess(false_check_pos, recover_pos)

    def test_15_missing_capture_sides_are_queued_for_role_specific_alarms(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        self.assertIn("pending_camera_alarm_sides = list(missing_capture_sides)", text)
        self.assertIn("pending_camera_alarm_reason = capture_failure_message", text)
        self.assertIn("AI inspection skipped", text)

    def test_16_capture_or_rearm_exception_gets_generic_array_alarm(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        self.assertIn('camera_failure_stage in {"CAMERA_CAPTURE", "CAMERA_REARM_BOUNDARY"}', text)
        self.assertIn('pending_camera_alarm_sides = ["array"]', text)

    def test_17_alarm_persistence_happens_after_production_gate_release(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        final_start = text.index("# PostgreSQL/outbox work is released only after local saving")
        end_prod = text.index("end_production()", final_start)
        alarm_loop = text.index("for failed_side in pending_camera_alarm_sides", end_prod)
        self.assertLess(end_prod, alarm_loop)

    def test_18_ap024_does_not_change_inspection_final_label(self):
        text = MAIN_CAM.read_text(encoding="utf-8")
        # AP-024 must be alarm/recovery only. The existing result is still read,
        # not overwritten by the camera failure code.
        self.assertIn('final_label = result.get("final_label", "Unknown")', text)
        self.assertNotIn('result["final_label"] = "CAMERA_ERROR"', text)


if __name__ == "__main__":
    unittest.main()
