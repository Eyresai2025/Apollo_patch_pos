from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.COMMON.camera_role_mapping import (
    get_authoritative_camera_role_mapping,
    validate_camera_profile_role_mapping,
    validate_connected_camera_serials,
)
from src.device.sku_profile_runtime import load_sku_camera_profile


EXPECTED = {
    "sidewall1": "254901432",
    "sidewall2": "254901431",
    "tread": "254901430",
    "innerwall": "254901428",
    "bead": "254901428",
}


def profile_cameras(mapping=None):
    mapping = dict(EXPECTED if mapping is None else mapping)
    return {
        "sidewall1": {"serial": mapping["sidewall1"], "exposure_time": 100.0},
        "sidewall2": {"serial": mapping["sidewall2"], "exposure_time": 101.0},
        "tread": {"serial": mapping["tread"], "exposure_time": 102.0},
        "inner": {"serial": mapping["innerwall"], "exposure_time": 103.0},
        "bead": {"serial": mapping["bead"], "exposure_time": 104.0},
    }


class CameraAssignmentSafetyTests(unittest.TestCase):
    def test_matching_profile_is_valid(self):
        result = validate_camera_profile_role_mapping(profile_cameras(), EXPECTED)
        self.assertTrue(result["valid"], result["errors"])

    def test_sidewall_swap_is_blocked(self):
        swapped = dict(EXPECTED)
        swapped["sidewall1"], swapped["sidewall2"] = swapped["sidewall2"], swapped["sidewall1"]
        result = validate_camera_profile_role_mapping(profile_cameras(swapped), EXPECTED)
        self.assertFalse(result["valid"])
        self.assertTrue(any("sidewall1 serial mismatch" in e for e in result["errors"]))

    def test_tread_wrong_serial_is_blocked(self):
        bad = dict(EXPECTED)
        bad["tread"] = "999999999"
        result = validate_camera_profile_role_mapping(profile_cameras(bad), EXPECTED)
        self.assertFalse(result["valid"])

    def test_missing_required_role_is_blocked(self):
        cameras = profile_cameras()
        cameras.pop("tread")
        result = validate_camera_profile_role_mapping(cameras, EXPECTED)
        self.assertFalse(result["valid"])
        self.assertTrue(any("missing required role tread" in e for e in result["errors"]))

    def test_inner_alias_is_accepted(self):
        result = validate_camera_profile_role_mapping(profile_cameras(), EXPECTED)
        self.assertTrue(result["valid"])
        self.assertEqual(result["profile_mapping"]["innerwall"], "254901428")

    def test_connected_expected_four_physical_cameras_is_valid(self):
        connected = {"254901432", "254901431", "254901430", "254901428"}
        result = validate_connected_camera_serials(EXPECTED, connected)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["missing_serials"], [])

    def test_missing_physical_camera_is_blocked(self):
        connected = {"254901432", "254901431", "254901428"}
        result = validate_connected_camera_serials(EXPECTED, connected)
        self.assertFalse(result["valid"])
        self.assertEqual(result["missing_serials"], ["254901430"])

    def test_extra_connected_device_is_warning_not_role_remap(self):
        connected = {"254901432", "254901431", "254901430", "254901428", "LASER001"}
        result = validate_connected_camera_serials(EXPECTED, connected)
        self.assertTrue(result["valid"])
        self.assertIn("LASER001", result["unexpected_serials"])

    def test_authoritative_mapping_reads_project_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            root.joinpath(".env").write_text(
                "CAM_SIDEWALL1_SERIAL=11\nCAM_SIDEWALL2_SERIAL=22\n"
                "CAM_TREAD_SERIAL=33\nCAM_INNERWALL_SERIAL=44\nCAM_BEAD_SERIAL=44\n"
                "CAM_SHARED_INNER_BEAD=True\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                mapping = get_authoritative_camera_role_mapping(root)
            self.assertEqual(mapping, {
                "sidewall1":"11", "sidewall2":"22", "tread":"33",
                "innerwall":"44", "bead":"44"
            })

    def test_runtime_loader_rejects_stale_profile_serial(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td) / "media"
            sku = "SKU_001"
            path = media / "Camera_Profiles" / sku / "camera_profile.json"
            path.parent.mkdir(parents=True)
            bad = dict(EXPECTED)
            bad["sidewall1"] = "000000001"
            path.write_text(json.dumps({
                "profile_type":"camera", "sku_name":sku, "cameras":profile_cameras(bad)
            }), encoding="utf-8")
            with mock.patch(
                "src.device.sku_profile_runtime.get_authoritative_camera_role_mapping",
                return_value=dict(EXPECTED),
            ), mock.patch(
                "src.device.sku_profile_runtime.camera_mapping_shared_inner_bead",
                return_value=True,
            ):
                with self.assertRaisesRegex(ValueError, "physical-role preflight failed"):
                    load_sku_camera_profile(str(media), sku)

    def test_runtime_loader_keeps_acquisition_settings_when_mapping_matches(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td) / "media"
            sku = "SKU_001"
            path = media / "Camera_Profiles" / sku / "camera_profile.json"
            path.parent.mkdir(parents=True)
            cameras = profile_cameras()
            path.write_text(json.dumps({
                "profile_type":"camera", "sku_name":sku, "cameras":cameras
            }), encoding="utf-8")
            with mock.patch(
                "src.device.sku_profile_runtime.get_authoritative_camera_role_mapping",
                return_value=dict(EXPECTED),
            ), mock.patch(
                "src.device.sku_profile_runtime.camera_mapping_shared_inner_bead",
                return_value=True,
            ):
                loaded = load_sku_camera_profile(str(media), sku)
            self.assertEqual(loaded["cameras"]["sidewall1"]["exposure_time"], 100.0)
            self.assertEqual(loaded["cameras"]["bead"]["exposure_time"], 104.0)

    def test_arena_manager_contains_blocking_presence_contract(self):
        source = Path("src/device/arena_camera_manager.py").read_text(encoding="utf-8")
        self.assertIn("validate_connected_camera_serials", source)
        self.assertIn("assert_expected_camera_presence", source)
        self.assertIn("[ARENA][BLOCK]", source)


if __name__ == "__main__":
    unittest.main()
