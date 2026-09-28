from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.COMMON.camera_geometry_contract import (
    camera_geometry_capability,
    validate_camera_geometry_settings,
    validate_camera_profile_geometry,
)
from src.device.sku_profile_runtime import load_sku_camera_profile


CURRENT_MAPPING = {
    "sidewall1": "254901432",
    "sidewall2": "254901431",
    "tread": "254901430",
    "innerwall": "254901428",
    "bead": "254901428",
}


def role(serial: str, *, width=4096, camera_height=15000, final_height=75000,
         line_rate_enable=True, line_rate=8169.0, enabled=True):
    return {
        "serial": serial,
        "enabled": enabled,
        "width": width,
        "height": camera_height,
        "camera_height": camera_height,
        "final_height": final_height,
        "pixel_format": "Mono8",
        "acquisition_line_rate_enable": line_rate_enable,
        "acquisition_line_rate": line_rate,
    }


def valid_profile():
    return {
        "sidewall1": role(CURRENT_MAPPING["sidewall1"]),
        "sidewall2": role(CURRENT_MAPPING["sidewall2"]),
        "tread": role(CURRENT_MAPPING["tread"]),
        "inner": role(CURRENT_MAPPING["innerwall"]),
        "bead": role(CURRENT_MAPPING["bead"], final_height=60000),
    }


class CameraGeometryContractTests(unittest.TestCase):
    def test_current_4k_profile_is_valid(self):
        result = validate_camera_profile_geometry(valid_profile())
        self.assertTrue(result["valid"], result["errors"])

    def test_capability_is_always_4k(self):
        cap = camera_geometry_capability("254901432")
        self.assertEqual(cap["family"], "4K")
        self.assertEqual(cap["max_width"], 4096)
        self.assertTrue(cap["supports_line_rate"])

    def test_4k_width_exactly_4096_is_valid(self):
        cfg = role("254901432", width=4096)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertTrue(result["valid"], result["errors"])

    def test_4k_width_above_4096_is_rejected(self):
        cfg = role("254901432", width=4097)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("max_width=4096", " ".join(result["errors"]))

    def test_zero_width_is_rejected(self):
        cfg = role("254901432", width=0)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("width must be > 0", " ".join(result["errors"]))

    def test_zero_camera_height_is_rejected(self):
        cfg = role("254901432", camera_height=0, final_height=75000)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("camera_height must be > 0", " ".join(result["errors"]))

    def test_enabled_4k_line_rate_requires_positive_value(self):
        cfg = role("254901432", line_rate_enable=True, line_rate=0.0)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("must be > 0", " ".join(result["errors"]))

    def test_conflicting_height_aliases_are_rejected(self):
        cfg = role("254901432")
        cfg["height"] = 14000
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("conflicting camera_height/height", " ".join(result["errors"]))

    def test_final_height_smaller_than_camera_height_is_rejected(self):
        cfg = role("254901432", camera_height=15000, final_height=10000)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertFalse(result["valid"])
        self.assertIn("cannot be smaller", " ".join(result["errors"]))

    def test_partial_final_stitch_chunk_is_allowed(self):
        cfg = role("254901432", camera_height=15000, final_height=46000)
        result = validate_camera_geometry_settings("sidewall1", cfg)
        self.assertTrue(result["valid"], result["errors"])

    def test_direct_full_frame_requires_equal_heights(self):
        cfg = role("254901428", camera_height=15000, final_height=60000)
        result = validate_camera_geometry_settings(
            "bead", cfg, direct_full_frame=True
        )
        self.assertFalse(result["valid"])
        self.assertIn("direct-full-frame", " ".join(result["errors"]))

    def test_runtime_loader_rejects_invalid_4k_geometry_before_profile_apply(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sku = "SKU_GEOM_BAD"
            profile_path = root / "Camera_Profiles" / sku / "camera_profile.json"
            profile_path.parent.mkdir(parents=True)
            cameras = valid_profile()
            cameras["sidewall1"]["width"] = 5000
            payload = {
                "schema_version": 2,
                "profile_type": "camera",
                "sku": sku,
                "sku_name": sku,
                "cameras": cameras,
            }
            profile_path.write_text(json.dumps(payload), encoding="utf-8")

            env = {
                "CAM_SIDEWALL1_SERIAL": CURRENT_MAPPING["sidewall1"],
                "CAM_SIDEWALL2_SERIAL": CURRENT_MAPPING["sidewall2"],
                "CAM_TREAD_SERIAL": CURRENT_MAPPING["tread"],
                "CAM_INNERWALL_SERIAL": CURRENT_MAPPING["innerwall"],
                "CAM_BEAD_SERIAL": CURRENT_MAPPING["bead"],
                "CAM_SHARED_INNER_BEAD": "True",
            }
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaisesRegex(ValueError, "geometry preflight failed"):
                    load_sku_camera_profile(str(root), sku)


class CameraGeometryIntegrationHookTests(unittest.TestCase):
    def test_save_and_live_paths_contain_ap021_geometry_guard(self):
        root = Path(__file__).resolve().parents[1]
        store = (root / "src/device/sku_device_profile_store.py").read_text(encoding="utf-8")
        hardware = (root / "src/camera/HARDWARE_TRIGGER.py").read_text(encoding="utf-8")
        runtime = (root / "src/device/sku_profile_runtime.py").read_text(encoding="utf-8")
        helper = (root / "src/COMMON/camera_geometry_contract.py").read_text(encoding="utf-8")
        self.assertIn("validate_camera_profile_geometry", store)
        self.assertIn("Camera profile geometry validation failed", store)
        self.assertIn("validate_camera_profile_geometry", hardware)
        self.assertIn("Camera profile geometry preflight failed", hardware)
        self.assertIn("validate_camera_profile_geometry", runtime)
        self.assertNotIn("CAM_NO_LINE_RATE_SERIALS", helper)
        self.assertNotIn("LEGACY_2K", helper)
        self.assertNotIn("2048", helper)


if __name__ == "__main__":
    unittest.main()
