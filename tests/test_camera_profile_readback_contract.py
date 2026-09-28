from __future__ import annotations

import unittest
from pathlib import Path

from src.COMMON.camera_profile_readback import (
    validate_camera_profile_readback,
    format_camera_profile_readback_summary,
)


ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "src" / "camera" / "HARDWARE_TRIGGER.py"


def _expected():
    return {
        "width": 4096,
        "height": 15000,
        "pixel_format": "Mono8",
        "acquisition_mode": "Continuous",
        "exposure_time": 75.0,
        "gain": 24.0,
        "acquisition_line_rate_enable": True,
        "acquisition_line_rate": 13117.0,
        "trigger_selector": "AcquisitionStart",
        "trigger_source": "Software",
        "trigger_activation": "RisingEdge",
        "trigger_mode": "On",
    }


class CameraProfileReadbackContractTests(unittest.TestCase):
    def test_exact_profile_readback_passes(self):
        exp = _expected()
        result = validate_camera_profile_readback(exp, dict(exp))
        self.assertTrue(result["valid"], result["errors"])

    def test_geometry_mismatch_fails(self):
        exp = _expected(); actual = dict(exp); actual["width"] = 2048
        result = validate_camera_profile_readback(exp, actual)
        self.assertFalse(result["valid"])
        self.assertTrue(any("width" in e for e in result["errors"]))

    def test_pixel_format_mismatch_fails(self):
        exp = _expected(); actual = dict(exp); actual["pixel_format"] = "Mono16"
        result = validate_camera_profile_readback(exp, actual)
        self.assertFalse(result["valid"])

    def test_exposure_small_rounding_is_tolerated(self):
        exp = _expected(); actual = dict(exp); actual["exposure_time"] = 75.5
        self.assertTrue(validate_camera_profile_readback(exp, actual)["valid"])

    def test_exposure_large_mismatch_fails(self):
        exp = _expected(); actual = dict(exp); actual["exposure_time"] = 90.0
        self.assertFalse(validate_camera_profile_readback(exp, actual)["valid"])

    def test_gain_rounding_is_tolerated(self):
        exp = _expected(); actual = dict(exp); actual["gain"] = 24.02
        self.assertTrue(validate_camera_profile_readback(exp, actual)["valid"])

    def test_line_rate_small_rounding_is_tolerated(self):
        exp = _expected(); actual = dict(exp); actual["acquisition_line_rate"] = 13120.0
        self.assertTrue(validate_camera_profile_readback(exp, actual)["valid"])

    def test_line_rate_enable_mismatch_fails_even_when_numeric_rate_not_required(self):
        exp = _expected(); exp["acquisition_line_rate_enable"] = False
        actual = dict(exp); actual["acquisition_line_rate_enable"] = True
        result = validate_camera_profile_readback(exp, actual, line_rate_required=False)
        self.assertFalse(result["valid"])

    def test_trigger_mismatch_fails(self):
        exp = _expected(); actual = dict(exp); actual["trigger_source"] = "Line0"
        result = validate_camera_profile_readback(exp, actual)
        self.assertFalse(result["valid"])
        self.assertTrue(any("trigger_source" in e for e in result["errors"]))

    def test_trigger_off_mode_can_skip_selector_source(self):
        exp = _expected(); exp["trigger_mode"] = "Off"
        actual = dict(exp)
        actual["trigger_selector"] = "Whatever"
        actual["trigger_source"] = "Line0"
        actual["trigger_activation"] = "FallingEdge"
        result = validate_camera_profile_readback(exp, actual, trigger_required=False)
        self.assertTrue(result["valid"], result["errors"])

    def test_summary_format_marks_pass_and_fail(self):
        exp = _expected()
        good = validate_camera_profile_readback(exp, dict(exp))
        self.assertIn("status=PASS", format_camera_profile_readback_summary(good))
        bad_actual = dict(exp); bad_actual["height"] = 1
        bad = validate_camera_profile_readback(exp, bad_actual)
        text = format_camera_profile_readback_summary(bad)
        self.assertIn("status=FAIL", text)
        self.assertIn("height", text)

    def test_live_runtime_contains_blocking_readback_and_persistence_contract(self):
        source = HW.read_text(encoding="utf-8")
        self.assertIn("def _validate_live_profile_readback", source)
        self.assertIn('self._validate_live_profile_readback("configure_for_live")', source)
        self.assertIn("shared_role_transition:", source)
        self.assertIn("_persist_profile_readback_summary(summary)", source)
        self.assertIn("camera_profile_readback.jsonl", source)
        self.assertIn("Camera profile readback validation failed", source)


if __name__ == "__main__":
    unittest.main()
