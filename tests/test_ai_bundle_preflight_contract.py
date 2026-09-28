from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.COMMON.ai_bundle_preflight import (
    AIBundlePreflightError,
    assert_loaded_ai_bundle_ready,
    format_ai_bundle_preflight,
    validate_loaded_ai_bundle,
)


SIDES = ["sidewall1", "sidewall2", "innerwall", "tread", "bead"]


class _FakeScorer:
    device = "cuda"


class AIBundlePreflightContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _file(self, name: str, content: bytes = b"x") -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def _runtime(self, side: str):
        threshold = self._file(f"{side}/threshold.json", b'{"threshold": 1.2}')
        model = self._file(f"{side}/model.pth", b"model")
        template = self._file(f"{side}/template.png", b"template") if side.startswith("sidewall") else None
        recipe = self._file(f"{side}/recipe.json", b'{"ok": true}') if side.startswith("sidewall") else None
        calibration = self._file(f"{side}/calibration.json", b'{"offset_ratio": 0.1, "one_rev_target_px": 100}') if side in {"innerwall", "tread", "bead"} else None
        calibration_metadata = (
            {"offset_ratio": 0.1, "one_rev_target_px": 100}
            if calibration is not None else {}
        )
        artifacts = SimpleNamespace(
            threshold=1.2,
            threshold_path=threshold,
            model_path=model,
            template_path=template,
            r_recipe_path=recipe,
            calibration_path=calibration,
            calibration_metadata=calibration_metadata,
        )
        return SimpleNamespace(
            sku_name="SKU_001",
            side_name=side,
            scorer=_FakeScorer(),
            artifacts=artifacts,
            r_template=(np.ones((2, 2), dtype=np.uint8) if side.startswith("sidewall") else None),
            r_detection_method=("fast" if side.startswith("sidewall") else ""),
            fast_r_recipe=(object() if side.startswith("sidewall") else None),
            resize_width=4096,
            resize_height=23000,
            patch_width=224,
            patch_height=224,
            patch_stride_x=112,
            patch_stride_y=112,
            device_name="cuda",
        )

    def _bundle(self):
        return {
            "configured": True,
            "pipeline": "PATCHCORE_FIVE_SIDE",
            "sku_name": "SKU_001",
            "device": "cuda",
            "sides": list(SIDES),
            "side_runtimes": {side: self._runtime(side) for side in SIDES},
        }

    def test_valid_five_side_bundle_passes(self):
        report = validate_loaded_ai_bundle(self._bundle(), sku_name="SKU_001", sides=SIDES)
        self.assertTrue(report["valid"], report["errors"])

    def test_assert_returns_report_for_valid_bundle(self):
        report = assert_loaded_ai_bundle_ready(self._bundle(), sku_name="SKU_001", sides=SIDES)
        self.assertTrue(report["valid"])

    def test_missing_side_runtime_fails(self):
        bundle = self._bundle()
        del bundle["side_runtimes"]["bead"]
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("No loaded runtime for bead" in e for e in report["errors"]))

    def test_sku_mismatch_fails(self):
        report = validate_loaded_ai_bundle(self._bundle(), sku_name="SKU_999", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Loaded SKU mismatch" in e for e in report["errors"]))

    def test_missing_scorer_fails(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["tread"].scorer = None
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("scorer is not loaded" in e for e in report["errors"]))

    def test_negative_threshold_fails(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["bead"].artifacts.threshold = -0.1
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Threshold must be >= 0" in e for e in report["errors"]))

    def test_nonfinite_threshold_fails(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["bead"].artifacts.threshold = float("nan")
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Threshold is not a finite number" in e for e in report["errors"]))

    def test_zero_byte_model_fails(self):
        bundle = self._bundle()
        model = bundle["side_runtimes"]["innerwall"].artifacts.model_path
        model.write_bytes(b"")
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("PatchCore model is empty" in e for e in report["errors"]))

    def test_missing_threshold_file_fails(self):
        bundle = self._bundle()
        path = bundle["side_runtimes"]["tread"].artifacts.threshold_path
        path.unlink()
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("threshold JSON not found" in e for e in report["errors"]))

    def test_sidewall_requires_loaded_template(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["sidewall1"].r_template = None
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("R template was not loaded successfully" in e for e in report["errors"]))

    def test_fast_sidewall_requires_loaded_recipe(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["sidewall2"].fast_r_recipe = None
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("Fast R recipe was not loaded successfully" in e for e in report["errors"]))

    def test_offset_side_requires_calibration_file(self):
        bundle = self._bundle()
        path = bundle["side_runtimes"]["innerwall"].artifacts.calibration_path
        path.unlink()
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("offset calibration not found" in e for e in report["errors"]))

    def test_offset_ratio_must_be_finite(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["tread"].artifacts.calibration_metadata["offset_ratio"] = "bad"
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("offset_ratio must be finite" in e for e in report["errors"]))

    def test_one_revolution_pixels_must_be_positive(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["bead"].artifacts.calibration_metadata["one_rev_target_px"] = 0
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("must be > 0 for bead" in e for e in report["errors"]))

    def test_invalid_processing_geometry_fails(self):
        bundle = self._bundle()
        bundle["side_runtimes"]["sidewall1"].patch_width = 5000
        report = validate_loaded_ai_bundle(bundle, sku_name="SKU_001", sides=SIDES)
        self.assertFalse(report["valid"])
        self.assertTrue(any("patch_width exceeds prepared width" in e for e in report["errors"]))

    def test_assert_raises_on_invalid_bundle(self):
        bundle = self._bundle()
        bundle["configured"] = False
        with self.assertRaises(AIBundlePreflightError):
            assert_loaded_ai_bundle_ready(bundle, sku_name="SKU_001", sides=SIDES)

    def test_format_summary_reports_pass(self):
        report = validate_loaded_ai_bundle(self._bundle(), sku_name="SKU_001", sides=SIDES)
        text = format_ai_bundle_preflight(report)
        self.assertIn("status=PASS", text)
        self.assertIn("sku=SKU_001", text)

    def test_main_cam_preflight_is_before_camera_profile_and_stream_start(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        preload = source.index("self._preload_runtimes()")
        profile = source.index("load_sku_camera_profile(")
        stream = source.index("start_all_streams()")
        self.assertLess(preload, profile)
        self.assertLess(preload, stream)

    def test_main_cam_preflight_is_not_conditioned_on_auto_preload(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        self.assertIn("if not self._runtimes_preloaded:", source)
        self.assertNotIn("if self.auto_preload and not self._runtimes_preloaded:", source)

    def test_cycle_engine_attaches_mandatory_preflight_report(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "COMMON" / "cycle_engine.py").read_text(encoding="utf-8")
        self.assertIn('runtime_bundle["ai_bundle_preflight"] = assert_loaded_ai_bundle_ready(', source)

    def test_patchcore_runtime_rejects_empty_artifacts_and_negative_thresholds(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "models" / "patchcore_runtime.py").read_text(encoding="utf-8")
        self.assertIn("def _require_nonempty_file", source)
        self.assertIn("Threshold must be >= 0 for PatchCore anomaly distance", source)
        self.assertIn("one_rev_target_px/one_rev_tread_px must be > 0", source)

    def test_model_validation_service_is_not_repurposed_for_runtime_preflight(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "COMMON" / "model_validation_service.py").read_text(encoding="utf-8")
        self.assertIn("F-019 backend", source)
        self.assertNotIn("AI_BUNDLE_PREFLIGHT", source)


if __name__ == "__main__":
    unittest.main()
