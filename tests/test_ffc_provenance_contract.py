import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.COMMON.ffc_provenance import (
    FFC_ALGORITHM_ID,
    FFC_SOURCE_MODE,
    append_ffc_provenance_jsonl,
    build_ffc_provenance_record,
    canonical_ffc_config,
    fingerprint_ffc_config,
    fingerprint_ffc_gain_vector,
    validate_ffc_provenance_record,
)


ROOT = Path(__file__).resolve().parents[1]
HARDWARE_TRIGGER = ROOT / "src" / "camera" / "HARDWARE_TRIGGER.py"


class TestFFCProvenanceContract(unittest.TestCase):
    def _config(self):
        return {
            "enabled": True,
            "target_mode": "PERCENTILE_95",
            "gain_min": 1.0,
            "gain_max": 15.99,
            "row_block": 512,
        }

    def _record(self, **overrides):
        kwargs = {
            "sku": "SKU_005",
            "cycle_index": 3,
            "role": "sidewall1",
            "camera_serial": "254901432",
            "config": self._config(),
            "image_shape": (42000, 4096),
            "image_dtype": "uint16",
            "stats": {"enabled": True, "target": 1200.0},
            "gain_sha256": "a" * 64,
            "timestamp": "2026-08-25T15:00:00.000",
        }
        kwargs.update(overrides)
        return build_ffc_provenance_record(**kwargs)

    def test_01_canonical_config_contains_only_effective_fields(self):
        cfg = dict(self._config(), ignored="x")
        self.assertEqual(
            canonical_ffc_config(cfg),
            {
                "enabled": True,
                "target_mode": "PERCENTILE_95",
                "gain_min": 1.0,
                "gain_max": 15.99,
                "row_block": 512,
            },
        )

    def test_02_config_fingerprint_is_order_independent(self):
        a = self._config()
        b = dict(reversed(list(a.items())))
        self.assertEqual(fingerprint_ffc_config(a), fingerprint_ffc_config(b))

    def test_03_gain_fingerprint_is_deterministic(self):
        gains = np.array([1.0, 1.25, 2.0, 3.5], dtype=np.float32)
        self.assertEqual(
            fingerprint_ffc_gain_vector(gains),
            fingerprint_ffc_gain_vector(gains.copy()),
        )

    def test_04_gain_fingerprint_changes_when_gain_changes(self):
        a = np.array([1.0, 1.25, 2.0], dtype=np.float32)
        b = np.array([1.0, 1.25, 2.01], dtype=np.float32)
        self.assertNotEqual(
            fingerprint_ffc_gain_vector(a),
            fingerprint_ffc_gain_vector(b),
        )

    def test_05_enabled_record_has_runtime_dynamic_identity(self):
        record = self._record()
        self.assertEqual(record["algorithm_id"], FFC_ALGORITHM_ID)
        self.assertEqual(record["source_mode"], FFC_SOURCE_MODE)
        self.assertEqual(record["camera_serial"], "254901432")
        self.assertEqual(record["role"], "sidewall1")
        self.assertEqual(record["sku"], "SKU_005")
        self.assertEqual(len(record["gain_sha256"]), 64)
        self.assertEqual(len(record["config_sha256"]), 64)
        self.assertEqual(len(record["provenance_id"]), 64)
        self.assertIsNone(record["persistent_calibration_asset"])

    def test_06_provenance_id_excludes_wall_clock_timestamp(self):
        a = self._record(timestamp="2026-08-25T15:00:00.000")
        b = self._record(timestamp="2026-08-25T15:10:00.000")
        self.assertEqual(a["provenance_id"], b["provenance_id"])

    def test_07_disabled_ffc_record_does_not_require_gain_hash(self):
        cfg = self._config()
        cfg["enabled"] = False
        record = self._record(config=cfg, gain_sha256=None, stats={"enabled": False})
        self.assertIsNone(record["gain_sha256"])
        self.assertTrue(validate_ffc_provenance_record(record)["valid"])

    def test_08_validation_rejects_missing_camera_serial(self):
        record = self._record(camera_serial="")
        check = validate_ffc_provenance_record(record)
        self.assertFalse(check["valid"])
        self.assertTrue(any("camera_serial" in e for e in check["errors"]))

    def test_09_jsonl_append_creates_parseable_record(self):
        record = self._record()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "logs" / "ffc_provenance.jsonl"
            append_ffc_provenance_jsonl(path, record)
            saved = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["provenance_id"], record["provenance_id"])

    def test_10_jsonl_append_is_one_record_per_line(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ffc_provenance.jsonl"
            append_ffc_provenance_jsonl(path, self._record(cycle_index=1))
            append_ffc_provenance_jsonl(path, self._record(cycle_index=2))
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["cycle_index"], 1)
            self.assertEqual(json.loads(lines[1])["cycle_index"], 2)

    def test_11_hardware_trigger_persists_role_sku_serial_provenance(self):
        text = HARDWARE_TRIGGER.read_text(encoding="utf-8")
        self.assertIn("from src.COMMON.ffc_provenance import", text)
        self.assertIn('self.active_sku_name: str = "-"', text)
        self.assertIn("self.active_sku_name = str(sku_name", text)
        self.assertIn('self.side_to_camera.get(role, "")', text)
        self.assertIn('"ffc_provenance.jsonl"', text)
        self.assertIn("append_ffc_provenance_jsonl", text)
        self.assertIn('stats["provenance_id"]', text)

    def test_12_hardware_trigger_fingerprints_gain_vector_only(self):
        text = HARDWARE_TRIGGER.read_text(encoding="utf-8")
        self.assertIn('"gain_sha256": fingerprint_ffc_gain_vector(gain_values)', text)
        self.assertNotIn("hashlib.sha256(image", text)
        self.assertNotIn("image.tobytes", text)

    def test_13_existing_ffc_math_and_inplace_path_are_preserved(self):
        text = HARDWARE_TRIGGER.read_text(encoding="utf-8")
        self.assertIn("column_profile = np.mean(image, axis=0, dtype=np.float64)", text)
        self.assertIn("gain_values[valid] = target / column_profile[valid]", text)
        self.assertIn("gain_values = np.clip(", text)
        self.assertIn("np.multiply(block, gains_2d, out=block)", text)
        self.assertIn("np.clip(block, 0.0, maximum_value, out=block)", text)
        self.assertIn("np.copyto(image[row0:row1, :], block, casting=\"unsafe\")", text)


if __name__ == "__main__":
    unittest.main()
