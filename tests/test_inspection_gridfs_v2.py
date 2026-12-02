from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from bson import ObjectId

from src.COMMON.config import get_config
from src.COMMON.inspection_image_store import resolve_output_image_path
from tests.inspection_postgres_test_support import (
    make_repository,
    assert_upsert_contract,
)
from src.COMMON.inspection_schema import build_inspection_document, derive_cycle_uid






class InspectionGridFSV2Tests(unittest.TestCase):
    def sample(self):
        return {
            "cycle_id": "Cycle_10",
            "sku_name": "SKU_001",
            "tyre_name": "195_65_R15",
            "final_label": "DEFECT",
            "cycle_latency_sec": 2.5,
            "image_map": {
                "sidewall1": r"C:\\Apollo\\Capture_Input\\SKU_001\\23-06-2026\\Cycle_10\\sidewall1.png"
            },
            "side_results": {
                "sidewall1": {"final_label": "DEFECT", "pipeline_time": 0.1},
            },
        }

    def test_gridfs_config_is_typed(self):
        cfg = get_config().inspection
        self.assertTrue(cfg.gridfs_enabled)
        self.assertEqual(cfg.input_gridfs_bucket, "input_images_fs")
        self.assertEqual(cfg.output_metadata_collection, "Output Images")

    def test_cycle_uid_uses_capture_date(self):
        uid = derive_cycle_uid(self.sample())
        self.assertEqual(uid, "SKU_001:20260623:Cycle_10")

    def test_schema_preserves_json_safe_gridfs_ids(self):
        input_id = ObjectId()
        output_id = ObjectId()
        doc = build_inspection_document(
            self.sample(),
            image_refs={
                "input_count": 1,
                "output_count": 1,
                "inputs": {
                    "sidewall1": {
                        "image_name": "sidewall1.png",
                        "gridfs_file_id": input_id,
                        "gridfs_bucket": "input_images_fs",
                        "status": "STORED",
                    }
                },
                "outputs": {
                    "sidewall1": {
                        "image_name": "final_stitched.png",
                        "original_path": "final_stitched.png",
                        "gridfs_file_id": output_id,
                        "gridfs_bucket": "output_images_fs",
                        "status": "STORED",
                    }
                },
            },
        )
        self.assertEqual(doc["cycle_uid"], "SKU_001:20260623:Cycle_10")
        self.assertEqual(doc["images"]["sidewall1"]["input_gridfs_id"], str(input_id))
        self.assertEqual(doc["images"]["sidewall1"]["output_gridfs_id"], str(output_id))
        self.assertTrue(doc["storage_status"]["gridfs_linked"])

    def test_postgres_duplicate_cycle_uid_check(self):
        repository, manager = make_repository()

        manager.fetch_all.return_value = [
            {
                "cycle_uid": "SKU_001:20260623:Cycle_10",
                "count": 2,
            }
        ]

        info = repository.ensure_indexes()

        self.assertEqual(
            info["metadata_backend"],
            "POSTGRESQL",
        )

        self.assertEqual(
            info["duplicates"],
            manager.fetch_all.return_value,
        )

        self.assertEqual(info["created"], [])

        query = (
            manager.fetch_all.call_args.args[0]
            .as_string()
        )

        self.assertIn("GROUP BY cycle_uid", query)
        self.assertIn("HAVING COUNT(*) > 1", query)

        manager.execute.assert_not_called()

    def test_repository_upserts_by_cycle_uid(self):
        assert_upsert_contract(self, self.sample())

    def test_output_discovery_matches_gui_preference(self):
        with tempfile.TemporaryDirectory() as td:
            final_dir = Path(td) / "sidewall1" / "final"
            final_dir.mkdir(parents=True)
            preferred = final_dir / "template_stitched.png"
            preferred.write_bytes(b"test")
            result = {"cycle_dir": td, "side_results": {"sidewall1": {"final_label": "OK"}}}
            self.assertEqual(resolve_output_image_path(result, "sidewall1"), str(preferred))


if __name__ == "__main__":
    unittest.main()
