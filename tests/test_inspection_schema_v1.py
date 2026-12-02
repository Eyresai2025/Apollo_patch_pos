from __future__ import annotations

import unittest

from src.COMMON.config import get_config
from tests.inspection_postgres_test_support import (
    make_repository,
    assert_upsert_contract,
)
from src.COMMON.inspection_schema import ALL_INSPECTION_ZONES, build_inspection_document






class InspectionSchemaV1Tests(unittest.TestCase):
    def sample(self):
        return {
            "cycle_id": "Cycle_10",
            "sku_name": "SKU_001",
            "tyre_name": "195_65_R15",
            "final_label": "DEFECT",
            "cycle_latency_sec": 2.5,
            "image_map": {
                "sidewall1": r"C:\\Apollo\\Capture_Input\\SKU_001\\23-06-2026\\Cycle_10\\a.png",
                "tread": r"C:\\Apollo\\Capture_Input\\SKU_001\\23-06-2026\\Cycle_10\\b.png",
            },
            "side_results": {
                "sidewall1": {"final_label": "DEFECT", "pipeline_time": 0.1},
                "tread": {"final_label": "OK", "pipeline_time": 0.2},
            },
        }

    def test_config_is_typed(self):
        cfg = get_config().inspection
        self.assertEqual(cfg.collection_name, "TYRE DETAILS")
        self.assertTrue(cfg.schema_version)

    def test_schema_preserves_legacy_and_adds_five_zones(self):
        doc = build_inspection_document(self.sample())
        self.assertIn("side_results", doc)
        self.assertIn("image_map", doc)
        self.assertIn("cycle_uid", doc)
        self.assertEqual(set(doc["zone_results"]), set(ALL_INSPECTION_ZONES))
        self.assertEqual(doc["final_result"], "REJECT")

    def test_repository_upserts_same_cycle(self):
        assert_upsert_contract(self, self.sample())

    def test_postgres_schema_validation_is_cached(self):
        repository, manager = make_repository()

        first = repository.ensure_indexes()
        second = repository.ensure_indexes()

        self.assertEqual(
            first["metadata_backend"],
            "POSTGRESQL",
        )

        self.assertEqual(
            second["metadata_backend"],
            "POSTGRESQL",
        )

        manager.fetch_one.assert_called_once_with(
            "SELECT COUNT(*) AS count FROM inspection_cycles"
        )

        self.assertEqual(
            manager.fetch_all.call_count,
            1,
        )

        manager.execute.assert_not_called()
        manager.connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
