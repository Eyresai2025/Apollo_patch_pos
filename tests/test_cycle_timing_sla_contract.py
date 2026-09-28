from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from src.COMMON.cycle_timing_reporter import save_cycle_timing_report
from src.COMMON.cycle_timing_sla import (
    collect_cycle_timing_metrics,
    evaluate_cycle_timing_sla,
    evaluate_cycle_timing_sla_from_env,
    load_timing_sla_config,
)


class TimingSLAContractTests(unittest.TestCase):
    def _config(self, **rules):
        return {
            "schema_version": 1,
            "enabled": True,
            "config_sha256": "test-config",
            "errors": [],
            "rules": rules,
        }

    def test_01_disabled_by_default(self):
        cfg = load_timing_sla_config({})
        self.assertFalse(cfg["enabled"])
        result = evaluate_cycle_timing_sla(
            config=cfg,
            overall={"total_cycle_from_trigger_sec": 99},
        )
        self.assertEqual(result["status"], "DISABLED")

    def test_02_enabled_without_thresholds_is_not_configured(self):
        result = evaluate_cycle_timing_sla_from_env(
            overall={"total_cycle_from_trigger_sec": 5},
            env={"APOLLO_TIMING_SLA_ENABLED": "True"},
        )
        self.assertEqual(result["status"], "NOT_CONFIGURED")
        self.assertEqual(result["evaluated_count"], 0)

    def test_03_total_cycle_pass_warn_breach(self):
        cfg = self._config(total_cycle={"warn_sec": 10.0, "breach_sec": 12.0})
        self.assertEqual(evaluate_cycle_timing_sla(
            config=cfg, overall={"total_cycle_from_trigger_sec": 9.0}
        )["status"], "PASS")
        self.assertEqual(evaluate_cycle_timing_sla(
            config=cfg, overall={"total_cycle_from_trigger_sec": 11.0}
        )["status"], "WARN")
        self.assertEqual(evaluate_cycle_timing_sla(
            config=cfg, overall={"total_cycle_from_trigger_sec": 13.0}
        )["status"], "BREACH")

    def test_04_breach_has_priority_over_warn(self):
        cfg = self._config(
            total_cycle={"warn_sec": 10.0, "breach_sec": 12.0},
            image_save_total={"warn_sec": 1.0, "breach_sec": 2.0},
        )
        result = evaluate_cycle_timing_sla(
            config=cfg,
            overall={
                "total_cycle_from_trigger_sec": 11.0,
                "image_save_sec": 3.0,
            },
        )
        self.assertEqual(result["status"], "BREACH")
        self.assertEqual(result["warn_count"], 1)
        self.assertEqual(result["breach_count"], 1)

    def test_05_capture_total_metric_uses_after_trigger_value(self):
        metrics = collect_cycle_timing_metrics(
            overall={"capture_after_trigger_sec": 4.25}
        )
        by_name = {m["metric"]: m for m in metrics}
        self.assertEqual(by_name["overall.capture_after_trigger_sec"]["duration_sec"], 4.25)

    def test_06_ffc_total_and_side_metrics_are_collected(self):
        metrics = collect_cycle_timing_metrics(
            camera_timing={
                "ffc_total_sec": 0.8,
                "sides": {"sidewall1": {"ffc_sec": 0.2}},
            }
        )
        by_name = {m["metric"]: m for m in metrics}
        self.assertEqual(by_name["camera.ffc_total_sec"]["duration_sec"], 0.8)
        self.assertEqual(by_name["camera.sidewall1.ffc_sec"]["duration_sec"], 0.2)

    def test_07_per_side_camera_capture_is_evaluated(self):
        cfg = self._config(camera_side={"warn_sec": 2.0, "breach_sec": 3.0})
        result = evaluate_cycle_timing_sla(
            config=cfg,
            camera_timing={
                "sides": {
                    "sidewall1": {"camera_capture_sec": 1.0},
                    "innerwall": {"camera_capture_sec": 3.5},
                }
            },
        )
        self.assertEqual(result["evaluated_count"], 2)
        self.assertEqual(result["breach_count"], 1)

    def test_08_image_save_side_metrics_are_evaluated(self):
        cfg = self._config(image_save_side={"warn_sec": 1.0, "breach_sec": 2.0})
        result = evaluate_cycle_timing_sla(
            config=cfg,
            image_save_timing={
                "tread": {"duration_sec": 1.5},
                "bead": {"duration_sec": 0.5},
            },
        )
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["warn_count"], 1)

    def test_09_ai_side_prefers_total_time(self):
        cfg = self._config(ai_side={"warn_sec": 3.0, "breach_sec": 5.0})
        result = evaluate_cycle_timing_sla(
            config=cfg,
            ai_result={
                "side_results": {
                    "sidewall1": {
                        "total_time": 4.0,
                        "stage_timings": {"crop_sec": 100.0},
                    }
                }
            },
        )
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["evaluations"][0]["duration_sec"], 4.0)

    def test_10_laser_wait_can_be_monitored_without_affecting_result(self):
        cfg = self._config(laser_wait={"warn_sec": 0.5, "breach_sec": 1.0})
        result = evaluate_cycle_timing_sla(
            config=cfg,
            overall={"laser_boundary_wait_sec": 1.1},
        )
        self.assertEqual(result["status"], "BREACH")

    def test_11_invalid_env_threshold_order_returns_config_error(self):
        result = evaluate_cycle_timing_sla_from_env(
            overall={"total_cycle_from_trigger_sec": 5},
            env={
                "APOLLO_TIMING_SLA_ENABLED": "True",
                "APOLLO_TIMING_SLA_TOTAL_WARN_SEC": "10",
                "APOLLO_TIMING_SLA_TOTAL_BREACH_SEC": "8",
            },
        )
        self.assertEqual(result["status"], "CONFIG_ERROR")
        self.assertTrue(result["errors"])

    def test_12_reporter_persists_sla_json_and_csv_with_barcode_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            sla = {
                "schema_version": 1,
                "enabled": True,
                "status": "WARN",
                "config_sha256": "abc",
                "evaluated_count": 1,
                "pass_count": 0,
                "warn_count": 1,
                "breach_count": 0,
                "errors": [],
                "evaluations": [{
                    "rule": "total_cycle",
                    "metric": "overall.total_cycle_from_trigger_sec",
                    "scope": "all",
                    "label": "Total cycle",
                    "duration_sec": 11.0,
                    "warn_sec": 10.0,
                    "breach_sec": 12.0,
                    "status": "WARN",
                }],
            }
            files = save_cycle_timing_report(
                media_root=tmp,
                sku_name="SKU_005",
                cycle_id="Cycle_2",
                cycle_wall_start="2026-08-25 12:00:00.000",
                overall={"total_cycle_from_trigger_sec": 11.0},
                barcode="BC-001",
                barcode_folder="BC-001",
                date_folder="25-08-2026",
                sla_result=sla,
                status="OK",
            )
            self.assertTrue(Path(files["sla_json"]).is_file())
            self.assertTrue(Path(files["sla_csv"]).is_file())
            self.assertTrue(Path(files["date_sla_csv"]).is_file())
            payload = json.loads(Path(files["summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["timing_sla"]["status"], "WARN")
            self.assertIn("BC-001", files["sla_json"])
            self.assertIn("Cycle_2", files["sla_json"])

    def test_13_reporter_remains_backward_compatible_without_sla(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = save_cycle_timing_report(
                media_root=tmp,
                sku_name="SKU",
                cycle_id="Cycle_1",
                cycle_wall_start="2026-08-25 12:00:00.000",
                overall={"total_cycle_from_trigger_sec": 1.0},
            )
            self.assertNotIn("sla_json", files)
            payload = json.loads(Path(files["summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["timing_sla"], {})

    def test_14_main_cam_integration_is_monitoring_only(self):
        root = Path(__file__).resolve().parents[1]
        text = (root / "src" / "Main_cam.py").read_text(encoding="utf-8")
        self.assertIn("evaluate_cycle_timing_sla_from_env(", text)
        self.assertIn('result["timing_sla_status"]', text)
        self.assertIn("sla_result=timing_sla", text)
        self.assertIn("PERFORMANCE_SLA_", text)
        # AP-023 must not rewrite inspection final_label based on SLA.
        self.assertNotIn('result["final_label"] = timing_sla', text)

    def test_15_no_numeric_production_thresholds_are_hard_coded(self):
        root = Path(__file__).resolve().parents[1]
        text = (root / "src" / "COMMON" / "cycle_timing_sla.py").read_text(encoding="utf-8")
        self.assertIn("Numeric limits are intentionally absent by default", text)
        cfg = load_timing_sla_config({"APOLLO_TIMING_SLA_ENABLED": "True"})
        self.assertEqual(cfg["rules"], {})


if __name__ == "__main__":
    unittest.main()
