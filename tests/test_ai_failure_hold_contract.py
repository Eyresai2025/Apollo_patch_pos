from __future__ import annotations

import unittest
from pathlib import Path

from src.COMMON.inspection_failure_policy import (
    INSPECTION_ERROR_LABEL,
    PLC_HOLD_POLICY,
    apply_inspection_failure_policy,
    assess_required_side_failures,
    build_plc_hold_status,
    evaluate_inspection_result,
    format_inspection_hold,
)

SIDES = ["sidewall1", "sidewall2", "innerwall", "tread", "bead"]


def _side(label="OK", status="COMPLETED", error=""):
    return {
        "final_label": label,
        "pipeline_status": status,
        "error": error,
        "defect_count": 1 if label == "DEFECT" else 0,
    }


def _result(labels=None):
    labels = labels or {side: "OK" for side in SIDES}
    side_results = {side: _side(label) for side, label in labels.items()}
    return {
        "cycle_id": "Cycle_1",
        "sku_name": "SKU_001",
        "pipeline_status": "COMPLETED",
        "final_label": "DEFECT" if "DEFECT" in labels.values() else "OK",
        "final_tire_label": "DEFECT" if "DEFECT" in labels.values() else "OK",
        "active_sides": list(SIDES),
        "side_results": side_results,
    }


class AIFailureHoldContractTests(unittest.TestCase):
    def test_all_ok_is_valid(self):
        policy = evaluate_inspection_result(_result(), SIDES)
        self.assertFalse(policy["hold"])
        self.assertTrue(policy["plc_dispatch_allowed"])

    def test_completed_defect_is_valid_production_result(self):
        data = _result({**{s: "OK" for s in SIDES}, "tread": "DEFECT"})
        policy = evaluate_inspection_result(data, SIDES)
        self.assertFalse(policy["hold"])
        self.assertEqual(policy["final_result"], "DEFECT")

    def test_failed_side_requires_hold(self):
        data = _result()
        data["side_results"]["bead"] = _side("FAILED", "FAILED", "boom")
        data["pipeline_status"] = "FAILED"
        data["final_label"] = "INVALID"
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])
        self.assertIn("bead", policy["failed_sides"])

    def test_failed_side_has_precedence_over_defect(self):
        data = _result({**{s: "OK" for s in SIDES}, "tread": "DEFECT"})
        data["side_results"]["bead"] = _side("FAILED", "FAILED", "scorer error")
        data["pipeline_status"] = "FAILED"
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])
        self.assertEqual(policy["final_result"], INSPECTION_ERROR_LABEL)

    def test_missing_required_side_requires_hold(self):
        data = _result()
        del data["side_results"]["innerwall"]
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])
        self.assertIn("innerwall", policy["failed_sides"])

    def test_missing_pipeline_status_requires_hold(self):
        data = _result()
        data["side_results"]["tread"].pop("pipeline_status")
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])
        self.assertIn("tread", policy["failed_sides"])

    def test_invalid_label_requires_hold(self):
        data = _result()
        data["side_results"]["sidewall2"]["final_label"] = "INVALID"
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])

    def test_unknown_label_requires_hold(self):
        data = _result()
        data["side_results"]["sidewall2"]["final_label"] = "UNKNOWN"
        policy = evaluate_inspection_result(data, SIDES)
        self.assertTrue(policy["hold"])

    def test_suspect_is_not_system_failure(self):
        data = _result({**{s: "OK" for s in SIDES}, "sidewall1": "SUSPECT"})
        data["final_label"] = "SUSPECT"
        policy = evaluate_inspection_result(data, SIDES)
        self.assertFalse(policy["hold"])

    def test_apply_policy_sets_explicit_hold_fields(self):
        data = _result()
        data["side_results"]["bead"] = _side("FAILED", "FAILED", "model exception")
        data["pipeline_status"] = "FAILED"
        out = apply_inspection_failure_policy(data, SIDES)
        self.assertEqual(out["inspection_state"], "HOLD")
        self.assertTrue(out["inspection_error"])
        self.assertEqual(out["final_label"], INSPECTION_ERROR_LABEL)
        self.assertEqual(out["plc_result_policy"], PLC_HOLD_POLICY)

    def test_apply_policy_preserves_failed_side_error(self):
        data = _result()
        data["side_results"]["sidewall1"] = _side("FAILED", "FAILED", "R mapping failed")
        data["pipeline_status"] = "FAILED"
        out = apply_inspection_failure_policy(data, SIDES)
        self.assertEqual(out["inspection_error_details"]["sidewall1"], "R mapping failed")

    def test_apply_policy_does_not_change_valid_defect(self):
        data = _result({**{s: "OK" for s in SIDES}, "tread": "DEFECT"})
        out = apply_inspection_failure_policy(data, SIDES)
        self.assertEqual(out["inspection_state"], "VALID")
        self.assertEqual(out["final_label"], "DEFECT")

    def test_plc_hold_status_never_claims_sent(self):
        status = build_plc_hold_status({"failed_sides": ["bead"], "reason": "failure"})
        self.assertFalse(status["sent"])
        self.assertEqual(status["policy"], PLC_HOLD_POLICY)
        self.assertEqual(status["final_result"], INSPECTION_ERROR_LABEL)

    def test_hold_status_is_distinct_from_reject(self):
        status = build_plc_hold_status({"failed_sides": ["bead"]})
        self.assertNotIn("REJECT", status["display"].upper())
        self.assertIn("HOLD", status["display"].upper())

    def test_hold_formatter_names_failed_side(self):
        text = format_inspection_hold({"failed_sides": ["sidewall2"], "reason": "boom"})
        self.assertIn("sidewall2", text)
        self.assertIn("HOLD", text)

    def test_assessment_preserves_required_side_order(self):
        results = {side: _side() for side in SIDES}
        results["sidewall1"] = _side("FAILED", "FAILED", "a")
        results["bead"] = _side("FAILED", "FAILED", "b")
        report = assess_required_side_failures(results, SIDES)
        self.assertEqual(report["failed_sides"], ["sidewall1", "bead"])

    def test_cycle_engine_failure_precedes_defect(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "COMMON" / "cycle_engine.py").read_text(encoding="utf-8")
        func = source[source.index("def combine_tire_decision"):source.index("def build_all_runtimes")]
        self.assertLess(func.index('status != "COMPLETED"'), func.index('label == "DEFECT"'))
        self.assertIn('return "INSPECTION_ERROR"', func)

    def test_cycle_engine_applies_policy_before_summary_save(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "COMMON" / "cycle_engine.py").read_text(encoding="utf-8")
        policy_pos = source.index("payload = apply_inspection_failure_policy(")
        summary_pos = source.index("if SAVE_CYCLE_SUMMARY:", policy_pos)
        self.assertLess(policy_pos, summary_pos)

    def test_main_cam_checks_hold_after_timing_persistence_boundary(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        timing_saved = source.index("TIMING_REPORT_SAVED")
        hold_check = source.index("inspection_policy = evaluate_inspection_result(", timing_saved)
        self.assertLess(timing_saved, hold_check)

    def test_main_cam_stops_live_after_ai_hold(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        hold_check = source.index("inspection_policy = evaluate_inspection_result(")
        block = source[hold_check:hold_check + 5000]
        self.assertIn("self.processing_completed.emit(result)", block)
        self.assertIn("self._stop_event.set()", block)
        self.assertIn("return False, result", block)

    def test_main_cam_does_not_mark_hold_completed(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "Main_cam.py").read_text(encoding="utf-8")
        hold_check = source.index("if inspection_policy.get(\"hold\"):")
        block = source[hold_check:hold_check + 1400]
        self.assertIn('phase="FAILED"', block)

    def test_gui_has_one_normal_plc_sender_call(self):
        source = (Path(__file__).resolve().parents[1] / "GUI.py").read_text(encoding="utf-8")
        # One real call remains in the centralized normal-result branch. The
        # other textual occurrence is the explanatory AP-048 comment.
        self.assertEqual(source.count("plc_status = send_tyre_result_to_plc("), 1)

    def test_gui_hold_branch_builds_status_without_sender(self):
        source = (Path(__file__).resolve().parents[1] / "GUI.py").read_text(encoding="utf-8")
        start = source.index("if policy.get(\"hold\"):")
        end = source.index("summary = update_live_result_from_cycle_result(", start)
        hold_block = source[start:end]
        self.assertIn("build_plc_hold_status(policy)", hold_block)
        self.assertNotIn("plc_status = send_tyre_result_to_plc(", hold_block)

    def test_gui_both_completion_paths_use_central_policy(self):
        source = (Path(__file__).resolve().parents[1] / "GUI.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("self._finalize_result_for_plc_and_ui("), 2)


if __name__ == "__main__":
    unittest.main()
