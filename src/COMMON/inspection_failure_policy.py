from __future__ import annotations

"""AP-048 fail-safe policy for required-side AI failures.

This module has no camera, PLC, PyQt, Torch or database dependency.  It only
classifies an already-produced inspection result.  A required-side inference
failure is a system/inspection error, not a tyre defect, so the production
policy is HOLD with no normal ACCEPT/REJECT result pulse.
"""

from typing import Any, Dict, Mapping, Optional, Sequence

INSPECTION_ERROR_LABEL = "INSPECTION_ERROR"
INSPECTION_HOLD_STATE = "HOLD"
PLC_HOLD_POLICY = "HOLD_NO_RESULT_PULSE"

_COMPLETED_STATUS = {"COMPLETED", "OK", "PASS", "SUCCESS"}
_FAILURE_LABELS = {
    "",
    "FAILED",
    "FAIL",
    "INVALID",
    "ERROR",
    "UNKNOWN",
    INSPECTION_ERROR_LABEL,
}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _upper(value: Any) -> str:
    return _text(value).upper()


def assess_required_side_failures(
    side_results: Mapping[str, Any] | None,
    required_sides: Sequence[str] | None,
) -> Dict[str, Any]:
    """Return deterministic failure evidence for every required inspection side."""
    results = dict(side_results or {})
    sides = [
        _text(side).lower()
        for side in (required_sides or results.keys())
        if _text(side)
    ]
    sides = list(dict.fromkeys(sides))

    failed_sides: list[str] = []
    errors: Dict[str, str] = {}
    evidence: Dict[str, Dict[str, str]] = {}

    for side in sides:
        raw = results.get(side)
        if not isinstance(raw, Mapping):
            failed_sides.append(side)
            errors[side] = "Required side result is missing."
            evidence[side] = {
                "pipeline_status": "MISSING",
                "final_label": "MISSING",
                "error": errors[side],
            }
            continue

        item = dict(raw)
        pipeline_status = _upper(item.get("pipeline_status"))
        final_label = _upper(item.get("final_label"))
        error = _text(item.get("error"))

        is_failed = (
            pipeline_status not in _COMPLETED_STATUS
            or final_label in _FAILURE_LABELS
        )
        if is_failed:
            failed_sides.append(side)
            if not error:
                if pipeline_status not in _COMPLETED_STATUS:
                    error = f"pipeline_status={pipeline_status or 'MISSING'}"
                else:
                    error = f"final_label={final_label or 'MISSING'}"
            errors[side] = error

        evidence[side] = {
            "pipeline_status": pipeline_status or "MISSING",
            "final_label": final_label or "MISSING",
            "error": error,
        }

    return {
        "hold": bool(failed_sides),
        "state": INSPECTION_HOLD_STATE if failed_sides else "VALID",
        "failed_sides": failed_sides,
        "errors": errors,
        "side_evidence": evidence,
    }


def evaluate_inspection_result(
    result: Mapping[str, Any] | None,
    required_sides: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Classify a complete cycle payload as valid production result or HOLD."""
    payload = dict(result or {})
    side_results = payload.get("side_results")
    active_sides = required_sides or payload.get("active_sides") or (
        list(side_results.keys()) if isinstance(side_results, Mapping) else []
    )
    assessment = assess_required_side_failures(
        side_results if isinstance(side_results, Mapping) else {},
        active_sides,
    )

    cycle_status = _upper(payload.get("pipeline_status"))
    final_label = _upper(payload.get("final_label"))

    cycle_failed = bool(cycle_status and cycle_status not in _COMPLETED_STATUS)
    invalid_cycle_label = final_label in _FAILURE_LABELS
    missing_payload = not isinstance(result, Mapping)

    hold = bool(
        assessment["hold"]
        or cycle_failed
        or invalid_cycle_label
        or missing_payload
    )

    reasons: list[str] = []
    if assessment["failed_sides"]:
        reasons.append(
            "required side failure: " + ", ".join(assessment["failed_sides"])
        )
    if cycle_failed:
        reasons.append(f"cycle pipeline_status={cycle_status}")
    if invalid_cycle_label and not assessment["failed_sides"]:
        reasons.append(f"cycle final_label={final_label or 'MISSING'}")
    if missing_payload:
        reasons.append("inspection result payload is missing")

    return {
        **assessment,
        "hold": hold,
        "state": INSPECTION_HOLD_STATE if hold else "VALID",
        "inspection_error": hold,
        "final_result": INSPECTION_ERROR_LABEL if hold else final_label,
        "plc_dispatch_allowed": not hold,
        "plc_policy": PLC_HOLD_POLICY if hold else "NORMAL_RESULT_PULSE",
        "cycle_pipeline_status": cycle_status or "MISSING",
        "original_final_label": final_label or "MISSING",
        "reason": "; ".join(reasons) if reasons else "",
    }


def apply_inspection_failure_policy(
    result: Mapping[str, Any],
    required_sides: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return a copy annotated with the AP-048 fail-safe result contract."""
    output = dict(result or {})
    policy = evaluate_inspection_result(output, required_sides)
    output["inspection_state"] = policy["state"]
    output["inspection_error"] = bool(policy["hold"])
    output["failed_sides"] = list(policy["failed_sides"])
    output["inspection_error_details"] = dict(policy["errors"])
    output["inspection_error_reason"] = policy["reason"]
    output["plc_result_policy"] = policy["plc_policy"]

    if policy["hold"]:
        output["pipeline_status"] = "FAILED"
        output["final_label"] = INSPECTION_ERROR_LABEL
        output["final_tire_label"] = INSPECTION_ERROR_LABEL

    return output


def build_plc_hold_status(policy: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    """Represent an intentional PLC result hold without touching PLC hardware."""
    data = dict(policy or {})
    failed = list(data.get("failed_sides") or [])
    reason = _text(data.get("reason"))
    detail = "AI/system inspection failure; ACCEPT/REJECT pulse intentionally withheld"
    if failed:
        detail += "; failed_sides=" + ",".join(failed)
    if reason:
        detail += "; " + reason
    return {
        "sent": False,
        "display": "HOLD - AI Error / Not Sent",
        "detail": detail,
        "final_result": INSPECTION_ERROR_LABEL,
        "policy": PLC_HOLD_POLICY,
        "failed_sides": failed,
    }


def format_inspection_hold(policy: Mapping[str, Any] | None) -> str:
    data = dict(policy or {})
    failed = list(data.get("failed_sides") or [])
    reason = _text(data.get("reason"))
    base = "INSPECTION HOLD - AI/system failure"
    if failed:
        base += " | failed side(s): " + ", ".join(failed)
    if reason:
        base += " | " + reason
    return base
