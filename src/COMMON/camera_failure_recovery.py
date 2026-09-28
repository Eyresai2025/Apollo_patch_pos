from __future__ import annotations

"""Pure fail-safe alarm contract for Live camera failures.

This module deliberately performs no camera I/O and no database I/O.  It only
builds the deterministic AlarmService payloads/identities used by Main_cam.
"""

from typing import Any, Dict, Mapping, Optional, List

LIVE_CAMERA_ALARM_CODE = "CAM-LIVE-001"
LIVE_CAMERA_ALARM_SOURCE = "LIVE_CAMERA"
LIVE_CAMERA_ALARM_SEVERITY = "CRITICAL"
LIVE_CAMERA_ARRAY_COMPONENT = "CAMERA:LIVE_ARRAY"


def normalize_camera_side(value: Any) -> str:
    name = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "sidewall_1": "sidewall1",
        "side_wall_1": "sidewall1",
        "sidewall_2": "sidewall2",
        "side_wall_2": "sidewall2",
        "inner": "innerwall",
        "inner_wall": "innerwall",
        "all": "array",
        "camera_array": "array",
        "live_array": "array",
    }
    return aliases.get(name, name or "array")


def camera_alarm_component(side_name: Any, serial: Any = "") -> str:
    side = normalize_camera_side(side_name)
    if side == "array":
        return LIVE_CAMERA_ARRAY_COMPONENT
    serial_text = str(serial or "UNKNOWN").strip() or "UNKNOWN"
    return f"CAMERA:{side.upper()}:{serial_text}"


def build_live_camera_failure_alarm(
    *,
    side_name: Any,
    serial: Any = "",
    reason: Any,
    stage: str,
    cycle_id: str = "-",
    tyre_id: str = "-",
    sku_name: str = "-",
    barcode: str = "",
    extra_context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    side = normalize_camera_side(side_name)
    serial_text = str(serial or "UNKNOWN").strip() or "UNKNOWN"
    reason_text = str(reason or "Camera capture/recovery failure").strip()
    stage_text = str(stage or "camera").strip().upper()
    component = camera_alarm_component(side, serial_text)

    if side == "array":
        title = "Live camera array is not production-ready"
        zone = "All Zones"
        message = f"Live camera failure during {stage_text}: {reason_text}"
    else:
        title = f"Live camera failure - {side}"
        zone = side
        message = (
            f"Camera failure during {stage_text}: side={side}, "
            f"serial={serial_text}. {reason_text}"
        )

    context = {
        "failure_stage": stage_text,
        "camera_side": side,
        "camera_serial": serial_text,
        "barcode": str(barcode or ""),
        "fail_safe_policy": "HOLD_CURRENT_TYRE_AND_REQUIRE_CLEAN_RESTART",
        "ai_allowed_for_incomplete_capture": False,
    }
    if extra_context:
        context.update(dict(extra_context))

    return {
        "code": LIVE_CAMERA_ALARM_CODE,
        "component": component,
        "severity": LIVE_CAMERA_ALARM_SEVERITY,
        "title": title,
        "message": message,
        "recommended_action": (
            "Keep the current tyre on HOLD. Check camera power/Ethernet and the configured "
            "physical serial, run the hardware/camera check, then reopen Live only after all "
            "required cameras are READY. Do not reuse the partial tyre result."
        ),
        "source": LIVE_CAMERA_ALARM_SOURCE,
        "context": context,
        "cycle_id": str(cycle_id or "-"),
        "tyre_id": str(tyre_id or "-"),
        "sku_name": str(sku_name or "-"),
        "zone": zone,
    }


def build_live_camera_recovery_targets(
    side_to_camera: Optional[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    """Return alarm identities that may be recovered after a clean Live start.

    Role-level identities are intentional: Innerwall and Bead can share the same
    physical serial but still represent separate logical failure alarms.
    """
    targets: List[Dict[str, str]] = [
        {
            "code": LIVE_CAMERA_ALARM_CODE,
            "component": LIVE_CAMERA_ARRAY_COMPONENT,
            "source": LIVE_CAMERA_ALARM_SOURCE,
        }
    ]
    seen = {LIVE_CAMERA_ARRAY_COMPONENT}
    for raw_side, raw_serial in dict(side_to_camera or {}).items():
        component = camera_alarm_component(raw_side, raw_serial)
        if component in seen:
            continue
        seen.add(component)
        targets.append({
            "code": LIVE_CAMERA_ALARM_CODE,
            "component": component,
            "source": LIVE_CAMERA_ALARM_SOURCE,
        })
    return targets


def format_live_camera_failure(payload: Mapping[str, Any]) -> str:
    return (
        f"{payload.get('code', LIVE_CAMERA_ALARM_CODE)} | "
        f"component={payload.get('component', '-')} | "
        f"zone={payload.get('zone', '-')} | "
        f"message={payload.get('message', '-')}"
    )
