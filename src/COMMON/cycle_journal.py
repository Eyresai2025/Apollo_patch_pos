"""Crash-safe per-cycle journal and startup recovery helpers (AP-107).

The journal is intentionally independent of camera, PLC, AI and Qt code.  It
records lifecycle boundaries using atomic JSON replacement so an unexpected
process/Windows stop leaves enough evidence for Apollo to put the tyre on HOLD
at the next startup instead of silently forgetting the incomplete inspection.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

JOURNAL_SCHEMA_VERSION = 1
JOURNAL_FILENAME = "cycle_journal.json"
ACTIVE_INDEX_FILENAME = "active_cycle_journals.json"

STATE_RESERVED = "RESERVED"
STATE_TRIGGERED = "TRIGGERED"
STATE_CAPTURED = "CAPTURED"
STATE_IMAGES_SAVED = "IMAGES_SAVED"
STATE_AI_STARTED = "AI_STARTED"
STATE_AI_COMPLETED = "AI_COMPLETED"
STATE_RESULT_DISPATCHED = "RESULT_DISPATCHED"
STATE_INTERRUPTED = "INTERRUPTED"
STATE_FINALIZED = "FINALIZED"
STATE_FAILED = "FAILED"
STATE_CANCELLED = "CANCELLED"
STATE_INTERRUPTED_ACKNOWLEDGED = "INTERRUPTED_ACKNOWLEDGED"

TERMINAL_STATES = {
    STATE_FINALIZED,
    STATE_FAILED,
    STATE_CANCELLED,
    STATE_INTERRUPTED_ACKNOWLEDGED,
}

_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(
        f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(_json_safe(dict(payload)), handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def _runtime_root_from_media(media_root: str | os.PathLike[str]) -> Path:
    media = Path(media_root).expanduser().resolve()
    return media.parent if media.name.lower() == "media" else media


def active_index_path(media_root: str | os.PathLike[str]) -> Path:
    return (
        _runtime_root_from_media(media_root)
        / "data"
        / "inspection"
        / ACTIVE_INDEX_FILENAME
    )


def journal_path_for_cycle(cycle_capture_dir: str | os.PathLike[str]) -> Path:
    return Path(cycle_capture_dir).expanduser().resolve() / JOURNAL_FILENAME


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object expected: {path}")
    return payload


def load_cycle_journal(path: str | os.PathLike[str]) -> Dict[str, Any]:
    return _load_json(Path(path))


def _load_active_index(media_root: str | os.PathLike[str]) -> Dict[str, Any]:
    path = active_index_path(media_root)
    if not path.is_file():
        return {
            "schema_version": JOURNAL_SCHEMA_VERSION,
            "updated_at": _now_iso(),
            "journals": [],
        }
    try:
        payload = _load_json(path)
    except Exception:
        # A damaged index must never erase the per-cycle journals. Start a new
        # index and let the next cycle register itself; the damaged file remains
        # recoverable from backups/logs rather than crashing Apollo startup.
        return {
            "schema_version": JOURNAL_SCHEMA_VERSION,
            "updated_at": _now_iso(),
            "journals": [],
        }
    if not isinstance(payload.get("journals"), list):
        payload["journals"] = []
    return payload


def _write_active_index(media_root: str | os.PathLike[str], payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["schema_version"] = JOURNAL_SCHEMA_VERSION
    payload["updated_at"] = _now_iso()
    _atomic_write_json(active_index_path(media_root), payload)


def _register_active(
    media_root: str | os.PathLike[str],
    journal_path: Path,
    identity: Mapping[str, Any],
) -> None:
    with _LOCK:
        index = _load_active_index(media_root)
        normalized = str(journal_path.resolve())
        entries = [
            dict(item)
            for item in index.get("journals", [])
            if str((item or {}).get("journal_path", "")) != normalized
        ]
        entries.append({
            "journal_path": normalized,
            "cycle_id": identity.get("cycle_id"),
            "sku_name": identity.get("sku_name"),
            "barcode": identity.get("barcode"),
            "registered_at": _now_iso(),
        })
        index["journals"] = entries
        _write_active_index(media_root, index)


def _unregister_active(media_root: str | os.PathLike[str], journal_path: Path) -> None:
    with _LOCK:
        index = _load_active_index(media_root)
        normalized = str(journal_path.resolve())
        entries = [
            dict(item)
            for item in index.get("journals", [])
            if str((item or {}).get("journal_path", "")) != normalized
        ]
        if len(entries) != len(index.get("journals", [])):
            index["journals"] = entries
            _write_active_index(media_root, index)


def _append_history(payload: Dict[str, Any], state: str, details: Optional[Mapping[str, Any]]) -> None:
    history = list(payload.get("history") or [])
    history.append({
        "state": str(state),
        "timestamp": _now_iso(),
        "details": _json_safe(dict(details or {})),
    })
    payload["history"] = history


def create_cycle_journal(
    *,
    media_root: str,
    cycle_capture_dir: str,
    cycle_id: str,
    sku_name: str,
    barcode: str,
    barcode_folder: str,
    tyre_name: str = "",
    date_folder: str = "",
    capture_count: Optional[int] = None,
) -> str:
    """Create and register a RESERVED journal before waiting for the trigger.

    The active index is written first. If the process dies in the tiny window
    before the journal file is created, startup sees a stale index entry and
    safely removes it; the opposite failure mode (journal exists but is absent
    from the active index) is avoided.
    """

    path = journal_path_for_cycle(cycle_capture_dir)
    identity = {
        "cycle_id": str(cycle_id),
        "sku_name": str(sku_name),
        "barcode": str(barcode),
    }
    _register_active(media_root, path, identity)

    created_at = _now_iso()
    payload: Dict[str, Any] = {
        "schema_version": JOURNAL_SCHEMA_VERSION,
        "state": STATE_RESERVED,
        "terminal": False,
        "created_at": created_at,
        "updated_at": created_at,
        "media_root": str(Path(media_root).expanduser().resolve()),
        "cycle_capture_dir": str(Path(cycle_capture_dir).expanduser().resolve()),
        "cycle_id": str(cycle_id),
        "sku_name": str(sku_name),
        "tyre_name": str(tyre_name or ""),
        "barcode": str(barcode or ""),
        "barcode_folder": str(barcode_folder or ""),
        "date_folder": str(date_folder or ""),
        "capture_count": int(capture_count) if capture_count is not None else None,
        "trigger_received": False,
        "images_saved": False,
        "ai_started": False,
        "ai_completed": False,
        "plc_result_sent": False,
        "db_finalized": False,
        "history": [],
    }
    _append_history(payload, STATE_RESERVED, {"reason": "cycle_reserved"})
    _atomic_write_json(path, payload)
    return str(path)


def update_cycle_journal(
    path: str | os.PathLike[str],
    state: str,
    *,
    details: Optional[Mapping[str, Any]] = None,
    fields: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    path_obj = Path(path)
    with _LOCK:
        payload = load_cycle_journal(path_obj)
        current_state = str(payload.get("state") or "")
        if current_state in TERMINAL_STATES and state != current_state:
            # A finalized/handled journal is immutable. This protects against a
            # delayed worker callback regressing lifecycle state.
            return payload

        payload["state"] = str(state)
        payload["terminal"] = str(state) in TERMINAL_STATES
        payload["updated_at"] = _now_iso()
        if fields:
            for key, value in fields.items():
                payload[str(key)] = _json_safe(value)
        _append_history(payload, str(state), details)
        _atomic_write_json(path_obj, payload)

        media_root = payload.get("media_root")
        if media_root and str(state) in TERMINAL_STATES:
            _unregister_active(str(media_root), path_obj)
        return payload


def mark_cycle_failed(
    path: Optional[str],
    error: str,
    *,
    failure_stage: str = "",
    details: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    combined = dict(details or {})
    combined["error"] = str(error)
    combined["failure_stage"] = str(failure_stage or "")
    return update_cycle_journal(
        path,
        STATE_FAILED,
        details=combined,
        fields={
            "error": str(error),
            "failure_stage": str(failure_stage or ""),
        },
    )


def discard_cycle_journal(path: Optional[str]) -> None:
    """Remove a no-trigger RESERVED journal without consuming a Cycle_N."""
    if not path:
        return
    path_obj = Path(path)
    with _LOCK:
        media_root = None
        try:
            payload = load_cycle_journal(path_obj)
            media_root = payload.get("media_root")
        except Exception:
            pass
        try:
            path_obj.unlink(missing_ok=True)
        finally:
            if media_root:
                _unregister_active(str(media_root), path_obj)


def record_result_dispatch(
    result: Mapping[str, Any],
    summary: Mapping[str, Any],
    plc_status: Mapping[str, Any],
    *,
    inspection_hold: bool,
) -> Optional[Dict[str, Any]]:
    path = str(result.get("cycle_journal_path") or "").strip()
    if not path:
        return None
    return update_cycle_journal(
        path,
        STATE_RESULT_DISPATCHED,
        details={
            "inspection_hold": bool(inspection_hold),
            "final_result": summary.get("final_result"),
            "plc_sent": bool(plc_status.get("sent", False)),
            "plc_display": plc_status.get("display"),
        },
        fields={
            "inspection_hold": bool(inspection_hold),
            "inspection_state": summary.get("inspection_state"),
            "final_result": summary.get("final_result"),
            "plc_result_sent": bool(plc_status.get("sent", False)),
            "plc_decision": plc_status.get("decision"),
            "plc_display": plc_status.get("display"),
            "plc_detail": plc_status.get("detail"),
        },
    )


def mark_finalized_from_result(
    result: Mapping[str, Any],
    *,
    db_status: Any = None,
    final_result: Any = None,
    plc_status: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    path = str(result.get("cycle_journal_path") or "").strip()
    if not path:
        return None
    return update_cycle_journal(
        path,
        STATE_FINALIZED,
        details={
            "db_status": db_status,
            "final_result": final_result,
        },
        fields={
            "db_finalized": True,
            "db_status": db_status,
            "final_result": final_result,
            "plc_result_sent": bool((plc_status or {}).get("sent", False)),
        },
    )


def _interruption_record(payload: Mapping[str, Any], journal_path: Path) -> Dict[str, Any]:
    return {
        "journal_path": str(journal_path),
        "cycle_capture_dir": payload.get("cycle_capture_dir"),
        "cycle_id": payload.get("cycle_id"),
        "sku_name": payload.get("sku_name"),
        "tyre_name": payload.get("tyre_name"),
        "barcode": payload.get("barcode"),
        "date_folder": payload.get("date_folder"),
        "state": payload.get("state"),
        "last_state_before_interruption": payload.get("last_state_before_interruption"),
        "updated_at": payload.get("updated_at"),
        "trigger_received": bool(payload.get("trigger_received", False)),
        "images_saved": bool(payload.get("images_saved", False)),
        "ai_started": bool(payload.get("ai_started", False)),
        "ai_completed": bool(payload.get("ai_completed", False)),
        "plc_result_sent": bool(payload.get("plc_result_sent", False)),
        "db_finalized": bool(payload.get("db_finalized", False)),
        "error": payload.get("error"),
    }


def discover_interrupted_cycles(media_root: str) -> List[Dict[str, Any]]:
    """Return active journals from a prior process and mark them INTERRUPTED.

    No cycle is resumed, no PLC result is re-sent and no database finalization
    is attempted here. Recovery is deliberately operator-driven.
    """

    with _LOCK:
        index = _load_active_index(media_root)
        retained_entries: List[Dict[str, Any]] = []
        interrupted: List[Dict[str, Any]] = []

        for entry in list(index.get("journals") or []):
            path_text = str((entry or {}).get("journal_path") or "").strip()
            if not path_text:
                continue
            path = Path(path_text)
            if not path.is_file():
                # Stale registration (e.g. process died while creating the file).
                continue

            try:
                payload = load_cycle_journal(path)
            except Exception as exc:
                # A corrupt active journal is itself a recovery condition. Keep
                # it indexed and surface it rather than deleting evidence.
                retained_entries.append(dict(entry))
                interrupted.append({
                    "journal_path": str(path),
                    "cycle_id": (entry or {}).get("cycle_id"),
                    "sku_name": (entry or {}).get("sku_name"),
                    "barcode": (entry or {}).get("barcode"),
                    "state": "CORRUPT_JOURNAL",
                    "last_state_before_interruption": "UNKNOWN",
                    "error": f"Journal could not be read: {exc}",
                    "plc_result_sent": False,
                    "db_finalized": False,
                })
                continue

            state = str(payload.get("state") or "")
            if state in TERMINAL_STATES:
                continue

            if state != STATE_INTERRUPTED:
                previous = state or "UNKNOWN"
                payload["last_state_before_interruption"] = previous
                payload["recovery_detected_at"] = _now_iso()
                payload["state"] = STATE_INTERRUPTED
                payload["terminal"] = False
                payload["updated_at"] = _now_iso()
                _append_history(
                    payload,
                    STATE_INTERRUPTED,
                    {
                        "reason": "application_restart_detected",
                        "last_state": previous,
                    },
                )
                _atomic_write_json(path, payload)

            retained_entries.append(dict(entry))
            interrupted.append(_interruption_record(payload, path))

        index["journals"] = retained_entries
        _write_active_index(media_root, index)
        interrupted.sort(
            key=lambda item: str(item.get("updated_at") or ""),
            reverse=True,
        )
        return interrupted


def acknowledge_interrupted_cycles(
    records: Iterable[Mapping[str, Any]],
    *,
    operator: str,
) -> int:
    acknowledged = 0
    for record in records:
        path = str(record.get("journal_path") or "").strip()
        if not path or not Path(path).is_file():
            continue
        try:
            update_cycle_journal(
                path,
                STATE_INTERRUPTED_ACKNOWLEDGED,
                details={
                    "operator": str(operator or "unknown"),
                    "action": "manual_recovery_acknowledgement",
                },
                fields={
                    "recovery_acknowledged": True,
                    "recovery_acknowledged_by": str(operator or "unknown"),
                    "recovery_acknowledged_at": _now_iso(),
                },
            )
            acknowledged += 1
        except Exception:
            continue
    return acknowledged


def format_interrupted_cycles(records: Iterable[Mapping[str, Any]], limit: int = 8) -> str:
    items = list(records)
    lines = [
        f"{len(items)} interrupted inspection(s) require operator review.",
        "",
    ]
    for record in items[: max(1, int(limit))]:
        last_state = (
            record.get("last_state_before_interruption")
            or record.get("state")
            or "UNKNOWN"
        )
        lines.append(
            f"• {record.get('sku_name') or '-'} | "
            f"Barcode {record.get('barcode') or '-'} | "
            f"{record.get('cycle_id') or '-'} | Last stage: {last_state} | "
            f"PLC result sent: {'YES' if record.get('plc_result_sent') else 'NO'}"
        )
    if len(items) > limit:
        lines.append(f"• ... and {len(items) - limit} more")
    lines.extend([
        "",
        "Apollo will not automatically resume, re-send a PLC result, or finalize "
        "these cycles. The tyre(s) must be reviewed/reinspected according to the "
        "production procedure.",
    ])
    return "\n".join(lines)
