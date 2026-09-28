"""Apollo software-FFC provenance helpers (AP-022).

This module is intentionally hardware-independent.  It does not change or
implement the FFC correction mathematics.  It only fingerprints the existing
runtime-generated gain vector/configuration and writes a compact JSONL record
that can be tied back to SKU, cycle, logical role and physical camera serial.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np


FFC_PROVENANCE_SCHEMA_VERSION = "1.0"
FFC_ALGORITHM_ID = "apollo-software-ffc-column-mean-v1"
FFC_SOURCE_MODE = "runtime_dynamic_from_capture"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def canonical_ffc_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the stable subset that changes the existing software-FFC result."""
    return {
        "enabled": bool(config.get("enabled", False)),
        "target_mode": str(config.get("target_mode", "")).strip().upper(),
        "gain_min": float(config.get("gain_min", 0.0)),
        "gain_max": float(config.get("gain_max", 0.0)),
        "row_block": int(config.get("row_block", 0)),
    }


def _sha256_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fingerprint_ffc_config(config: Mapping[str, Any]) -> str:
    return _sha256_json(canonical_ffc_config(config))


def fingerprint_ffc_gain_vector(gain_values: Sequence[float]) -> str:
    """Fingerprint the compact per-column gain vector, not the full tyre image.

    A 4K gain vector is ~16 KB as float32, so this adds negligible work compared
    with hashing a stitched 4K x tens-of-thousands-of-lines image.
    """
    array = np.asarray(gain_values, dtype="<f4")
    if array.ndim != 1:
        array = array.reshape(-1)
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(int(array.size)).encode("ascii"))
    digest.update(b"|")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def build_ffc_provenance_record(
    *,
    sku: str,
    cycle_index: int,
    role: str,
    camera_serial: str,
    config: Mapping[str, Any],
    image_shape: Sequence[int],
    image_dtype: str,
    stats: Mapping[str, Any],
    gain_sha256: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    canonical_config = canonical_ffc_config(config)
    enabled = bool(canonical_config["enabled"])
    stats_safe = _json_safe(dict(stats))

    if gain_sha256 is None:
        gain_sha256 = stats_safe.get("gain_sha256") if isinstance(stats_safe, dict) else None

    record: Dict[str, Any] = {
        "schema_version": FFC_PROVENANCE_SCHEMA_VERSION,
        "algorithm_id": FFC_ALGORITHM_ID,
        "source_mode": FFC_SOURCE_MODE,
        "timestamp": timestamp or datetime.now().isoformat(timespec="milliseconds"),
        "sku": str(sku or "-").strip() or "-",
        "cycle_index": int(cycle_index),
        "role": str(role or "").strip().lower(),
        "camera_serial": str(camera_serial or "").strip(),
        "enabled": enabled,
        "image": {
            "shape": [int(v) for v in image_shape],
            "dtype": str(image_dtype),
        },
        "config": canonical_config,
        "config_sha256": fingerprint_ffc_config(canonical_config),
        "gain_sha256": str(gain_sha256 or "") if enabled else None,
        "stats": stats_safe,
        "persistent_calibration_asset": None,
        "persistent_calibration_asset_status": "not_used_by_current_live_software_ffc",
    }

    identity_payload = {
        "schema_version": record["schema_version"],
        "algorithm_id": record["algorithm_id"],
        "source_mode": record["source_mode"],
        "sku": record["sku"],
        "cycle_index": record["cycle_index"],
        "role": record["role"],
        "camera_serial": record["camera_serial"],
        "config_sha256": record["config_sha256"],
        "gain_sha256": record["gain_sha256"],
        "image": record["image"],
    }
    record["provenance_id"] = _sha256_json(identity_payload)
    return record


def validate_ffc_provenance_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    errors = []
    required_text = ("algorithm_id", "source_mode", "role", "camera_serial", "config_sha256", "provenance_id")
    for key in required_text:
        if not str(record.get(key, "")).strip():
            errors.append(f"missing {key}")

    if str(record.get("schema_version", "")) != FFC_PROVENANCE_SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    try:
        if int(record.get("cycle_index", 0)) <= 0:
            errors.append("cycle_index must be > 0")
    except Exception:
        errors.append("cycle_index must be an integer")

    image = record.get("image")
    if not isinstance(image, Mapping) or len(image.get("shape", [])) != 2:
        errors.append("image.shape must contain [height, width]")

    enabled = bool(record.get("enabled", False))
    gain_sha = record.get("gain_sha256")
    if enabled and len(str(gain_sha or "")) != 64:
        errors.append("enabled FFC requires a 64-character gain_sha256")

    for key in ("config_sha256", "provenance_id"):
        value = str(record.get(key, ""))
        if value and len(value) != 64:
            errors.append(f"{key} must be a 64-character SHA-256")

    return {"valid": not errors, "errors": errors}


def append_ffc_provenance_jsonl(path: Path, record: Mapping[str, Any]) -> Path:
    """Append one validated provenance record and flush it to disk."""
    check = validate_ffc_provenance_record(record)
    if not check["valid"]:
        raise ValueError("Invalid FFC provenance record: " + "; ".join(check["errors"]))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(dict(record)), ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
    return path


__all__ = [
    "FFC_PROVENANCE_SCHEMA_VERSION",
    "FFC_ALGORITHM_ID",
    "FFC_SOURCE_MODE",
    "canonical_ffc_config",
    "fingerprint_ffc_config",
    "fingerprint_ffc_gain_vector",
    "build_ffc_provenance_record",
    "validate_ffc_provenance_record",
    "append_ffc_provenance_jsonl",
]
