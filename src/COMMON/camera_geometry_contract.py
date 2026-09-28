"""Hardware-independent 4K Lucid camera geometry/profile validation.

AP-021 keeps geometry safety separate from Arena SDK access so SKU camera
profiles can be validated before a device stream is opened.

Apollo production contract for this deployment:
- all production Lucid cameras use the 4K geometry path,
- maximum configured width is 4096 pixels,
- camera_height/height describe one acquired frame/chunk,
- final_height describes the stitched production image,
- normal stitched capture permits a partial final chunk, therefore final_height
  does not need to be an exact multiple of camera_height,
- direct-full-frame roles, when explicitly requested by the runtime, require
  final_height == camera_height,
- when line-rate is explicitly enabled and a line-rate value is present, that
  value must be positive.

No 2K/legacy-camera capability logic is part of this AP-021 contract.
This module imports no Arena, PyQt, PLC or Torch code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, List

from src.COMMON.camera_role_mapping import (
    CAMERA_ROLE_ORDER,
    normalise_camera_role_name,
)

PRODUCTION_4K_MAX_WIDTH = 4096


def _as_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value if value is not None else "").strip().lower()
    if not text:
        return bool(default)
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def _as_int(value: object, field_name: str, errors: List[str]) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        errors.append(f"{field_name} must be an integer, got {value!r}.")
        return None


def _as_float(value: object, field_name: str, errors: List[str]) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        errors.append(f"{field_name} must be numeric, got {value!r}.")
        return None


def camera_geometry_capability(serial: object) -> Dict[str, object]:
    """Return the fixed production 4K capability used by this deployment."""
    return {
        "serial": str(serial or "").strip(),
        "family": "4K",
        "max_width": PRODUCTION_4K_MAX_WIDTH,
        "supports_line_rate": True,
    }


def validate_camera_geometry_settings(
    role: object,
    settings: Mapping[str, object],
    *,
    project_root: Optional[Path] = None,
    direct_full_frame: bool = False,
    environ: Optional[Mapping[str, str]] = None,
    file_values: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Validate one logical-role 4K camera profile without opening hardware.

    project_root/environ/file_values are intentionally accepted for API
    compatibility with the earlier AP-021 draft and current call sites, but the
    4K-only contract does not use any legacy-camera environment list.
    """
    del project_root, environ, file_values

    role_name = normalise_camera_role_name(role)
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(settings, Mapping):
        return {
            "valid": False,
            "role": role_name,
            "errors": [f"Camera role {role_name!r} settings must be an object."],
            "warnings": [],
        }

    enabled = _as_bool(settings.get("enabled", True), True)
    serial = str(settings.get("serial", "")).strip()
    capability = camera_geometry_capability(serial)

    if not enabled:
        return {
            "valid": True,
            "role": role_name,
            "enabled": False,
            "serial": serial,
            "capability": capability,
            "errors": [],
            "warnings": [f"Camera role {role_name} is disabled; geometry checks skipped."],
        }

    if not serial:
        errors.append(f"Camera role {role_name} has no serial.")

    # Backward compatibility: older profile fixtures may contain only serial +
    # exposure/gain. AP-021 validates geometry that is explicitly present;
    # absent fields continue to use the existing runtime defaults/readback.
    has_width = "width" in settings
    has_camera_height = "camera_height" in settings or "height" in settings
    has_final_height = "final_height" in settings
    has_line_rate_enable = "acquisition_line_rate_enable" in settings
    has_line_rate = "acquisition_line_rate" in settings

    width = (
        _as_int(settings.get("width"), f"{role_name}.width", errors)
        if has_width else None
    )
    camera_height_raw = settings.get("camera_height", settings.get("height"))
    camera_height = (
        _as_int(camera_height_raw, f"{role_name}.camera_height", errors)
        if has_camera_height else None
    )
    final_height = (
        _as_int(settings.get("final_height"), f"{role_name}.final_height", errors)
        if has_final_height else None
    )

    if "camera_height" in settings and "height" in settings:
        height_alias = _as_int(settings.get("height"), f"{role_name}.height", errors)
        if camera_height is not None and height_alias is not None and camera_height != height_alias:
            errors.append(
                f"{role_name} has conflicting camera_height/height values "
                f"({camera_height} != {height_alias})."
            )

    if width is not None:
        if width <= 0:
            errors.append(f"{role_name}.width must be > 0, got {width}.")
        if width > PRODUCTION_4K_MAX_WIDTH:
            errors.append(
                f"{role_name}.width={width} exceeds 4K capability "
                f"max_width={PRODUCTION_4K_MAX_WIDTH} for serial={serial or '-'} ."
            )

    if camera_height is not None and camera_height <= 0:
        errors.append(f"{role_name}.camera_height must be > 0, got {camera_height}.")
    if final_height is not None and final_height <= 0:
        errors.append(f"{role_name}.final_height must be > 0, got {final_height}.")

    if camera_height is not None and final_height is not None:
        if final_height < camera_height:
            errors.append(
                f"{role_name}.final_height={final_height} cannot be smaller than "
                f"camera_height={camera_height}."
            )
        if direct_full_frame and final_height != camera_height:
            errors.append(
                f"{role_name} direct-full-frame mode requires final_height == "
                f"camera_height ({final_height} != {camera_height})."
            )
    elif direct_full_frame and (has_camera_height or has_final_height):
        warnings.append(
            f"{role_name} direct-full-frame equality could not be fully checked because "
            "camera_height or final_height is absent; runtime defaults/readback remain active."
        )

    line_rate_enabled = (
        _as_bool(settings.get("acquisition_line_rate_enable"), True)
        if has_line_rate_enable else None
    )
    line_rate = (
        _as_float(
            settings.get("acquisition_line_rate") or 0.0,
            f"{role_name}.acquisition_line_rate",
            errors,
        )
        if has_line_rate else None
    )

    if line_rate_enabled is True and line_rate is not None and line_rate <= 0:
        errors.append(
            f"{role_name}.acquisition_line_rate must be > 0 when line-rate is enabled."
        )

    return {
        "valid": not errors,
        "role": role_name,
        "enabled": enabled,
        "serial": serial,
        "capability": capability,
        "width": width,
        "camera_height": camera_height,
        "final_height": final_height,
        "direct_full_frame": bool(direct_full_frame),
        "line_rate_enabled": line_rate_enabled,
        "line_rate": line_rate,
        "errors": errors,
        "warnings": warnings,
    }


def validate_camera_profile_geometry(
    cameras: Mapping[str, object],
    *,
    project_root: Optional[Path] = None,
    require_all_roles: bool = True,
    direct_full_frame_roles: Optional[Iterable[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    file_values: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Validate all logical camera-role geometry entries in a SKU profile."""
    errors: List[str] = []
    warnings: List[str] = []
    normalized: Dict[str, Mapping[str, object]] = {}

    for raw_role, raw_settings in (cameras or {}).items():
        role = normalise_camera_role_name(raw_role)
        if role not in CAMERA_ROLE_ORDER:
            warnings.append(f"Unknown camera profile role ignored for geometry validation: {raw_role}")
            continue
        if not isinstance(raw_settings, Mapping):
            errors.append(f"Camera role {raw_role!r} settings must be an object.")
            continue
        if role in normalized:
            errors.append(f"Camera profile contains duplicate geometry role {role}.")
            continue
        normalized[role] = raw_settings

    if require_all_roles:
        for role in CAMERA_ROLE_ORDER:
            if role not in normalized:
                errors.append(f"Camera profile is missing required geometry role {role}.")

    direct_roles = {
        normalise_camera_role_name(role)
        for role in (direct_full_frame_roles or [])
    }
    role_results: Dict[str, Dict[str, object]] = {}
    for role, settings in normalized.items():
        result = validate_camera_geometry_settings(
            role,
            settings,
            project_root=project_root,
            direct_full_frame=role in direct_roles,
            environ=environ,
            file_values=file_values,
        )
        role_results[role] = result
        errors.extend(result.get("errors", []))
        warnings.extend(result.get("warnings", []))

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "roles": role_results,
    }


def format_camera_geometry_validation(result: Mapping[str, object]) -> str:
    if bool(result.get("valid", False)):
        return "camera geometry profile valid"
    errors = [str(item) for item in (result.get("errors") or [])]
    return "; ".join(errors) if errors else "camera geometry profile invalid"
