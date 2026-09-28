from __future__ import annotations

"""Fail-closed validation of a loaded Apollo PatchCore SKU bundle.

The preflight is intentionally SDK-free: it performs no camera/PLC/laser I/O and
never reloads an AI model.  It inspects the runtime objects that were already
constructed by ``cycle_engine.build_all_runtimes``.  Successful construction of
those runtime objects is the proof that the PatchCore scorer/model and any fast-R
recipe/template loader completed successfully.
"""

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence


AI_BUNDLE_PREFLIGHT_SCHEMA_VERSION = 1
SIDEWALL_SIDES = {"sidewall1", "sidewall2"}
OFFSET_SIDES = {"innerwall", "tread", "bead"}


class AIBundlePreflightError(RuntimeError):
    """Raised when a selected SKU is not safe to arm for Live inspection."""


def _normalise_side(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _finite_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except Exception:
        return None
    return number if math.isfinite(number) else None


def _check_nonempty_file(
    path_value: Any,
    *,
    label: str,
    errors: list[str],
) -> Dict[str, Any]:
    info: Dict[str, Any] = {"label": label, "path": str(path_value or ""), "size_bytes": 0}
    if path_value is None or not str(path_value).strip():
        errors.append(f"{label} path is missing")
        return info

    path = Path(path_value)
    if not path.is_file():
        errors.append(f"{label} not found: {path}")
        return info

    try:
        size = int(path.stat().st_size)
    except Exception as error:
        errors.append(f"{label} cannot be stat'ed: {path}: {error}")
        return info

    info["size_bytes"] = size
    if size <= 0:
        errors.append(f"{label} is empty: {path}")
    return info


def validate_loaded_ai_bundle(
    runtimes: Mapping[str, Any],
    *,
    sku_name: str,
    sides: Sequence[str],
) -> Dict[str, Any]:
    """Validate the exact loaded runtime bundle that Live will use.

    This function assumes model construction has already happened.  It therefore
    verifies the loaded scorer/runtime objects plus the resolved artifact files,
    threshold/calibration values, fast-R state and processing geometry.
    """
    errors: list[str] = []
    warnings: list[str] = []
    expected_sides = list(dict.fromkeys(_normalise_side(side) for side in sides if str(side).strip()))
    sku = str(sku_name or "").strip()

    if not isinstance(runtimes, Mapping):
        raise AIBundlePreflightError("AI runtime bundle is not a mapping")

    if not bool(runtimes.get("configured")):
        errors.append("AI runtime bundle is not marked configured")

    runtime_sku = str(runtimes.get("sku_name") or "").strip()
    if runtime_sku != sku:
        errors.append(f"Loaded SKU mismatch: expected={sku!r}, runtime={runtime_sku!r}")

    runtime_sides = [_normalise_side(side) for side in (runtimes.get("sides") or [])]
    missing_declared = [side for side in expected_sides if side not in runtime_sides]
    if missing_declared:
        errors.append("Runtime bundle does not declare required side(s): " + ", ".join(missing_declared))

    side_runtimes = runtimes.get("side_runtimes")
    if not isinstance(side_runtimes, Mapping):
        errors.append("AI runtime bundle has no side_runtimes mapping")
        side_runtimes = {}

    side_reports: Dict[str, Dict[str, Any]] = {}

    for side in expected_sides:
        side_errors: list[str] = []
        runtime = side_runtimes.get(side)
        report: Dict[str, Any] = {"side": side, "valid": False, "artifacts": {}}
        side_reports[side] = report

        if runtime is None:
            side_errors.append(f"No loaded runtime for {side}")
            report["errors"] = side_errors
            errors.extend(side_errors)
            continue

        runtime_side = _normalise_side(getattr(runtime, "side_name", side))
        if runtime_side != side:
            side_errors.append(
                f"Runtime side mismatch for {side}: runtime.side_name={runtime_side!r}"
            )

        runtime_side_sku = str(getattr(runtime, "sku_name", sku) or "").strip()
        if runtime_side_sku != sku:
            side_errors.append(
                f"Runtime SKU mismatch for {side}: expected={sku!r}, runtime={runtime_side_sku!r}"
            )

        scorer = getattr(runtime, "scorer", None)
        if scorer is None:
            side_errors.append(f"PatchCore scorer is not loaded for {side}")
        else:
            report["scorer_loaded"] = True
            report["device"] = str(getattr(scorer, "device", getattr(runtime, "device_name", "")))

        artifacts = getattr(runtime, "artifacts", None)
        if artifacts is None:
            side_errors.append(f"Resolved artifact set is missing for {side}")
        else:
            threshold_value = _finite_number(getattr(artifacts, "threshold", None))
            report["threshold"] = threshold_value
            if threshold_value is None:
                side_errors.append(f"Threshold is not a finite number for {side}")
            elif threshold_value < 0:
                side_errors.append(f"Threshold must be >= 0 for {side}, got {threshold_value}")

            report["artifacts"]["threshold"] = _check_nonempty_file(
                getattr(artifacts, "threshold_path", None),
                label=f"{side} threshold JSON",
                errors=side_errors,
            )
            report["artifacts"]["model"] = _check_nonempty_file(
                getattr(artifacts, "model_path", None),
                label=f"{side} PatchCore model",
                errors=side_errors,
            )

            if side in SIDEWALL_SIDES:
                report["artifacts"]["template"] = _check_nonempty_file(
                    getattr(artifacts, "template_path", None),
                    label=f"{side} R template",
                    errors=side_errors,
                )
                template = getattr(runtime, "r_template", None)
                if template is None or getattr(template, "size", 0) <= 0:
                    side_errors.append(f"R template was not loaded successfully for {side}")

                method = str(getattr(runtime, "r_detection_method", "")).strip().lower()
                report["r_detection_method"] = method
                if method == "fast":
                    report["artifacts"]["r_recipe"] = _check_nonempty_file(
                        getattr(artifacts, "r_recipe_path", None),
                        label=f"{side} fast R recipe",
                        errors=side_errors,
                    )
                    if getattr(runtime, "fast_r_recipe", None) is None:
                        side_errors.append(f"Fast R recipe was not loaded successfully for {side}")

            if side in OFFSET_SIDES:
                report["artifacts"]["calibration"] = _check_nonempty_file(
                    getattr(artifacts, "calibration_path", None),
                    label=f"{side} offset calibration",
                    errors=side_errors,
                )
                calibration = getattr(artifacts, "calibration_metadata", None)
                if not isinstance(calibration, Mapping):
                    side_errors.append(f"Offset calibration JSON is not an object for {side}")
                else:
                    offset_ratio = _finite_number(calibration.get("offset_ratio"))
                    if offset_ratio is None:
                        side_errors.append(f"offset_ratio must be finite for {side}")
                    one_rev = _finite_number(
                        calibration.get("one_rev_target_px", calibration.get("one_rev_tread_px"))
                    )
                    if one_rev is None or one_rev <= 0:
                        side_errors.append(
                            f"one_rev_target_px/one_rev_tread_px must be > 0 for {side}"
                        )
                    report["offset_ratio"] = offset_ratio
                    report["one_rev_target_px"] = one_rev

        for attr in (
            "resize_width",
            "resize_height",
            "patch_width",
            "patch_height",
            "patch_stride_x",
            "patch_stride_y",
        ):
            value = getattr(runtime, attr, None)
            number = _finite_number(value)
            report[attr] = number
            if number is None or number <= 0:
                side_errors.append(f"{attr} must be > 0 for {side}, got {value!r}")

        if (
            report.get("patch_width")
            and report.get("resize_width")
            and report["patch_width"] > report["resize_width"]
        ):
            side_errors.append(
                f"patch_width exceeds prepared width for {side}: "
                f"{report['patch_width']} > {report['resize_width']}"
            )
        if (
            report.get("patch_height")
            and report.get("resize_height")
            and report["patch_height"] > report["resize_height"]
        ):
            side_errors.append(
                f"patch_height exceeds prepared height for {side}: "
                f"{report['patch_height']} > {report['resize_height']}"
            )

        report["errors"] = side_errors
        report["valid"] = not side_errors
        errors.extend(side_errors)

    return {
        "schema_version": AI_BUNDLE_PREFLIGHT_SCHEMA_VERSION,
        "valid": not errors,
        "sku_name": sku,
        "expected_sides": expected_sides,
        "runtime_sides": runtime_sides,
        "device": str(runtimes.get("device") or ""),
        "errors": errors,
        "warnings": warnings,
        "sides": side_reports,
    }


def format_ai_bundle_preflight(report: Mapping[str, Any]) -> str:
    status = "PASS" if report.get("valid") else "FAIL"
    sides = ",".join(str(side) for side in report.get("expected_sides", [])) or "-"
    errors = list(report.get("errors") or [])
    suffix = "" if not errors else " | " + "; ".join(str(item) for item in errors)
    return f"status={status} | sku={report.get('sku_name', '-')} | sides={sides}{suffix}"


def assert_loaded_ai_bundle_ready(
    runtimes: Mapping[str, Any],
    *,
    sku_name: str,
    sides: Sequence[str],
) -> Dict[str, Any]:
    report = validate_loaded_ai_bundle(runtimes, sku_name=sku_name, sides=sides)
    if not report.get("valid"):
        raise AIBundlePreflightError(
            "AI bundle preflight failed: " + "; ".join(report.get("errors") or ["unknown error"])
        )
    return report


__all__ = [
    "AI_BUNDLE_PREFLIGHT_SCHEMA_VERSION",
    "AIBundlePreflightError",
    "validate_loaded_ai_bundle",
    "assert_loaded_ai_bundle_ready",
    "format_ai_bundle_preflight",
]
