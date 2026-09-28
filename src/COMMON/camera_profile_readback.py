"""Pure camera profile readback validation helpers for AP-020.

This module intentionally has no Arena/PyQt/Torch imports so its comparison
contract can be unit-tested on a development PC without production hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable


@dataclass(frozen=True)
class ReadbackTolerance:
    abs_tol: float = 0.0
    rel_tol: float = 0.0


def _norm_text(value: Any) -> str:
    return str(value if value is not None else "").strip().lower()


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return _norm_text(value) in {"1", "true", "yes", "on"}


def _to_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric camera readback")
    return float(value)


def _numeric_match(expected: Any, actual: Any, tolerance: ReadbackTolerance) -> tuple[bool, float | None]:
    try:
        exp = _to_float(expected)
        act = _to_float(actual)
    except (TypeError, ValueError):
        return False, None
    delta = abs(act - exp)
    allowed = max(float(tolerance.abs_tol), abs(exp) * float(tolerance.rel_tol))
    return delta <= allowed, delta


def validate_camera_profile_readback(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    *,
    line_rate_required: bool = True,
    trigger_required: bool = True,
    tolerances: Dict[str, ReadbackTolerance] | None = None,
) -> Dict[str, Any]:
    """Compare critical camera nodes against requested/applied settings.

    Required critical fields:
      width, height, pixel_format, acquisition_mode,
      exposure_time, gain,
      trigger_selector, trigger_source, trigger_activation, trigger_mode.

    When ``line_rate_required`` is true, acquisition_line_rate_enable and
    acquisition_line_rate are also required and validated.
    """
    tolerances = dict(tolerances or {})
    defaults = {
        "exposure_time": ReadbackTolerance(abs_tol=2.0, rel_tol=0.01),
        "gain": ReadbackTolerance(abs_tol=0.05, rel_tol=0.01),
        "acquisition_line_rate": ReadbackTolerance(abs_tol=1.0, rel_tol=0.005),
    }
    for key, value in defaults.items():
        tolerances.setdefault(key, value)

    exact_int = ("width", "height")
    exact_text = [
        "pixel_format",
        "acquisition_mode",
    ]
    if trigger_required:
        exact_text.extend([
            "trigger_selector",
            "trigger_source",
            "trigger_activation",
            "trigger_mode",
        ])
    else:
        exact_text.append("trigger_mode")
    numeric = ("exposure_time", "gain")

    checks = []
    errors = []

    def add(field: str, ok: bool, *, delta: float | None = None, note: str = "") -> None:
        item = {
            "field": field,
            "expected": expected.get(field),
            "actual": actual.get(field),
            "ok": bool(ok),
            "delta": delta,
            "note": note,
        }
        checks.append(item)
        if not ok:
            errors.append(
                f"{field}: expected={expected.get(field)!r} actual={actual.get(field)!r}"
                + (f" ({note})" if note else "")
            )

    for field in exact_int:
        try:
            ok = int(float(actual.get(field))) == int(float(expected.get(field)))
        except (TypeError, ValueError):
            ok = False
        add(field, ok)

    for field in exact_text:
        add(field, _norm_text(actual.get(field)) == _norm_text(expected.get(field)))

    for field in numeric:
        ok, delta = _numeric_match(expected.get(field), actual.get(field), tolerances[field])
        add(field, ok, delta=delta, note=f"tol={asdict(tolerances[field])}")

    add(
        "acquisition_line_rate_enable",
        _to_bool(actual.get("acquisition_line_rate_enable"))
        == _to_bool(expected.get("acquisition_line_rate_enable")),
    )
    if line_rate_required:
        ok, delta = _numeric_match(
            expected.get("acquisition_line_rate"),
            actual.get("acquisition_line_rate"),
            tolerances["acquisition_line_rate"],
        )
        add(
            "acquisition_line_rate",
            ok,
            delta=delta,
            note=f"tol={asdict(tolerances['acquisition_line_rate'])}",
        )

    return {
        "valid": not errors,
        "errors": errors,
        "checks": checks,
        "expected": dict(expected),
        "actual": dict(actual),
        "line_rate_required": bool(line_rate_required),
        "trigger_required": bool(trigger_required),
    }


def format_camera_profile_readback_summary(summary: Dict[str, Any]) -> str:
    status = "PASS" if summary.get("valid") else "FAIL"
    failed = [item.get("field") for item in summary.get("checks", []) if not item.get("ok")]
    return f"status={status}" + (f" failed={','.join(str(x) for x in failed)}" if failed else "")
