from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Mapping, Optional


SLA_SCHEMA_VERSION = 1

# No numeric SLA limits are hard-coded. A rule exists only when at least one
# corresponding environment threshold is explicitly configured.
_RULE_DEFS = {
    "capture_total": {
        "warn_env": "APOLLO_TIMING_SLA_CAPTURE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_CAPTURE_BREACH_SEC",
        "label": "Capture after trigger",
        "source": "overall.capture_after_trigger_sec",
    },
    "camera_side": {
        "warn_env": "APOLLO_TIMING_SLA_CAMERA_SIDE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_CAMERA_SIDE_BREACH_SEC",
        "label": "Per-side camera capture",
        "source": "camera.<side>.camera_capture_sec",
    },
    "ffc_total": {
        "warn_env": "APOLLO_TIMING_SLA_FFC_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_FFC_BREACH_SEC",
        "label": "Software FFC total",
        "source": "camera.ffc_total_sec",
    },
    "ffc_side": {
        "warn_env": "APOLLO_TIMING_SLA_FFC_SIDE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_FFC_SIDE_BREACH_SEC",
        "label": "Per-side software FFC",
        "source": "camera.<side>.ffc_sec",
    },
    "image_save_total": {
        "warn_env": "APOLLO_TIMING_SLA_IMAGE_SAVE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_IMAGE_SAVE_BREACH_SEC",
        "label": "Image save total",
        "source": "overall.image_save_sec",
    },
    "image_save_side": {
        "warn_env": "APOLLO_TIMING_SLA_IMAGE_SAVE_SIDE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_IMAGE_SAVE_SIDE_BREACH_SEC",
        "label": "Per-side image save",
        "source": "save.<side>.image_save_sec",
    },
    "inspection_pipeline": {
        "warn_env": "APOLLO_TIMING_SLA_PIPELINE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_PIPELINE_BREACH_SEC",
        "label": "Inspection pipeline",
        "source": "overall.inspection_pipeline_sec",
    },
    "ai_side": {
        "warn_env": "APOLLO_TIMING_SLA_AI_SIDE_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_AI_SIDE_BREACH_SEC",
        "label": "Per-side AI",
        "source": "ai.<side>.total_sec",
    },
    "camera_ready_wait": {
        "warn_env": "APOLLO_TIMING_SLA_CAMERA_READY_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_CAMERA_READY_BREACH_SEC",
        "label": "Next-cycle camera ready boundary wait",
        "source": "overall.next_cycle_ready_boundary_wait_sec",
    },
    "laser_wait": {
        "warn_env": "APOLLO_TIMING_SLA_LASER_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_LASER_BREACH_SEC",
        "label": "Laser boundary wait",
        "source": "overall.laser_boundary_wait_sec",
    },
    "total_cycle": {
        "warn_env": "APOLLO_TIMING_SLA_TOTAL_WARN_SEC",
        "breach_env": "APOLLO_TIMING_SLA_TOTAL_BREACH_SEC",
        "label": "Total cycle from BEAD trigger",
        "source": "overall.total_cycle_from_trigger_sec",
    },
}


def _bool(value: Any, default: bool = False) -> bool:
    if value is None or str(value).strip() == "":
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "on", "y")


def _optional_float(value: Any) -> Optional[float]:
    if value is None or str(value).strip() == "":
        return None
    number = float(value)
    if number < 0:
        raise ValueError(f"SLA threshold must be >= 0, got {number}")
    return number


def load_timing_sla_config(
    env: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load AP-023 timing-SLA configuration.

    Numeric limits are intentionally absent by default. This prevents Apollo
    from inventing a production SLA. Engineering must explicitly enable the
    monitor and configure the required thresholds after observing production.
    """
    source = os.environ if env is None else env
    enabled = _bool(source.get("APOLLO_TIMING_SLA_ENABLED"), False)
    rules: Dict[str, Dict[str, Optional[float]]] = {}
    errors = []

    for rule_name, definition in _RULE_DEFS.items():
        try:
            warn_sec = _optional_float(source.get(definition["warn_env"]))
            breach_sec = _optional_float(source.get(definition["breach_env"]))
            if warn_sec is None and breach_sec is None:
                continue
            if (
                warn_sec is not None
                and breach_sec is not None
                and breach_sec < warn_sec
            ):
                raise ValueError(
                    f"{definition['breach_env']} ({breach_sec}) must be >= "
                    f"{definition['warn_env']} ({warn_sec})"
                )
            rules[rule_name] = {
                "warn_sec": warn_sec,
                "breach_sec": breach_sec,
            }
        except Exception as error:
            errors.append(f"{rule_name}: {error}")

    canonical = {
        "schema_version": SLA_SCHEMA_VERSION,
        "enabled": bool(enabled),
        "rules": rules,
    }
    config_sha = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    canonical["config_sha256"] = config_sha
    canonical["errors"] = errors
    return canonical


def _number(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def _metric(
    rule: str,
    metric: str,
    scope: str,
    duration: Any,
    label: str,
) -> Optional[Dict[str, Any]]:
    number = _number(duration)
    if number is None:
        return None
    return {
        "rule": rule,
        "metric": metric,
        "scope": scope,
        "label": label,
        "duration_sec": number,
    }


def collect_cycle_timing_metrics(
    *,
    overall: Optional[Mapping[str, Any]] = None,
    camera_timing: Optional[Mapping[str, Any]] = None,
    image_save_timing: Optional[Mapping[str, Any]] = None,
    ai_result: Optional[Mapping[str, Any]] = None,
) -> list[Dict[str, Any]]:
    """Flatten the existing Apollo timing structures into SLA-ready metrics."""
    overall = dict(overall or {})
    camera = dict(camera_timing or {})
    saves = dict(image_save_timing or {})
    result = dict(ai_result or {})

    metrics: list[Dict[str, Any]] = []

    fixed = [
        ("capture_total", "overall.capture_after_trigger_sec",
         overall.get("capture_after_trigger_sec"), "all"),
        ("ffc_total", "camera.ffc_total_sec",
         camera.get("ffc_total_sec"), "all"),
        ("image_save_total", "overall.image_save_sec",
         overall.get("image_save_sec"), "all"),
        ("inspection_pipeline", "overall.inspection_pipeline_sec",
         overall.get("inspection_pipeline_sec"), "all"),
        ("camera_ready_wait", "overall.next_cycle_ready_boundary_wait_sec",
         overall.get("next_cycle_ready_boundary_wait_sec"), "all"),
        ("laser_wait", "overall.laser_boundary_wait_sec",
         overall.get("laser_boundary_wait_sec"), "all"),
        ("total_cycle", "overall.total_cycle_from_trigger_sec",
         overall.get("total_cycle_from_trigger_sec"), "all"),
    ]
    for rule, metric_name, value, scope in fixed:
        item = _metric(
            rule,
            metric_name,
            scope,
            value,
            _RULE_DEFS[rule]["label"],
        )
        if item:
            metrics.append(item)

    for side, side_timing_raw in dict(camera.get("sides") or {}).items():
        side_timing = dict(side_timing_raw or {})
        item = _metric(
            "camera_side",
            f"camera.{side}.camera_capture_sec",
            str(side),
            side_timing.get("camera_capture_sec"),
            _RULE_DEFS["camera_side"]["label"],
        )
        if item:
            metrics.append(item)
        item = _metric(
            "ffc_side",
            f"camera.{side}.ffc_sec",
            str(side),
            side_timing.get("ffc_sec"),
            _RULE_DEFS["ffc_side"]["label"],
        )
        if item:
            metrics.append(item)

    for side, save_raw in saves.items():
        save_info = dict(save_raw or {})
        item = _metric(
            "image_save_side",
            f"save.{side}.image_save_sec",
            str(side),
            save_info.get("duration_sec"),
            _RULE_DEFS["image_save_side"]["label"],
        )
        if item:
            metrics.append(item)

    for side, side_result_raw in dict(result.get("side_results") or {}).items():
        side_result = dict(side_result_raw or {})
        total = _number(side_result.get("total_time"))
        stage_timings = dict(side_result.get("stage_timings") or {})
        if total is None:
            total = _number(stage_timings.get("total_ai_side_sec"))
        if total is None and stage_timings:
            stage_values = []
            for stage_name, stage_value in stage_timings.items():
                # Avoid summing a total together with its component stages.
                if "total" in str(stage_name).lower():
                    continue
                number = _number(stage_value)
                if number is not None:
                    stage_values.append(number)
            if stage_values:
                total = sum(stage_values)
        item = _metric(
            "ai_side",
            f"ai.{side}.total_sec",
            str(side),
            total,
            _RULE_DEFS["ai_side"]["label"],
        )
        if item:
            metrics.append(item)

    return metrics


def _classify(
    duration_sec: float,
    warn_sec: Optional[float],
    breach_sec: Optional[float],
) -> str:
    if breach_sec is not None and duration_sec > breach_sec:
        return "BREACH"
    if warn_sec is not None and duration_sec > warn_sec:
        return "WARN"
    return "PASS"


def evaluate_cycle_timing_sla(
    *,
    config: Mapping[str, Any],
    overall: Optional[Mapping[str, Any]] = None,
    camera_timing: Optional[Mapping[str, Any]] = None,
    image_save_timing: Optional[Mapping[str, Any]] = None,
    ai_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate configured rules without changing the inspection result."""
    cfg = dict(config or {})
    enabled = bool(cfg.get("enabled", False))
    config_errors = list(cfg.get("errors") or [])
    config_sha = str(cfg.get("config_sha256") or "")

    base = {
        "schema_version": SLA_SCHEMA_VERSION,
        "enabled": enabled,
        "status": "DISABLED",
        "config_sha256": config_sha,
        "evaluated_count": 0,
        "pass_count": 0,
        "warn_count": 0,
        "breach_count": 0,
        "evaluations": [],
        "errors": config_errors,
    }
    if config_errors:
        base["status"] = "CONFIG_ERROR"
        return base
    if not enabled:
        return base

    rules = dict(cfg.get("rules") or {})
    if not rules:
        base["status"] = "NOT_CONFIGURED"
        return base

    metrics = collect_cycle_timing_metrics(
        overall=overall,
        camera_timing=camera_timing,
        image_save_timing=image_save_timing,
        ai_result=ai_result,
    )
    evaluations = []
    for item in metrics:
        rule_name = item["rule"]
        if rule_name not in rules:
            continue
        threshold = dict(rules[rule_name] or {})
        warn_sec = _number(threshold.get("warn_sec"))
        breach_sec = _number(threshold.get("breach_sec"))
        status = _classify(item["duration_sec"], warn_sec, breach_sec)
        evaluations.append({
            **item,
            "warn_sec": warn_sec,
            "breach_sec": breach_sec,
            "status": status,
        })

    base["evaluations"] = evaluations
    base["evaluated_count"] = len(evaluations)
    base["pass_count"] = sum(1 for item in evaluations if item["status"] == "PASS")
    base["warn_count"] = sum(1 for item in evaluations if item["status"] == "WARN")
    base["breach_count"] = sum(1 for item in evaluations if item["status"] == "BREACH")

    if not evaluations:
        base["status"] = "NO_DATA"
    elif base["breach_count"]:
        base["status"] = "BREACH"
    elif base["warn_count"]:
        base["status"] = "WARN"
    else:
        base["status"] = "PASS"
    return base


def evaluate_cycle_timing_sla_from_env(
    *,
    overall: Optional[Mapping[str, Any]] = None,
    camera_timing: Optional[Mapping[str, Any]] = None,
    image_save_timing: Optional[Mapping[str, Any]] = None,
    ai_result: Optional[Mapping[str, Any]] = None,
    env: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load env config and evaluate safely.

    Configuration mistakes are returned as CONFIG_ERROR evidence rather than
    raising and changing the tyre inspection result.
    """
    try:
        config = load_timing_sla_config(env)
        return evaluate_cycle_timing_sla(
            config=config,
            overall=overall,
            camera_timing=camera_timing,
            image_save_timing=image_save_timing,
            ai_result=ai_result,
        )
    except Exception as error:
        return {
            "schema_version": SLA_SCHEMA_VERSION,
            "enabled": True,
            "status": "CONFIG_ERROR",
            "config_sha256": "",
            "evaluated_count": 0,
            "pass_count": 0,
            "warn_count": 0,
            "breach_count": 0,
            "evaluations": [],
            "errors": [str(error)],
        }


def format_timing_sla_summary(result: Mapping[str, Any]) -> str:
    status = str(result.get("status") or "UNKNOWN")
    return (
        f"status={status} "
        f"evaluated={int(result.get('evaluated_count', 0) or 0)} "
        f"pass={int(result.get('pass_count', 0) or 0)} "
        f"warn={int(result.get('warn_count', 0) or 0)} "
        f"breach={int(result.get('breach_count', 0) or 0)}"
    )


__all__ = [
    "SLA_SCHEMA_VERSION",
    "load_timing_sla_config",
    "collect_cycle_timing_metrics",
    "evaluate_cycle_timing_sla",
    "evaluate_cycle_timing_sla_from_env",
    "format_timing_sla_summary",
]
