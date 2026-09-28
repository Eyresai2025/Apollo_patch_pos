from __future__ import annotations

"""Apollo Version 2 sidewall cropping service.

This module is additive. It does not replace or modify ``cropping_service.py``.
Only Sidewall1 and Sidewall2 are handled here. The existing Version 1 service
continues to handle Tread, Inner Side and Bead.
"""

import json
import shutil
import threading
from pathlib import Path
from typing import Any, Dict

import cv2

from .ai_team_v2_runner import run_ai_sidewall_v2_batch
from .apollo_crop_module import list_images


_CONFIG_LOCK = threading.Lock()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"JSON must contain an object: {path}")
    return payload


def _update_sku_configuration_v2(
    output_root: Path,
    sku_name: str,
    role: str,
    settings: Dict[str, Any],
) -> Path:
    """Update the existing shared config without changing the V1 service code."""
    sku_root = output_root.parent
    config_path = sku_root / f"{sku_name}_crop_resize_configuration.json"

    with _CONFIG_LOCK:
        payload: Dict[str, Any] = {
            "schema_version": 2,
            "sku_name": sku_name,
            "roles": {},
        }
        if config_path.is_file():
            try:
                loaded = _load_json(config_path)
                if isinstance(loaded, dict):
                    payload.update(loaded)
                    payload.setdefault("roles", {})
            except Exception:
                pass

        payload["schema_version"] = 2
        payload["sku_name"] = sku_name
        payload.setdefault("roles", {})[role] = dict(settings)
        _write_json(config_path, payload)

    return config_path


def run_crop_job_v2(job: Dict[str, Any], status_callback=None) -> Dict[str, Any]:
    role = str(job["role"]).strip().lower()
    if role not in {"sidewall1", "sidewall2"}:
        raise ValueError(
            "Version 2 is only for Sidewall 1 and Sidewall 2. "
            "Tread, Inner Side and Bead must use the existing Version 1 offset engine."
        )

    sku_name = str(job.get("sku_name") or "unknown_sku").strip()
    input_path = Path(str(job["input_path"])).expanduser().resolve()
    output_root = Path(str(job["output_root"])).expanduser().resolve()
    clear_output = bool(job.get("clear_output", True))

    resize_width = int(job.get("resize_width", 4032))
    resize_height = int(job.get("resize_height", 29120))
    patch_width = int(job.get("patch_width", 448))
    patch_height = int(job.get("patch_height", 448))
    stride_x = int(job.get("stride_x", 448))
    stride_y = int(job.get("stride_y", 448))
    cover_edges = bool(job.get("cover_edges", True))

    if min(
        resize_width,
        resize_height,
        patch_width,
        patch_height,
        stride_x,
        stride_y,
    ) <= 0:
        raise ValueError("Resize, patch and stride values must be greater than zero.")
    if patch_width > resize_width or patch_height > resize_height:
        raise ValueError(
            f"Patch size {patch_width}x{patch_height} cannot exceed "
            f"resize size {resize_width}x{resize_height}."
        )

    template_path = Path(str(job.get("r_template") or "")).expanduser().resolve()
    recipe_path = Path(str(job.get("r_recipe") or "")).expanduser().resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"ROI template not found:\n{template_path}")
    if not recipe_path.is_file():
        raise FileNotFoundError(f"Fast recipe JSON not found:\n{recipe_path}")
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input image folder not found:\n{input_path}")

    images = list_images(input_path)
    if not images:
        raise RuntimeError(f"No supported images found in: {input_path}")

    if clear_output and output_root.exists():
        shutil.rmtree(output_root)

    cropped_dir = output_root / "cropped_images"
    resized_dir = output_root / "resized_images"
    engine_output = output_root / "_v2_ai_engine_output"
    cropped_dir.mkdir(parents=True, exist_ok=True)
    resized_dir.mkdir(parents=True, exist_ok=True)

    if status_callback:
        status_callback(
            f"{role}: Version 2 selected - AI Team Fast ROI engine."
        )

    ai_run = run_ai_sidewall_v2_batch(
        side=role,
        input_dir=input_path,
        output_dir=engine_output,
        template_path=template_path,
        recipe_path=recipe_path,
        status_callback=status_callback,
    )

    records_by_source = {
        Path(str(item.get("source_image") or "")).resolve(): item
        for item in ai_run.get("records", [])
    }

    results: list[dict[str, Any]] = []
    success_count = 0
    failed_count = 0

    for index, source in enumerate(images, 1):
        record = records_by_source.get(source.resolve()) or {}
        try:
            if record.get("status") != "success":
                error = str(
                    (record.get("metadata") or {}).get("error")
                    or "AI-team Version 2 sidewall crop failed."
                )
                raise RuntimeError(error)

            source_crop = Path(str(record.get("raw_crop_path") or ""))
            if not source_crop.is_file():
                raise FileNotFoundError(f"V2 crop output not found: {source_crop}")

            anchor = dict(record.get("r_anchor") or {})
            if not anchor:
                raise RuntimeError(
                    "V2 crop succeeded but ROI1/R1 and ROI2/R2 anchor data could "
                    "not be parsed. The Sidewall1 anchor is required for the existing "
                    "Tread/Inner/Bead offset flow."
                )

            final_crop = cropped_dir / f"{role}_{index:04d}_cropped.png"
            shutil.copy2(source_crop, final_crop)

            crop_image = cv2.imread(str(final_crop), cv2.IMREAD_UNCHANGED)
            if crop_image is None:
                raise RuntimeError(f"Cannot reopen cropped image: {final_crop}")

            resized_image = cv2.resize(
                crop_image,
                (resize_width, resize_height),
                interpolation=cv2.INTER_AREA,
            )
            final_resized = (
                resized_dir
                / f"{role}_{index:04d}_resized_{resize_width}x{resize_height}.png"
            )
            ok = cv2.imwrite(
                str(final_resized),
                resized_image,
                [cv2.IMWRITE_PNG_COMPRESSION, 0],
            )
            if not ok:
                raise OSError(f"Unable to save resized crop: {final_resized}")

            results.append(
                {
                    "side": role,
                    "kind": "sidewall",
                    "source_image": str(source),
                    "status": "success",
                    "raw_crop_path": str(final_crop),
                    "resized_crop_path": str(final_resized),
                    "crop_start_y": int(anchor["R1_top_y"]),
                    "crop_end_y": int(anchor["R2_top_y"]),
                    "crop_height": int(anchor["R2_top_y"] - anchor["R1_top_y"]),
                    "raw_width": None,
                    "raw_height": None,
                    "crop_width": int(crop_image.shape[1]),
                    "crop_height_pixels": int(crop_image.shape[0]),
                    "resize_width": resize_width,
                    "resize_height": resize_height,
                    "resized_width": resize_width,
                    "resized_height": resize_height,
                    "r_anchor": anchor,
                    "calibration_file": None,
                    "metadata_file": "",
                    "metadata": dict(record.get("metadata") or {}),
                }
            )
            success_count += 1
        except Exception as exc:
            failed_count += 1
            results.append(
                {
                    "side": role,
                    "kind": "sidewall",
                    "source_image": str(source),
                    "status": "failed",
                    "raw_crop_path": None,
                    "resized_crop_path": None,
                    "r_anchor": record.get("r_anchor"),
                    "calibration_file": None,
                    "metadata": {
                        **dict(record.get("metadata") or {}),
                        "cropping_version": "v2",
                        "engine": "ai_team_fast_roi_v2",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                }
            )

    shutil.rmtree(engine_output, ignore_errors=True)

    settings = {
        "resize_width": resize_width,
        "resize_height": resize_height,
        "patch_width": patch_width,
        "patch_height": patch_height,
        "stride_x": stride_x,
        "stride_y": stride_y,
        "cover_edges": cover_edges,
        "source": "cropping_ui",
        "cropping_version": "v2",
        "sidewall_engine": "ai_team_fast_roi_v2",
    }
    sku_config_path = _update_sku_configuration_v2(
        output_root=output_root,
        sku_name=sku_name,
        role=role,
        settings=settings,
    )

    summary = {
        "schema_version": 3,
        "cropping_version": "v2",
        "sidewall_engine": "ai_team_fast_roi_v2",
        "sku_name": sku_name,
        "side": role,
        "kind": "sidewall",
        "input_path": str(input_path),
        "output_root": str(output_root),
        "cropped_images_folder": str(cropped_dir),
        "resized_images_folder": str(resized_dir),
        "sku_configuration_json": str(sku_config_path),
        "settings": settings,
        "image_count": len(images),
        "successful_count": success_count,
        "failed_count": failed_count,
        "r_template": str(template_path),
        "r_recipe": str(recipe_path),
        "calibration_json": "",
        "anchor_json": "",
        "results": results,
    }

    summary_path = output_root / f"{role}_crop_resize_summary.json"
    _write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path)
    return summary
