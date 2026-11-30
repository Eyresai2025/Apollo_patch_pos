"""Sidewall1 laser pipeline: original crop -> YOLO instance segmentation -> 3D measure.

Preserves the supplied 6,725-line crop code and 6,049-line measurement code.
Uses only a small compatibility adapter for the missing '3d_63sec' mask loader.

USAGE:
    python laser_pipeline.py --config pipeline_config.json --mode all
    python laser_pipeline.py --config pipeline_config.json --mode crop
    python laser_pipeline.py --config pipeline_config.json --mode segment
    python laser_pipeline.py --config pipeline_config.json --mode annotate  # manual fallback
    python laser_pipeline.py --config pipeline_config.json --mode measure
    python laser_pipeline.py --config pipeline_config.json --mode measure --stats path/to/defect_000_stats.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from manual_defect_select import select_manual_defects
from laser_mask_compat import load_defect_mask_full_image
from yolo_segmentation import run_yolo_segmentation

ROOT = Path(__file__).resolve().parent
ORIGINAL_CROP = ROOT / "sidewall1_laser_cropping.py"
ORIGINAL_MEASURE = ROOT / "measurement_subpixel_refined_sidewall1.py"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def load_config(config_path: Path):
    config_path = config_path.resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a JSON object")
    def absolute(key, required=True):
        raw = cfg.get(key)
        if not raw:
            if required:
                raise ValueError(f"Missing required config key: {key}")
            return None
        p = Path(raw).expanduser()
        return (p if p.is_absolute() else config_path.parent / p).resolve()
    paths = {
        "input_reflectance": absolute("input_reflectance"),
        "input_ply": absolute("input_ply"),
        "crop_recipe": absolute("crop_recipe"),
        "radius_calibration": absolute("radius_calibration", required=cfg.get("y_radius_mode", "calibration_map") == "calibration_map"),
        "output_dir": absolute("output_dir"),
        "template_image": absolute("template_image", required=False),
        "segmentation_model": absolute("segmentation_model", required=False),
    }
    cfg["_paths"] = paths
    return cfg


def validate_inputs(cfg, for_crop=True, for_measure=True, for_segment=False):
    p = cfg["_paths"]
    if not ORIGINAL_CROP.is_file() or not ORIGINAL_MEASURE.is_file():
        raise FileNotFoundError("Keep both supplied original .py files beside laser_pipeline.py")
    if for_crop:
        for name in ("input_reflectance", "input_ply", "crop_recipe"):
            if not p[name].is_file():
                raise FileNotFoundError(f"Missing {name}: {p[name]}")
        # If both paths are genuine Z-Trak exports, enforce exact serial/time.
        pat = re.compile(r"^(ztrak_[^_]+_\d{8}_\d{6})_", re.IGNORECASE)
        img_tag = pat.match(p["input_reflectance"].stem)
        ply_tag = pat.match(p["input_ply"].stem)
        if img_tag and ply_tag and img_tag.group(1).lower() != ply_tag.group(1).lower():
            raise ValueError("Image and PLY are from different Z-Trak capture timestamps/serials")
        # Crop is full-width to respect the original code's supported PLY mapping.
        png_header = cv2.imread(str(p["input_reflectance"]), cv2.IMREAD_UNCHANGED)
        if png_header is None or png_header.ndim != 2:
            raise ValueError("Raw laser input must be a readable single-channel reflectance image")
        print(f"[VALIDATE] Raw reflectance: {png_header.shape[1]}x{png_header.shape[0]} {png_header.dtype}")
        del png_header

    if for_segment:
        model_path = p.get("segmentation_model")
        if model_path is None:
            raise ValueError(
                "Set segmentation_model in pipeline_config.json "
                "to your YOLO .pt weights (detection or segmentation)"
            )
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {model_path}")
        if importlib.util.find_spec("ultralytics") is None:
            raise RuntimeError(
                "Ultralytics is not installed. Run: "
                "python -m pip install -r requirements.txt"
            )

        seg = cfg.get("segmentation", {}) or {}

        if not 0.0 < float(seg.get("confidence", 0.25)) < 1.0:
            raise ValueError("segmentation.confidence must be between 0 and 1")

        if int(seg.get("tile_height", 1024)) < 64 or int(seg.get("tile_width", 1024)) < 64:
            raise ValueError("YOLO tile dimensions must be at least 64 pixels")

        if not 0.0 <= float(seg.get("tile_overlap", 0.20)) < 0.9:
            raise ValueError("segmentation.tile_overlap must be in [0, 0.9)")

        print(f"[VALIDATE] YOLO weights: {model_path}")
        print("[VALIDATE] Model task will be detected automatically during inference")

    if for_measure:
        if cfg.get("y_radius_mode", "calibration_map") == "calibration_map":
            if not p["radius_calibration"].is_file():
                raise FileNotFoundError(f"Missing existing radius calibration: {p['radius_calibration']}")
            d = json.loads(p["radius_calibration"].read_text(encoding="utf-8"))
            if not isinstance(d.get("points"), list) or len(d["points"]) < 2:
                raise ValueError("Radius map needs >=2 points with center_x_mm, center_col, local_radius_mm")
            for row in d["points"]:
                for key in ("center_x_mm", "center_col", "local_radius_mm"):
                    if key not in row:
                        raise ValueError(f"Radius map is missing points[].{key}")
        if cfg.get("y_radius_mode") == "manual" and float(cfg.get("manual_radius_mm", 0)) <= 0:
            raise ValueError("Manual radius must be positive")
        if float(cfg.get("profile_rate_hz", 0)) <= 0:
            raise ValueError("Set the actual profile_rate_hz for this capture")
        if float(cfg.get("tyre_rpm", 0)) <= 0:
            raise ValueError("Set the actual tyre_rpm for this capture")
        if cfg.get("y_radius_mode", "calibration_map") not in ("calibration_map", "manual"):
            raise ValueError("y_radius_mode must be calibration_map or manual")
        if cfg.get("manual_x_left_offset_cols") is not None and int(cfg["manual_x_left_offset_cols"]) < 0:
            raise ValueError("manual_x_left_offset_cols cannot be negative")
    print("[VALIDATE] Input configuration accepted (real measurement still requires data QA)")


def load_crop_code():
    spec = importlib.util.spec_from_file_location("source_sidewall1_crop", ORIGINAL_CROP)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {ORIGINAL_CROP}")
    crop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crop)
    return crop


def fingerprint(path: Path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def capture_fingerprint(cfg):
    p = cfg["_paths"]
    return {key: fingerprint(p[key]) for key in ("input_reflectance", "input_ply", "crop_recipe")}


def crop_paths(cfg):
    stem = cfg["_paths"]["input_reflectance"].stem
    d = cfg["_paths"]["output_dir"] / "crops"
    return d / f"{stem}_ROI_CROPPED.png", d / f"{stem}_ROI_CROPPED.ply"


def parse_ply_crop_comment(path: Path):
    """Read crop metadata from PLY header without reading multi-GB vertices."""
    header = bytearray()
    with path.open("rb") as f:
        while len(header) < 1024 * 1024:
            line = f.readline()
            if not line:
                break
            header.extend(line)
            if line.strip() == b"end_header":
                break
    if b"end_header" not in header:
        raise ValueError(f"PLY header missing end_header: {path}")
    match = re.search(rb"(?m)^comment cropped_png_roi (\d+) (\d+) (\d+) (\d+)\r?$", header)
    if match is None:
        raise ValueError(
            "Cropped PLY is missing the original crop rectangle comment. "
            "Do not infer its physical row origin or use it for measurement."
        )
    x, y, w, h = map(int, match.groups())
    return {"x": x, "y": y, "width": w, "height": h}


def verify_crop_pair(png: Path, ply: Path):
    if not png.is_file() or not ply.is_file():
        raise FileNotFoundError(
            f"Cropped pair incomplete: {png}\n{ply}"
        )

    coords = parse_ply_crop_comment(ply)

    print("\n[DEBUG] Checking cropped image")
    print("[DEBUG] PNG path:", png)
    print("[DEBUG] PNG exists:", png.is_file())
    print("[DEBUG] PNG size:", png.stat().st_size, "bytes")

    image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)

    print("[DEBUG] OpenCV loaded:", image is not None)

    if image is not None:
        print("[DEBUG] Image shape:", image.shape)
        print("[DEBUG] Image dimensions:", image.ndim)
        print("[DEBUG] Image dtype:", image.dtype)

    if image is None or image.ndim != 2:
        raise ValueError(f"Cropped image invalid: {png}")

    print("[DEBUG] PLY crop dimensions:", coords)
    print("[DEBUG] Image dimensions:", image.shape)

    if image.shape != (coords["height"], coords["width"]):
        raise ValueError(
            f"Cropped image {image.shape} and PLY ROI {coords} disagree"
        )

    del image
    return coords


def run_crop(cfg, force=False):
    p = cfg["_paths"]
    image_out, ply_out = crop_paths(cfg)
    image_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = p["output_dir"] / "crop_manifest.json"
    if image_out.is_file() or ply_out.is_file():
        if not force:
            if not (image_out.is_file() and ply_out.is_file() and manifest_path.is_file()):
                raise RuntimeError("Existing crop is incomplete or has no provenance manifest. "
                                   "Use a separate output_dir or --force-crop to regenerate")
            recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if recorded.get("input_fingerprint") != capture_fingerprint(cfg):
                raise RuntimeError("Existing crop came from different/modified inputs or recipe. "
                                   "Choose a new output_dir or --force-crop after reviewing annotations")
            roi = verify_crop_pair(image_out, ply_out)
            print("[CROP] Reusing provenance-verified crop; use --force-crop to regenerate")
            return image_out, ply_out, roi
        has_manual = list((p["output_dir"] / "annotations").glob("defect_*_stats.json"))
        has_yolo = (p["output_dir"] / "segmentation_manifest.json").is_file()
        if has_manual or has_yolo:
            raise RuntimeError("Cannot force-recrop with existing defect annotations/detections: their "
                               "coordinates would become stale. Archive old outputs or use a new output_dir")

    crop = load_crop_code()
    # Only IO/paths/options change; all R matching / pair validation / crop
    # geometry functions remain exactly as in the supplied source file.
    crop.INPUT_DIR = str(p["input_reflectance"].parent)
    crop.OUTPUT_DIR = str(image_out.parent)
    crop.RECIPE_JSON = str(p["crop_recipe"])
    crop.TEMPLATE_IMAGE = str(p["template_image"]) if p["template_image"] else ""
    crop.PREFER_RECIPE_TEMPLATE = True
    crop.PLY_INPUT_DIR = str(p["input_ply"])
    crop.PLY_OUTPUT_FOLDER = str(image_out.parent)
    crop.PLY_MISSING_IS_ERROR = True
    crop.SAVE_MATCHING_PLY_CROP = True
    crop.OPEN_CROPPED_PLY_VIEWER = False
    crop.CROP_FULL_WIDTH = True
    crop.SAVE_RESIZED_CROP = bool(cfg.get("save_resized_copy_for_inference", False))
    crop.PARTIAL_DECODE = False
    crop._MAX_DECODE_ROWS = None
    crop.ASYNC_PNG_SAVE = True
    crop.USE_FAST_PNG_IO = bool(cfg.get("crop_fast_8bit_png_io", False))
    crop._CROPPED_PLY_FILES.clear()

    recipe = crop.load_recipe(p["crop_recipe"])
    template_path = crop.resolve_template_path(recipe, p["crop_recipe"])
    template = crop.read_gray(template_path)
    cache = crop.build_template_cache(template, crop.TEMPLATE_SCALES)
    print("[CROP] Detecting reference ROI pair and cropping image/PLY...")
    t0 = time.perf_counter()
    try:
        ok = crop.process_image(p["input_reflectance"], cache, recipe, image_out.parent)
    finally:
        # Do not overwrite async 8-bit crop with 16-bit source until all PNG
        # writer operations have actually finished.
        crop.flush_async_png_saves()
    if not ok:
        raise RuntimeError("ROI matching or crop validation failed; no measurement will run")
    if not image_out.is_file() or not ply_out.is_file():
        raise RuntimeError("Cropping reported success but cropped image+PLY pair is incomplete")
    roi = verify_crop_pair(image_out, ply_out)
    if roi["x"] != 0:
        raise ValueError("Measurement pipeline supports full-width PLY crop only")

    # Source crop script decodes all reflectance as 8-bit grayscale for R
    # matching. Its PNG crop will thus be 8-bit even for 16-bit laser input.
    # Restore the ORIGINAL native bit depth with the EXACT same crop rectangle.
    # This matters for subpixel intensity edge localization.
    raw = cv2.imread(str(p["input_reflectance"]), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise ValueError("Failed to reload native-depth laser input")
    x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
    native_crop = np.ascontiguousarray(raw[y:y+h, x:x+w])
    if native_crop.shape != (h, w):
        raise RuntimeError("Native-depth crop dimensions disagree with ROI")
    temp_out = image_out.with_name(image_out.stem + ".native_temp.png")
    try:
        if not cv2.imwrite(str(temp_out), native_crop):
            raise OSError(f"Failed to write native-depth PNG: {temp_out}")
        os.replace(temp_out, image_out)
    finally:
        if temp_out.exists():
            temp_out.unlink()
    saved_dtype = native_crop.dtype.name
    del raw, native_crop
    roi = verify_crop_pair(image_out, ply_out)
    manifest = {
        "created_at_utc": utc_now(),
        "source_image": str(p["input_reflectance"]),
        "source_ply": str(p["input_ply"]),
        "input_fingerprint": capture_fingerprint(cfg),
        "recipe": str(p["crop_recipe"]),
        "template": str(template_path),
        "cropped_png": str(image_out),
        "cropped_ply": str(ply_out),
        "roi_raw_image_xywh": roi,
        "native_reflectance_dtype": saved_dtype,
        "crop_duration_seconds": round(time.perf_counter() - t0, 3),
        "note": "Cropping uses original ROI logic; reflectance bit depth restored after crop; PLY coordinates unchanged",
    }
    write_json(p["output_dir"] / "crop_manifest.json", manifest)
    print(f"[CROP] OK: PNG={image_out} PLY={ply_out} | {saved_dtype}")
    return image_out, ply_out, roi


def segmentation_settings(cfg):
    p = cfg["_paths"]
    settings = dict(cfg.get("segmentation", {}) or {})
    settings["model_path"] = str(p["segmentation_model"]) if p.get("segmentation_model") else ""
    return settings


def _segmentation_signature(cfg, cropped_png):
    model_path = cfg["_paths"].get("segmentation_model")
    if model_path is None or not model_path.is_file():
        raise FileNotFoundError(f"YOLO segmentation model not found: {model_path}")
    crop_manifest_path = cfg["_paths"]["output_dir"] / "crop_manifest.json"
    crop_manifest = json.loads(crop_manifest_path.read_text(encoding="utf-8"))
    model_stat = model_path.stat()
    return {
        "crop_image": fingerprint(cropped_png),
        "crop_manifest_input_fingerprint": crop_manifest.get("input_fingerprint"),
        "model": {"path": str(model_path), "size": model_stat.st_size, "mtime_ns": model_stat.st_mtime_ns},
        "settings": cfg.get("segmentation", {}) or {},
    }


def run_segmentation(cfg, cropped_png, force=False):
    """Run/reuse YOLO segmentation and return per-instance compatible stats JSONs."""
    p = cfg["_paths"]
    manifest_path = p["output_dir"] / "segmentation_manifest.json"
    signature = _segmentation_signature(cfg, cropped_png)
    existing_stats = sorted((p["output_dir"] / "detections").glob("defect_*_stats.json"))
    if manifest_path.is_file() and not force:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("signature") == signature:
            if old.get("status") == "no_detections":
                print("[YOLO] Reusing verified segmentation result: no defects detected")
                return []
            if existing_stats:
                print(f"[YOLO] Reusing verified segmentation outputs ({len(existing_stats)} defects); use --force-segment to rerun")
                return existing_stats
        raise RuntimeError("Existing YOLO outputs were created with a different crop/model/configuration. "
                           "Use --force-segment to regenerate them or choose a new output_dir.")
    if not manifest_path.is_file() and existing_stats and not force:
        raise RuntimeError("YOLO stats already exist without a provenance manifest. Use --force-segment after reviewing them.")
    if force:
        for folder in (p["output_dir"] / "detections", p["output_dir"] / "masks"):
            if folder.exists():
                shutil.rmtree(folder)
        if manifest_path.exists():
            manifest_path.unlink()

    t0 = time.perf_counter()
    stats_paths = run_yolo_segmentation(cropped_png, p["output_dir"], segmentation_settings(cfg))
    
    detection_info_path = p["output_dir"] / "detections" / "detections.json"
    detection_info = {}

    if detection_info_path.is_file():
        detection_info = json.loads(
            detection_info_path.read_text(encoding="utf-8")
        )

    model_task = detection_info.get("model_task", "unknown")

    manifest = {
        "created_at_utc": utc_now(),
        "status": "complete" if stats_paths else "no_detections",
        "signature": signature,
        "cropped_image": str(cropped_png),
        "model_path": str(p["segmentation_model"]),
        "model_task": model_task,
        "mask_type": detection_info.get("mask_type"),
        "measurement_quality": detection_info.get("measurement_quality"),
        "approximate_measurement": detection_info.get(
            "approximate_measurement", False
        ),
        "stats_files": [str(x) for x in stats_paths],
        "defect_count": len(stats_paths),
        "duration_seconds": round(time.perf_counter() - t0, 3),
    }

    write_json(manifest_path, manifest)

    print(
        f"[YOLO] {model_task} inference finished: "
        f"{len(stats_paths)} defect(s) in "
        f"{manifest['duration_seconds']:.2f}s"
    )
    return stats_paths


def output_paths(defect_out: Path):
    return {
        "OUT_PLY": defect_out / "defect_only_points.ply",
        "FULL_PREVIEW_OUT": defect_out / "defect_full_preview.png",
        "ZOOM_PREVIEW_OUT": defect_out / "defect_zoom_preview.png",
        "ROW_WIDTHS_OUT": defect_out / "xz_surface_widths_per_row.csv",
        "XZ_PROFILE_OUT": defect_out / "xz_surface_representative_profile.png",
        "XZ_ALL_ROWS_OUT": defect_out / "xz_surface_all_mask_rows.png",
        "XZ_CONTEXT_OUT": defect_out / "xz_surface_with_healthy_context.png",
        "Y_ARC_DIAGNOSTIC_OUT": defect_out / "y_arc_diagnostic.png",
        "Y_COLUMN_DIAGNOSTIC_CSV_OUT": defect_out / "y_arc_per_column.csv",
        "Y_CALIBRATION_JSON_OUT": defect_out / "y_radius_calibration_diagnostic.json",
        "DEPTH_RESIDUAL_MAP_OUT": defect_out / "depth_normal_residual_map.png",
        "DEPTH_HISTOGRAM_OUT": defect_out / "depth_normal_residual_histogram.png",
        "DEPTH_RING_PREVIEW_OUT": defect_out / "depth_healthy_ring_preview.png",
        "MEASUREMENT_SUMMARY_JSON_OUT": defect_out / "measurement_xyz_summary.json",
        "SUBPIXEL_X_ROW_CSV_OUT": defect_out / "subpixel_x_rows.csv",
        "SUBPIXEL_EDGE_OVERLAY_OUT": defect_out / "subpixel_edge_overlay.png",
    }


def run_one_measure(cfg, cropped_png, cropped_ply, stats_path):
    p = cfg["_paths"]
    roi = verify_crop_pair(cropped_png, cropped_ply)
    if roi["x"] != 0:
        raise ValueError("Measurement requires a full-width crop")
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)
    # Validate mask schema and coordinate space before allocating huge PLY arrays.
    im = cv2.imread(str(cropped_png), cv2.IMREAD_UNCHANGED)
    shape = im.shape
    del im
    mask, stats = load_defect_mask_full_image(stats_path, shape)
    if stats.get("image_file") is not None and stats["image_file"] != cropped_png.name:
        raise ValueError("Annotation was made on a different cropped PNG; refusing stale coordinates")
    mask_n = int(np.count_nonzero(mask))
    del mask
    if mask_n < 10:
        raise ValueError(f"Defect mask too small ({mask_n} pixels): {stats_path}")

    defect_id = str(stats.get("defect_id", stats_path.stem.removesuffix("_stats")))
    if not re.fullmatch(r"[\w-]{1,80}", defect_id):
        raise ValueError(f"Unsafe defect_id: {defect_id}")
    defect_out = p["output_dir"] / "measurements" / defect_id
    defect_out.mkdir(parents=True, exist_ok=True)

    # Original crop code explicitly validates Y = -265 um * source row.
    # Once cropped, the first pixel row is y_original=roi['y']. Original
    # measurement assumes the PLY Y-max is the image first row; that can be
    # false if no valid laser points exist on the first few cropped rows.
    # Supply the exact crop-row origin instead of silently shifting the mask.
    y_origin_um = -265.0 * roi["y"]
    mode = cfg.get("y_radius_mode", "calibration_map")
    settings = {
        "PLY_PATH": str(cropped_ply),
        "REFLECTANCE_PATH": str(cropped_png),
        "DEFECT_STATS": str(stats_path),
        "PROFILE_RATE_HZ": float(cfg["profile_rate_hz"]),
        "TYRE_RPM": float(cfg["tyre_rpm"]),
        "Y_RADIUS_MODE": mode,
        "Y_RADIUS_CALIBRATION_MAP_PATH": str(p["radius_calibration"]) if p["radius_calibration"] else None,
        "Y_LOCAL_RADIUS_MM": float(cfg.get("manual_radius_mm", 241.696)),
        "Y_ALLOW_CALIBRATION_EXTRAPOLATION": False,
        "AUTO_INFER_X_OFFSET_FROM_REFLECTANCE": cfg.get("manual_x_left_offset_cols") is None,
        "MANUAL_X_LEFT_OFFSET_COLS": cfg.get("manual_x_left_offset_cols"),
        "KNOWN_REFERENCE_MM": float(cfg.get("known_reference_diagnostic_mm", 6.0)),
        "SHOW_XZ_WINDOWS": False,
        "SHOW_Y_DEPTH_WINDOWS": False,
        "SUBPIXEL_ENABLE": True,
        "SUBPIXEL_REFLECTANCE_PATH": None,
    }
    settings.update({key: str(value) for key, value in output_paths(defect_out).items()})
    job = {
        "original_measurement_script": str(ORIGINAL_MEASURE),
        "cropped_ply_y_origin_um": y_origin_um,
        "settings": settings,
    }
    job_path = defect_out / "measurement_job.json"
    write_json(job_path, job)
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    command = [sys.executable, str(ROOT / "measurement_bridge.py"), "--job", str(job_path)]
    print(f"[MEASURE] {defect_id}: {mask_n} selected pixels. Running supplied subpixel algorithms...")
    t0 = time.perf_counter()
    log_path = defect_out / "measurement_console.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                text=True, check=False)
    if result.returncode:
        excerpt = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        raise RuntimeError(f"Measurement failed for {defect_id}. See {log_path}.\n{excerpt}")
    summary_file = defect_out / "measurement_xyz_summary.json"
    if not summary_file.is_file():
        raise RuntimeError(f"Measurement process returned success but did not write {summary_file}")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    record = {
        "defect_id": defect_id,
        "status": "measured",
        "source": stats.get("source", "manual_polygon"),
        "class_id": stats.get("class_id"),
        "class_name": stats.get("class_name"),
        "confidence": stats.get("confidence"),
        "mask_refinement": stats.get("mask_refinement"),
        "crop_image": str(cropped_png),
        "crop_ply": str(cropped_ply),
        "mask_stats": str(stats_path),
        "calibration_file": str(p["radius_calibration"]) if p["radius_calibration"] else None,
        "crop_origin_raw_xywh": roi,
        "profile_rate_hz": settings["PROFILE_RATE_HZ"],
        "tyre_rpm": settings["TYRE_RPM"],
        "width_xz_mm": summary.get("x", {}).get("boundary_surface_width_mm"),
        "length_y_arc_mm": summary.get("y", {}).get("boundary_arc_mm"),
        "depth_normal_mm": summary.get("depth", {}).get("depth_magnitude_mm"),
        "diagnostics_dir": str(defect_out),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "model_task": stats.get("model_task"),
        "mask_type": stats.get("mask_type"),
        "measurement_quality": stats.get("measurement_quality", "UNKNOWN"),
        "approximate_measurement": bool(
            stats.get("approximate_measurement", False)
        ),
    }
    write_json(defect_out / "result.json", record)
    print(f"[MEASURE] DONE {defect_id}: XZ={record['width_xz_mm']} mm, "
          f"Y-arc={record['length_y_arc_mm']} mm, depth={record['depth_normal_mm']} mm")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline_config.json")
    parser.add_argument("--mode", choices=("validate", "all", "crop", "segment", "annotate", "measure"), default="all")
    parser.add_argument("--stats", type=Path, action="append", default=[],
                        help="Existing defect mask JSON; repeat for multiple defects")
    parser.add_argument("--force-crop", action="store_true", help="Overwrite an existing matching crop (only if no annotations/detections exist)")
    parser.add_argument("--force-segment", action="store_true", help="Rerun YOLO even if a segmentation result already exists")
    args = parser.parse_args()
    cfg = load_config(args.config)
    need_crop = args.mode in ("validate", "all", "crop")
    need_measure = args.mode in ("validate", "all", "measure")
    need_segment = args.mode in ("validate", "all", "segment")
    validate_inputs(cfg, for_crop=need_crop, for_measure=need_measure, for_segment=need_segment)
    p = cfg["_paths"]
    p["output_dir"].mkdir(parents=True, exist_ok=True)
    if args.mode == "validate":
        print("[OK] Crop, calibration, and YOLO segmentation inputs validated. Real measurement still requires data QA.")
        return
    if args.mode in ("all", "crop"):
        cropped_png, cropped_ply, roi = run_crop(cfg, force=args.force_crop)
    else:
        cropped_png, cropped_ply = crop_paths(cfg)
        roi = verify_crop_pair(cropped_png, cropped_ply)
    if args.mode == "crop":
        return

    if args.mode == "annotate" and not args.stats:
        print("[ANNOTATE] Manual fallback: outline defects on native cropped reflectance. Q to finish.")
        annotated = select_manual_defects(cropped_png, p["output_dir"] / "annotations")
        print(f"[ANNOTATE] Saved {len(annotated)} polygon(s). Run --mode measure next.")
        return

    if args.mode in ("all", "segment"):
        stats_paths = run_segmentation(cfg, cropped_png, force=args.force_segment)
        if args.mode == "segment":
            print(f"[YOLO] Saved {len(stats_paths)} defect mask(s). Run --mode measure to measure existing detections.")
            return
    elif args.stats:
        stats_paths = [x.expanduser().resolve() for x in args.stats]
    else:
        auto_stats = sorted((p["output_dir"] / "detections").glob("defect_*_stats.json"))
        manual_stats = sorted((p["output_dir"] / "annotations").glob("defect_*_stats.json"))
        if auto_stats:
            manifest_path = p["output_dir"] / "segmentation_manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError("YOLO stats exist without segmentation_manifest.json; rerun --mode segment")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("signature") != _segmentation_signature(cfg, cropped_png):
                raise RuntimeError("YOLO detections do not match the current crop/model/configuration; rerun --mode segment --force-segment")
        stats_paths = auto_stats or manual_stats

    if not stats_paths:
        report = {
            "created_at_utc": utc_now(),
            "status": "no_defects_detected",
            "crop_image": str(cropped_png),
            "crop_ply": str(cropped_ply),
            "crop_origin_raw_xywh": roi,
            "calibration_file": str(p["radius_calibration"]) if p["radius_calibration"] else None,
            "successful_defects": [],
            "failed_defects": [],
            "note": "No defect masks were available for measurement. If YOLO ran, review detections/detection_overlay.png and the confidence/class settings.",
        }
        summary_path = p["output_dir"] / "pipeline_summary.json"
        write_json(summary_path, report)
        print(f"[SUMMARY] No defects detected; {summary_path}")
        return

    completed, errors = [], []
    for stat_path in stats_paths:
        try:
            completed.append(run_one_measure(cfg, cropped_png, cropped_ply, stat_path))
        except Exception as exc:
            print(f"[ERROR] {stat_path.name}: {exc}", file=sys.stderr)
            errors.append({"stats_file": str(stat_path), "error": str(exc)})
    report = {
        "created_at_utc": utc_now(),
        "status": "complete" if not errors else ("partial_failure" if completed else "failed"),
        "crop_image": str(cropped_png),
        "crop_ply": str(cropped_ply),
        "crop_origin_raw_xywh": roi,
        "calibration_file": str(p["radius_calibration"]) if p["radius_calibration"] else None,
        "successful_defects": completed,
        "failed_defects": errors,
        "note": "Unreviewed engineering measurements; validate against traceable known defects before production use",
    }
    summary_path = p["output_dir"] / "pipeline_summary.json"
    write_json(summary_path, report)
    print(f"[SUMMARY] Measured {len(completed)}/{len(stats_paths)} defects; {summary_path}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
