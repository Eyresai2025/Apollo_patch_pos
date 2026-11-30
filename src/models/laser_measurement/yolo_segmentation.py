"""YOLO instance-segmentation stage for Sidewall 1 laser reflectance crops.

The original 16-bit crop is never modified. A separate uint8 image is prepared
for YOLO inference, and every predicted mask is mapped back to native cropped
image coordinates before it is passed to the existing measurement bridge.

Ultralytics is imported lazily so crop-only and test workflows do not require
it to be installed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _tensor_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def to_model_uint8(image: np.ndarray, low_percentile=1.0, high_percentile=99.5) -> np.ndarray:
    """Create a stable uint8 inference image; the source image is not changed.

    This percentile conversion must match the preprocessing used to create the
    YOLO training images. If training used a different mapping, update the
    inference percentiles or conversion mode in pipeline_config.json.
    """
    src = np.asarray(image)
    if src.ndim == 3:
        if src.shape[2] == 3:
            src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Expected grayscale reflectance image, got {src.shape}")
    if src.ndim != 2:
        raise ValueError(f"Expected 2D reflectance image, got {src.shape}")
    if src.dtype == np.uint8:
        return cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    if not np.issubdtype(src.dtype, np.number):
        raise TypeError(f"Unsupported reflectance dtype: {src.dtype}")

    sample = src[::max(1, src.shape[0] // 1400), ::max(1, src.shape[1] // 1400)]
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError("Reflectance image contains no finite values")
    lo, hi = np.percentile(finite, [float(low_percentile), float(high_percentile)])
    if hi <= lo:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        gray = np.zeros(src.shape, dtype=np.uint8)
    else:
        gray = np.clip((src.astype(np.float32) - float(lo)) * (255.0 / float(hi - lo)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _load_reflectance_crop(cropped_png: Path) -> np.ndarray:
    """Load a native crop while accepting grayscale PNGs stored as 1/3/4 channels.

    Some PNG writers store a monochrome reflectance image as BGR/BGRA with
    replicated channels. Those files contain the same pixel information, but
    OpenCV returns an HxWx3 or HxWx4 array. Collapse replicated grayscale
    channels without changing bit depth. If the BGR channels genuinely differ,
    retain them; to_model_uint8() performs the BGR-to-gray conversion used for
    model inference. The original crop file is never modified.
    """
    path = Path(cropped_png)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read cropped reflectance PNG: {path}")

    if raw.ndim == 2:
        return raw

    if raw.ndim != 3:
        raise ValueError(
            f"Unsupported cropped reflectance shape {raw.shape} "
            f"(dtype={raw.dtype}); expected HxW, HxWx1, HxWx3, or HxWx4: {path}"
        )

    channels = raw.shape[2]
    if channels == 1:
        return raw[:, :, 0]
    if channels == 4:
        # Alpha does not carry reflectance information.
        raw = raw[:, :, :3]
        channels = 3
    if channels != 3:
        raise ValueError(
            f"Unsupported cropped reflectance channel count {channels} "
            f"(shape={raw.shape}, dtype={raw.dtype}): {path}"
        )

    # Losslessly collapse RGB/BGR files that are just a grayscale plane copied
    # into three channels. Keep genuinely different channels for the standard
    # BGR-to-gray conversion in to_model_uint8().
    if (np.array_equal(raw[:, :, 0], raw[:, :, 1])
            and np.array_equal(raw[:, :, 0], raw[:, :, 2])):
        print(
            f"[YOLO] Crop is stored as {channels}-channel replicated grayscale; "
            "using one native channel without changing pixel values."
        )
        return raw[:, :, 0]

    print(
        f"[YOLO] Crop has 3 distinct BGR channels (shape={raw.shape}, "
        f"dtype={raw.dtype}); converting to grayscale for reflectance inference. "
        "Confirm this matches the YOLO training preprocessing."
    )
    return raw


def _tile_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    """Return evenly distributed starts with at least the requested overlap."""
    length, tile_size = int(length), int(tile_size)
    if length <= tile_size:
        return [0]
    if not 0.0 <= float(overlap) < 0.9:
        raise ValueError("tile_overlap must be in [0.0, 0.9)")
    last = length - tile_size
    stride = max(1.0, tile_size * (1.0 - float(overlap)))
    intervals = max(1, int(math.ceil(last / stride)))
    # Evenly distribute starts so the final tile does not leave an unusually
    # narrow overlap at the far edge. Rounding can vary adjacent gaps by 1 px.
    starts = [int(round(i * last / intervals)) for i in range(intervals + 1)]
    starts[0] = 0
    starts[-1] = last
    return sorted(set(starts))


def _mask_from_result(result, index: int, tile_shape: tuple[int, int], threshold: float) -> np.ndarray:
    """Return a mask in exact tile pixel coordinates or fail safely."""
    h, w = tile_shape
    masks = getattr(result, "masks", None)
    if masks is None:
        raise RuntimeError("YOLO returned boxes but no instance masks; check that the supplied weights are a segmentation model")

    data = getattr(masks, "data", None)
    if data is not None:
        arr = _tensor_numpy(data[index])
        arr = np.squeeze(arr)
        if arr.ndim == 2 and arr.shape == (h, w):
            return (arr >= float(threshold)).astype(np.uint8)

    # Ultralytics' masks.xy is expressed in the original source tile's pixels.
    polygons = getattr(masks, "xy", None)
    if polygons is not None and index < len(polygons):
        points = np.asarray(polygons[index], dtype=np.float32)
        out = np.zeros((h, w), dtype=np.uint8)
        if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3:
            points[:, 0] = np.clip(points[:, 0], 0, w - 1)
            points[:, 1] = np.clip(points[:, 1], 0, h - 1)
            cv2.fillPoly(out, [np.rint(points).astype(np.int32)], 1)
            return out

    raise RuntimeError(
        "YOLO mask geometry did not match the source tile and no usable masks.xy polygon was returned. "
        "Keep retina_masks=True; refusing to guess a coordinate transform."
    )


def _compact_detection(tile_mask: np.ndarray, x0: int, y0: int, conf: float,
                       class_id: int, class_name: str, tile_id: int) -> dict | None:
    ys, xs = np.nonzero(tile_mask)
    if len(xs) == 0:
        return None
    lx0, lx1 = int(xs.min()), int(xs.max()) + 1
    ly0, ly1 = int(ys.min()), int(ys.max()) + 1
    return {
        "x0": int(x0 + lx0),
        "y0": int(y0 + ly0),
        "mask": np.ascontiguousarray(tile_mask[ly0:ly1, lx0:lx1].astype(bool)),
        "confidence": float(conf),
        "class_id": int(class_id),
        "class_name": str(class_name),
        "tile_ids": {int(tile_id)},
    }


def _bbox(det: dict) -> tuple[int, int, int, int]:
    h, w = det["mask"].shape
    return det["x0"], det["y0"], det["x0"] + w, det["y0"] + h


def _intersection_count(a: dict, b: dict) -> tuple[int, int, int]:
    ax0, ay0, ax1, ay1 = _bbox(a)
    bx0, by0, bx1, by1 = _bbox(b)
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0, int(a["mask"].sum()), int(b["mask"].sum())
    am = a["mask"][y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0]
    bm = b["mask"][y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
    inter = int(np.count_nonzero(am & bm))
    return inter, int(a["mask"].sum()), int(b["mask"].sum())


def _union_detections(a: dict, b: dict) -> dict:
    ax0, ay0, ax1, ay1 = _bbox(a)
    bx0, by0, bx1, by1 = _bbox(b)
    x0, y0, x1, y1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    merged = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    merged[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] |= a["mask"]
    merged[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] |= b["mask"]
    return {
        "x0": x0, "y0": y0, "mask": merged,
        "confidence": max(a["confidence"], b["confidence"]),
        "class_id": a["class_id"], "class_name": a["class_name"],
        "tile_ids": set(a["tile_ids"]) | set(b["tile_ids"]),
    }


def merge_tile_duplicates(detections: list[dict], iou_threshold=0.45, containment_threshold=0.80) -> list[dict]:
    """Merge same-class copies seen in different overlapping tiles only."""
    ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    merged: list[dict] = []
    for candidate in ordered:
        best_index, best_score = None, -1.0
        for index, existing in enumerate(merged):
            if existing["class_id"] != candidate["class_id"]:
                continue
            # Same-tile detections are distinct model instances and must not be
            # collapsed here. YOLO's own NMS handles same-tile duplicates.
            if existing["tile_ids"] & candidate["tile_ids"]:
                continue
            inter, area_a, area_b = _intersection_count(existing, candidate)
            if inter <= 0:
                continue
            union = area_a + area_b - inter
            iou = inter / max(1, union)
            containment = inter / max(1, min(area_a, area_b))
            if iou >= float(iou_threshold) or containment >= float(containment_threshold):
                score = max(iou, containment)
                if score > best_score:
                    best_index, best_score = index, score
        if best_index is None:
            merged.append(candidate)
        else:
            merged[best_index] = _union_detections(merged[best_index], candidate)
    return merged


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    flood = padded.copy()
    flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 2)
    holes = flood == 0
    filled = (padded > 0) | holes
    return filled[1:-1, 1:-1]


def refine_instance_mask(mask: np.ndarray, settings: dict) -> tuple[np.ndarray, dict]:
    """Optional conservative mask cleanup; off by default."""
    raw = np.asarray(mask, dtype=bool)
    if not settings.get("enabled", False):
        return raw.copy(), {"enabled": False, "applied": False, "reason": "disabled"}

    out = raw.copy()
    operations = []
    if settings.get("remove_small_components", False):
        minimum = max(1, int(settings.get("min_component_area_px", 8)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
        keep = np.zeros(count, dtype=bool)
        for label in range(1, count):
            if int(stats[label, cv2.CC_STAT_AREA]) >= minimum:
                keep[label] = True
        out = keep[labels]
        operations.append("remove_small_components")

    if settings.get("fill_holes", False):
        out = _fill_holes(out)
        operations.append("fill_holes")

    kernel_size = int(settings.get("morph_kernel_size", 0))
    if kernel_size > 1:
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        if int(settings.get("morph_open_iterations", 0)) > 0:
            out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, kernel,
                                   iterations=int(settings["morph_open_iterations"])).astype(bool)
            operations.append("morph_open")
        if int(settings.get("morph_close_iterations", 0)) > 0:
            out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                                   iterations=int(settings["morph_close_iterations"])).astype(bool)
            operations.append("morph_close")

    raw_area, new_area = int(raw.sum()), int(out.sum())
    change = abs(new_area - raw_area) / max(1, raw_area)
    max_change = float(settings.get("max_area_change_fraction", 0.35))
    if new_area == 0 or change > max_change:
        return raw.copy(), {
            "enabled": True, "applied": False,
            "reason": "refinement_rejected_area_change", "operations": operations,
            "raw_area_px": raw_area, "candidate_area_px": new_area,
            "area_change_fraction": change,
        }
    return out, {
        "enabled": True, "applied": bool(operations), "reason": "accepted",
        "operations": operations, "raw_area_px": raw_area,
        "measurement_area_px": new_area, "area_change_fraction": change,
    }


def _global_mask(det: dict, image_shape: tuple[int, int]) -> np.ndarray:
    h, w = image_shape
    out = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = _bbox(det)
    out[y0:y1, x0:x1] = det["mask"].astype(np.uint8) * 255
    return out


def _draw_overlay(image_bgr: np.ndarray, detections: list[dict], image_shape: tuple[int, int]) -> np.ndarray:
    overlay = image_bgr.copy()
    for index, det in enumerate(detections):
        x0, y0, x1, y1 = _bbox(det)
        roi = det["mask"].astype(np.uint8) * 255
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shifted = [c + np.array([[[x0, y0]]], dtype=np.int32) for c in contours]
        cv2.drawContours(overlay, shifted, -1, (0, 255, 0), 1)
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 180, 255), 1)
        label = f"{index:03d} {det['class_name']} {det['confidence']:.2f}"
        cv2.putText(overlay, label, (x0, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 180, 255), 1, cv2.LINE_AA)
    return overlay

def _detection_box_to_mask(box_xyxy, tile_shape):
    """
    Convert a YOLO detection bounding box into a filled rectangular mask.

    This is only an end-to-end pipeline validation fallback.
    It is NOT a true defect segmentation.
    """
    h, w = tile_shape

    x1, y1, x2, y2 = map(float, box_xyxy)

    # Clip coordinates to the source tile.
    x1 = max(0, min(w, x1))
    y1 = max(0, min(h, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))

    left = int(np.floor(x1))
    top = int(np.floor(y1))
    right = int(np.ceil(x2))
    bottom = int(np.ceil(y2))

    mask = np.zeros((h, w), dtype=np.uint8)

    if right <= left or bottom <= top:
        return mask

    mask[top:bottom, left:right] = 1
    return mask


def run_yolo_segmentation(cropped_png: Path, output_dir: Path, settings: dict) -> list[Path]:
    """Tile-infer a YOLO-seg model and save compatible per-defect JSON/masks."""
    cropped_png = Path(cropped_png)
    output_dir = Path(output_dir)
    model_path = Path(settings["model_path"]).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO segmentation weights not found: {model_path}\n"
            "Set segmentation_model in pipeline_config.json to your trained .pt file."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO segmentation requires Ultralytics. Install it with: python -m pip install 'ultralytics>=8.2,<9'") from exc

    raw = _load_reflectance_crop(cropped_png)
    height, width = raw.shape[:2]
    print(f"[YOLO] Loaded crop: {width}x{height}; dtype={raw.dtype}; shape={raw.shape}")
    inference_image = to_model_uint8(
        raw,
        settings.get("input_low_percentile", 1.0),
        settings.get("input_high_percentile", 99.5),
    )
    del raw

    tile_h = int(settings.get("tile_height", 1024))
    tile_w = int(settings.get("tile_width", 1024))
    overlap = float(settings.get("tile_overlap", 0.20))
    if tile_h < 64 or tile_w < 64:
        raise ValueError("YOLO tile dimensions must be at least 64 pixels")
    y_starts = _tile_starts(height, tile_h, overlap)
    x_starts = _tile_starts(width, tile_w, overlap)

    model = YOLO(str(model_path))
    model_names = getattr(model, "names", {}) or {}

    model_task = str(getattr(model, "task", "")).lower().strip()

    if model_task not in ("detect", "segment"):
        raise RuntimeError(
            f"Unsupported YOLO model task: {model_task!r}. "
            "Only detection and segmentation models are supported."
        )

    if model_task == "detect":
        print("[YOLO] DETECTION MODEL detected.")
        print(
            "[YOLO] Using rectangular bounding-box masks for "
            "end-to-end pipeline validation."
        )
        print(
            "[WARNING] Measurements from this model are APPROXIMATE "
            "and are NOT valid defect-boundary measurements."
        )
    else:
        print("[YOLO] SEGMENTATION MODEL detected. Using actual instance masks.")

    conf_threshold = float(settings.get("confidence", 0.25))
    mask_threshold = float(settings.get("mask_threshold", 0.50))
    min_area = int(settings.get("min_mask_area_px", 12))
    classes = settings.get("classes")
    if classes is not None:
        classes = [int(x) for x in classes]

    candidates: list[dict] = []
    tile_count = len(x_starts) * len(y_starts)
    tile_index = 0
    print(f"[YOLO] Model: {model_path.name}")
    print(f"[YOLO] Native crop: {width}x{height}; tiles={tile_count}; tile={tile_w}x{tile_h}; overlap={overlap:.2f}")

    for y0 in y_starts:
        y1 = min(height, y0 + tile_h)
        for x0 in x_starts:
            x1 = min(width, x0 + tile_w)
            tile = inference_image[y0:y1, x0:x1]
            kwargs = {
                "source": tile,
                "imgsz": int(settings.get("imgsz", 1024)),
                "conf": conf_threshold,
                "iou": float(settings.get("nms_iou", 0.50)),
                "max_det": int(settings.get("max_det", 300)),
                "retina_masks": True,
                "verbose": False,
                "device": settings.get("device") or None,
            }
            if classes is not None:
                kwargs["classes"] = classes
            predictions = model.predict(**kwargs)
            if not predictions:
                tile_index += 1
                continue
            result = predictions[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                tile_index += 1
                continue
            confs = _tensor_numpy(boxes.conf).reshape(-1)

            class_ids = _tensor_numpy(boxes.cls).reshape(-1).astype(int)
            masks_obj = getattr(result, "masks", None)

            # Detection boxes are expressed in the source tile's pixel space.
            boxes_xyxy = _tensor_numpy(boxes.xyxy)

            if model_task == "segment" and masks_obj is None:
                raise RuntimeError(
                    "The model task is 'segment', but YOLO returned no masks. "
                    "Check the segmentation weights and inference output."
                )

            for i, (confidence, class_id) in enumerate(zip(confs, class_ids)):
                if float(confidence) < conf_threshold:
                    continue

                if model_task == "segment":
                    # Original segmentation behaviour: preserve actual masks.
                    tile_mask = _mask_from_result(
                        result, i, tile.shape[:2], mask_threshold
                    )

                elif model_task == "detect":
                    # Fallback: rectangular mask from the detection box.
                    tile_mask = _detection_box_to_mask(
                        boxes_xyxy[i], tile.shape[:2]
                    )

                else:
                    raise RuntimeError(
                        f"Unsupported YOLO task: {model_task}"
                    )
                if isinstance(model_names, dict):
                    class_name = model_names.get(int(class_id), str(class_id))
                elif isinstance(model_names, (list, tuple)) and 0 <= int(class_id) < len(model_names):
                    class_name = model_names[int(class_id)]
                else:
                    class_name = str(class_id)
                candidate = _compact_detection(
                    tile_mask, x0, y0, float(confidence), int(class_id),
                    class_name, tile_index,
                )
                if candidate is not None and int(candidate["mask"].sum()) >= min_area:
                    candidates.append(candidate)
            tile_index += 1

    merged = merge_tile_duplicates(
        candidates,
        iou_threshold=float(settings.get("merge_mask_iou", 0.45)),
        containment_threshold=float(settings.get("merge_mask_containment", 0.80)),
    )
    merged = [d for d in merged if int(d["mask"].sum()) >= min_area]
    merged.sort(key=lambda d: (_bbox(d)[1], _bbox(d)[0], -d["confidence"]))

    detections_dir = output_dir / "detections"
    raw_mask_dir = output_dir / "masks" / "raw"
    measurement_mask_dir = output_dir / "masks" / "measurement"
    detections_dir.mkdir(parents=True, exist_ok=True)
    raw_mask_dir.mkdir(parents=True, exist_ok=True)
    measurement_mask_dir.mkdir(parents=True, exist_ok=True)

    refinement = settings.get("refinement", {}) or {}
    stats_paths: list[Path] = []
    summary_items = []
    for index, det in enumerate(merged):
        defect_id = f"defect_{index:03d}"
        raw_mask = _global_mask(det, (height, width))
        measurement_bool, refinement_info = refine_instance_mask(raw_mask > 0, refinement)
        measurement_mask = measurement_bool.astype(np.uint8) * 255

        raw_mask_path = raw_mask_dir / f"{defect_id}_raw.png"
        measurement_mask_path = measurement_mask_dir / f"{defect_id}_measurement.png"
        if not cv2.imwrite(str(raw_mask_path), raw_mask):
            raise OSError(f"Could not save YOLO raw mask: {raw_mask_path}")
        if not cv2.imwrite(str(measurement_mask_path), measurement_mask):
            raise OSError(f"Could not save measurement mask: {measurement_mask_path}")

        ys, xs = np.nonzero(measurement_mask)
        if len(xs) == 0:
            print(f"[YOLO] Skipping {defect_id}: active mask is empty after refinement")
            continue
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        stats_path = detections_dir / f"{defect_id}_stats.json"
        stats = {
            "format": "laser_yolo_mask_v2",
            "coordinate_space": "cropped_original_pixels",
            "source": (
                "yolo_segmentation"
                if model_task == "segment"
                else "yolo_detection_bbox_fallback"
            ),
            "model_task": model_task,
            "mask_type": (
                "instance_segmentation"
                if model_task == "segment"
                else "rectangular_bbox"
            ),
            "measurement_quality": (
                "SEGMENTATION_MASK"
                if model_task == "segment"
                else "APPROXIMATE_DETECTION_BOX"
            ),
            "approximate_measurement": model_task == "detect",
            "image_file": cropped_png.name,
            "image_shape": [height, width],
            "defect_id": defect_id,
            "class_id": int(det["class_id"]),
            "class_name": str(det["class_name"]),
            "confidence": float(det["confidence"]),
            "bbox_xyxy": bbox,
            "mask_file": str(Path("..") / "masks" / "measurement" / measurement_mask_path.name),
            "raw_mask_file": str(Path("..") / "masks" / "raw" / raw_mask_path.name),
            "measurement_mask_file": str(Path("..") / "masks" / "measurement" / measurement_mask_path.name),
            "raw_mask_pixels": int(np.count_nonzero(raw_mask)),
            "measurement_mask_pixels": int(np.count_nonzero(measurement_mask)),
            "mask_refinement": refinement_info,
            "tile_ids": sorted(int(x) for x in det["tile_ids"]),
        }
        _json_write(stats_path, stats)
        stats_paths.append(stats_path)
        summary_items.append({
            "defect_id": defect_id,
            "class_id": int(det["class_id"]),
            "class_name": str(det["class_name"]),
            "confidence": float(det["confidence"]),
            "bbox_xyxy": bbox,
            "raw_mask_pixels": int(np.count_nonzero(raw_mask)),
            "measurement_mask_pixels": int(np.count_nonzero(measurement_mask)),
            "stats_file": str(stats_path),
            "mask_file": str(measurement_mask_path),
            "mask_refinement": refinement_info,
        })

    overlay = _draw_overlay(inference_image, merged, (height, width))
    overlay_path = detections_dir / "detection_overlay.png"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"Could not save YOLO detection overlay: {overlay_path}")

    _json_write(detections_dir / "detections.json", {
        "model_task": model_task,
        "mask_type": (
            "instance_segmentation"
            if model_task == "segment"
            else "rectangular_bbox"
        ),
        "measurement_quality": (
            "SEGMENTATION_MASK"
            if model_task == "segment"
            else "APPROXIMATE_DETECTION_BOX"
        ),
        "approximate_measurement": model_task == "detect",
        "format": "laser_yolo_detections_v1",
        "image_file": cropped_png.name,
        "image_shape": [height, width],
        "model_path": str(model_path),
        "confidence_threshold": conf_threshold,
        "tile_count": tile_count,
        "candidate_instances_before_tile_merge": len(candidates),
        "instances_after_tile_merge": len(merged),
        "measurable_instances": len(stats_paths),
        "detections": summary_items,
    })
    print(f"[YOLO] Candidate masks={len(candidates)}; after overlap merge={len(merged)}; measurable={len(stats_paths)}")
    print(f"[YOLO] Overlay: {overlay_path}")
    return stats_paths
