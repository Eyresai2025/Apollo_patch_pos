"""Mask/visualization adapter for the original subpixel measurement script.

It implements only the three functions the supplied measurement code calls
from its unavailable '3d_63sec' module. Manual annotations are stored as
explicit pixel-space polygons (or optionally a full-resolution mask image).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_defect_mask_full_image(stats_path, image_shape):
    """Return (uint8 mask [H,W], stats with exclusive-end bbox_xyxy).

    This adapter accepts the package's 'laser_manual_polygon_v1' JSON format.
    No attempt is made to guess the schema of a different original stats JSON.
    """
    path = Path(stats_path)
    with path.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    if not isinstance(stats, dict):
        raise ValueError(f"Defect stats must contain an object: {path}")

    h, w = (int(v) for v in image_shape)
    stated_shape = stats.get("image_shape")
    if stated_shape is not None and list(stated_shape) != [h, w]:
        raise ValueError(f"Defect stats shape {stated_shape} != image {(h, w)}")
    if stats.get("coordinate_space") != "cropped_original_pixels":
        raise ValueError(
            f"Defect JSON {path} needs coordinate_space='cropped_original_pixels'. "
            "Convert coordinates explicitly rather than guessing from raw/resized images."
        )

    mask = np.zeros((h, w), dtype=np.uint8)
    if "polygon_xy" in stats:
        pts = np.asarray(stats["polygon_xy"], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError("polygon_xy must contain >=3 [x,y] points")
        if not np.isfinite(pts).all():
            raise ValueError("polygon_xy has non-finite coordinates")
        if not ((pts[:, 0] >= 0).all() and (pts[:, 0] < w).all() and
                (pts[:, 1] >= 0).all() and (pts[:, 1] < h).all()):
            raise ValueError("Polygon coordinates are outside the cropped image")
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255)
    elif "mask_file" in stats:
        p = Path(stats["mask_file"])
        if not p.is_absolute():
            p = path.parent / p
        loaded = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if loaded is None or loaded.shape != (h, w):
            raise ValueError(f"Mask must be an existing full-resolution {w}x{h} image: {p}")
        mask[loaded > 0] = 255
    else:
        raise ValueError("Defect JSON must contain polygon_xy or mask_file")

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Selected defect mask has zero pixels")
    actual_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    if "bbox_xyxy" in stats and list(stats["bbox_xyxy"]) != actual_bbox:
        raise ValueError(
            f"Stored bbox {stats['bbox_xyxy']} != polygon/mask bbox {actual_bbox}; "
            "refusing to measure inconsistent coordinates"
        )
    stats["bbox_xyxy"] = actual_bbox
    return mask, stats


def to_uint8_display(img):
    """Convert 8/16-bit grayscale reflectance to a display image only."""
    src = np.asarray(img)
    if src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    if src.dtype == np.uint8:
        return src.copy()
    sample = src[::max(1, src.shape[0] // 1200), ::max(1, src.shape[1] // 1200)]
    finite = sample[np.isfinite(sample)]
    if len(finite) == 0:
        return np.zeros(src.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [1, 99.5])
    if hi <= lo:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        return np.zeros(src.shape, dtype=np.uint8)
    return (np.clip((src.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255)).astype(np.uint8)


def draw_defect_overlay(image_bgr, mask, text=""):
    """Draw semi-transparent red mask plus green outline in place."""
    binary = np.asarray(mask) > 0
    if binary.shape != image_bgr.shape[:2]:
        raise ValueError("Overlay mask and image must be same height/width")
    image_bgr[binary] = (
        0.55 * image_bgr[binary].astype(np.float32) +
        0.45 * np.asarray((0, 0, 255), dtype=np.float32)
    ).astype(np.uint8)
    # Work in ROI to avoid copying or contour-finding across an enormous capture.
    ys, xs = np.nonzero(binary)
    if len(xs):
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        roi = np.ascontiguousarray(binary[y0:y1, x0:x1].astype(np.uint8) * 255)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image_bgr[y0:y1, x0:x1], contours, -1, (0, 255, 0), 1)
    if text:
        cv2.putText(image_bgr, str(text), (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return image_bgr
