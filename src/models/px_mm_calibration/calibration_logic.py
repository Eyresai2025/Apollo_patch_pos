# ============================================================
# auto_calib_logic.py
#
# Pure logic for the "automated_detect_px_mm_convert" module. No Qt / no GUI
# here, so the whole pipeline can be driven headlessly from a host
# application:
#
#     from auto_calib_logic import (
#         load_model, run_sticker_inference,
#         build_calibration, save_calibration,
#     )
#     model  = load_model("stickers.pt")
#     dets   = run_sticker_inference(model, image_bgr, conf_threshold=0.25)
#     calib  = build_calibration(dets, image_width=image_bgr.shape[1],
#                                sticker_width_mm=6.0, sticker_height_mm=6.0)
#     save_calibration(calib, "calibration.json")
#
# The YOLO detection half (bbox_iou / nms / suppress_contained /
# create_slices / measure_from_mask / run_sticker_inference) is a
# self-contained copy of the SAHI-tiled sticker detector used elsewhere, so
# this file has NO dependency on any other project folder. Only ultralytics
# (YOLO) + opencv + numpy are needed.
#
# The calibration half (build_calibration / segment helpers) writes the
# SAME JSON shape a manual calibration tool produces:
#     {
#       "boundary_lines_px": [<ascending x positions>],
#       "segments": [
#         {"segment": 1, "x_start_px": .., "x_end_px": ..,
#          "label": "..", "width_mm_per_px": .., "height_mm_per_px": ..},
#         ...
#       ]
#     }
# so it is drop-in readable by any tool that already consumes that format.
# The segment-lookup convention is replicated exactly in segment_index_for_x:
# first segment whose boundary line exceeds x, else the last segment.
# ============================================================

import json
from datetime import datetime

import cv2
import numpy as np

MIN_DET_AREA = 1500  # px^2. Rejects thin sliver artifacts left over after
                     # tiled inference (real stickers run ~4000-19000 px^2).


# ============================================================
# MODEL
# ============================================================

def load_model(checkpoint_path, device=None):
    """Load a YOLO segmentation model. `device` is optional ("cpu", "cuda",
    0, ...); None lets ultralytics pick."""
    from ultralytics import YOLO
    model = YOLO(checkpoint_path)
    if device is not None:
        try:
            model.to(device)
        except Exception:
            pass
    return model


# ============================================================
# NMS
# ============================================================

def bbox_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def nms_detections(detections, iou_threshold):
    if not detections:
        return []
    detections = sorted(detections, key=lambda x: x["score"], reverse=True)
    kept = []
    while detections:
        best = detections.pop(0)
        kept.append(best)
        remaining = []
        for det in detections:
            same_class = det["class_id"] == best["class_id"]
            iou = bbox_iou(det["bbox"], best["bbox"])
            if same_class and iou > iou_threshold:
                continue
            remaining.append(det)
        detections = remaining
    return kept


def bbox_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _bbox_intersection(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def suppress_contained_detections(detections, containment_threshold):
    """Second NMS pass, by AREA not confidence: keeps the larger-area box of
    a contained pair (tile-seam fragment sitting inside a complete
    detection), regardless of score."""
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: bbox_area(d["bbox"]), reverse=True)
    kept = []
    for det in detections:
        area = bbox_area(det["bbox"])
        if area <= 0:
            continue
        contained = any(
            k["class_id"] == det["class_id"] and
            _bbox_intersection(det["bbox"], k["bbox"]) / area >= containment_threshold
            for k in kept
        )
        if contained:
            continue
        kept.append(det)
    return kept


# ============================================================
# MASK CLEANING / MEASUREMENT
# ============================================================

def clean_binary_mask(mask, edge_erosion_px=1):
    if mask is None:
        return None
    mask = (mask > 0).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    if edge_erosion_px > 0:
        mask = cv2.erode(mask, kernel, iterations=edge_erosion_px)
    return mask


def measure_from_mask(mask):
    """Measure a sticker's pixel width/height from its mask contour as the
    AXIS-ALIGNED bounding box: horizontal extent -> width_px, vertical extent
    -> height_px.

    Axis-aligned (not a rotated minAreaRect) is correct for calibration: the
    scale distortion runs along the image's X and Y axes, and a 6mm circle --
    rotation-invariant, so unaffected by a tilted label -- images as an
    axis-aligned ellipse whose horizontal / vertical spans ARE the quantities
    width_mm_per_px / height_mm_per_px calibrate. This also matches the manual
    tool (a horizontal P1-P2 line and a vertical P3-P4 line), and makes each
    caliper a clean horizontal / vertical line instead of a tilted one.

    width_line / height_line are [[x1, y1], [x2, y2]] in the mask's own
    (full-image) pixel coords: the horizontal span at mid-height, and the
    vertical span at mid-width."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(contour))
    if area_px < MIN_DET_AREA:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    cx, cy = x + w / 2.0, y + h / 2.0
    return {
        "width_px": float(w),
        "height_px": float(h),
        "width_line": [[float(x), cy], [float(x + w), cy]],
        "height_line": [[cx, float(y)], [cx, float(y + h)]],
        "area_px": area_px,
    }


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

def ensure_3channel_uint8(image):
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def polygon_to_mask(polygon_xy, image_shape):
    image_h, image_w = image_shape[:2]
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    if polygon_xy is None or len(polygon_xy) < 3:
        return mask
    pts = np.array(polygon_xy, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


# ============================================================
# SLICING (SAHI-style tiling)
# ============================================================

def create_slices(image_h, image_w, slice_h, slice_w, overlap_ratio):
    step_h = max(1, int(slice_h * (1.0 - overlap_ratio)))
    step_w = max(1, int(slice_w * (1.0 - overlap_ratio)))
    slices = []
    y = 0
    while y < image_h:
        y2 = min(y + slice_h, image_h)
        y1 = max(0, y2 - slice_h)
        x = 0
        while x < image_w:
            x2 = min(x + slice_w, image_w)
            x1 = max(0, x2 - slice_w)
            slices.append((x1, y1, x2, y2))
            if x + slice_w >= image_w:
                break
            x += step_w
        if y + slice_h >= image_h:
            break
        y += step_h
    return list(dict.fromkeys(slices))


def _predict_local_detections(model, image_local, conf_threshold):
    results = model.predict(source=image_local, conf=conf_threshold, verbose=False)
    if not results:
        return []
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy()
    scores = r.boxes.conf.cpu().numpy()
    class_ids = r.boxes.cls.cpu().numpy().astype(int)
    polygons = r.masks.xy if r.masks is not None else [None] * len(boxes)

    detections = []
    for i in range(len(boxes)):
        class_id = int(class_ids[i])
        if isinstance(model.names, dict):
            class_name = model.names.get(class_id, str(class_id))
        else:
            class_name = model.names[class_id]
        detections.append({
            "bbox": boxes[i].tolist(),
            "score": float(scores[i]),
            "class_id": class_id,
            "class_name": class_name,
            "polygon": polygons[i] if i < len(polygons) else None,
        })
    return detections


def _offset_detection(det, sx1, sy1, image_w, image_h):
    bx1, by1, bx2, by2 = det["bbox"]
    det["bbox"] = [
        max(0.0, min(bx1 + sx1, float(image_w))),
        max(0.0, min(by1 + sy1, float(image_h))),
        max(0.0, min(bx2 + sx1, float(image_w))),
        max(0.0, min(by2 + sy1, float(image_h))),
    ]
    polygon = det["polygon"]
    if polygon is not None:
        det["polygon"] = polygon + np.array([sx1, sy1], dtype=polygon.dtype)
    return det


def run_sticker_inference(model, image_bgr, conf_threshold=0.25, iou_threshold=0.45,
                          edge_erosion_px=1, slice_height=1024, slice_width=1024,
                          overlap_ratio=0.3, containment_threshold=0.7,
                          progress_cb=None):
    """Run SAHI-tiled YOLO segmentation on image_bgr and return a list of
    deduplicated, mask-measured detections, each with:
        bbox (full-image xyxy), score, class_id, class_name,
        width_px, height_px, area_px, box
    """
    image_bgr = ensure_3channel_uint8(image_bgr)
    image_h, image_w = image_bgr.shape[:2]
    slices = create_slices(image_h, image_w, slice_height, slice_width, overlap_ratio)

    raw_detections = []
    for n, (sx1, sy1, sx2, sy2) in enumerate(slices):
        crop = image_bgr[sy1:sy2, sx1:sx2]
        if crop.size == 0:
            continue
        for det in _predict_local_detections(model, crop, conf_threshold):
            raw_detections.append(_offset_detection(det, sx1, sy1, image_w, image_h))
        if progress_cb is not None:
            progress_cb(n + 1, len(slices))

    kept = suppress_contained_detections(raw_detections, containment_threshold)
    kept = nms_detections(kept, iou_threshold)

    enriched = []
    for det in kept:
        polygon = det.pop("polygon")
        if polygon is None or len(polygon) < 3:
            continue
        mask = polygon_to_mask(polygon, (image_h, image_w))
        mask = clean_binary_mask(mask, edge_erosion_px)
        measurement = measure_from_mask(mask)
        if measurement is None:
            continue
        det.update(measurement)
        enriched.append(det)
    return enriched


# ============================================================
# CALIBRATION  (detections -> boundary_lines_px + segments)
# ============================================================

def detection_center_x(det):
    """x-center of a detection. Uses the mask-derived bbox if present, else
    the raw YOLO bbox."""
    x1, _, x2, _ = det["bbox"]
    return (x1 + x2) / 2.0


def segment_index_for_x(x, boundary_lines):
    """Replicates the manual tool's rule EXACTLY: first segment whose
    boundary line exceeds x, else the last segment."""
    for i, line_x in enumerate(boundary_lines):
        if x < line_x:
            return i
    return len(boundary_lines)


def flag_detection(det, median_w, median_h, min_conf=0.25,
                   height_tol=0.30, width_tol=0.50, min_aspect=0.34):
    """Return a list of human-readable warning strings for a detection
    (empty = looks fine). Since there is no human-verified averaging in the
    single-strip workflow, one bad box directly corrupts a segment, so these
    flags surface suspect detections before saving.

    The checks respect the physics of the scan (a 6mm circle imaged where the
    X and Y scales differ becomes an axis-aligned ELLIPSE, so width_px !=
    height_px is normal, NOT a defect):

      - height-outlier: the Y (rotation-direction) scale is ~uniform across
        the whole width, so every sticker's VERTICAL span should be close.
        A height_px far from the median points to a clipped / merged / bad
        mask. (Strongest signal.)
      - width-outlier: the X scale legitimately varies across the width, so
        widths vary too -- only a LARGE deviation from the median width is
        suspicious (looser tolerance).
      - bad-shape: even under anisotropy a 6mm dot shouldn't image as an
        extreme sliver; min/max side below min_aspect is almost certainly a
        broken mask.
      - low-confidence: detection score below min_conf.
    """
    flags = []
    w, h = det.get("width_px", 0.0), det.get("height_px", 0.0)
    if median_h > 0 and abs(h - median_h) / median_h > height_tol:
        flags.append("height-outlier")
    if median_w > 0 and abs(w - median_w) / median_w > width_tol:
        flags.append("width-outlier")
    if max(w, h) > 0 and min(w, h) / max(w, h) < min_aspect:
        flags.append("bad-shape")
    if det.get("score", 1.0) < min_conf:
        flags.append("low-confidence")
    return flags


def build_calibration(detections, image_width, sticker_width_mm=6.0,
                      sticker_height_mm=6.0, basis="both", labels=None,
                      boundary_lines=None):
    """Turn a set of single-strip sticker detections into a calibration dict
    in the manual-tool format.

    Each detection becomes ONE segment. Detections are sorted left->right by
    x-center; a vertical boundary is placed at the midpoint between every pair
    of consecutive x-centers (so each segment holds exactly one sticker). The
    first segment runs from x=0, the last to x=image_width.

      width_mm_per_px  = sticker_width_mm  / detection width_px
      height_mm_per_px = sticker_height_mm / detection height_px

    basis:
      "both"   -> set both rates independently (default).
      "width"  -> use the sticker's width px for BOTH rates (isotropic).
      "height" -> use the sticker's height px for BOTH rates (isotropic).

    labels: optional list (one per sorted detection) of segment label strings.
    boundary_lines: optional explicit, ascending x boundary list to use
      instead of the auto midpoints (e.g. after the user dragged them). When
      given it must have exactly len(detections)-1 entries; each detection is
      then assigned to the segment its x-center falls in.

    Returns a dict ready for save_calibration(). Raises ValueError if there
    are no detections.
    """
    dets = [d for d in detections if d.get("width_px", 0) > 0 and d.get("height_px", 0) > 0]
    if not dets:
        raise ValueError("No usable detections to build a calibration from.")

    dets = sorted(dets, key=detection_center_x)
    centers = [detection_center_x(d) for d in dets]
    n = len(dets)

    if boundary_lines is None:
        boundary_lines = [(centers[i] + centers[i + 1]) / 2.0 for i in range(n - 1)]
    else:
        boundary_lines = sorted(float(b) for b in boundary_lines)

    edges = [0.0] + list(boundary_lines) + [float(image_width)]

    median_w = float(np.median([d["width_px"] for d in dets]))
    median_h = float(np.median([d["height_px"] for d in dets]))

    segments = []
    for i, det in enumerate(dets):
        w_px, h_px = det["width_px"], det["height_px"]
        if basis == "width":
            w_rate = sticker_width_mm / w_px
            h_rate = sticker_width_mm / w_px
        elif basis == "height":
            w_rate = sticker_height_mm / h_px
            h_rate = sticker_height_mm / h_px
        else:
            w_rate = sticker_width_mm / w_px
            h_rate = sticker_height_mm / h_px

        label = (labels[i] if labels and i < len(labels) and labels[i]
                 else f"Segment {i + 1}")
        segments.append({
            "segment": i + 1,
            "x_start_px": edges[i],
            "x_end_px": edges[i + 1],
            "label": label,
            "width_mm_per_px": round(float(w_rate), 8),
            "height_mm_per_px": round(float(h_rate), 8),
            # extra provenance fields (ignored by readers that only want the
            # two rates, kept for traceability of how each rate was derived):
            "sticker_center_x_px": round(float(centers[i]), 2),
            "sticker_width_px": round(float(w_px), 3),
            "sticker_height_px": round(float(h_px), 3),
            "detection_score": round(float(det.get("score", 0.0)), 4),
            "flags": flag_detection(det, median_w, median_h),
        })

    return {
        "title": "Automated px->mm Calibration",
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sticker_width_mm": sticker_width_mm,
        "sticker_height_mm": sticker_height_mm,
        "basis": basis,
        "image_width_px": int(image_width),
        "detection_count": n,
        "boundary_lines_px": [round(float(b), 3) for b in boundary_lines],
        "segments": segments,
    }


def save_calibration(calibration, path):
    """Write the calibration dict to `path` as indented JSON."""
    with open(path, "w") as f:
        json.dump(calibration, f, indent=4)
    return path
