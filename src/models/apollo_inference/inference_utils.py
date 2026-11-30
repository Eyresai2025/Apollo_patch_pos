        # ============================================================
# YOLO segmentation inference utilities for roi_circle.py
#
# bbox_iou / nms_detections / clean_binary_mask / measure_from_mask
# are ported from "measurement 1.py" (this project's earlier
# SAHI-tiled measurement pipeline). No Qt dependency here.
#
# 2026-07-23: three fixes ported over from the Round_sticker project's
# predict_sticker_tiled.py, after both were found live on real tyre images
# there (round sticker detector, same physical object this file also
# detects). None of the three needed a roi_circle.py change -- all three
# land on run_sticker_inference()'s existing keyword defaults, which the
# GUI's call site (roi_circle.py's run_inference(), around line 2459) never
# overrides except conf_threshold.
#   1. overlap_ratio default 0.1 -> 0.3 (see run_sticker_inference)
#   2. suppress_contained_detections(), a second NMS pass (see below)
#   3. MIN_DET_AREA filter in measure_from_mask (see MEASUREMENT section)
# ============================================================

import math

import cv2
import numpy as np

MIN_DET_AREA = 1500  # px^2. See measure_from_mask -- rejects thin sliver
                      # artifacts left over after tiled inference.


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


def suppress_contained_detections(detections, containment_threshold):
    """Second NMS pass, by AREA not confidence. Tiled inference near a tile
    seam can produce a small partial-object fragment alongside a larger, more
    complete detection of the SAME sticker. Their boxes overlap enough that
    the fragment sits almost entirely inside the larger box, but the size
    mismatch keeps standard IoU low (nms_detections above computes
    intersection/union, and union stays large when one box is much bigger
    than the other) -- verified real case: a 49x96px fragment at conf 0.89
    inside a 171x134px full detection at conf 0.84, true IoU ~0.21, both
    survived nms_detections at iou_threshold=0.45.

    Confidence isn't a safe tie-breaker here either -- the fragment scored
    HIGHER than the full detection in that case -- so this always keeps the
    larger-area box of a contained pair, regardless of score."""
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


def _bbox_intersection(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


# ============================================================
# MASK CLEANING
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


# ============================================================
# MEASUREMENT
# ============================================================

def _classify_box_axes(box_f):
    """Given cv2.boxPoints() output (4 corners, float), determine which of the
    two edge lengths is horizontal-ish ("width") vs vertical-ish ("height"),
    directly from corner geometry -- independent of cv2.minAreaRect's internal
    angle/width/height sign convention (verified empirically to vary/confuse
    across cases; corner-point geometry is unambiguous).

    Also derives a single width-line and height-line: the segment connecting
    the midpoints of one edge-pair runs parallel to, and exactly the length
    of, the OTHER (perpendicular) edge-pair, and always crosses through the
    box's true center (verified empirically) -- giving one caliper line per
    axis, mirroring the manual ROI's P1-P2/P3-P4 lines, with no picked points
    needed.

    Returns a dict: short_px/short_axis/long_px/long_axis (orientation-
    independent true short/long of the shape, unchanged from before) plus
    width_px/width_line/height_px/height_line (resolved onto the image's
    actual horizontal/vertical axes)."""
    p0, p1, p2, p3 = box_f[0], box_f[1], box_f[2], box_f[3]
    edge_a = p1 - p0
    edge_b = p2 - p1
    len_a = float(np.hypot(edge_a[0], edge_a[1]))
    len_b = float(np.hypot(edge_b[0], edge_b[1]))

    theta_a = math.degrees(math.atan2(edge_a[1], edge_a[0])) % 180
    if theta_a > 90:
        theta_a -= 180
    edge_a_axis = "width" if abs(theta_a) <= 45 else "height"
    edge_b_axis = "height" if edge_a_axis == "width" else "width"

    if len_a <= len_b:
        short_px, short_axis, long_px, long_axis = len_a, edge_a_axis, len_b, edge_b_axis
    else:
        short_px, short_axis, long_px, long_axis = len_b, edge_b_axis, len_a, edge_a_axis

    mid_a1, mid_a2 = (p0 + p1) / 2.0, (p2 + p3) / 2.0
    mid_b1, mid_b2 = (p1 + p2) / 2.0, (p3 + p0) / 2.0
    caliper_a = (mid_b1, mid_b2)  # length len_a, direction of edge_a, through center
    caliper_b = (mid_a1, mid_a2)  # length len_b, direction of edge_b, through center

    if edge_a_axis == "width":
        width_px, width_line, height_px, height_line = len_a, caliper_a, len_b, caliper_b
    else:
        width_px, width_line, height_px, height_line = len_b, caliper_b, len_a, caliper_a

    return {
        "short_px": short_px, "short_axis": short_axis,
        "long_px": long_px, "long_axis": long_axis,
        "width_px": width_px, "width_line": width_line,
        "height_px": height_px, "height_line": height_line,
    }


def measure_from_mask(mask):
    """
    Measures object using YOLO mask contour and rotated rectangle.
    """
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(contour))

    if area_px < MIN_DET_AREA:  # was `< 5` (2026-07-23) -- that only rejected
        return None             # near-empty masks. Real sliver artifacts from
                                 # tiled inference run ~300-800px^2; real
                                 # stickers run ~4000-19000px^2. MIN_DET_AREA
                                 # (1500) sits in the gap between the two.

    rect = cv2.minAreaRect(contour)
    box_f = cv2.boxPoints(rect)
    box = np.int32(box_f)

    width_px_raw, height_px_raw = rect[1]

    short_px = float(min(width_px_raw, height_px_raw))
    long_px = float(max(width_px_raw, height_px_raw))

    axes = _classify_box_axes(box_f)

    return {
        "contour": contour,
        "box": box,

        "rect_center": rect[0],

        "raw_rect_width_px": float(width_px_raw),
        "raw_rect_height_px": float(height_px_raw),

        "short_px": short_px,
        "long_px": long_px,
        "short_axis": axes["short_axis"],
        "long_axis": axes["long_axis"],

        "width_px": axes["width_px"],
        "height_px": axes["height_px"],
        "width_line": axes["width_line"],
        "height_line": axes["height_line"],

        "area_px": area_px,
        "angle": float(rect[2]),
    }


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

def ensure_3channel_uint8(image):
    """YOLO expects a 3-channel uint8 image. Source images loaded with
    cv2.IMREAD_UNCHANGED (as ImageCanvas does) can be single-channel
    grayscale and/or a different bit depth (e.g. 16-bit) — normalize/convert
    if so. Mirrors ImageCanvas._make_display()'s conversion logic.

    Handles both single-channel shapes OpenCV can return: (H, W) and (H, W, 1).
    """
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


# ============================================================
# POLYGON -> MASK
# ============================================================

def polygon_to_mask(polygon_xy, image_shape):
    """Rasterize a masks.xy[i] polygon (already in original-image coords)
    into a full-resolution binary mask."""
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
    """Ported verbatim from measurement 1.py's create_slices (already
    validated/production-used elsewhere in this project). Produces
    overlapping tile bounding boxes (x1, y1, x2, y2) covering the full
    image. Collapses to a single (0, 0, image_w, image_h) tile whenever
    image_h <= slice_h and image_w <= slice_w — no special-casing needed
    by callers."""
    step_h = int(slice_h * (1.0 - overlap_ratio))
    step_w = int(slice_w * (1.0 - overlap_ratio))

    step_h = max(1, step_h)
    step_w = max(1, step_w)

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

    slices = list(dict.fromkeys(slices))
    return slices


# ============================================================
# INFERENCE ORCHESTRATOR
# ============================================================

def _predict_local_detections(model, image_local, conf_threshold):
    """Run model.predict on `image_local` (may be the full image or a tile
    crop) and return raw detections with bbox/polygon in image_local's OWN
    local pixel-coordinate space — i.e. not yet offset to any larger
    canvas. Caller is responsible for coordinate-space translation."""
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
    """Translate a tile-local detection's bbox/polygon into full-image
    coordinates given the tile's top-left offset (sx1, sy1). When
    (sx1, sy1) == (0, 0) and image_w/image_h equal the tile's own bounds
    (the fits-in-one-tile case), this is a numeric no-op."""
    bx1, by1, bx2, by2 = det["bbox"]
    x1 = max(0.0, min(bx1 + sx1, float(image_w)))
    y1 = max(0.0, min(by1 + sy1, float(image_h)))
    x2 = max(0.0, min(bx2 + sx1, float(image_w)))
    y2 = max(0.0, min(by2 + sy1, float(image_h)))
    det["bbox"] = [x1, y1, x2, y2]

    polygon = det["polygon"]
    if polygon is not None:
        det["polygon"] = polygon + np.array([sx1, sy1], dtype=polygon.dtype)

    return det


def run_sticker_inference(model, image_bgr, conf_threshold=0.25, iou_threshold=0.45,
                           edge_erosion_px=1, slice_height=1024, slice_width=1024,
                           overlap_ratio=0.3, containment_threshold=0.7):
    """Run YOLO segmentation inference on image_bgr, tiling internally
    (SAHI-style) whenever image_bgr is larger than one slice_height x
    slice_width tile, so small objects in large images aren't destroyed by
    YOLO's internal auto-downscale-to-training-resolution behavior.

    For images that already fit within one slice, this degenerates to a
    single model.predict() call over the whole image (same behavior/cost
    as before this change).

    overlap_ratio default raised 0.1 -> 0.3 (2026-07-23): at 0.1 the overlap
    band between tiles (~103px on a 1024px tile) was smaller than these
    stickers (observed up to ~180px), so one straddling a tile seam could
    end up not fully inside ANY tile -- verified case returned a clean
    semicircle mask at conf 0.93, the rest of the sticker never seen by any
    tile. 0.3 -> ~307px band, comfortably above the largest sticker seen.

    Returns a list of enriched, deduplicated, mask-measured detections,
    same shape as before:
        bbox, score, class_id, class_name,
        contour, box, rect_center, raw_rect_width_px, raw_rect_height_px,
        short_px, long_px, area_px, angle
    """
    image_bgr = ensure_3channel_uint8(image_bgr)
    image_h, image_w = image_bgr.shape[:2]

    slices = create_slices(image_h, image_w, slice_height, slice_width, overlap_ratio)

    raw_detections = []
    for (sx1, sy1, sx2, sy2) in slices:
        crop = image_bgr[sy1:sy2, sx1:sx2]
        if crop.size == 0:
            continue

        tile_detections = _predict_local_detections(model, crop, conf_threshold)
        for det in tile_detections:
            raw_detections.append(_offset_detection(det, sx1, sy1, image_w, image_h))

    # suppress_contained_detections MUST run before nms_detections, not after.
    # Verified real case (2026-07-28): a sticker straddling a tile seam produced
    # a confidently-scored CLIPPED detection (e.g. 0.9567, half the object) in
    # the tile that cut it off, alongside a lower-scored but COMPLETE detection
    # (e.g. 0.8826) in a neighboring tile that fully contained it. Their IoU
    # (~0.52) exceeds iou_threshold, so running nms_detections (score-priority)
    # first discarded the correct, complete detection in favor of the clipped
    # one -- by the time suppress_contained_detections (area-priority) ran, the
    # good detection was already gone, so it had nothing left to prefer. Running
    # containment suppression first, on the full raw candidate pool, lets it see
    # and keep the larger/complete box regardless of score, exactly as intended;
    # nms_detections then only needs to resolve genuine remaining duplicates.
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
