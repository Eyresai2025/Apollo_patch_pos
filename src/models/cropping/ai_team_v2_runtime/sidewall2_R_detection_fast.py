import cv2
import numpy as np
from pathlib import Path
import time
import json
import shutil
import os
from concurrent.futures import ThreadPoolExecutor

# ============================================================
# RECIPE-GUIDED FULL-RESOLUTION ANY-ROI DETECTION - SIDEWALL2 FAST VERSION
# ============================================================
#
# PERFORMANCE STRATEGY
# --------------------
# 1. Read the ORIGINAL raw image. Final coordinates/crop are full resolution.
# 2. Use recipe X/Y information only to restrict the search.
# 3. Large template-search windows use FAST_SEARCH_SCALE (0.40); final positions are still full-resolution.
# 4. The coarse match is mapped back to full resolution.
# 5. Only a very small full-resolution window around that coarse position is
#    searched again. Therefore the final R1/R2 coordinates remain full-res.
# 6. Scale 1.00 is tried first. Other scales are tried only if necessary.
# 7. R2 first searches a very small window predicted from R1 + one revolution.
# 8. Failure debug is kept; success debug/result text are disabled by default
#    because disk I/O adds cycle time.
# 9. Original-resolution PNG crop is still saved.
#
# IMPORTANT:
# - No full-image resize is used for the final crop.
# - Canny is NOT used in normal detection (unless USE_FINAL_EDGE_CHECK=True).
# - Recipe score_threshold and method are honored.
# ============================================================


# ============================================================
# 1. PATHS - SIDEWALL2
# ============================================================
#
# ONLY SET THE PATHS YOU WANT TO USE.
#
# INPUT_DIR:
#   Can point to ANY folder containing the raw Sidewall2 images.
#
# OUTPUT_DIR:
#   Can point to ANY folder where the cropped images must be saved.
#
# RECIPE_JSON:
#   Can point to ANY recipe JSON file created for the selected ROI.
#
# TEMPLATE_IMAGE:
#   Keep empty normally.
#   The template for the CURRENT selected ROI is read from the recipe.
#   You may optionally set this only as a manual fallback.
#
# The selected ROI may be:
#   R / R17 / word / number / logo / symbol / any repeatable ROI.
#
TEMPLATE_IMAGE = r"C:\ApolLo_R_Detection\SKU_003\sidewall2\sidewall2_ROI\SKU_003_sidewall2_template.png"

INPUT_DIR = r"C:\ApolLo_R_Detection\SKU_003\sidewall2"
OUTPUT_DIR = r"C:\ApolLo_R_Detection\SKU_003\sidewall2\output"
RECIPE_JSON = r"C:\ApolLo_R_Detection\SKU_003\sidewall2\sidewall2_Recipe\SKU_003_sidewall2_fast_recipe.json"

# Current recipe template is always preferred.
PREFER_RECIPE_TEMPLATE = True


# Dedicated SIDEWALL2 safety setting. Even if an old recipe accidentally says
# "left", this script searches the RIGHT side of the detected tyre.
FORCE_SIDEWALL2_RIGHT = True


# ============================================================
# 2. CROP SETTINGS
# ============================================================
CROP_FULL_WIDTH = True
FIXED_CROP_X = 0
FIXED_CROP_WIDTH = 4096

TOP_EXTRA_Y = 0
BOTTOM_EXTRA_Y = 0
INCLUDE_BOTTOM_R = False


# ============================================================
# 3. SEARCH SETTINGS
# ============================================================
USE_RECIPE_BAND = True
EXTRA_X_MARGIN = 250

# Primary search is still reasonably tolerant, but large-window matching is
# coarse-to-fine so this does not cost as much as the old implementation.
R1_PRIMARY_Y_MARGIN = 2500
R2_PRIMARY_Y_MARGIN = 900
R2_X_PAD = 100

# Fallback R2 geometry.
R2_FALLBACK_MIN_GAP_RATIO = 0.50
R2_FALLBACK_MAX_GAP_RATIO = 1.50

# Pair validation.
MAX_PAIR_X_DISTANCE = 250
REV_DISTANCE_TOLERANCE_RATIO = 0.05
REV_DISTANCE_TOLERANCE_MIN = 1000

# Used only if the recipe does not provide score_threshold.
FINAL_MIN_SCORE = 0.40


# ============================================================
# 4. SPEED SETTINGS
# ============================================================
# Large-window matching is performed at 40% in X and Y and then refined at
# full resolution locally. Detection order/thresholds remain unchanged.
FAST_SEARCH_SCALE = 0.40

# Full-resolution refinement window around the mapped coarse candidate.
REFINE_X_PAD = 90
REFINE_Y_PAD = 160

# Scale 1.0 first. Only try fallback scales when the primary candidate is not
# confidently accepted.
PRIMARY_TEMPLATE_SCALE = 1.00
FALLBACK_TEMPLATE_SCALES = (0.95, 1.05, 0.90, 1.10)
TEMPLATE_SCALES = (PRIMARY_TEMPLATE_SCALE,) + FALLBACK_TEMPLATE_SCALES

# If exact scale produces a score this high, do not test other scales.
PRIMARY_SCORE_STOP = 0.55

# For a low exact-scale result, test nearby scales only. If these are also weak
# the normal R1/R2 fallback geometry is then used.
TRY_FALLBACK_SCALES = True

# Faster tyre boundary estimate; raw image is not resized.
BOUNDARY_ROW_STEP = 250
BOUNDARY_SMOOTH = 51
BOUNDARY_THRESHOLD_FRACTION = 0.18


# ============================================================
# 5. OPTIONAL EDGE VERIFICATION
# ============================================================
# Keep OFF for lowest cycle time. Main detection is grayscale template matching.
USE_FINAL_EDGE_CHECK = False
FINAL_EDGE_MIN = 0.03
FINAL_EDGE_WEIGHT = 0.15
FINAL_GRAY_WEIGHT = 0.85
BLUR_SIZE = 3
CANNY_LOW = 25
CANNY_HIGH = 150


# ============================================================
# 6. OUTPUT / DEBUG SETTINGS
# ============================================================
# The output root is split into TWO verification folders:
#   OUTPUT_DIR\Cropped_Images
#       - accepted crops
#       - provisional crops when R1/R2 geometry is good but score is too low
#   OUTPUT_DIR\Detection_Debug
#       - annotated raw image for EVERY input image
#       - R1/R2 template-vs-detected-patch comparison images
#       - per-image text report
#
# This is intentionally verification-heavy. Once Sidewall2 is tuned and stable,
# you can turn some of these OFF to reduce disk I/O and cycle time.
SAVE_DETECTION_DEBUG_EVERY_IMAGE = False
SAVE_CANDIDATE_COMPARE = False
SAVE_RESULT_TEXT_EVERY_IMAGE = False

# If R1/R2 geometry is plausible, the circumferential crop is considered a
# SUCCESS even when template score is below the recipe threshold. This matches
# the production requirement: cropping success is the process result; R score is
# still reported separately for verification.
SAVE_CROP_ON_GEOMETRY_PASS = True
COUNT_GEOMETRY_CROP_AS_SUCCESS = True

# Verification/debug image keeps the COMPLETE RAW image including background.
# Tyre edges are marked on top of the raw image. This old setting is retained
# only for backward compatibility and is not used by the current debug view.
TYRE_ONLY_DEBUG_INSET_PX = 12

# Mark the exact taught R X-region (recipe band_cols) from TOP to BOTTOM of the
# tyre-only verification image. This is separate from the wider search margin.
MARK_EXACT_R_REGION = True
R_REGION_SHADE_ALPHA = 0.10

# Legacy flags kept for compatibility with the rest of this file.
SAVE_SUCCESS_DEBUG = False
SAVE_FAILURE_DEBUG = False
SAVE_RESULT_TEXT = False

# Debug raw overview. Width-only scaling keeps the complete long tyre visible
# and gives enough horizontal resolution to see which X location was selected.
DEBUG_MAX_WIDTH = 1400
DEBUG_JPEG_QUALITY = 90

# Candidate comparison image adds a small margin around the detected R so you
# can visually compare TEMPLATE | DETECTED RAW PATCH.
CANDIDATE_CONTEXT_X = 80
CANDIDATE_CONTEXT_Y = 80

# PNG compression 0 is fastest (larger files, minimum CPU compression time).
PNG_COMPRESSION = 0

# Fast production crop encoding.
# The crop pixels are unchanged; only the storage encoding changes.
# PNG is lossless; compression level 0 is used for fastest PNG output.
CROP_OUTPUT_EXTENSION = ".png"

# Print detailed candidate diagnostics. Enable temporarily if you want every
# template scale printed in the console.
VERBOSE_CANDIDATES = False

# ============================================================
# PERFORMANCE-ONLY OPTIMIZATIONS
# ============================================================
# Detection windows, thresholds, template scales, candidate ranking, geometry,
# and crop coordinates are unchanged. These settings only execute independent
# existing work concurrently / overlap PNG disk I/O with the next image.
PARALLEL_FALLBACK_SCALES = True
FALLBACK_SCALE_WORKERS = 2

ASYNC_PNG_SAVE = True
ASYNC_PNG_MAX_PENDING = 2


# ============================================================
# 7. OPENCV
# ============================================================
try:
    cv2.setUseOptimized(True)

    # Runtime-only acceleration. Detection/crop logic is unchanged.
    try:
        if hasattr(cv2, "ipp"):
            cv2.ipp.setUseIPP(True)
    except Exception:
        pass

    # Avoid excessive thread scheduling while still using the CPU efficiently.
    _cpu_count = os.cpu_count() or 4
    cv2.setNumThreads(max(1, min(8, _cpu_count)))
except Exception:
    pass


# ============================================================
# 7A. PERFORMANCE EXECUTORS
# ============================================================
_SCALE_EXECUTOR = None
_PNG_EXECUTOR = None
_PENDING_PNG_SAVES = []


def _get_scale_executor():
    global _SCALE_EXECUTOR
    if (
        PARALLEL_FALLBACK_SCALES
        and FALLBACK_SCALE_WORKERS > 1
        and _SCALE_EXECUTOR is None
    ):
        _SCALE_EXECUTOR = ThreadPoolExecutor(
            max_workers=int(FALLBACK_SCALE_WORKERS),
            thread_name_prefix="roi_scale",
        )
    return _SCALE_EXECUTOR


def _write_png(path: Path, image: np.ndarray) -> bool:
    return bool(
        cv2.imwrite(
            str(path),
            image,
            [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
        )
    )


def _reap_png_saves(wait_oldest: bool = False):
    global _PENDING_PNG_SAVES

    if not _PENDING_PNG_SAVES:
        return

    remaining = []
    waited = False

    for path, future in _PENDING_PNG_SAVES:
        should_wait = (
            wait_oldest
            and not waited
            and len(_PENDING_PNG_SAVES) >= int(ASYNC_PNG_MAX_PENDING)
        )

        if future.done() or should_wait:
            waited = waited or should_wait
            ok = bool(future.result())
            if not ok:
                raise RuntimeError(f"Failed to save PNG crop: {path}")
        else:
            remaining.append((path, future))

    _PENDING_PNG_SAVES = remaining


def _queue_png_save(path: Path, image: np.ndarray):
    """
    Save exactly the same PNG pixels/options as before, but allow the disk write
    to overlap the next tyre's CPU detection work.
    """
    global _PNG_EXECUTOR, _PENDING_PNG_SAVES

    if not ASYNC_PNG_SAVE:
        return _write_png(path, image)

    if _PNG_EXECUTOR is None:
        _PNG_EXECUTOR = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="crop_png",
        )

    # Keep memory bounded. If the writer is behind, wait only when the small
    # queue is full.
    _reap_png_saves(wait_oldest=True)

    future = _PNG_EXECUTOR.submit(
        _write_png,
        path,
        image,
    )
    _PENDING_PNG_SAVES.append((path, future))
    return True


def _flush_performance_workers():
    global _SCALE_EXECUTOR, _PNG_EXECUTOR, _PENDING_PNG_SAVES

    png_errors = []

    for path, future in _PENDING_PNG_SAVES:
        try:
            if not bool(future.result()):
                png_errors.append(str(path))
        except Exception as exc:
            png_errors.append(f"{path}: {exc}")

    _PENDING_PNG_SAVES = []

    if _PNG_EXECUTOR is not None:
        _PNG_EXECUTOR.shutdown(wait=True)
        _PNG_EXECUTOR = None

    if _SCALE_EXECUTOR is not None:
        _SCALE_EXECUTOR.shutdown(wait=True)
        _SCALE_EXECUTOR = None

    if png_errors:
        raise RuntimeError(
            "PNG save failure(s):\n" + "\n".join(png_errors)
        )


# ============================================================
# 8. BASIC HELPERS
# ============================================================
def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not read image:\n{path}")
    return image


def resize_image(image: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-9:
        return image
    h, w = image.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_gray(image: np.ndarray) -> np.ndarray:
    if BLUR_SIZE < 3:
        return image
    k = BLUR_SIZE if BLUR_SIZE % 2 else BLUR_SIZE + 1
    return cv2.GaussianBlur(image, (k, k), 0)


def make_edges(image: np.ndarray) -> np.ndarray:
    return cv2.Canny(preprocess_gray(image), CANNY_LOW, CANNY_HIGH)


def normalize_match_score(method: int, min_val: float, max_val: float):
    if method == cv2.TM_SQDIFF:
        # TM_SQDIFF itself is not normalized, so convert its raw value only for
        # compatibility with old recipes. In practice your recipe uses method 5.
        return 1.0 - float(min_val), True
    if method == cv2.TM_SQDIFF_NORMED:
        return 1.0 - float(min_val), True
    return float(max_val), False


def candidate_summary(candidate):
    if candidate is None:
        return "None"
    return (
        f"score={candidate['score']:.4f} "
        f"X={candidate['x']} Y={candidate['y']} "
        f"scale={candidate['template_scale']:.2f}"
    )


# ============================================================
# 9. FAST TYRE BOUNDARY / MID DETECTION - SIDEWALL2
# ============================================================
def _odd_kernel(value: int, maximum: int) -> int:
    """Return a safe odd 1-D kernel size."""
    value = max(1, int(value))
    maximum = max(1, int(maximum))
    if maximum % 2 == 0:
        maximum -= 1
    value = min(value, maximum)
    if value % 2 == 0:
        value -= 1
    return max(1, value)


def _binary_segments(mask: np.ndarray):
    """Return inclusive [start, end] runs from a 1-D binary mask."""
    # Use a signed integer dtype before np.diff so falling edges become -1
    # instead of uint8 underflow (255).
    m = (np.asarray(mask).ravel() > 0).astype(np.int16)
    if m.size == 0:
        return []
    d = np.diff(np.r_[0, m, 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def _close_1d(mask: np.ndarray, gap: int) -> np.ndarray:
    """Bridge small horizontal gaps in a 1-D tyre mask."""
    w = int(mask.size)
    if w <= 2:
        return mask
    k = _odd_kernel(gap, w)
    if k < 3:
        return mask
    kernel = np.ones((1, k), dtype=np.uint8)
    closed = cv2.morphologyEx(
        mask.astype(np.uint8).reshape(1, -1),
        cv2.MORPH_CLOSE,
        kernel,
    )
    return closed.ravel()


def detect_tyre_boundary(img: np.ndarray, recipe: dict | None = None) -> dict:
    """
    Detect BOTH outer tyre edges and the split between left/right sidewall.

    SIDEWALL2 requirement:
      tyre LEFT EDGE -------- tyre MID -------- tyre RIGHT EDGE
                                           ^^^^^^^^^^^^^^^^^^^
                                           search R only here

    The recipe already contains boundary parameters. The original sidewall1
    runtime did not use most of them, so this version uses them here.

    The detector combines:
      1) persistent horizontal-gradient energy, and
      2) vertical texture variation.

    Outside the tyre is normally flatter; the tyre sidewall is textured.
    After thresholding, small gaps are bridged and the widest plausible tyre
    segment becomes [left_edge, right_edge].

    If boundary evidence is weak, it safely falls back to the full image. The
    R search is STILL restricted to the right half for sidewall2.
    """
    h, w = img.shape[:2]
    recipe = recipe or {}

    row_step = max(1, int(recipe.get("boundary_row_step", BOUNDARY_ROW_STEP)))
    smooth = int(recipe.get("boundary_smooth", BOUNDARY_SMOOTH))
    threshold_fraction = float(
        recipe.get(
            "boundary_edge_thr",
            recipe.get("first_half_thr", BOUNDARY_THRESHOLD_FRACTION),
        )
    )
    close_gap = int(recipe.get("boundary_mask_close_gap", 41))
    bridge_gap = int(recipe.get("boundary_bridge_gap", 301))
    edge_pad = max(0, int(recipe.get("boundary_edge_pad", 10)))
    min_segment_width = max(3, int(recipe.get("boundary_min_segment_width", 25)))
    min_width_ratio = float(recipe.get("boundary_min_width_ratio", 0.35))
    min_width_ratio = min(max(min_width_ratio, 0.05), 1.0)

    sub = img[::row_step, :]
    if sub.shape[0] < 2 or w < 8:
        left_edge, right_edge = 0, w - 1
        mid = w // 2
        return {
            "left_edge": left_edge,
            "right_edge": right_edge,
            "mid": mid,
            "source": "fallback_full_image",
        }

    # Persistent left/right edge response over many rows.
    gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    grad_profile = np.mean(np.abs(gx), axis=0)

    # Sidewall texture variation. This helps distinguish tyre body from flatter
    # background even when the outer edge itself is not extremely bright.
    texture_profile = np.std(sub.astype(np.float32), axis=0)

    def robust_normalize(profile: np.ndarray) -> np.ndarray:
        p = np.asarray(profile, dtype=np.float32)
        lo = float(np.percentile(p, 5))
        hi = float(np.percentile(p, 95))
        if hi - lo <= 1e-6:
            lo = float(p.min())
            hi = float(p.max())
        if hi - lo <= 1e-6:
            return np.zeros_like(p, dtype=np.float32)
        return np.clip((p - lo) / (hi - lo), 0.0, 1.0)

    grad_n = robust_normalize(grad_profile)
    texture_n = robust_normalize(texture_profile)

    # Outer edges dominate grad_n while embossed sidewall detail keeps
    # texture_n active inside the tyre. Using both makes the detected tyre
    # segment more stable than taking first/last strong gradient column.
    profile = 0.60 * grad_n + 0.40 * texture_n

    if smooth >= 3:
        ks = _odd_kernel(smooth, w)
        if ks >= 3:
            profile = cv2.GaussianBlur(
                profile.reshape(1, -1), (ks, 1), 0
            ).ravel()

    if float(profile.max() - profile.min()) <= 1e-6:
        left_edge, right_edge = 0, w - 1
        source = "fallback_flat_profile"
    else:
        pmin = float(profile.min())
        pmax = float(profile.max())
        normalized = (profile - pmin) / max(pmax - pmin, 1e-6)

        mask = (normalized >= threshold_fraction).astype(np.uint8)
        mask = _close_1d(mask, close_gap)

        # Remove tiny isolated islands before the larger bridge.
        cleaned = np.zeros_like(mask)
        for seg_start, seg_end in _binary_segments(mask):
            if seg_end - seg_start + 1 >= min_segment_width:
                cleaned[seg_start:seg_end + 1] = 1
        if np.any(cleaned):
            mask = cleaned

        mask = _close_1d(mask, bridge_gap)
        segments = _binary_segments(mask)

        min_tyre_width = max(min_segment_width, int(round(w * min_width_ratio)))
        plausible = [
            (seg_start, seg_end)
            for seg_start, seg_end in segments
            if seg_end - seg_start + 1 >= min_tyre_width
        ]

        if not plausible and segments:
            # If the strict width test fails, keep the widest segment rather
            # than throwing away valid edge evidence.
            plausible = segments

        if plausible:
            left_edge, right_edge = max(
                plausible,
                key=lambda ab: ab[1] - ab[0] + 1,
            )
            left_edge = max(0, left_edge - edge_pad)
            right_edge = min(w - 1, right_edge + edge_pad)
            source = "detected_both_edges"
        else:
            left_edge, right_edge = 0, w - 1
            source = "fallback_no_segment"

    # Recipe offsets, if present.
    left_edge = max(
        0,
        int(left_edge) - max(0, int(recipe.get("left_edge_outset_px", 0))),
    )
    right_edge = min(
        w - 1,
        int(right_edge) - max(0, int(recipe.get("right_edge_inset_px", 0))),
    )

    if right_edge <= left_edge:
        left_edge, right_edge = 0, w - 1
        source = "fallback_invalid_edges"

    # Your sidewall2 recipe has use_image_mid_split=true. Respect it when set;
    # otherwise use the midpoint of the detected tyre edges.
    if bool(recipe.get("use_image_mid_split", False)):
        mid = w // 2
        mid_source = "image_mid"
    else:
        mid = (left_edge + right_edge) // 2
        mid_source = "tyre_mid"

    # Keep split inside the tyre.
    if right_edge - left_edge >= 4:
        mid = max(left_edge + 1, min(int(mid), right_edge - 1))
    else:
        mid = (left_edge + right_edge) // 2

    return {
        "left_edge": int(left_edge),
        "right_edge": int(right_edge),
        "mid": int(mid),
        "source": source,
        "mid_source": mid_source,
    }


# ============================================================
# 10. RECIPE LOADING
# ============================================================
def _parse_roi_box(value):
    """Return [x1, y1, x2, y2] or None."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None

    try:
        box = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        return None

    if box[2] <= box[0] or box[3] <= box[1]:
        return None

    return box


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def load_recipe(path: Path) -> dict:
    """
    Load a recipe for ANY taught Sidewall2 ROI.

    Preferred generic recipe fields:
        roi_name
        roi1_box
        roi2_box
        roi1_top_y
        roi2_top_y
        one_rev_height
        score_threshold
        method
        roi_side
        template_path

    Backward-compatible old R recipe fields are also supported:
        r1_box / r2_box
        r1_top_y / r2_top_y
        r_anchor
        band_cols
        expected_center

    IMPORTANT:
    The detector below is NOT changed. This function only converts whichever
    recipe format is supplied into the same internal fields the existing
    Sidewall2 detector already uses.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Recipe JSON not found:\n{path}"
        )

    with open(path, "r", encoding="utf-8-sig") as f:
        recipe = json.load(f)

    if not isinstance(recipe, dict):
        raise ValueError(
            "Recipe JSON must contain a JSON object."
        )

    roi_anchor = recipe.get("roi_anchor", {})
    marker_anchor = recipe.get("marker_anchor", {})
    r_anchor = recipe.get("r_anchor", {})

    if not isinstance(roi_anchor, dict):
        roi_anchor = {}
    if not isinstance(marker_anchor, dict):
        marker_anchor = {}
    if not isinstance(r_anchor, dict):
        r_anchor = {}

    # --------------------------------------------------------
    # ROI1 / ROI2 boxes
    # --------------------------------------------------------
    roi1_box = _first_not_none(
        _parse_roi_box(recipe.get("roi1_box")),
        _parse_roi_box(recipe.get("marker1_box")),
        _parse_roi_box(recipe.get("anchor1_box")),
        _parse_roi_box(recipe.get("roi_box")),
        _parse_roi_box(recipe.get("template_box")),
        _parse_roi_box(recipe.get("r1_box")),
        _parse_roi_box(roi_anchor.get("ROI1_box")),
        _parse_roi_box(marker_anchor.get("marker1_box")),
        _parse_roi_box(r_anchor.get("R1_box")),
    )

    roi2_box = _first_not_none(
        _parse_roi_box(recipe.get("roi2_box")),
        _parse_roi_box(recipe.get("marker2_box")),
        _parse_roi_box(recipe.get("anchor2_box")),
        _parse_roi_box(recipe.get("r2_box")),
        _parse_roi_box(roi_anchor.get("ROI2_box")),
        _parse_roi_box(marker_anchor.get("marker2_box")),
        _parse_roi_box(r_anchor.get("R2_box")),
    )

    # --------------------------------------------------------
    # Taught ROI1 / ROI2 Y positions
    # --------------------------------------------------------
    roi1_top_y = _first_not_none(
        recipe.get("roi1_top_y"),
        recipe.get("marker1_top_y"),
        recipe.get("anchor1_top_y"),
        recipe.get("r1_top_y"),
        roi_anchor.get("ROI1_top_y"),
        marker_anchor.get("marker1_top_y"),
        r_anchor.get("R1_top_y"),
        roi1_box[1] if roi1_box else None,
    )

    roi2_top_y = _first_not_none(
        recipe.get("roi2_top_y"),
        recipe.get("marker2_top_y"),
        recipe.get("anchor2_top_y"),
        recipe.get("r2_top_y"),
        roi_anchor.get("ROI2_top_y"),
        marker_anchor.get("marker2_top_y"),
        r_anchor.get("R2_top_y"),
        roi2_box[1] if roi2_box else None,
    )

    # --------------------------------------------------------
    # One revolution
    # --------------------------------------------------------
    one_rev = _first_not_none(
        recipe.get("one_rev_height"),
        recipe.get("circumference_px"),
        roi_anchor.get("one_rev_height"),
        marker_anchor.get("one_rev_height"),
        r_anchor.get("one_rev_height"),
    )

    if (
        one_rev is None
        and roi1_top_y is not None
        and roi2_top_y is not None
    ):
        one_rev = (
            float(roi2_top_y)
            - float(roi1_top_y)
        )

    if roi1_top_y is None:
        raise ValueError(
            "Recipe needs roi1_box/roi1_top_y "
            "(old r1_box/r1_top_y is also supported)."
        )

    if one_rev is None or float(one_rev) <= 0:
        raise ValueError(
            "Recipe needs a positive one_rev_height/circumference_px "
            "or both ROI1 and ROI2 taught positions."
        )

    if roi2_top_y is None:
        roi2_top_y = (
            float(roi1_top_y)
            + float(one_rev)
        )

    # --------------------------------------------------------
    # ROI X band
    # Existing detector still receives _band_x1 / _band_x2.
    # --------------------------------------------------------
    band = recipe.get("band_cols")
    expected = recipe.get("expected_center")

    if roi1_box is not None:
        band_x1 = int(roi1_box[0])
        band_x2 = int(roi1_box[2])

        expected_x = int(
            round(
                (roi1_box[0] + roi1_box[2])
                / 2.0
            )
        )

        expected_y = int(
            round(
                (roi1_box[1] + roi1_box[3])
                / 2.0
            )
        )

    else:
        if (
            not isinstance(band, (list, tuple))
            or len(band) != 2
        ):
            raise ValueError(
                "Recipe needs roi1_box (preferred) "
                "or old band_cols=[x1,x2]."
            )

        band_x1 = int(
            round(float(band[0]))
        )

        band_x2 = int(
            round(float(band[1]))
        )

        if (
            isinstance(expected, (list, tuple))
            and len(expected) == 2
        ):
            expected_x = int(
                round(float(expected[0]))
            )

            expected_y = int(
                round(float(expected[1]))
            )
        else:
            expected_x = (
                band_x1 + band_x2
            ) // 2

            expected_y = int(
                round(float(roi1_top_y))
            )

    if band_x2 <= band_x1:
        raise ValueError(
            "Invalid ROI X range in recipe."
        )

    # --------------------------------------------------------
    # Normalize into the SAME internal fields used by the
    # original Sidewall2 detection/crop logic.
    # --------------------------------------------------------
    recipe["_r1_top_y"] = int(
        round(float(roi1_top_y))
    )

    recipe["_r2_top_y"] = int(
        round(float(roi2_top_y))
    )

    recipe["_one_rev_height"] = int(
        round(float(one_rev))
    )

    recipe["_band_x1"] = int(band_x1)
    recipe["_band_x2"] = int(band_x2)

    recipe["_expected_x"] = int(expected_x)
    recipe["_expected_y"] = int(expected_y)

    recipe["_search_margin_y"] = int(
        round(
            float(
                recipe.get(
                    "search_margin_y",
                    R1_PRIMARY_Y_MARGIN,
                )
            )
        )
    )

    recipe["_score_threshold"] = float(
        recipe.get(
            "score_threshold",
            FINAL_MIN_SCORE,
        )
    )

    # --------------------------------------------------------
    # Sidewall2 must ALWAYS remain RIGHT.
    # --------------------------------------------------------
    roi_side = str(
        recipe.get("roi_side", "right")
    ).lower()

    if FORCE_SIDEWALL2_RIGHT:
        roi_side = "right"

    if roi_side not in {"left", "right"}:
        roi_side = "right"

    recipe["_roi_side"] = roi_side

    # Generic ROI name for console/debug only.
    recipe["_roi_name"] = str(
        recipe.get(
            "roi_name",
            recipe.get(
                "marker_name",
                recipe.get(
                    "template_name",
                    "ROI",
                ),
            ),
        )
    )

    recipe["_roi1_box"] = roi1_box
    recipe["_roi2_box"] = roi2_box

    # --------------------------------------------------------
    # Existing OpenCV matching method mapping - unchanged.
    # --------------------------------------------------------
    method = int(
        recipe.get("method", 5)
    )

    if method == 5:
        recipe["_method"] = cv2.TM_CCOEFF_NORMED
    elif method == 3:
        recipe["_method"] = cv2.TM_CCORR_NORMED
    elif method == 1:
        recipe["_method"] = cv2.TM_SQDIFF
    else:
        recipe["_method"] = cv2.TM_CCOEFF_NORMED

    recipe["_model"] = str(
        recipe.get(
            "model",
            recipe.get(
                "roi_name",
                "ANY_ROI",
            ),
        )
    )

    return recipe


def get_runtime_threshold(recipe: dict) -> float:
    return float(recipe.get("_score_threshold", FINAL_MIN_SCORE))


# ============================================================
# 11. TEMPLATE CACHE
# ============================================================
def build_template_cache(template: np.ndarray, scales) -> dict:
    cache = {}
    for scale in scales:
        scale = float(scale)
        scaled = resize_image(template, scale)
        coarse = resize_image(scaled, FAST_SEARCH_SCALE)

        entry = {
            "scale": scale,
            "gray": np.ascontiguousarray(scaled),
            "coarse_gray": np.ascontiguousarray(coarse),
            "width": int(scaled.shape[1]),
            "height": int(scaled.shape[0]),
        }

        # Do not spend startup CPU/memory creating edges unless edge verification
        # is actually enabled.
        if USE_FINAL_EDGE_CHECK:
            entry["edges"] = make_edges(scaled)

        cache[scale] = entry

    return cache


# ============================================================
# 12. SIDEWALL2 SEARCH BANDS
# ============================================================
def get_sidewall_band(raw_shape, recipe, boundary) -> tuple[int, int]:
    """
    Full detected SIDEWALL half.

    For SIDEWALL2 this is from tyre/image midpoint to the detected RIGHT tyre
    edge. This is the geometry fallback if the narrow recipe X band is shifted.
    """
    _, w = raw_shape[:2]

    if recipe["_roi_side"] == "right":
        x0 = max(boundary["left_edge"], boundary["mid"])
        x1 = boundary["right_edge"] + 1
    else:
        x0 = boundary["left_edge"]
        x1 = min(boundary["right_edge"] + 1, boundary["mid"] + 1)

    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    return x0, x1


def get_recipe_band(raw_shape, recipe, boundary) -> tuple[int, int]:
    """
    Fast PRIMARY band.

    First use the taught recipe X band, but clip it to the detected tyre side.
    If that intersection becomes invalid, use the full sidewall band.
    """
    _, w = raw_shape[:2]
    side_x0, side_x1 = get_sidewall_band(raw_shape, recipe, boundary)

    if USE_RECIPE_BAND:
        x0 = max(side_x0, recipe["_band_x1"] - EXTRA_X_MARGIN)
        x1 = min(side_x1, recipe["_band_x2"] + EXTRA_X_MARGIN)
        if x1 - x0 < 10:
            x0, x1 = side_x0, side_x1
    else:
        x0, x1 = side_x0, side_x1

    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    return x0, x1


# ============================================================
# 13. FULL-RES MATCH IN A SMALL WINDOW
# ============================================================
def match_fullres_window(
    raw: np.ndarray,
    template_data: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    method: int,
):
    h, w = raw.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(y0 + 1, min(int(y1), h))

    tpl = template_data["gray"]
    th, tw = tpl.shape[:2]
    roi = raw[y0:y1, x0:x1]

    if roi.shape[0] < th or roi.shape[1] < tw:
        return None

    roi = np.ascontiguousarray(roi)
    result = cv2.matchTemplate(roi, tpl, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    score, use_min = normalize_match_score(method, min_val, max_val)
    loc = min_loc if use_min else max_loc

    return {
        "score": float(score),
        "x": int(x0 + loc[0]),
        "y": int(y0 + loc[1]),
        "template_w": int(tw),
        "template_h": int(th),
    }


# ============================================================
# 14. COARSE-TO-FINE MATCH
# ============================================================
def coarse_to_fine_match(
    raw: np.ndarray,
    template_data: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    method: int,
):
    """
    Search a large ROI at FAST_SEARCH_SCALE, map the result back to raw pixels,
    then refine around that location at full resolution.

    The returned X/Y are always ORIGINAL raw-image coordinates.
    """
    h, w = raw.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(y0 + 1, min(int(y1), h))

    tpl_coarse = template_data["coarse_gray"]
    cth, ctw = tpl_coarse.shape[:2]
    roi = raw[y0:y1, x0:x1]

    if roi.shape[0] < template_data["height"] or roi.shape[1] < template_data["width"]:
        return None

    # Downscale ONLY the search ROI for locating the approximate candidate.
    coarse_w = max(1, int(round(roi.shape[1] * FAST_SEARCH_SCALE)))
    coarse_h = max(1, int(round(roi.shape[0] * FAST_SEARCH_SCALE)))
    coarse_roi = cv2.resize(roi, (coarse_w, coarse_h), interpolation=cv2.INTER_AREA)
    coarse_roi = np.ascontiguousarray(coarse_roi)

    if coarse_roi.shape[0] < cth or coarse_roi.shape[1] < ctw:
        return None

    result = cv2.matchTemplate(coarse_roi, tpl_coarse, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    _, use_min = normalize_match_score(method, min_val, max_val)
    loc = min_loc if use_min else max_loc

    # Map approximate top-left from coarse ROI back to raw coordinates.
    approx_x = int(round(x0 + loc[0] / FAST_SEARCH_SCALE))
    approx_y = int(round(y0 + loc[1] / FAST_SEARCH_SCALE))

    tw = template_data["width"]
    th = template_data["height"]

    # Tiny full-res refinement area. This is where the final coordinate comes
    # from, so crop accuracy is not reduced by the coarse search.
    rx0 = max(x0, approx_x - REFINE_X_PAD)
    rx1 = min(x1, approx_x + tw + REFINE_X_PAD)
    ry0 = max(y0, approx_y - REFINE_Y_PAD)
    ry1 = min(y1, approx_y + th + REFINE_Y_PAD)

    refined = match_fullres_window(raw, template_data, rx0, rx1, ry0, ry1, method)
    if refined is None:
        return None

    refined["coarse_x"] = approx_x
    refined["coarse_y"] = approx_y
    return refined


# ============================================================
# 15. SEARCH BEST R - EXACT SCALE FIRST, FALLBACK SCALES ON DEMAND
# ============================================================
def search_best_r_fast(
    raw: np.ndarray,
    template_cache: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    recipe: dict,
    expected_x: int | None = None,
    expected_y: int | None = None,
    label: str = "R",
    preferred_scale: float | None = None,
    allow_fallback_scales: bool = True,
):
    """
    SAME detection logic as the supplied code.

    Performance-only difference:
      - primary scale is still evaluated first
      - the same early-stop rules are still applied
      - only when primary does NOT early-stop, the remaining independent
        fallback scales can run concurrently
      - candidate math/ranking and returned candidate are unchanged
    """
    h, w = raw.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(y0 + 1, min(int(y1), h))

    roi = raw[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    threshold = get_runtime_threshold(recipe)
    method = recipe["_method"]

    if preferred_scale is None:
        first_scale = PRIMARY_TEMPLATE_SCALE
    else:
        first_scale = float(preferred_scale)

    ordered_scales = [float(first_scale)]
    if allow_fallback_scales and TRY_FALLBACK_SCALES:
        for s in TEMPLATE_SCALES:
            s = float(s)
            if all(abs(s - e) > 1e-9 for e in ordered_scales):
                ordered_scales.append(s)

    # Same one-time coarse ROI resize as the supplied optimized code.
    coarse_w = max(1, int(round(roi.shape[1] * FAST_SEARCH_SCALE)))
    coarse_h = max(1, int(round(roi.shape[0] * FAST_SEARCH_SCALE)))
    coarse_roi = cv2.resize(
        roi,
        (coarse_w, coarse_h),
        interpolation=cv2.INTER_AREA,
    )

    def evaluate_scale(scale: float):
        data = template_cache.get(float(scale))
        if data is None:
            return None

        if (
            roi.shape[0] < int(data["height"])
            or roi.shape[1] < int(data["width"])
        ):
            return None

        tpl_coarse = data["coarse_gray"]
        cth, ctw = tpl_coarse.shape[:2]
        if coarse_roi.shape[0] < cth or coarse_roi.shape[1] < ctw:
            return None

        result_map = cv2.matchTemplate(
            coarse_roi,
            tpl_coarse,
            method,
        )
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result_map)
        _, use_min = normalize_match_score(
            method,
            min_val,
            max_val,
        )
        loc = min_loc if use_min else max_loc

        approx_x = int(round(x0 + loc[0] / FAST_SEARCH_SCALE))
        approx_y = int(round(y0 + loc[1] / FAST_SEARCH_SCALE))

        tw = int(data["width"])
        th = int(data["height"])

        rx0 = max(x0, approx_x - REFINE_X_PAD)
        rx1 = min(x1, approx_x + tw + REFINE_X_PAD)
        ry0 = max(y0, approx_y - REFINE_Y_PAD)
        ry1 = min(y1, approx_y + th + REFINE_Y_PAD)

        refined = match_fullres_window(
            raw,
            data,
            rx0,
            rx1,
            ry0,
            ry1,
            method,
        )
        if refined is None:
            return None

        candidate = {
            "name": label,
            "x": refined["x"],
            "y": refined["y"],
            "score": refined["score"],
            "gray_score": refined["score"],
            "edge_score": -1.0,
            "template_scale": float(scale),
            "template_w": data["width"],
            "template_h": data["height"],
            "search_x1": int(x0),
            "search_x2": int(x1),
            "search_y1": int(y0),
            "search_y2": int(y1),
            "coarse_x": approx_x,
            "coarse_y": approx_y,
        }

        if expected_x is not None and expected_y is not None:
            dx = abs(
                candidate["x"]
                + candidate["template_w"] // 2
                - expected_x
            )
            dy = abs(candidate["y"] - expected_y)
            candidate["prior_score"] = candidate["score"] - (
                0.00005 * dx + 0.000003 * dy
            )
        else:
            candidate["prior_score"] = candidate["score"]

        return candidate

    # Primary scale ALWAYS first, exactly as before.
    best = evaluate_scale(ordered_scales[0])

    if best is not None:
        if VERBOSE_CANDIDATES:
            print(
                f"[{label}] scale={ordered_scales[0]:.2f} "
                f"{candidate_summary(best)}"
            )

        # SAME original early-stop rules.
        if best["score"] >= max(threshold, PRIMARY_SCORE_STOP):
            return best

        if best["score"] >= threshold + 0.06:
            return best

    remaining_scales = ordered_scales[1:]
    if not remaining_scales:
        return best

    # Same scales and same ranking; only execution is concurrent.
    executor = _get_scale_executor()

    if executor is not None:
        futures = [
            executor.submit(evaluate_scale, scale)
            for scale in remaining_scales
        ]
        results = [
            future.result()
            for future in futures
        ]
    else:
        results = [
            evaluate_scale(scale)
            for scale in remaining_scales
        ]

    # Consume in ORIGINAL scale order so equal-score/tie behavior is unchanged.
    for scale, candidate in zip(remaining_scales, results):
        if candidate is None:
            continue

        if VERBOSE_CANDIDATES:
            print(
                f"[{label}] scale={scale:.2f} "
                f"{candidate_summary(candidate)}"
            )

        if best is None or candidate["prior_score"] > best["prior_score"]:
            best = candidate

    return best


def _search_r2_predicted_reuse(
    raw: np.ndarray,
    template_cache: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    recipe: dict,
    expected_x: int,
    expected_y: int,
    preferred_scale: float,
):
    """
    SAME R2 decision logic as the supplied code.

    Preferred scale is still evaluated first. Only when it is below threshold
    are the same remaining fallback scales evaluated concurrently.
    """
    h, w = raw.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(y0 + 1, min(int(y1), h))

    roi = raw[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None

    method = recipe["_method"]
    threshold = get_runtime_threshold(recipe)

    coarse_w = max(1, int(round(roi.shape[1] * FAST_SEARCH_SCALE)))
    coarse_h = max(1, int(round(roi.shape[0] * FAST_SEARCH_SCALE)))
    coarse_roi = cv2.resize(
        roi,
        (coarse_w, coarse_h),
        interpolation=cv2.INTER_AREA,
    )

    def evaluate_scale(scale: float, label: str):
        data = template_cache.get(float(scale))
        if data is None:
            return None

        if (
            roi.shape[0] < int(data["height"])
            or roi.shape[1] < int(data["width"])
        ):
            return None

        tpl_coarse = data["coarse_gray"]
        cth, ctw = tpl_coarse.shape[:2]
        if coarse_roi.shape[0] < cth or coarse_roi.shape[1] < ctw:
            return None

        result_map = cv2.matchTemplate(
            coarse_roi,
            tpl_coarse,
            method,
        )
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result_map)
        _, use_min = normalize_match_score(
            method,
            min_val,
            max_val,
        )
        loc = min_loc if use_min else max_loc

        approx_x = int(round(x0 + loc[0] / FAST_SEARCH_SCALE))
        approx_y = int(round(y0 + loc[1] / FAST_SEARCH_SCALE))

        tw = int(data["width"])
        th = int(data["height"])

        rx0 = max(x0, approx_x - REFINE_X_PAD)
        rx1 = min(x1, approx_x + tw + REFINE_X_PAD)
        ry0 = max(y0, approx_y - REFINE_Y_PAD)
        ry1 = min(y1, approx_y + th + REFINE_Y_PAD)

        refined = match_fullres_window(
            raw,
            data,
            rx0,
            rx1,
            ry0,
            ry1,
            method,
        )
        if refined is None:
            return None

        candidate = {
            "name": label,
            "x": refined["x"],
            "y": refined["y"],
            "score": refined["score"],
            "gray_score": refined["score"],
            "edge_score": -1.0,
            "template_scale": float(scale),
            "template_w": data["width"],
            "template_h": data["height"],
            "search_x1": int(x0),
            "search_x2": int(x1),
            "search_y1": int(y0),
            "search_y2": int(y1),
            "coarse_x": approx_x,
            "coarse_y": approx_y,
        }

        dx = abs(
            candidate["x"]
            + candidate["template_w"] // 2
            - expected_x
        )
        dy = abs(candidate["y"] - expected_y)
        candidate["prior_score"] = candidate["score"] - (
            0.00005 * dx + 0.000003 * dy
        )

        return candidate

    preferred_scale = float(preferred_scale)
    preferred = evaluate_scale(
        preferred_scale,
        "R2-predicted",
    )

    if VERBOSE_CANDIDATES and preferred is not None:
        print(
            f"[R2-predicted] scale={preferred_scale:.2f} "
            f"{candidate_summary(preferred)}"
        )

    # SAME original decision.
    if preferred is not None and preferred["score"] >= threshold:
        return preferred, preferred

    best = preferred

    ordered_scales = [preferred_scale]
    if TRY_FALLBACK_SCALES:
        for s in TEMPLATE_SCALES:
            s = float(s)
            if all(abs(s - e) > 1e-9 for e in ordered_scales):
                ordered_scales.append(s)

    remaining_scales = ordered_scales[1:]
    executor = _get_scale_executor()

    if executor is not None and remaining_scales:
        futures = [
            executor.submit(
                evaluate_scale,
                scale,
                "R2-predicted-scales",
            )
            for scale in remaining_scales
        ]
        results = [
            future.result()
            for future in futures
        ]
    else:
        results = [
            evaluate_scale(
                scale,
                "R2-predicted-scales",
            )
            for scale in remaining_scales
        ]

    # Consume in original scale order.
    for scale, candidate in zip(remaining_scales, results):
        if candidate is None:
            continue

        if VERBOSE_CANDIDATES:
            print(
                f"[R2-predicted-scales] scale={scale:.2f} "
                f"{candidate_summary(candidate)}"
            )

        if best is None or candidate["prior_score"] > best["prior_score"]:
            best = candidate

    return preferred, best


# ============================================================
# 16. OPTIONAL LOCAL EDGE VERIFICATION
# ============================================================
def edge_verify(raw: np.ndarray, candidate: dict, template_cache: dict) -> float:
    scale = float(candidate["template_scale"])
    data = template_cache[scale]
    tw = data["width"]
    th = data["height"]
    x = candidate["x"]
    y = candidate["y"]

    patch = raw[y:y + th, x:x + tw]
    if patch.shape[:2] != (th, tw):
        return -1.0

    patch_edges = make_edges(patch)
    template_edges = data.get("edges")
    if template_edges is None:
        template_edges = make_edges(data["gray"])

    score_map = cv2.matchTemplate(patch_edges, template_edges, cv2.TM_CCOEFF_NORMED)
    return float(score_map[0, 0])


def finalize_r_score(raw: np.ndarray, candidate: dict, template_cache: dict) -> dict:
    out = dict(candidate)
    gray_score = float(candidate["gray_score"])

    if not USE_FINAL_EDGE_CHECK:
        out["edge_score"] = -1.0
        out["score"] = gray_score
        return out

    edge_score = edge_verify(raw, candidate, template_cache)
    out["edge_score"] = float(edge_score)
    if edge_score >= 0:
        out["score"] = (
            FINAL_GRAY_WEIGHT * gray_score + FINAL_EDGE_WEIGHT * edge_score
        )
    else:
        out["score"] = gray_score
    return out


# ============================================================
# 17. R1 DETECTION - SIDEWALL2 RIGHT-SIDE SEARCH
# ============================================================
def detect_r1(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    side_band: tuple[int, int] | None = None,
):
    """
    SIDEWALL2 search order:

    1) Taught recipe band on the RIGHT side (fastest).
    2) If weak, same Y anchor window across the whole detected RIGHT side.
    3) If still weak, search the first revolution across the whole RIGHT side.

    This keeps sidewall1 speed/logic, while removing the sidewall1 assumption
    that the R must stay in a left-side X band.
    """
    x0, x1 = band
    if side_band is None:
        side_band = band
    sx0, sx1 = side_band

    h = raw.shape[0]
    threshold = get_runtime_threshold(recipe)

    # 1) Fast primary anchor search in taught sidewall2 recipe band.
    primary_y0 = max(0, recipe["_r1_top_y"] - R1_PRIMARY_Y_MARGIN)
    primary_y1 = min(h, recipe["_r1_top_y"] + R1_PRIMARY_Y_MARGIN + 1)

    r1 = search_best_r_fast(
        raw,
        template_cache,
        x0,
        x1,
        primary_y0,
        primary_y1,
        recipe,
        expected_x=recipe["_expected_x"],
        expected_y=recipe["_r1_top_y"],
        label="R1-right-recipe-band",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=True,
    )

    if r1 is not None and r1["score"] >= threshold:
        return r1, "right_recipe_band"

    # 2) IMPORTANT SIDEWALL2 FALLBACK:
    # Search the whole detected right tyre half at the same expected Y.
    # This handles horizontal tyre movement / edge-position variation.
    r1_side = None
    if (sx0, sx1) != (x0, x1):
        r1_side = search_best_r_fast(
            raw,
            template_cache,
            sx0,
            sx1,
            primary_y0,
            primary_y1,
            recipe,
            expected_x=recipe["_expected_x"],
            expected_y=recipe["_r1_top_y"],
            label="R1-right-full-side",
            preferred_scale=PRIMARY_TEMPLATE_SCALE,
            allow_fallback_scales=True,
        )
        if r1_side is not None and r1_side["score"] >= threshold:
            return r1_side, "right_full_side_anchor"

    # 3) Full first revolution fallback, still coarse-to-fine, and restricted
    # to SIDEWALL2/right side rather than the complete raw width.
    template_h = template_cache[PRIMARY_TEMPLATE_SCALE]["height"]
    first_rev_start = max(1, template_h)
    first_rev_end = min(
        h,
        first_rev_start + recipe["_one_rev_height"] + template_h,
    )

    r1_fb = search_best_r_fast(
        raw,
        template_cache,
        sx0,
        sx1,
        first_rev_start,
        first_rev_end,
        recipe,
        expected_x=recipe["_expected_x"],
        expected_y=recipe["_r1_top_y"],
        label="R1-right-first-revolution",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=True,
    )

    # Keep the best candidate for diagnostics. Pair validation will still enforce
    # the actual score threshold and revolution geometry.
    candidates = [c for c in (r1, r1_side, r1_fb) if c is not None]
    if not candidates:
        return None, "failed"

    best = max(candidates, key=lambda c: c["score"])
    if best is r1_fb:
        return best, "right_first_revolution_weak"
    if best is r1_side:
        return best, "right_full_side_weak"
    return best, "right_recipe_band_weak"


# ============================================================
# 18. R2 DETECTION
# ============================================================
def detect_r2(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    r1: dict,
):
    h, _ = raw.shape[:2]
    x0, x1 = band
    threshold = get_runtime_threshold(recipe)

    tw = r1["template_w"]
    x_left = max(x0, r1["x"] - R2_X_PAD)
    x_right = min(x1, r1["x"] + tw + R2_X_PAD)

    predicted_y = r1["y"] + recipe["_one_rev_height"]
    y0 = max(r1["y"] + 1, predicted_y - R2_PRIMARY_Y_MARGIN)
    y1 = min(h, predicted_y + R2_PRIMARY_Y_MARGIN + 1)

    # SAME two-stage R2 logic, but the predicted ROI is resized only once and
    # the preferred scale is not calculated twice.
    r2, r2_scaled = _search_r2_predicted_reuse(
        raw,
        template_cache,
        x_left,
        x_right,
        y0,
        y1,
        recipe,
        expected_x=r1["x"] + tw // 2,
        expected_y=predicted_y,
        preferred_scale=r1["template_scale"],
    )

    if r2 is not None and r2["score"] >= threshold:
        return r2, "predicted_coarse_to_fine"

    if r2_scaled is not None and r2_scaled["score"] >= threshold:
        return r2_scaled, "predicted_scaled_coarse_to_fine"

    # Broad geometry fallback. Still coarse-to-fine, and X remains narrow.
    fallback_y0 = max(
        r1["y"] + int(recipe["_one_rev_height"] * R2_FALLBACK_MIN_GAP_RATIO),
        r1["y"] + 1,
    )
    fallback_y1 = min(
        h,
        r1["y"] + int(recipe["_one_rev_height"] * R2_FALLBACK_MAX_GAP_RATIO),
    )

    r2_fb = search_best_r_fast(
        raw,
        template_cache,
        x_left,
        x_right,
        fallback_y0,
        fallback_y1,
        recipe,
        expected_x=r1["x"] + tw // 2,
        expected_y=predicted_y,
        label="R2-fallback",
        preferred_scale=r1["template_scale"],
        allow_fallback_scales=True,
    )

    candidates = [c for c in (r2, r2_scaled, r2_fb) if c is not None]
    if not candidates:
        return None, "failed"

    best = max(candidates, key=lambda c: c["score"])
    if best is r2_fb:
        return best, "fallback_column_coarse_to_fine"
    if best is r2_scaled:
        return best, "predicted_scaled_weak"
    return best, "predicted_weak"


# ============================================================
# 19. PAIR VALIDATION
# ============================================================
def validate_pair(top: dict, bottom: dict, recipe: dict):
    if top["y"] >= bottom["y"]:
        return False, "R1/R2 ordering invalid."

    x_diff = abs(top["x"] - bottom["x"])
    gap = bottom["y"] - top["y"]

    if x_diff > MAX_PAIR_X_DISTANCE:
        return False, f"X difference too large: {x_diff}px."

    expected_gap = recipe["_one_rev_height"]
    tolerance = max(
        REV_DISTANCE_TOLERANCE_MIN,
        int(round(expected_gap * REV_DISTANCE_TOLERANCE_RATIO)),
    )

    if abs(gap - expected_gap) > tolerance:
        return False, (
            f"Revolution gap mismatch: measured={gap}px, "
            f"recipe={expected_gap}px, tolerance={tolerance}px."
        )

    threshold = get_runtime_threshold(recipe)
    if top["score"] < threshold:
        return False, (
            f"TOP R score too low: {top['score']:.4f}; required={threshold:.4f}."
        )
    if bottom["score"] < threshold:
        return False, (
            f"BOTTOM R score too low: {bottom['score']:.4f}; required={threshold:.4f}."
        )

    if USE_FINAL_EDGE_CHECK:
        if top["edge_score"] >= 0 and top["edge_score"] < FINAL_EDGE_MIN:
            return False, f"TOP R edge verification too low: {top['edge_score']:.4f}."
        if bottom["edge_score"] >= 0 and bottom["edge_score"] < FINAL_EDGE_MIN:
            return False, f"BOTTOM R edge verification too low: {bottom['edge_score']:.4f}."

    return True, "OK"


# ============================================================
# 20. CREATE CROP
# ============================================================
def create_crop(raw: np.ndarray, top: dict, bottom: dict):
    h, w = raw.shape[:2]

    if CROP_FULL_WIDTH:
        x = 0
        width = w
    else:
        x = max(0, min(FIXED_CROP_X, w - 1))
        width = min(FIXED_CROP_WIDTH, w - x)

    start_y = top["y"] + TOP_EXTRA_Y
    if INCLUDE_BOTTOM_R:
        end_y = bottom["y"] + bottom["template_h"] + BOTTOM_EXTRA_Y
    else:
        end_y = bottom["y"] + BOTTOM_EXTRA_Y

    start_y = max(0, min(start_y, h - 1))
    end_y = max(start_y + 1, min(end_y, h))
    return int(x), int(start_y), int(width), int(end_y - start_y)


# ============================================================
# 21. OPTIONAL RESULT TEXT
# ============================================================
def save_result(
    path: Path,
    raw: np.ndarray,
    top: dict,
    bottom: dict,
    roi,
    recipe: dict,
    r1_mode: str,
    r2_mode: str,
    timing: dict,
):
    h, w = raw.shape[:2]
    x, y, rw, rh = roi

    with open(path, "w", encoding="utf-8") as f:
        f.write("TYRE R DETECTION RESULT - FAST VERSION\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"MODEL             : {recipe['_model']}\n")
        f.write(f"RAW WIDTH         : {w}\n")
        f.write(f"RAW HEIGHT        : {h}\n")
        f.write(f"R1 DETECTION MODE : {r1_mode}\n")
        f.write(f"R2 DETECTION MODE : {r2_mode}\n")
        f.write(f"Threshold         : {get_runtime_threshold(recipe):.4f}\n")
        f.write(f"One revolution    : {recipe['_one_rev_height']} px\n\n")

        f.write(f"R1: X={top['x']} Y={top['y']} score={top['score']:.6f} scale={top['template_scale']:.2f}\n")
        f.write(f"R2: X={bottom['x']} Y={bottom['y']} score={bottom['score']:.6f} scale={bottom['template_scale']:.2f}\n")
        f.write(f"Gap: {bottom['y'] - top['y']} px\n")
        f.write(f"X difference: {abs(bottom['x'] - top['x'])} px\n\n")

        f.write(f"CROP: X={x} Y={y} W={rw} H={rh} END_Y={y + rh}\n\n")
        f.write("TIMING\n")
        for key, value in timing.items():
            f.write(f"{key:24s}: {value:.4f} sec\n")


# ============================================================
# 22. DEBUG / VERIFICATION HELPERS
# ============================================================
def _debug_base(raw: np.ndarray):
    """Return a scrollable annotated-view base while preserving the whole height."""
    max_width = max(200, int(DEBUG_MAX_WIDTH))
    scale = min(1.0, max_width / raw.shape[1])
    if scale < 1.0:
        dbg = cv2.resize(
            raw,
            (max(1, int(round(raw.shape[1] * scale))),
             max(1, int(round(raw.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        dbg = raw.copy()

    dbg = cv2.cvtColor(dbg, cv2.COLOR_GRAY2BGR)
    return dbg, dbg.shape[1] / raw.shape[1], dbg.shape[0] / raw.shape[0]


def _put_debug_text(img, text, x, y, color=(255, 255, 255), scale=0.62, thickness=2):
    x = max(0, min(int(x), max(0, img.shape[1] - 2)))
    y = max(18, min(int(y), max(18, img.shape[0] - 4)))
    cv2.putText(
        img,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        float(scale),
        color,
        int(thickness),
        cv2.LINE_AA,
    )


def _geometry_status(top: dict | None, bottom: dict | None, recipe: dict):
    """
    Validate only the geometry, NOT template score.

    This is used only for verification/provisional crop saving. A low-score pair
    remains a FAILED production detection unless validate_pair() also passes.
    """
    if top is None or bottom is None:
        return False, "R1/R2 pair incomplete"

    if top["y"] >= bottom["y"]:
        return False, "R1/R2 ordering invalid"

    x_diff = abs(int(top["x"]) - int(bottom["x"]))
    if x_diff > MAX_PAIR_X_DISTANCE:
        return False, f"X difference too large: {x_diff}px"

    expected_gap = int(recipe["_one_rev_height"])
    gap = int(bottom["y"] - top["y"])
    tolerance = max(
        REV_DISTANCE_TOLERANCE_MIN,
        int(round(expected_gap * REV_DISTANCE_TOLERANCE_RATIO)),
    )
    if abs(gap - expected_gap) > tolerance:
        return False, (
            f"Revolution gap mismatch: measured={gap}px, "
            f"recipe={expected_gap}px, tolerance={tolerance}px"
        )

    return True, (
        f"geometry OK: xdiff={x_diff}px, gap={gap}px, "
        f"expected={expected_gap}px"
    )


def _safe_candidate_roi(raw: np.ndarray, candidate: dict | None, pad_x=0, pad_y=0):
    if candidate is None:
        return None, None

    h, w = raw.shape[:2]
    x = int(candidate["x"])
    y = int(candidate["y"])
    tw = int(candidate["template_w"])
    th = int(candidate["template_h"])

    x0 = max(0, x - int(pad_x))
    y0 = max(0, y - int(pad_y))
    x1 = min(w, x + tw + int(pad_x))
    y1 = min(h, y + th + int(pad_y))

    if x1 <= x0 or y1 <= y0:
        return None, None
    return raw[y0:y1, x0:x1], (x0, y0, x1, y1)


def save_candidate_compare(
    debug_dir: Path,
    image_path: Path,
    raw: np.ndarray,
    candidate: dict | None,
    template_cache: dict,
    label: str,
):
    """
    Save what template matching actually selected.

    Output contains:
      LEFT  = template used for this candidate scale
      RIGHT = exact raw-image patch selected by template matching

    A second context image shows the selected box with surrounding tyre texture.
    """
    if not SAVE_CANDIDATE_COMPARE or candidate is None:
        return []

    debug_dir.mkdir(parents=True, exist_ok=True)
    scale = float(candidate["template_scale"])
    data = template_cache.get(scale)
    if data is None:
        return []

    template = data["gray"]
    th, tw = template.shape[:2]
    x = int(candidate["x"])
    y = int(candidate["y"])
    patch = raw[y:y + th, x:x + tw]
    if patch.shape != template.shape:
        return []

    threshold = None
    score = float(candidate.get("score", candidate.get("gray_score", -1.0)))

    # Template | raw selected patch.
    left = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    header_h = 42
    gap = 10
    canvas = np.zeros((header_h + max(th, patch.shape[0]), tw * 2 + gap, 3), dtype=np.uint8)
    canvas[header_h:header_h + th, 0:tw] = left
    canvas[header_h:header_h + th, tw + gap:tw + gap + tw] = right
    _put_debug_text(canvas, "TEMPLATE", 8, 27, (255, 255, 255), 0.62, 2)
    _put_debug_text(
        canvas,
        f"{label} RAW MATCH  score={score:.4f}  scale={scale:.2f}",
        tw + gap + 6,
        27,
        (255, 255, 255),
        0.52,
        1,
    )

    compare_path = debug_dir / f"{image_path.stem}_{label}_TEMPLATE_vs_MATCH.png"
    cv2.imwrite(str(compare_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])

    # Wider raw context around selected candidate.
    context, rect = _safe_candidate_roi(
        raw,
        candidate,
        pad_x=CANDIDATE_CONTEXT_X,
        pad_y=CANDIDATE_CONTEXT_Y,
    )
    context_path = None
    if context is not None and rect is not None:
        x0, y0, _, _ = rect
        context_bgr = cv2.cvtColor(context, cv2.COLOR_GRAY2BGR)
        bx = x - x0
        by = y - y0
        cv2.rectangle(
            context_bgr,
            (bx, by),
            (bx + tw - 1, by + th - 1),
            (0, 255, 0),
            2,
        )
        _put_debug_text(
            context_bgr,
            f"{label} score={score:.4f} rawXY=({x},{y})",
            5,
            22,
            (0, 255, 0),
            0.48,
            1,
        )
        context_path = debug_dir / f"{image_path.stem}_{label}_RAW_CONTEXT.png"
        cv2.imwrite(str(context_path), context_bgr, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])

    paths = [compare_path]
    if context_path is not None:
        paths.append(context_path)
    return paths


def create_detection_debug(
    raw: np.ndarray,
    boundary: dict,
    recipe_band: tuple[int, int],
    side_band: tuple[int, int],
    recipe: dict,
    r1: dict | None = None,
    r2: dict | None = None,
    roi: tuple[int, int, int, int] | None = None,
    status: str = "",
    process_success: bool = False,
    detection_passed: bool = False,
):
    """
    Create an annotated verification image using the COMPLETE RAW image.

    Sidewall2 verification:
      1) Keep the original background visible. Do NOT crop the debug image to tyre only.
      2) Mark the detected LEFT and RIGHT tyre edges vertically over the full image height.
      3) Mark the exact taught R-region boundaries (recipe band_cols) vertically
         over the complete image/tyre height.
      4) Keep Sidewall2/search guides and R1/R2 candidate boxes.
      5) Report crop success and R-template score status separately.

    IMPORTANT:
      - This function changes ONLY the verification/debug image.
      - The actual production crop logic is unchanged.
    """
    h, w = raw.shape[:2]
    threshold = get_runtime_threshold(recipe)

    # --------------------------------------------------------
    # COMPLETE RAW IMAGE - KEEP BACKGROUND
    # --------------------------------------------------------
    # Do not remove the left/right background. _debug_base() only downsizes the
    # image for visualization; all marked X/Y positions still come from the
    # ORIGINAL raw-image coordinates.
    dbg, sx, sy = _debug_base(raw)

    def map_x(raw_x: int) -> int:
        xx = int(round(int(raw_x) * sx))
        return max(0, min(xx, dbg.shape[1] - 1))

    def map_y(raw_y: int) -> int:
        yy = int(round(int(raw_y) * sy))
        return max(0, min(yy, dbg.shape[0] - 1))

    # --------------------------------------------------------
    # TYRE EDGES + SIDEWALL GEOMETRY
    # --------------------------------------------------------
    # RED = actual detected tyre edges. Background remains visible outside them.
    tyre_left_x = int(boundary["left_edge"])
    tyre_right_x = int(boundary["right_edge"])

    for xx, label in [
        (tyre_left_x, "TYRE LEFT EDGE"),
        (tyre_right_x, "TYRE RIGHT EDGE"),
    ]:
        x = map_x(xx)
        cv2.line(dbg, (x, 0), (x, dbg.shape[0] - 1), (0, 0, 255), 3)

    # Other horizontal-position guides:
    # YELLOW = image/tyre midpoint
    # CYAN   = complete Sidewall2 right-side search limits
    # ORANGE/BLUE = expanded recipe search limits
    for xx, color, thickness in [
        (boundary["mid"], (0, 255, 255), 1),
        (side_band[0], (255, 255, 0), 1),
        (side_band[1] - 1, (255, 255, 0), 1),
        (recipe_band[0], (255, 180, 0), 1),
        (recipe_band[1] - 1, (255, 180, 0), 1),
    ]:
        if 0 <= int(xx) < w:
            x = map_x(xx)
            cv2.line(dbg, (x, 0), (x, dbg.shape[0] - 1), color, thickness)

    # --------------------------------------------------------
    # EXACT R REGION - FULL HEIGHT
    # --------------------------------------------------------
    # Use the raw recipe band_cols, NOT the expanded EXTRA_X_MARGIN search band.
    exact_r_x0 = int(recipe.get("_band_x1", recipe_band[0]))
    exact_r_x1 = int(recipe.get("_band_x2", recipe_band[1]))
    exact_r_x0 = max(0, min(exact_r_x0, w - 1))
    exact_r_x1 = max(exact_r_x0 + 1, min(exact_r_x1, w))

    if MARK_EXACT_R_REGION and exact_r_x1 > exact_r_x0:
        rx0 = map_x(exact_r_x0)
        rx1 = map_x(exact_r_x1 - 1)

        # Keep the same light green R-region marking as before.
        if rx1 > rx0:
            overlay = dbg.copy()
            cv2.rectangle(
                overlay,
                (rx0, 0),
                (rx1, dbg.shape[0] - 1),
                (0, 255, 0),
                -1,
            )
            alpha = float(max(0.0, min(R_REGION_SHADE_ALPHA, 0.35)))
            dbg = cv2.addWeighted(overlay, alpha, dbg, 1.0 - alpha, 0)

        # Exact R region boundaries continue vertically for the complete image/tyre.
        cv2.line(dbg, (rx0, 0), (rx0, dbg.shape[0] - 1), (0, 255, 0), 3)
        cv2.line(dbg, (rx1, 0), (rx1, dbg.shape[0] - 1), (0, 255, 0), 3)

    # --------------------------------------------------------
    # RECIPE R1/R2 REFERENCE ROWS
    # --------------------------------------------------------
    for yy, label in [
        (recipe["_r1_top_y"], "RECIPE R1 Y"),
        (recipe["_r2_top_y"], "RECIPE R2 Y"),
    ]:
        if 0 <= int(yy) < h:
            y = map_y(yy)
            cv2.line(dbg, (0, y), (dbg.shape[1] - 1, y), (255, 0, 255), 1)
            _put_debug_text(dbg, label, 6, y - 4, (255, 0, 255), 0.42, 1)

    # --------------------------------------------------------
    # R1 / R2 CANDIDATES
    # --------------------------------------------------------
    for candidate, label in [(r1, "R1"), (r2, "R2")]:
        if candidate is None:
            continue

        score = float(candidate.get("score", -1.0))
        # Green = score passes recipe threshold.
        # Orange = candidate used for crop geometry but template score is low.
        color = (0, 255, 0) if score >= threshold else (0, 165, 255)

        raw_x = int(candidate["x"])
        raw_y = int(candidate["y"])
        x = map_x(raw_x)
        y = map_y(raw_y)
        ww = max(4, int(round(candidate["template_w"] * sx)))
        hh = max(4, int(round(candidate["template_h"] * sy)))

        cv2.rectangle(
            dbg,
            (x, y),
            (
                min(dbg.shape[1] - 1, x + ww),
                min(dbg.shape[0] - 1, y + hh),
            ),
            color,
            3,
        )
        _put_debug_text(
            dbg,
            f"{label} {score:.3f} raw=({raw_x},{raw_y})",
            x,
            y - 6,
            color,
            0.48,
            2,
        )

    # --------------------------------------------------------
    # R1 + ONE REVOLUTION PREDICTION
    # --------------------------------------------------------
    if r1 is not None:
        pred_y = int(r1["y"] + recipe["_one_rev_height"])
        if 0 <= pred_y < h:
            py = map_y(pred_y)
            cv2.line(
                dbg,
                (0, py),
                (dbg.shape[1] - 1, py),
                (255, 255, 255),
                1,
            )
            _put_debug_text(
                dbg,
                "R1 + ONE REV",
                6,
                py - 4,
                (255, 255, 255),
                0.42,
                1,
            )

    # --------------------------------------------------------
    # ACTUAL CROP TOP/BOTTOM
    # --------------------------------------------------------
    # The production crop is full width. On this full-raw debug image show its
    # top and bottom rows across the full image width.
    if roi is not None:
        _, crop_y, _, crop_h = roi
        y0 = map_y(crop_y)
        y1 = map_y(crop_y + crop_h)
        crop_color = (255, 0, 0) if process_success else (255, 0, 255)
        cv2.line(dbg, (0, y0), (dbg.shape[1] - 1, y0), crop_color, 3)
        cv2.line(dbg, (0, y1), (dbg.shape[1] - 1, y1), crop_color, 3)

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------
    header_h = min(170, dbg.shape[0])
    cv2.rectangle(
        dbg,
        (0, 0),
        (dbg.shape[1] - 1, header_h - 1),
        (0, 0, 0),
        -1,
    )

    if process_success and detection_passed:
        state = "SUCCESS - CROP OK / R MATCH PASS"
        state_color = (0, 255, 0)
    elif process_success:
        state = "SUCCESS - CROP OK / R MATCH LOW SCORE"
        state_color = (0, 255, 255)
    else:
        state = "FAILED - CROP NOT AVAILABLE"
        state_color = (0, 0, 255)

    _put_debug_text(dbg, state, 12, 28, state_color, 0.67, 2)
    _put_debug_text(
        dbg,
        f"RAW IMAGE KEPT  TYRE EDGE={tyre_left_x}..{tyre_right_x}  "
        f"R REGION={exact_r_x0}..{exact_r_x1}  Threshold={threshold:.3f}",
        12,
        57,
        (255, 255, 255),
        0.46,
        1,
    )
    _put_debug_text(
        dbg,
        "RED=tyre edges  GREEN=exact R region  YELLOW/CYAN=sidewall/search guides  "
        "ORANGE box=low-score R candidate",
        12,
        84,
        (255, 255, 255),
        0.43,
        1,
    )

    if r1 is not None and r2 is not None:
        gap = int(r2["y"] - r1["y"])
        xdiff = abs(int(r2["x"]) - int(r1["x"]))
        _put_debug_text(
            dbg,
            f"R1={r1['score']:.3f}@({r1['x']},{r1['y']})  "
            f"R2={r2['score']:.3f}@({r2['x']},{r2['y']})  "
            f"gap={gap}  xdiff={xdiff}",
            12,
            112,
            (255, 255, 255),
            0.45,
            1,
        )

    _put_debug_text(dbg, status[:150], 12, 142, state_color, 0.43, 1)

    return dbg

def save_detection_debug_bundle(
    debug_dir: Path,
    image_path: Path,
    raw: np.ndarray,
    boundary: dict,
    recipe_band: tuple[int, int],
    side_band: tuple[int, int],
    recipe: dict,
    template_cache: dict,
    r1: dict | None = None,
    r2: dict | None = None,
    roi: tuple[int, int, int, int] | None = None,
    status: str = "",
    process_success: bool = False,
    detection_passed: bool = False,
):
    if not SAVE_DETECTION_DEBUG_EVERY_IMAGE:
        return []

    debug_dir.mkdir(parents=True, exist_ok=True)
    dbg = create_detection_debug(
        raw,
        boundary,
        recipe_band,
        side_band,
        recipe,
        r1=r1,
        r2=r2,
        roi=roi,
        status=status,
        process_success=process_success,
        detection_passed=detection_passed,
    )

    debug_path = debug_dir / f"{image_path.stem}_R_DETECTION_RAW.jpg"
    cv2.imwrite(str(debug_path), dbg, [cv2.IMWRITE_JPEG_QUALITY, DEBUG_JPEG_QUALITY])

    paths = [debug_path]
    paths.extend(save_candidate_compare(debug_dir, image_path, raw, r1, template_cache, "R1"))
    paths.extend(save_candidate_compare(debug_dir, image_path, raw, r2, template_cache, "R2"))
    return paths


def save_verification_report(
    debug_dir: Path,
    image_path: Path,
    raw: np.ndarray,
    boundary: dict,
    recipe_band: tuple[int, int],
    side_band: tuple[int, int],
    recipe: dict,
    r1: dict | None,
    r2: dict | None,
    r1_mode: str,
    r2_mode: str,
    process_success: bool,
    detection_passed: bool,
    validation_reason: str,
    geometry_reason: str,
    crop_path: Path | None,
):
    if not SAVE_RESULT_TEXT_EVERY_IMAGE:
        return None

    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"{image_path.stem}_R_VERIFICATION.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("SIDEWALL2 R DETECTION VERIFICATION\n")
        f.write("=" * 80 + "\n")
        f.write(f"IMAGE              : {image_path}\n")
        f.write(f"RAW SHAPE          : {raw.shape[1]} x {raw.shape[0]}\n")
        f.write(f"MODEL              : {recipe.get('_model', 'UNKNOWN')}\n")
        f.write(f"THRESHOLD          : {get_runtime_threshold(recipe):.6f}\n")
        f.write(f"TYRE X             : {boundary['left_edge']} -> {boundary['right_edge']}\n")
        f.write(f"MID                : {boundary['mid']}\n")
        f.write(f"SIDEWALL2 SEARCH X : {side_band[0]} -> {side_band[1]}\n")
        f.write(f"RECIPE PRIMARY X   : {recipe_band[0]} -> {recipe_band[1]}\n")
        f.write(f"RECIPE R1 Y        : {recipe['_r1_top_y']}\n")
        f.write(f"RECIPE R2 Y        : {recipe['_r2_top_y']}\n")
        f.write(f"ONE REVOLUTION     : {recipe['_one_rev_height']}\n")
        f.write(f"R1 MODE            : {r1_mode}\n")
        f.write(f"R2 MODE            : {r2_mode}\n")
        if r1 is None:
            f.write("R1                 : NONE\n")
        else:
            f.write(
                f"R1                 : X={r1['x']} Y={r1['y']} "
                f"score={r1['score']:.6f} scale={r1['template_scale']:.2f}\n"
            )
        if r2 is None:
            f.write("R2                 : NONE\n")
        else:
            f.write(
                f"R2                 : X={r2['x']} Y={r2['y']} "
                f"score={r2['score']:.6f} scale={r2['template_scale']:.2f}\n"
            )
        if r1 is not None and r2 is not None:
            f.write(f"MEASURED GAP       : {r2['y'] - r1['y']}\n")
            f.write(f"X DIFFERENCE       : {abs(r2['x'] - r1['x'])}\n")
        f.write(f"GEOMETRY           : {geometry_reason}\n")
        f.write(f"VALIDATION         : {validation_reason}\n")
        f.write(f"R DETECTION STATUS : {'PASS' if detection_passed else 'FAIL / LOW SCORE'}\n")
        f.write(f"CROP STATUS        : {'SUCCESS' if crop_path is not None else 'FAILED'}\n")
        f.write(f"PROCESS STATUS     : {'SUCCESS' if process_success else 'FAILED'}\n")
        f.write(f"CROP               : {crop_path if crop_path is not None else 'NOT SAVED'}\n")
    return path


# ============================================================
# 23. PROCESS ONE IMAGE
# ============================================================
def _prepare_sidewall1_style_output(output_dir: Path):
    """
    Match the Sidewall1 saving layout:
        OUTPUT_DIR/
            <image>_R_CROPPED.png

    No Detection_Debug folder, TXT report, candidate image, context image,
    or Cropped_Images subfolder is created.

    Old Sidewall2 folders from previous runs are cleaned once at startup.
    Existing cropped files inside the old Cropped_Images folder are moved
    into OUTPUT_DIR before that old folder is removed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove old Sidewall2 debug bundle completely.
    old_debug = output_dir / "Detection_Debug"
    if old_debug.exists():
        shutil.rmtree(old_debug, ignore_errors=True)

    # Convert the previous two-folder layout to the Sidewall1 layout.
    old_crop_dir = output_dir / "Cropped_Images"
    if old_crop_dir.exists() and old_crop_dir.is_dir():
        for p in old_crop_dir.iterdir():
            if not p.is_file():
                continue
            if "_R_CROPPED" not in p.stem:
                continue

            target = output_dir / p.name
            if not target.exists():
                try:
                    shutil.move(str(p), str(target))
                except OSError:
                    pass

        shutil.rmtree(old_crop_dir, ignore_errors=True)


# ============================================================
# 23. PROCESS ONE IMAGE
# ============================================================
def process_image(
    image_path: Path,
    template_cache: dict,
    recipe: dict,
    output_dir: Path,
) -> bool:
    total_start = time.perf_counter()

    print("\n" + "#" * 80)
    print(f"PROCESSING: {image_path.name}")
    print("#" * 80)

    # --------------------------------------------------------
    # READ ORIGINAL RAW
    # --------------------------------------------------------
    t0 = time.perf_counter()
    raw = read_gray(image_path)
    read_time = time.perf_counter() - t0

    # --------------------------------------------------------
    # TYRE BOUNDARY / SEARCH BAND
    # --------------------------------------------------------
    t0 = time.perf_counter()
    boundary = detect_tyre_boundary(raw, recipe)
    side_band = get_sidewall_band(raw.shape, recipe, boundary)
    recipe_band = get_recipe_band(raw.shape, recipe, boundary)
    boundary_time = time.perf_counter() - t0

    print(
        f"TYRE X     : left={boundary['left_edge']} "
        f"mid={boundary['mid']} right={boundary['right_edge']} "
        f"({boundary.get('source', 'unknown')}, "
        f"{boundary.get('mid_source', 'unknown')})"
    )
    print(f"SIDEWALL2 X: {side_band[0]} -> {side_band[1]} (RIGHT side)")
    print(f"RECIPE X   : {recipe_band[0]} -> {recipe_band[1]} (primary)")

    # --------------------------------------------------------
    # R1 - SAME SIDEWALL2 DETECTION LOGIC
    # --------------------------------------------------------
    t0 = time.perf_counter()
    r1, r1_mode = detect_r1(
        raw,
        recipe,
        template_cache,
        recipe_band,
        side_band=side_band,
    )
    r1_time = time.perf_counter() - t0

    if r1 is None:
        print("R1 DETECTION FAILED - no candidate returned")
        return False

    r1 = finalize_r_score(raw, r1, template_cache)

    # --------------------------------------------------------
    # R2 - SAME SIDEWALL2 DETECTION LOGIC
    # --------------------------------------------------------
    t0 = time.perf_counter()
    r2, r2_mode = detect_r2(raw, recipe, template_cache, side_band, r1)
    r2_time = time.perf_counter() - t0

    if r2 is None:
        print("R2 DETECTION FAILED - no candidate returned")
        return False

    r2 = finalize_r_score(raw, r2, template_cache)

    # Keep top/bottom ordering explicit.
    top, bottom = (r1, r2) if r1["y"] <= r2["y"] else (r2, r1)

    # --------------------------------------------------------
    # SAME SIDEWALL2 GEOMETRY + FULL VALIDATION
    # --------------------------------------------------------
    geometry_ok, geometry_reason = _geometry_status(top, bottom, recipe)
    valid, validation_reason = validate_pair(top, bottom, recipe)

    # --------------------------------------------------------
    # SAME SIDEWALL2 CROP-SUCCESS LOGIC
    # --------------------------------------------------------
    # A correct R1/R2 geometry may produce the crop even when the appearance
    # score is below the recipe threshold. This behavior is NOT changed.
    roi = create_crop(raw, top, bottom) if geometry_ok else None
    crop_path = None
    save_time = 0.0

    if geometry_ok and roi is not None and SAVE_CROP_ON_GEOMETRY_PASS:
        x, y, cw, ch = roi
        cropped = raw[y:y + ch, x:x + cw]

        if cropped.size > 0:
            # SIDEWALL1-STYLE SAVING:
            # save the crop DIRECTLY in OUTPUT_DIR.
            crop_path = output_dir / (
                f"{image_path.stem}_R_CROPPED{CROP_OUTPUT_EXTENSION}"
            )

            t0 = time.perf_counter()
            # SAME PNG pixels / compression setting as before.
            # Performance-only change: queue the write so disk I/O can overlap
            # the next tyre's detection work.
            ok = _queue_png_save(
                crop_path,
                cropped,
            )
            save_time = time.perf_counter() - t0

            if not ok:
                crop_path = None

    # R-template validation and crop/process success remain separate exactly as
    # in the supplied Sidewall2 pipeline.
    detection_passed = bool(valid)
    process_success = (
        bool(crop_path is not None)
        if COUNT_GEOMETRY_CROP_AS_SUCCESS
        else detection_passed
    )

    total_time = time.perf_counter() - total_start
    gap = bottom["y"] - top["y"]
    xdiff = abs(bottom["x"] - top["x"])

    print("=" * 80)
    print(
        f"R1          : X={top['x']} Y={top['y']} "
        f"score={top['score']:.4f} scale={top['template_scale']:.2f}"
    )
    print(
        f"R2          : X={bottom['x']} Y={bottom['y']} "
        f"score={bottom['score']:.4f} scale={bottom['template_scale']:.2f}"
    )
    print(f"Gap         : {gap}px (recipe={recipe['_one_rev_height']}px)")
    print(f"X diff      : {xdiff}px")
    print(f"Geometry    : {'PASS' if geometry_ok else 'FAIL'} - {geometry_reason}")
    print(f"R detection : {'PASS' if detection_passed else 'FAIL'} - {validation_reason}")
    print(f"Crop status : {'SUCCESS' if crop_path is not None else 'FAILED'}")
    print(f"FINAL       : {'SUCCESS' if process_success else 'FAILED'}")
    print(f"Modes       : {r1_mode} | {r2_mode}")
    print(f"Read time   : {read_time:.3f} sec")
    print(f"Boundary    : {boundary_time:.3f} sec")
    print(f"R1 time     : {r1_time:.3f} sec")
    print(f"R2 time     : {r2_time:.3f} sec")
    print(f"PNG queue   : {save_time:.3f} sec")
    print(f"TOTAL       : {total_time:.3f} sec")
    print(f"CROP        : {crop_path if crop_path else 'NOT SAVED'}")
    print("=" * 80)

    if process_success and not detection_passed:
        print(
            "NOTE: CROP IS SUCCESS. R template score is low, so R detection "
            "is kept as a verification warning only."
        )

    return bool(process_success)


# ============================================================
# 23A. CURRENT ROI TEMPLATE RESOLUTION
# ============================================================
def resolve_template_path(
    recipe: dict,
    recipe_path: Path,
) -> Path:
    """
    Resolve the template for the CURRENT selected ROI.

    Priority:
      1) template_path / roi_template_path / template_image from recipe
      2) optional TEMPLATE_IMAGE fallback supplied by user

    The path may point to ANY folder.
    Relative recipe template paths are resolved relative to the recipe JSON.
    """
    recipe_value = ""
    recipe_key = ""

    for key in (
        "template_path",
        "roi_template_path",
        "template_image",
    ):
        value = str(
            recipe.get(key, "")
        ).strip()

        if value:
            recipe_value = value
            recipe_key = key
            break

    candidates = []

    if PREFER_RECIPE_TEMPLATE and recipe_value:
        p = Path(recipe_value)

        if not p.is_absolute():
            p = (
                recipe_path.parent
                / p
            )

        candidates.append(
            (
                f"recipe:{recipe_key}",
                p,
            )
        )

    fallback = str(
        TEMPLATE_IMAGE
    ).strip()

    if fallback:
        candidates.append(
            (
                "configured:TEMPLATE_IMAGE",
                Path(fallback),
            )
        )

    if (
        not PREFER_RECIPE_TEMPLATE
        and recipe_value
    ):
        p = Path(recipe_value)

        if not p.is_absolute():
            p = (
                recipe_path.parent
                / p
            )

        candidates.append(
            (
                f"recipe:{recipe_key}",
                p,
            )
        )

    for source_name, path in candidates:
        if path.exists():
            recipe["_template_source"] = (
                source_name
            )
            return path

    attempted = "\n".join(
        f"  {name}: {path}"
        for name, path in candidates
    )

    if not attempted:
        attempted = (
            "  No template path was supplied. "
            "Add template_path to the recipe "
            "or set TEMPLATE_IMAGE."
        )

    raise FileNotFoundError(
        "No valid template found for the current selected ROI.\n"
        "Checked:\n"
        + attempted
    )


# ============================================================
# 24. MAIN
# ============================================================
def main():
    # These paths may point to ANY folders supplied by the user.
    recipe_path = Path(RECIPE_JSON)
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    print("=" * 80)
    print("FAST SIDEWALL2 RECIPE-GUIDED FULL-RESOLUTION ANY-ROI DETECTION")
    print("RIGHT SIDE ROI -> ROI1/ROI2 -> ORIGINAL RAW CROP")
    print("=" * 80)

    if not recipe_path.exists():
        raise FileNotFoundError(
            f"Recipe not found:\n{recipe_path}"
        )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found:\n{input_dir}"
        )

    # Load the CURRENT ROI recipe.
    recipe = load_recipe(
        recipe_path
    )

    # Use the template belonging to the CURRENT recipe/ROI.
    template_path = resolve_template_path(
        recipe,
        recipe_path,
    )

    template = read_gray(
        template_path
    )

    # Existing output preparation / save behavior is unchanged.
    _prepare_sidewall1_style_output(
        output_dir
    )

    t0 = time.perf_counter()

    template_cache = build_template_cache(
        template,
        TEMPLATE_SCALES,
    )

    template_cache_time = (
        time.perf_counter()
        - t0
    )

    print(
        f"Recipe threshold  = "
        f"{get_runtime_threshold(recipe):.4f}"
    )

    print(
        f"Recipe method     = "
        f"{recipe['_method']}"
    )

    print(
        f"ROI side          = "
        f"{recipe['_roi_side'].upper()} "
        f"(SIDEWALL2)"
    )

    print(
        f"ROI name          = "
        f"{recipe.get('_roi_name', 'ROI')}"
    )

    print(
        f"Template          = "
        f"{template_path}"
    )

    print(
        f"Template source   = "
        f"{recipe.get('_template_source', 'unknown')}"
    )

    print(
        f"ROI1 box          = "
        f"{recipe.get('_roi1_box')}"
    )

    print(
        f"ROI2 box          = "
        f"{recipe.get('_roi2_box')}"
    )

    print(
        f"One revolution   = "
        f"{recipe['_one_rev_height']} px"
    )

    print(
        f"Recipe band       = "
        f"{recipe['_band_x1']} -> "
        f"{recipe['_band_x2']}"
    )

    print(
        f"X margin          = "
        f"{EXTRA_X_MARGIN} px"
    )

    print(
        f"Fast search scale = "
        f"{FAST_SEARCH_SCALE:.2f}"
    )

    print(
        f"Template scales   = "
        f"{TEMPLATE_SCALES}"
    )

    print(
        f"Template cache    = "
        f"{template_cache_time:.3f} sec "
        f"(once per batch)"
    )

    print(
        f"Geometry crop success = "
        f"{SAVE_CROP_ON_GEOMETRY_PASS}"
    )

    print(
        f"Parallel fallback = "
        f"{PARALLEL_FALLBACK_SCALES} "
        f"({FALLBACK_SCALE_WORKERS} workers)"
    )

    print(
        f"Async PNG save    = "
        f"{ASYNC_PNG_SAVE}"
    )

    print(
        f"Input             = "
        f"{input_dir}"
    )

    print(
        f"Output            = "
        f"{output_dir} "
        f"(CROPPED PNG ONLY)"
    )

    # --------------------------------------------------------
    # SAME input-image processing behavior.
    # INPUT_DIR may be ANY folder selected by the user.
    # --------------------------------------------------------
    extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }

    images = []

    for p in input_dir.iterdir():
        if not p.is_file():
            continue

        if p.suffix.lower() not in extensions:
            continue

        # Never process the current selected ROI template as a raw image.
        try:
            if (
                p.resolve()
                == template_path.resolve()
            ):
                continue
        except OSError:
            pass

        # Existing generated-file guards + generic ROI equivalents.
        if (
            "_R_CROPPED" in p.stem
            or "_R_DEBUG" in p.stem
            or "_R_FAILED_DEBUG" in p.stem
            or "_ROI_CROPPED" in p.stem
            or "_ROI_DEBUG" in p.stem
            or "_ROI_FAILED_DEBUG" in p.stem
        ):
            continue

        images.append(p)

    images.sort()

    print(
        f"Raw images found  = "
        f"{len(images)}"
    )

    if not images:
        print("No input images.")
        return

    success_count = 0
    fail_count = 0

    batch_start = (
        time.perf_counter()
    )

    # Existing process_image() is used unchanged.
    for image_path in images:
        try:
            if process_image(
                image_path,
                template_cache,
                recipe,
                output_dir,
            ):
                success_count += 1
            else:
                fail_count += 1

        except Exception as exc:
            fail_count += 1

            print(
                "\n"
                + "=" * 80
            )

            print(
                f"ERROR: "
                f"{image_path.name}"
            )

            print(
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            print(
                "=" * 80
            )

    # Existing asynchronous-save flush remains unchanged.
    flush_start = (
        time.perf_counter()
    )

    _flush_performance_workers()

    final_flush_time = (
        time.perf_counter()
        - flush_start
    )

    batch_time = (
        time.perf_counter()
        - batch_start
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "PROCESSING COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"Successful = "
        f"{success_count}"
    )

    print(
        f"Failed     = "
        f"{fail_count}"
    )

    print(
        f"Output     = "
        f"{output_dir}"
    )

    print(
        f"Batch time = "
        f"{batch_time:.3f} sec"
    )

    print(
        f"Final save flush = "
        f"{final_flush_time:.3f} sec"
    )

    if images:
        print(
            f"Average    = "
            f"{batch_time / len(images):.3f} sec/image"
        )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()
