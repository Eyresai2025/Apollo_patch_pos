import cv2
import numpy as np
from pathlib import Path
import time
import json
import shutil
import os
from concurrent.futures import ThreadPoolExecutor
import threading
import re

# Console output: keep only final total-images + processing-time lines.
import builtins as _builtins
_ORIGINAL_PRINT = _builtins.print
def print(*args, **kwargs):
    pass

# ============================================================
# RECIPE-GUIDED FULL-RESOLUTION ANY-ROI DETECTION - SIDEWALL1 FAST VERSION
# ============================================================
#
# PERFORMANCE STRATEGY
# --------------------
# PERFORMANCE-ONLY OPTIMIZATIONS ADDED:
# - multiple next-image PNG decodes are prefetched concurrently
# - redundant NumPy copies are avoided where safe
# - existing async PNG writer is preserved
# - R detection, validation, thresholds, template scales and crop geometry are unchanged
# 1. Read the ORIGINAL raw image. Final coordinates/crop are full resolution.
# 2. Use recipe X/Y information only to restrict the search.
# 3. Large template-search windows use FAST_SEARCH_SCALE (0.40); final positions are still full-resolution.
# 4. The coarse match is mapped back to full resolution.
# 5. Only a very small full-resolution window around that coarse position is
#    searched again. Therefore the final ROI1/ROI2 coordinates remain full-res.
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
# 1. PATHS - SIDEWALL1
# ============================================================
#
# SIDEWALL1 REQUIREMENT:
# - The taught ROI is on the LEFT side of the tyre.
# - ROI may be R, R17, a word, number, logo, symbol, etc.
# - The recipe for THIS ROI controls:
#       ROI X position / box
#       taught ROI1 Y
#       taught ROI2 Y
#       one revolution height
#       threshold / method
#
# TEMPLATE_IMAGE can be left empty ("") if the recipe contains template_path.
#
TEMPLATE_IMAGE = r"C:\Laser_Profile_Rate\sidewall1\template\SKU_008_sidewall1_template.png"

INPUT_DIR = r"C:\Laser_Profile_Rate\sidewall1\sidewall1"
OUTPUT_DIR = r"C:\Laser_Profile_Rate\sidewall1\sidewall1\output"
RECIPE_JSON = r"C:\Laser_Profile_Rate\sidewall1\Recipe\SKU_008_sidewall1_fast_recipe.json"

# Dedicated SIDEWALL1 safety setting.
# Even if an old recipe accidentally says "right", this script searches LEFT.
FORCE_SIDEWALL1_LEFT = True

# For multi-SKU use, the ROI template stored in each recipe must take priority.
# TEMPLATE_IMAGE remains only as a backwards-compatible fallback.
PREFER_RECIPE_TEMPLATE = True


# ============================================================
# ADD-ON: MATCHING ORGANIZED PLY CROPPING (IMAGE LOGIC UNCHANGED)
# ============================================================
# An input image named capture_001.png is paired with capture_001.ply.
# Set PLY_INPUT_DIR to a separate folder if the PLYs are not beside PNGs.
# The point cloud must have ONE vertex for EVERY pixel in the FULL input
# image, with vertices saved in row-major (top-to-bottom, left-to-right)
# order. Do not use this for unordered XYZ point clouds.
SAVE_MATCHING_PLY_CROP = True
PLY_INPUT_DIR = r"C:\Laser_Profile_Rate\sidewall1\ply\ztrak_M0006674_20260809_114856_pointcloud_fullres_binary_sapera_um.ply"          # change only if PLY files are elsewhere
PLY_OUTPUT_FOLDER = r"C:\Laser_Profile_Rate\sidewall1\sidewall1\output"
PLY_MISSING_IS_ERROR = True         # avoid silently losing point-cloud crops
OPEN_CROPPED_PLY_VIEWER = True
PLY_VIEWER_MAX_POINTS = 1000000  # display only; saved PLY remains full resolution
_CROPPED_PLY_FILES = []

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
# 2A. POST-CROP RESIZE SETTINGS
# ============================================================
# Original crop is still saved exactly as before.
# A SECOND resized copy is saved in:
#     OUTPUT_DIR\Resized_Images
#
# Required resized width:
#     4032
#
# Required resized height:
#     cropped_height / 448
#     take ONLY the whole-number part
#     multiply that whole number by 448
#
# Example:
#     cropped_height / 448 = 24.98776
#     whole number = 24
#     resized height = 24 * 448 = 10752
SAVE_RESIZED_CROP = True
RESIZED_CROP_WIDTH = 4032
RESIZED_HEIGHT_BLOCK = 448
RESIZED_OUTPUT_FOLDER = "Resized_Images"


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
FAST_SEARCH_SCALE = 0.35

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
# the normal ROI1/ROI2 fallback geometry is then used.
TRY_FALLBACK_SCALES = True

# Faster tyre boundary estimate; raw image is not resized.
BOUNDARY_ROW_STEP = 250
BOUNDARY_SMOOTH = 51
BOUNDARY_THRESHOLD_FRACTION = 0.18

# ----------------------------------------------------------------
# ULTRA-FAST GEOMETRY-FIRST MODE
# ----------------------------------------------------------------
# Production flow:
#   1) Find ROI1 only in its taught recipe location using the primary scale.
#   2) Jump directly to ROI1_Y + one_rev_height.
#   3) Search ROI2 only in a very small local full-resolution window.
#   4) If ROI1/ROI2 geometry is valid -> crop immediately.
#   5) Use the old multi-scale/full-side search only if the fast path fails.
#
# This is the main cycle-time reduction.
FAST_GEOMETRY_FIRST = True

# A low appearance score can still be useful for geometry-based cropping.
# Your pipeline already allows crop-on-geometry-pass, so do not waste time
# searching five template scales just because the first score is below 0.40.
FAST_MIN_CANDIDATE_SCORE = 0.18

# ----------------------------------------------------------------
# TEMPLATE IDENTITY VERIFICATION
# ----------------------------------------------------------------
# Geometry alone is not enough: a different repeated tyre feature can also
# occur one revolution apart.  Before allowing a low-score geometry candidate
# to define the crop, verify that the detected patch still looks like the
# CURRENT taught ROI template.
REQUIRE_TEMPLATE_IDENTITY = True

# Default identity threshold is also derived from recipe score_threshold below.
# This absolute floor prevents very weak/random matches from being accepted.
IDENTITY_ABSOLUTE_MIN = 0.28

# With a normal recipe threshold of 0.40 this gives an identity requirement
# around 0.32, while CLAHE/gradient verification can rescue genuine brightness
# changes that score lower in raw grayscale.
IDENTITY_THRESHOLD_RELAX = 0.08

# Contrast-normalized verification is useful for bright/dark augmented images.
IDENTITY_CLAHE_CLIP = 2.0
IDENTITY_CLAHE_GRID = 8

# Combine structure and contrast-normalized appearance.
IDENTITY_CLAHE_WEIGHT = 0.75
IDENTITY_GRADIENT_WEIGHT = 0.25

# ROI1 fast anchor search. The old 2500px window is retained as fallback.
FAST_R1_Y_MARGIN = 650

# ROI2 "jump" search around:
#       detected_ROI1_Y + recipe["one_rev_height"]
# This is much smaller than the old +/-900px primary search.
FAST_R2_JUMP_Y_MARGIN = 160
FAST_R2_JUMP_X_PAD = 50

# If the fast candidate is too weak/missing, keep the existing slower logic
# as a safety fallback.
ENABLE_SLOW_FALLBACK = True

# ----------------------------------------------------------------
# SUB-5-SECOND PRODUCTION FAST PATH
# ----------------------------------------------------------------
# Normal case does NOT calculate tyre boundaries first.
# The recipe ROI itself defines the primary X/Y search.
FAST_SKIP_BOUNDARY_UNTIL_FALLBACK = True

# Smaller X expansion around the taught ROI for the normal fast path.
# The old EXTRA_X_MARGIN=250 remains available in the safety fallback.
FAST_R1_X_MARGIN = 110

# Do not wait for a very large PNG to finish writing before starting the next
# image. One background writer overlaps disk/PNG I/O with the next detection.
# Final program exit still waits for every PNG to finish and checks success.
ASYNC_PNG_SAVE = True
ASYNC_SAVE_MAX_PENDING = 2

# ------------------------------------------------------------
# PERFORMANCE-ONLY I/O PIPELINING
# ------------------------------------------------------------
# Decode the NEXT raw image in a background thread while the current
# image is being detected/cropped. This does NOT change detection or crop logic.
PREFETCH_NEXT_IMAGE = True
# Two parallel PNG decoders are the main throughput optimization.
# With ~3 sec PNG decode per image, 2 workers can theoretically bring
# steady-state input throughput close to ~1.5 sec/image on a CPU/SSD
# that can sustain two decodes concurrently.
PREFETCH_WORKERS = 2

# Keep two future raw images decoding ahead of the detector.
# This affects only I/O scheduling; pixel data and detection are unchanged.
PREFETCH_AHEAD = 2

# Keep verbose candidate logging off in production.
PERFORMANCE_QUIET_MODE = True

# ----------------------------------------------------------------
# PHASE-INDEPENDENT ROI1 SEARCH
# ----------------------------------------------------------------
# The tyre can start at ANY rotational position in every capture.
# Therefore ROI1 Y is NOT treated as an absolute runtime position.
#
# Runtime flow:
#   1) use the taught ROI X band
#   2) search vertically through all valid ROI1 phases
#   3) keep several distinct template candidates
#   4) for each candidate, jump exactly one revolution to ROI2
#   5) verify ROI identity + pair geometry
#   6) use the best valid pair for the unchanged create_crop()
PHASE_INDEPENDENT_ROI1 = True

# Number of distinct ROI1 candidates tested from the full-height match map.
# This protects against a different tyre feature having the single highest
# correlation while the correct taught ROI is the 2nd/3rd/etc. candidate.
PHASE_TOP_K_CANDIDATES = 24

# Pull more raw peaks before non-maximum suppression.
PHASE_RAW_PEAK_POOL = 320

# Candidate suppression distance. Nearby match-map peaks around the same
# physical ROI are treated as one candidate.
PHASE_NMS_Y_MIN = 180
PHASE_NMS_X_MIN = 30

# Use the recipe X position, but allow enough horizontal tolerance for normal
# tyre/camera lateral movement. Can be overridden per recipe with
# "phase_search_x_margin".
PHASE_SEARCH_X_MARGIN = 250

# Try scale 1.0 first. Other existing template scales are tested only if no
# valid ROI1/ROI2 pair is obtained at the primary scale.
PHASE_TRY_FALLBACK_SCALES = True

# A pair must either pass normal recipe scores or pass the existing robust
# template-identity verification. Geometry alone is not enough.
PHASE_REQUIRE_TEMPLATE_IDENTITY = True

# ----------------------------------------------------------------
# BRIGHTNESS / CONTRAST ROBUST PHASE RANKING
# ----------------------------------------------------------------
# Candidate generation must itself be brightness robust. Previously only the
# final identity check used CLAHE/gradient, so the correct ROI could be absent
# from the top candidate list on bright/dark images.
PHASE_ROBUST_CANDIDATE_RANKING = True

# Combined coarse/full-resolution ranking weights.
# Raw CCOEFF_NORMED already handles linear brightness changes reasonably well;
# CLAHE handles nonlinear contrast differences; gradient emphasizes the taught
# ROI structure even when intensity changes.
PHASE_RANK_RAW_WEIGHT = 0.45
PHASE_RANK_CLAHE_WEIGHT = 0.25
PHASE_RANK_GRADIENT_WEIGHT = 0.30

# Local ROI2 search also keeps several peaks instead of trusting one maximum.
PHASE_ROI2_TOP_K = 8
PHASE_ROI2_PEAK_POOL = 100

# When the first complete taught ROI is near the bottom of an image, the next
# occurrence may lie outside the capture. Search one revolution backward too.
PHASE_ALLOW_BACKWARD_PAIR = True

# Small geometric preference toward the exact one-revolution prediction.
# This is only a ranking term; geometry validation remains unchanged.
PHASE_POSITION_PENALTY = 0.00005

# ----------------------------------------------------------------
# FAST PHASE PREFILTER - SECOND-CODE SPEED, FIRST-CODE VALIDATION
# ----------------------------------------------------------------
# Normal images first use the lightweight raw-template phase search from the
# faster code.  A candidate is accepted ONLY after the same geometry +
# template-identity checks used by this robust first code.
#
# If this fast pass cannot prove the pair, the complete robust
# raw+CLAHE+gradient phase search below runs unchanged.
FAST_PHASE_PREFILTER = True
FAST_PHASE_PREFILTER_TOP_K = 12
FAST_PHASE_PREFILTER_RAW_POOL = 120

# Exact-scale first. Nearby scales are tried only when exact scale cannot prove
# a valid pair, matching the fast code's normal execution strategy.
FAST_PHASE_PREFILTER_TRY_SCALES = True

# Stop immediately only when BOTH occurrences clear the recipe threshold AND
# template identity. This avoids spending time ranking more candidates after a
# fully proven pair has already been found.
FAST_PHASE_STRONG_EARLY_STOP = True

# ------------------------------------------------------------
# PERFORMANCE-ONLY PARALLEL SCALE SEARCH
# ------------------------------------------------------------
# Scales are tried in the order 1.00, 0.95, 1.05, 0.90, 1.10. Tyres whose R
# needs scale 1.05 previously paid for 3 searches one after another (~1 s).
# This starts the first PARALLEL_SCALE_COUNT searches together on separate
# CPU cores. Decision order and stop rules are unchanged, so the selected
# ROI1/ROI2 pair and the crop are identical. Set False to disable.
PARALLEL_SCALE_SEARCH = True
PARALLEL_SCALE_COUNT = 3

_SCALE_EXECUTOR = None


def _get_scale_executor():
    global _SCALE_EXECUTOR
    if _SCALE_EXECUTOR is None:
        _SCALE_EXECUTOR = ThreadPoolExecutor(
            max_workers=max(1, 2 * int(PARALLEL_SCALE_COUNT)),
            thread_name_prefix="scale_search",
        )
    return _SCALE_EXECUTOR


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
#       - provisional crops when ROI1/ROI2 geometry is good but score is too low
#   OUTPUT_DIR\Detection_Debug
#       - annotated raw image for EVERY input image
#       - ROI1/ROI2 template-vs-detected-patch comparison images
#       - per-image text report
#
# This is intentionally verification-heavy. Once Sidewall2 is tuned and stable,
# you can turn some of these OFF to reduce disk I/O and cycle time.
SAVE_DETECTION_DEBUG_EVERY_IMAGE = False
SAVE_CANDIDATE_COMPARE = False
SAVE_RESULT_TEXT_EVERY_IMAGE = False

# If ROI1/ROI2 geometry is plausible, the circumferential crop is considered a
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
# PNG is lossless. Compression level 0 is used for fastest saving.
CROP_OUTPUT_EXTENSION = ".png"

# Print detailed candidate diagnostics. Enable temporarily if you want every
# template scale printed in the console.
VERBOSE_CANDIDATES = False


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
# 8. BASIC HELPERS
# ============================================================
# ------------------------------------------------------------
# FAST PNG I/O (performance only - pixels are bit-identical)
# ------------------------------------------------------------
# Needs `pip install numba isal`. If numba is missing the script falls back
# to cv2.imread / cv2.imwrite automatically and behaves exactly like before.
USE_FAST_PNG_IO = True

# OPTIONAL extra speed: decode only the first
#     2 x one_rev_height + template height + PARTIAL_DECODE_MARGIN_ROWS
# rows of each PNG. Every valid ROI1/ROI2 pair has a copy inside the first two
# revolutions, so the crop still covers one full revolution - but it is taken
# from the first two revolutions instead of wherever the best-scoring pair
# was. Leave False until you have checked crops with it on.
PARTIAL_DECODE = True
PARTIAL_DECODE_MARGIN_ROWS = 1200

_MAX_DECODE_ROWS = None   # set in main() from the recipe when PARTIAL_DECODE

# ============================================================
# 8A. FAST PNG READER / WRITER  (previously fast_png_read.py)
# ============================================================
# A PNG is (1) a zlib/deflate stream holding (2) rows that each carry a
# "filter" byte. This code:
#   - inflates with Intel ISA-L (`pip install isal`), 2-3x faster than zlib,
#   - undoes the row filters with a compiled numba kernel (`pip install numba`)
#     in a second thread while inflation continues,
#   - can stop after max_rows rows (used by PARTIAL_DECODE),
#   - writes crops as standard PNGs (filter None + stored deflate).
# Output is bit-identical to cv2.imread / cv2.imwrite. Unsupported PNG types,
# or a missing numba, fall back to OpenCV automatically.
import struct
import zlib
from queue import Queue

try:
    from isal import isal_zlib as _fast_zlib
    HAVE_ISAL = True
except Exception:  # pragma: no cover
    _fast_zlib = zlib
    HAVE_ISAL = False

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

_PNG_SIG = b"\x89PNG\r\n\x1a\n"

# Rows per block in pipelined mode. Big enough to amortise thread hand-off,
# small enough that inflate and unfilter overlap well.
PIPELINE_BLOCK_ROWS = 2048


# ============================================================
# PNG CONTAINER PARSING
# ============================================================
def _parse_png(buf):
    """Return (ihdr dict, list of IDAT memoryviews). Raises ValueError if not PNG."""
    mv = memoryview(buf)
    if bytes(mv[:8]) != _PNG_SIG:
        raise ValueError("not a PNG file")

    pos = 8
    n = len(mv)
    ihdr = None
    idats = []

    while pos + 8 <= n:
        length = struct.unpack(">I", mv[pos:pos + 4])[0]
        ctype = bytes(mv[pos + 4:pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        if data_end > n:
            raise ValueError("truncated PNG chunk")

        if ctype == b"IHDR":
            w, h, bd, ct, comp, filt, inter = struct.unpack(">IIBBBBB", mv[data_start:data_end])
            ihdr = {
                "width": w, "height": h, "bit_depth": bd, "color_type": ct,
                "compression": comp, "filter": filt, "interlace": inter,
            }
        elif ctype == b"IDAT":
            idats.append(mv[data_start:data_end])
        elif ctype == b"IEND":
            break

        pos = data_end + 4  # skip CRC

    if ihdr is None or not idats:
        raise ValueError("PNG has no IHDR/IDAT")
    return ihdr, idats


def _is_supported(ihdr):
    return (
        ihdr["bit_depth"] == 8
        and ihdr["color_type"] == 0      # grayscale, no alpha
        and ihdr["interlace"] == 0
        and ihdr["compression"] == 0
        and ihdr["filter"] == 0
    )


# ============================================================
# ROW UNFILTER KERNEL (8-bit gray => bpp = 1)
# ============================================================
if HAVE_NUMBA:
    @njit(nogil=True, cache=True)
    def _unfilter_rows(raw, out, y0, nrows, width):
        """
        raw : 1-D uint8, nrows * (width + 1) bytes, filter byte first per row
        out : 2-D uint8 (H, width); rows [y0, y0 + nrows) are written.
              Row y0 - 1 must already be reconstructed (or y0 == 0).
        Returns -1 on success, else the index of the first bad row.
        """
        stride = width + 1
        zero = np.zeros(width, np.uint8)
        for r in range(nrows):
            y = y0 + r
            base = r * stride
            ft = raw[base]
            src = raw[base + 1:base + 1 + width]
            cur = out[y]
            prev = out[y - 1] if y > 0 else zero

            if ft == 0:      # None
                cur[:] = src

            elif ft == 1:    # Sub
                left = 0
                for x in range(width):
                    left = (src[x] + left) & 0xFF
                    cur[x] = left

            elif ft == 2:    # Up
                for x in range(width):
                    cur[x] = (src[x] + prev[x]) & 0xFF

            elif ft == 3:    # Average
                left = 0
                for x in range(width):
                    left = (src[x] + ((left + prev[x]) >> 1)) & 0xFF
                    cur[x] = left

            elif ft == 4:    # Paeth
                left = 0
                upleft = 0
                for x in range(width):
                    up = np.int32(prev[x])
                    a = np.int32(left)
                    c = np.int32(upleft)
                    pa = abs(up - c)
                    pb = abs(a - c)
                    pc = abs(a + up - 2 * c)
                    if pa <= pb and pa <= pc:
                        pred = a
                    elif pb <= pc:
                        pred = up
                    else:
                        pred = c
                    left = (np.int32(src[x]) + pred) & 0xFF
                    cur[x] = left
                    upleft = up

            else:
                return y
        return -1


def warmup():
    """Compile the numba kernel once (call at program start, not per image)."""
    if not HAVE_NUMBA:
        return
    raw = np.zeros(5 * 9, np.uint8)
    raw[0::9] = np.arange(5, dtype=np.uint8)
    out = np.zeros((5, 8), np.uint8)
    _unfilter_rows(raw, out, 0, 5, 8)
    # Decoded data arrives as a read-only np.frombuffer view; numba treats
    # that as a separate type, so compile it here too (else ~2 s on 1st image).
    _unfilter_rows(np.frombuffer(raw.tobytes(), np.uint8), out, 0, 5, 8)


# ============================================================
# DECODERS
# ============================================================
def _read_file(path):
    with open(path, "rb") as f:
        return f.read()


def _decode_sequential(idats, h, w, zmod):
    """Inflate everything needed, then unfilter in one call."""
    stride = w + 1
    need = h * stride
    comp = b"".join(idats)
    d = zmod.decompressobj()
    raw = d.decompress(comp, need)
    if len(raw) < need:
        raise ValueError(f"PNG data ended early: {len(raw)} of {need} bytes")
    raw = np.frombuffer(raw, np.uint8)
    out = np.empty((h, w), np.uint8)
    bad = _unfilter_rows(raw, out, 0, h, w)
    if bad >= 0:
        raise ValueError(f"invalid PNG filter type at row {bad}")
    return out, raw


_FEED_BYTES = 1 << 20   # compressed bytes handed to the inflater per call


def _iter_compressed(idats):
    """Yield the IDAT payload in <= 1 MB memoryview pieces (no big copies)."""
    for chunk in idats:
        for i in range(0, len(chunk), _FEED_BYTES):
            yield chunk[i:i + _FEED_BYTES]


def _decode_pipelined(idats, h, w, zmod, block_rows=PIPELINE_BLOCK_ROWS):
    """
    This thread inflates into a preallocated buffer; a worker thread unfilters
    every completed block of rows while inflation continues.
    """
    stride = w + 1
    need = h * stride
    raw = np.empty(need, np.uint8)
    out = np.empty((h, w), np.uint8)
    d = zmod.decompressobj()

    q = Queue()
    err = []

    def worker():
        while True:
            item = q.get()
            if item is None:
                return
            y0, nrows = item
            if err:
                continue
            bad = _unfilter_rows(raw[y0 * stride:(y0 + nrows) * stride], out, y0, nrows, w)
            if bad >= 0:
                err.append(f"invalid PNG filter type at row {bad}")

    t = threading.Thread(target=worker, name="png_unfilter", daemon=True)
    t.start()

    filled = 0
    sent_rows = 0
    try:
        pieces = _iter_compressed(idats)
        while filled < need:
            piece = next(pieces, None)
            data = d.decompress(piece) if piece is not None else d.flush()
            if data:
                n = min(len(data), need - filled)
                raw[filled:filled + n] = np.frombuffer(data, np.uint8, count=n)
                filled += n
                ready = filled // stride
                if ready - sent_rows >= block_rows or filled >= need:
                    q.put((sent_rows, ready - sent_rows))
                    sent_rows = ready
            elif piece is None:
                raise ValueError(f"PNG data ended early: {filled} of {need} bytes")
    finally:
        q.put(None)
        t.join()

    if err:
        raise ValueError(err[0])
    return out


def read_png_gray_fast(path, max_rows=None, pipelined=True, stats=None):
    """
    Read an 8-bit grayscale PNG. Bit-exact with cv2.imread(..., IMREAD_GRAYSCALE).

    max_rows : decode only the first max_rows rows (None = full image).
    pipelined: overlap inflate and unfilter in two threads.
    stats    : optional dict; filled with timing / format information.
    Falls back to cv2.imread for unsupported PNGs or missing numba.
    """
    t0 = time.perf_counter()
    buf = _read_file(path)
    t_file = time.perf_counter() - t0

    try:
        ihdr, idats = _parse_png(buf)
    except ValueError:
        ihdr = None

    if ihdr is None or not _is_supported(ihdr) or not HAVE_NUMBA:
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Could not read image: {path}")
        if max_rows is not None:
            img = img[:max_rows]
        if stats is not None:
            stats.update({"path": "cv2_fallback", "t_file": t_file,
                          "t_total": time.perf_counter() - t0})
        return img

    h_full, w = ihdr["height"], ihdr["width"]
    h = h_full if max_rows is None else max(1, min(int(max_rows), h_full))

    t1 = time.perf_counter()
    if pipelined:
        img = _decode_pipelined(idats, h, w, _fast_zlib)
    else:
        img, _ = _decode_sequential(idats, h, w, _fast_zlib)
    t_decode = time.perf_counter() - t1

    if stats is not None:
        stats.update({
            "path": "fast_pipelined" if pipelined else "fast_sequential",
            "inflater": "isal" if HAVE_ISAL else "zlib",
            "rows_decoded": h, "rows_total": h_full,
            "t_file": t_file, "t_decode": t_decode,
            "t_total": time.perf_counter() - t0,
        })
    return img


# ============================================================
# FAST PNG WRITER (8-bit gray)
# ============================================================
_IDAT_MAX = 1 << 24   # 16 MB per IDAT chunk (well inside the PNG limit)
_STORED_BLOCK = 65535  # max payload of one stored deflate block


def _png_chunk(f, ctype, data):
    f.write(struct.pack(">I", len(data)))
    f.write(ctype)
    f.write(data)
    crc = _fast_zlib.crc32(data, _fast_zlib.crc32(ctype))
    f.write(struct.pack(">I", crc & 0xFFFFFFFF))


def _zlib_stored(data):
    """
    Build a valid zlib stream of uncompressed ("stored") deflate blocks with
    numpy (equivalent to zlib.compress(data, 0), but faster).
    """
    data = np.frombuffer(memoryview(data).cast("B"), np.uint8)
    n = data.size
    nfull, rem = divmod(n, _STORED_BLOCK)
    nblocks = nfull + (1 if rem or n == 0 else 0)

    out = np.empty(2 + n + 5 * nblocks + 4, np.uint8)
    out[0], out[1] = 0x78, 0x01                      # zlib header, no compression

    if nfull:
        body = out[2:2 + nfull * (_STORED_BLOCK + 5)].reshape(nfull, _STORED_BLOCK + 5)
        body[:, 0] = 0                                # BFINAL=0, BTYPE=00
        body[:, 1:3] = np.frombuffer(struct.pack("<H", _STORED_BLOCK), np.uint8)
        body[:, 3:5] = np.frombuffer(struct.pack("<H", 0xFFFF ^ _STORED_BLOCK), np.uint8)
        body[:, 5:] = data[:nfull * _STORED_BLOCK].reshape(nfull, _STORED_BLOCK)

    if rem or n == 0:
        pos = 2 + nfull * (_STORED_BLOCK + 5)
        out[pos:pos + 5] = np.frombuffer(
            struct.pack("<BHH", 1, rem, 0xFFFF ^ rem), np.uint8)
        out[pos + 5:pos + 5 + rem] = data[nfull * _STORED_BLOCK:]
    else:
        out[2 + (nfull - 1) * (_STORED_BLOCK + 5)] = 1  # mark last full block final

    out[-4:] = np.frombuffer(
        struct.pack(">I", _fast_zlib.adler32(data) & 0xFFFFFFFF), np.uint8)
    return out


def write_png_gray_fast(path, image, level=0):
    """
    Write an 8-bit grayscale image as a standard PNG.

    Pixels are identical to cv2.imwrite (PNG is lossless). Speed comes from
    filter type None on every row and level 0 (stored) deflate, so there is no
    per-row filter search and no compression work. File size is about the
    same as cv2.imwrite with IMWRITE_PNG_COMPRESSION=0.
    Returns True on success.
    """
    img = np.ascontiguousarray(image)
    if img.dtype != np.uint8 or img.ndim != 2:
        return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 0]))

    h, w = img.shape
    rows = np.empty((h, w + 1), np.uint8)
    rows[:, 0] = 0          # filter type None
    rows[:, 1:] = img
    z = _zlib_stored(rows) if level == 0 else zlib.compress(rows, level)
    del rows

    with open(path, "wb") as f:
        f.write(_PNG_SIG)
        _png_chunk(f, b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        zmv = memoryview(z)
        for i in range(0, len(zmv), _IDAT_MAX):
            _png_chunk(f, b"IDAT", zmv[i:i + _IDAT_MAX])
        _png_chunk(f, b"IEND", b"")
    return True


# Names used by read_gray() / _write_png_file() / main().
_read_png_gray_fast = read_png_gray_fast
_write_png_gray_fast = write_png_gray_fast
_fast_png_warmup = warmup
_FAST_PNG_HAS_NUMBA = HAVE_NUMBA
_FAST_PNG_HAS_ISAL = HAVE_ISAL
_FAST_PNG_AVAILABLE = True


def _fast_png_active() -> bool:
    return bool(USE_FAST_PNG_IO and _FAST_PNG_AVAILABLE and _FAST_PNG_HAS_NUMBA)


def read_gray(path: Path) -> np.ndarray:
    path = Path(path)
    if _fast_png_active() and path.suffix.lower() == ".png":
        image = _read_png_gray_fast(str(path), max_rows=_MAX_DECODE_ROWS)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None and _MAX_DECODE_ROWS is not None:
            image = image[:_MAX_DECODE_ROWS]
    if image is None:
        raise RuntimeError(f"Could not read image:\n{path}")
    return image


def _read_gray_timed(path: Path):
    """Read one image and return (image, decode_seconds)."""
    t0 = time.perf_counter()
    image = read_gray(path)
    return image, time.perf_counter() - t0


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
# 9. FAST TYRE BOUNDARY / MID DETECTION - SIDEWALL1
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
    Load a recipe for ANY taught Sidewall1 ROI.

    Supported ROI examples:
        R
        R17
        APOLLO
        tyre size text
        logo
        number
        symbol
        any other repeatable LEFT-side feature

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

    Backward-compatible fields are also accepted:
        r1_box / r2_box
        r1_top_y / r2_top_y
        r_anchor
        band_cols
        expected_center
    """
    if not path.exists():
        raise FileNotFoundError(f"Recipe JSON not found:\n{path}")

    with open(path, "r", encoding="utf-8-sig") as f:
        recipe = json.load(f)

    if not isinstance(recipe, dict):
        raise ValueError("Recipe JSON must contain a JSON object.")

    roi_anchor = recipe.get("roi_anchor", {})
    marker_anchor = recipe.get("marker_anchor", {})
    r_anchor = recipe.get("r_anchor", {})

    if not isinstance(roi_anchor, dict):
        roi_anchor = {}
    if not isinstance(marker_anchor, dict):
        marker_anchor = {}
    if not isinstance(r_anchor, dict):
        r_anchor = {}

    # ------------------------------------------------------------------
    # ROI BOXES
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # ROI1 / ROI2 TAUGHT Y
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # ONE REVOLUTION
    # ------------------------------------------------------------------
    one_rev = _first_not_none(
        recipe.get("one_rev_height"),
        recipe.get("circumference_px"),
        roi_anchor.get("one_rev_height"),
        marker_anchor.get("one_rev_height"),
        r_anchor.get("one_rev_height"),
    )

    if one_rev is None and roi1_top_y is not None and roi2_top_y is not None:
        one_rev = float(roi2_top_y) - float(roi1_top_y)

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
        roi2_top_y = float(roi1_top_y) + float(one_rev)

    # ------------------------------------------------------------------
    # ROI X POSITION
    # The actual ROI box takes priority over old band_cols.
    # ------------------------------------------------------------------
    band = recipe.get("band_cols")
    expected = recipe.get("expected_center")

    if roi1_box is not None:
        band_x1 = int(roi1_box[0])
        band_x2 = int(roi1_box[2])
        expected_x = int(round((roi1_box[0] + roi1_box[2]) / 2.0))
        expected_y = int(round((roi1_box[1] + roi1_box[3]) / 2.0))
    else:
        if not isinstance(band, (list, tuple)) or len(band) != 2:
            raise ValueError(
                "Recipe needs roi1_box (preferred) or band_cols=[x1,x2]."
            )

        band_x1 = int(round(float(band[0])))
        band_x2 = int(round(float(band[1])))

        if isinstance(expected, (list, tuple)) and len(expected) == 2:
            expected_x = int(round(float(expected[0])))
            expected_y = int(round(float(expected[1])))
        else:
            expected_x = (band_x1 + band_x2) // 2
            expected_y = int(round(float(roi1_top_y)))

    if band_x2 <= band_x1:
        raise ValueError("Invalid ROI X range in recipe.")

    # ------------------------------------------------------------------
    # NORMALIZE TO THE INTERNAL FIELDS USED BY THE EXISTING DETECTOR.
    # The detection/crop algorithm below is unchanged.
    # ------------------------------------------------------------------
    recipe["_r1_top_y"] = int(round(float(roi1_top_y)))
    recipe["_r2_top_y"] = int(round(float(roi2_top_y)))
    recipe["_one_rev_height"] = int(round(float(one_rev)))

    recipe["_band_x1"] = int(band_x1)
    recipe["_band_x2"] = int(band_x2)
    recipe["_expected_x"] = int(expected_x)
    recipe["_expected_y"] = int(expected_y)

    recipe["_search_margin_y"] = int(
        round(float(recipe.get("search_margin_y", R1_PRIMARY_Y_MARGIN)))
    )

    recipe["_score_threshold"] = float(
        recipe.get("score_threshold", FINAL_MIN_SCORE)
    )

    # Sidewall1 must always search LEFT.
    roi_side = str(recipe.get("roi_side", "left")).lower()
    if FORCE_SIDEWALL1_LEFT:
        roi_side = "left"
    if roi_side not in {"left", "right"}:
        roi_side = "left"
    recipe["_roi_side"] = roi_side

    recipe["_roi_name"] = str(
        recipe.get(
            "roi_name",
            recipe.get(
                "marker_name",
                recipe.get("template_name", "ROI"),
            ),
        )
    )

    recipe["_roi1_box"] = roi1_box
    recipe["_roi2_box"] = roi2_box

    # ------------------------------------------------------------------
    # SKU / ROI-SPECIFIC GEOMETRY
    # ------------------------------------------------------------------
    # Different SKUs can use completely different taught ROIs.  Do not assume
    # ROI2 has the same absolute X coordinate as ROI1.  When both taught boxes
    # exist, store the taught relative shift and reproduce that shift at runtime.
    if roi1_box is not None:
        roi_width = max(1, int(roi1_box[2] - roi1_box[0]))
        roi_height = max(1, int(roi1_box[3] - roi1_box[1]))
    else:
        roi_width = max(1, int(band_x2 - band_x1))
        roi_height = 0

    if roi1_box is not None and roi2_box is not None:
        expected_roi_dx = int(roi2_box[0] - roi1_box[0])
    else:
        expected_roi_dx = int(recipe.get("expected_roi_dx", 0))

    recipe["_roi_width"] = int(roi_width)
    recipe["_roi_height"] = int(roi_height)
    recipe["_expected_roi_dx"] = int(expected_roi_dx)

    # ROI1 search follows the recipe search margin by default instead of a
    # single hard-coded margin that only suits one SKU.
    recipe["_fast_r1_y_margin"] = max(
        150,
        int(round(float(
            recipe.get(
                "fast_r1_y_margin",
                recipe.get("search_margin_y", FAST_R1_Y_MARGIN),
            )
        ))),
    )

    recipe["_fast_r1_x_margin"] = max(
        20,
        int(round(float(
            recipe.get(
                "fast_r1_x_margin",
                recipe.get(
                    "search_margin_x",
                    max(
                        FAST_R1_X_MARGIN,
                        min(EXTRA_X_MARGIN, max(1, roi_width // 2)),
                    ),
                ),
            )
        ))),
    )

    # ROI2 is predicted from the detected ROI1.  Its fast search window is
    # recipe-driven and automatically made large enough for SKU-to-SKU
    # circumference variation while remaining much smaller than a full scan.
    rev_tolerance = max(
        REV_DISTANCE_TOLERANCE_MIN,
        int(round(recipe["_one_rev_height"] * REV_DISTANCE_TOLERANCE_RATIO)),
    )

    recipe["_fast_r2_y_margin"] = max(
        FAST_R2_JUMP_Y_MARGIN,
        int(round(float(
            recipe.get(
                "fast_r2_y_margin",
                recipe.get(
                    "r2_search_margin_y",
                    min(R2_PRIMARY_Y_MARGIN, rev_tolerance),
                ),
            )
        ))),
    )

    recipe["_fast_r2_x_pad"] = max(
        FAST_R2_JUMP_X_PAD,
        int(round(float(
            recipe.get(
                "fast_r2_x_pad",
                recipe.get(
                    "r2_search_margin_x",
                    min(R2_X_PAD, max(FAST_R2_JUMP_X_PAD, roi_width // 2)),
                ),
            )
        ))),
    )

    recipe["_pair_x_tolerance"] = max(
        1,
        int(round(float(
            recipe.get("pair_x_tolerance", MAX_PAIR_X_DISTANCE)
        ))),
    )

    method = int(recipe.get("method", 5))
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
            recipe.get("roi_name", "ANY_ROI"),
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

        # Extra representations are used only by the phase-independent search.
        # They do not alter the existing detector or crop logic.
        clahe = cv2.createCLAHE(
            clipLimit=float(IDENTITY_CLAHE_CLIP),
            tileGridSize=(
                max(2, int(IDENTITY_CLAHE_GRID)),
                max(2, int(IDENTITY_CLAHE_GRID)),
            ),
        )
        coarse_clahe = clahe.apply(np.ascontiguousarray(coarse))
        coarse_gradient = _identity_gradient(
            np.ascontiguousarray(coarse)
        )

        entry = {
            "scale": scale,
            "gray": np.ascontiguousarray(scaled),
            "coarse_gray": np.ascontiguousarray(coarse),
            "coarse_clahe": np.ascontiguousarray(coarse_clahe),
            "coarse_gradient": np.ascontiguousarray(coarse_gradient),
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
# 12A. ULTRA-FAST RECIPE-ONLY PRIMARY BAND
# ============================================================
def get_fast_recipe_band(raw_shape, recipe) -> tuple[int, int]:
    """
    Primary production X band.

    This intentionally skips tyre-boundary analysis. The current SKU recipe
    already tells us where the taught LEFT-side ROI lives.

    If this fast band fails, the original boundary-aware/full-side fallback is
    still available.
    """
    _, w = raw_shape[:2]

    margin = int(
        recipe.get("_fast_r1_x_margin", FAST_R1_X_MARGIN)
    )

    x0 = int(recipe["_band_x1"]) - margin
    x1 = int(recipe["_band_x2"]) + margin

    # Sidewall1 is LEFT. Do not let the normal fast search wander to the right
    # half where similar tyre text may create false matches.
    left_limit = max(1, w // 2 + 1)

    x0 = max(0, min(x0, left_limit - 1))
    x1 = max(x0 + 1, min(x1, left_limit))
    return int(x0), int(x1)


# ============================================================
# 12. SIDEWALL1 SEARCH BANDS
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

    # Performance-only: avoid copying if the slice is already contiguous.
    if not roi.flags.c_contiguous:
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
    Same detection logic as before, but avoids duplicate ROI resize work.

    OLD runtime behavior:
        for every template scale:
            crop same ROI -> resize same ROI -> match -> full-res refine

    NEW runtime behavior:
        crop ROI once -> resize ROI once
        then reuse that exact coarse ROI for every existing template scale.

    The following are unchanged:
      - FAST_SEARCH_SCALE
      - template scales and order
      - matchTemplate method
      - recipe threshold
      - expected-X/Y tie breaker
      - early-stop conditions
      - final full-resolution refinement
      - returned raw-image coordinates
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

    # Same coarse image that coarse_to_fine_match() created before, but only ONCE.
    coarse_w = max(1, int(round(roi.shape[1] * FAST_SEARCH_SCALE)))
    coarse_h = max(1, int(round(roi.shape[0] * FAST_SEARCH_SCALE)))
    coarse_roi = cv2.resize(
        roi,
        (coarse_w, coarse_h),
        interpolation=cv2.INTER_AREA,
    )
    best = None

    for index, scale in enumerate(ordered_scales):
        data = template_cache.get(float(scale))
        if data is None:
            continue

        # Preserve original physical-fit rule.
        if (
            roi.shape[0] < int(data["height"])
            or roi.shape[1] < int(data["width"])
        ):
            continue

        tpl_coarse = data["coarse_gray"]
        cth, ctw = tpl_coarse.shape[:2]
        if coarse_roi.shape[0] < cth or coarse_roi.shape[1] < ctw:
            continue

        result_map = cv2.matchTemplate(
            coarse_roi,
            tpl_coarse,
            method,
        )
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result_map)
        _, use_min = normalize_match_score(method, min_val, max_val)
        loc = min_loc if use_min else max_loc

        approx_x = int(round(x0 + loc[0] / FAST_SEARCH_SCALE))
        approx_y = int(round(y0 + loc[1] / FAST_SEARCH_SCALE))

        tw = int(data["width"])
        th = int(data["height"])

        # Same tiny full-resolution refinement used by the original code.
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
            continue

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

        # Same recipe tie-breaker.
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

        if VERBOSE_CANDIDATES:
            print(
                f"[{label}] scale={scale:.2f} "
                f"{candidate_summary(candidate)}"
            )

        if best is None or candidate["prior_score"] > best["prior_score"]:
            best = candidate

        # SAME original early-stop rules.
        if (
            index == 0
            and candidate["score"] >= max(threshold, PRIMARY_SCORE_STOP)
        ):
            break

        if (
            index == 0
            and candidate["score"] >= threshold + 0.06
        ):
            break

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
    Preserve the original TWO-STAGE R2 decision without recomputing work.

    Original logic:
      1) preferred scale only
      2) if score < threshold, search same window again with all scales

    Optimized logic:
      - resize the same predicted R2 ROI once
      - calculate preferred scale once
      - if low, reuse that result and test only the remaining scales

    Returns:
      preferred_candidate, best_multiscale_candidate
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
        _, use_min = normalize_match_score(method, min_val, max_val)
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

        if VERBOSE_CANDIDATES:
            print(
                f"[{label}] scale={scale:.2f} "
                f"{candidate_summary(candidate)}"
            )

        return candidate

    preferred_scale = float(preferred_scale)
    preferred = evaluate_scale(
        preferred_scale,
        "R2-predicted",
    )

    # SAME original decision: if preferred scale clears recipe threshold,
    # return before trying fallback scales.
    if preferred is not None and preferred["score"] >= threshold:
        return preferred, preferred

    best = preferred

    ordered_scales = [preferred_scale]
    if TRY_FALLBACK_SCALES:
        for s in TEMPLATE_SCALES:
            s = float(s)
            if all(abs(s - e) > 1e-9 for e in ordered_scales):
                ordered_scales.append(s)

    # Preferred result is already known; test only the remaining scales.
    for scale in ordered_scales[1:]:
        candidate = evaluate_scale(
            scale,
            "R2-predicted-scales",
        )
        if candidate is None:
            continue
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
# 16B. TEMPLATE IDENTITY VERIFICATION
# ============================================================
def _identity_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Return normalized correlation for two same-sized grayscale arrays."""
    if a is None or b is None:
        return -1.0

    if a.shape != b.shape or a.size == 0:
        return -1.0

    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)

    # Near-flat patches are not reliable template identities.
    if float(np.std(aa)) < 1e-6 or float(np.std(bb)) < 1e-6:
        return -1.0

    score = cv2.matchTemplate(
        aa,
        bb,
        cv2.TM_CCOEFF_NORMED,
    )

    value = float(score[0, 0])
    if not np.isfinite(value):
        return -1.0

    return value


def _identity_gradient(image: np.ndarray) -> np.ndarray:
    """Brightness-robust structural representation."""
    gx = cv2.Sobel(
        image,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )
    gy = cv2.Sobel(
        image,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )
    mag = cv2.magnitude(gx, gy)

    out = cv2.normalize(
        mag,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    )
    return out.astype(np.uint8)


def _candidate_identity_status(
    raw: np.ndarray,
    candidate: dict | None,
    template_cache: dict,
    recipe: dict,
):
    """
    Verify that a detected candidate is actually the CURRENT taught ROI.

    This is separate from search geometry. It prevents a different sidewall
    feature from being accepted only because another similar feature happens
    to be one tyre revolution away.
    """
    if candidate is None:
        return False, {
            "score": -1.0,
            "gray": -1.0,
            "clahe": -1.0,
            "gradient": -1.0,
            "required": 1.0,
        }

    scale = float(candidate["template_scale"])
    data = template_cache.get(scale)

    if data is None:
        return False, {
            "score": -1.0,
            "gray": -1.0,
            "clahe": -1.0,
            "gradient": -1.0,
            "required": 1.0,
        }

    template = data["gray"]
    th, tw = template.shape[:2]

    x = int(candidate["x"])
    y = int(candidate["y"])

    if (
        x < 0
        or y < 0
        or x + tw > raw.shape[1]
        or y + th > raw.shape[0]
    ):
        return False, {
            "score": -1.0,
            "gray": -1.0,
            "clahe": -1.0,
            "gradient": -1.0,
            "required": 1.0,
        }

    patch = np.ascontiguousarray(
        raw[y:y + th, x:x + tw]
    )

    # 1) Exact grayscale structural correlation.
    gray_score = _identity_corr(
        patch,
        template,
    )

    # 2) Contrast-normalized correlation for brightness changes.
    grid = max(2, int(IDENTITY_CLAHE_GRID))
    clahe = cv2.createCLAHE(
        clipLimit=float(IDENTITY_CLAHE_CLIP),
        tileGridSize=(grid, grid),
    )

    patch_clahe = clahe.apply(patch)
    template_clahe = clahe.apply(template)

    clahe_score = _identity_corr(
        patch_clahe,
        template_clahe,
    )

    # 3) Gradient structure correlation.
    patch_grad = _identity_gradient(patch)
    template_grad = _identity_gradient(template)

    gradient_score = _identity_corr(
        patch_grad,
        template_grad,
    )

    structure_score = (
        float(IDENTITY_CLAHE_WEIGHT)
        * max(-1.0, clahe_score)
        + float(IDENTITY_GRADIENT_WEIGHT)
        * max(-1.0, gradient_score)
    )

    # Use whichever representation gives stronger evidence while still
    # requiring actual template structure.
    identity_score = max(
        gray_score,
        structure_score,
    )

    recipe_threshold = get_runtime_threshold(recipe)

    required = float(
        recipe.get(
            "identity_min_score",
            max(
                IDENTITY_ABSOLUTE_MIN,
                recipe_threshold - IDENTITY_THRESHOLD_RELAX,
            ),
        )
    )

    passed = bool(
        np.isfinite(identity_score)
        and identity_score >= required
    )

    return passed, {
        "score": float(identity_score),
        "gray": float(gray_score),
        "clahe": float(clahe_score),
        "gradient": float(gradient_score),
        "required": float(required),
    }


def _pair_identity_status(
    raw: np.ndarray,
    top: dict | None,
    bottom: dict | None,
    template_cache: dict,
    recipe: dict,
):
    if not REQUIRE_TEMPLATE_IDENTITY:
        return True, {
            "top": {"score": 1.0, "required": 0.0},
            "bottom": {"score": 1.0, "required": 0.0},
        }

    top_ok, top_metrics = _candidate_identity_status(
        raw,
        top,
        template_cache,
        recipe,
    )

    bottom_ok, bottom_metrics = _candidate_identity_status(
        raw,
        bottom,
        template_cache,
        recipe,
    )

    return bool(top_ok and bottom_ok), {
        "top": top_metrics,
        "bottom": bottom_metrics,
    }



# ============================================================
# 16C-FAST. LIGHTWEIGHT PHASE PREFILTER
# ============================================================
def _fast_prefilter_candidate_from_approx(
    raw: np.ndarray,
    template_data: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    approx_x: int,
    approx_y: int,
    recipe: dict,
    label: str,
):
    """
    Fast full-resolution refinement used only by the lightweight prefilter.

    This is intentionally RAW template matching like the faster reference code.
    The robust first-code identity/geometry checks still decide acceptance.
    """
    tw = int(template_data["width"])
    th = int(template_data["height"])

    rx0 = max(int(x0), int(approx_x) - REFINE_X_PAD)
    rx1 = min(int(x1), int(approx_x) + tw + REFINE_X_PAD)

    ry0 = max(int(y0), int(approx_y) - REFINE_Y_PAD)
    ry1 = min(int(y1), int(approx_y) + th + REFINE_Y_PAD)

    refined = match_fullres_window(
        raw,
        template_data,
        rx0,
        rx1,
        ry0,
        ry1,
        recipe["_method"],
    )

    if refined is None:
        return None

    return {
        "name": label,
        "x": int(refined["x"]),
        "y": int(refined["y"]),
        "score": float(refined["score"]),
        "gray_score": float(refined["score"]),
        "edge_score": -1.0,
        "template_scale": float(template_data["scale"]),
        "template_w": int(template_data["width"]),
        "template_h": int(template_data["height"]),
        "search_x1": int(x0),
        "search_x2": int(x1),
        "search_y1": int(y0),
        "search_y2": int(y1),
        "coarse_x": int(approx_x),
        "coarse_y": int(approx_y),
        "prior_score": float(refined["score"]),
    }


def _fast_prefilter_top_candidates_for_scale(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    scale: float,
):
    """
    Lightweight RAW phase search copied from the speed strategy of the second
    code. Search only ROI1 locations that can have the next occurrence below.
    The robust search remains available if this fast assumption does not hold.
    """
    h, _ = raw.shape[:2]
    x0, x1 = band

    data = template_cache.get(float(scale))
    if data is None:
        return []

    tw = int(data["width"])
    th = int(data["height"])
    one_rev = int(recipe["_one_rev_height"])

    r2_margin = int(
        recipe.get(
            "_fast_r2_y_margin",
            FAST_R2_JUMP_Y_MARGIN,
        )
    )

    max_r1_top = h - one_rev - th + r2_margin

    if max_r1_top <= 0:
        return []

    search_y0 = 0
    search_y1 = min(
        h,
        max_r1_top + th + REFINE_Y_PAD + 1,
    )

    roi = raw[search_y0:search_y1, x0:x1]

    if roi.shape[0] < th or roi.shape[1] < tw:
        return []

    coarse_w = max(
        1,
        int(round(roi.shape[1] * FAST_SEARCH_SCALE)),
    )
    coarse_h = max(
        1,
        int(round(roi.shape[0] * FAST_SEARCH_SCALE)),
    )

    coarse_roi = cv2.resize(
        roi,
        (coarse_w, coarse_h),
        interpolation=cv2.INTER_AREA,
    )
    coarse_roi = np.ascontiguousarray(coarse_roi)

    tpl = data["coarse_gray"]
    cth, ctw = tpl.shape[:2]

    if coarse_roi.shape[0] < cth or coarse_roi.shape[1] < ctw:
        return []

    result = cv2.matchTemplate(
        coarse_roi,
        tpl,
        recipe["_method"],
    )

    if result.size == 0:
        return []

    if recipe["_method"] in (
        cv2.TM_SQDIFF,
        cv2.TM_SQDIFF_NORMED,
    ):
        rank_map = -result
    else:
        rank_map = result

    flat = rank_map.reshape(-1)
    pool_n = min(
        int(FAST_PHASE_PREFILTER_RAW_POOL),
        int(flat.size),
    )

    if pool_n <= 0:
        return []

    if pool_n == flat.size:
        flat_indices = np.argsort(flat)[::-1]
    else:
        part = np.argpartition(
            flat,
            -pool_n,
        )[-pool_n:]
        flat_indices = part[
            np.argsort(flat[part])[::-1]
        ]

    result_w = int(rank_map.shape[1])

    nms_y = max(
        int(PHASE_NMS_Y_MIN),
        int(th),
    )
    nms_x = max(
        int(PHASE_NMS_X_MIN),
        int(tw // 3),
    )

    selected_approx = []
    candidates = []

    for flat_index in flat_indices:
        cy = int(flat_index // result_w)
        cx = int(flat_index % result_w)

        approx_x = int(
            round(
                x0
                + cx / FAST_SEARCH_SCALE
            )
        )
        approx_y = int(
            round(
                search_y0
                + cy / FAST_SEARCH_SCALE
            )
        )

        if approx_y < 0 or approx_y > max_r1_top:
            continue

        duplicate = False
        for old_x, old_y in selected_approx:
            if (
                abs(approx_y - old_y) < nms_y
                and abs(approx_x - old_x) < nms_x
            ):
                duplicate = True
                break

        if duplicate:
            continue

        candidate = _fast_prefilter_candidate_from_approx(
            raw,
            data,
            x0,
            x1,
            search_y0,
            search_y1,
            approx_x,
            approx_y,
            recipe,
            label="ROI1-fast-phase-prefilter",
        )

        if candidate is None:
            continue

        final_duplicate = False
        for old in candidates:
            if (
                abs(candidate["y"] - old["y"]) < nms_y
                and abs(candidate["x"] - old["x"]) < nms_x
            ):
                final_duplicate = True
                break

        if final_duplicate:
            continue

        selected_approx.append((approx_x, approx_y))
        candidates.append(candidate)

        if len(candidates) >= int(FAST_PHASE_PREFILTER_TOP_K):
            break

    candidates.sort(
        key=lambda c: c["score"],
        reverse=True,
    )

    return candidates


def _fast_prefilter_evaluate_scale(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    scale: float,
    threshold: float,
    stop_event=None,
):
    """
    Complete fast-prefilter work for ONE template scale:
    ROI1 candidate search + ROI2 jump + geometry/identity checks.

    Returns (strong_result_or_None, best_pair_in_this_scale, best_score).
    This is the unchanged per-scale body of detect_phase_fast_prefilter_pair,
    moved into a function so different scales can run on separate cores.
    """
    best_pair = None
    best_pair_score = -1e9

    r1_candidates = _fast_prefilter_top_candidates_for_scale(
        raw,
        recipe,
        template_cache,
        band,
        scale,
    )

    if VERBOSE_CANDIDATES:
        print(
            f"[FAST PHASE] scale={scale:.2f} "
            f"ROI1 candidates={len(r1_candidates)}"
        )

    for r1 in r1_candidates:
        # Result no longer needed (an earlier scale already decided).
        if stop_event is not None and stop_event.is_set():
            return None, best_pair, best_pair_score

        r1 = finalize_r_score(
            raw,
            r1,
            template_cache,
        )

        r1_identity_ok, _ = _candidate_identity_status(
            raw,
            r1,
            template_cache,
            recipe,
        )

        if not (
            r1["score"] >= threshold
            or r1_identity_ok
        ):
            continue

        # Fast code: jump directly to the expected next revolution.
        r2 = _fast_jump_roi2(
            raw,
            recipe,
            template_cache,
            band,
            r1,
        )

        if r2 is None:
            continue

        r2 = finalize_r_score(
            raw,
            r2,
            template_cache,
        )

        top, bottom = (
            (r1, r2)
            if r1["y"] <= r2["y"]
            else (r2, r1)
        )

        geometry_ok, _ = _geometry_status(
            top,
            bottom,
            recipe,
        )

        if not geometry_ok:
            continue

        valid, _ = validate_pair(
            top,
            bottom,
            recipe,
        )

        identity_ok, identity_metrics = _pair_identity_status(
            raw,
            top,
            bottom,
            template_cache,
            recipe,
        )

        # SAME final acceptance semantics as the robust first code.
        pair_ok = bool(
            geometry_ok
            and (
                valid
                or identity_ok
            )
        )

        if not pair_ok:
            continue

        normal_score_ok = bool(
            top["score"] >= threshold
            and bottom["score"] >= threshold
        )

        id1 = float(
            identity_metrics["top"]["score"]
        )
        id2 = float(
            identity_metrics["bottom"]["score"]
        )

        pair_score = (
            0.35 * float(top["score"])
            + 0.35 * float(bottom["score"])
            + 0.15 * id1
            + 0.15 * id2
        )

        if normal_score_ok:
            pair_score += 0.05

        if pair_score > best_pair_score:
            best_pair_score = pair_score
            best_pair = (
                top,
                bottom,
                scale,
                pair_score,
            )

        # Strong proven pair: no need to spend time checking the rest.
        if (
            FAST_PHASE_STRONG_EARLY_STOP
            and normal_score_ok
            and identity_ok
        ):
            strong = (
                top,
                bottom,
                f"fast_phase_prefilter_scale_{scale:.2f}",
                "fast_phase_direct_one_rev",
            )
            return strong, best_pair, best_pair_score


    return None, best_pair, best_pair_score


def detect_phase_fast_prefilter_pair(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
):
    """
    Fast first attempt using the second code's lightweight phase strategy.

    IMPORTANT:
    It cannot bypass first-code validation. A returned pair must pass:
        - normal revolution geometry
        - and either normal recipe pair validation or robust template identity

    Therefore failure simply falls through to the full robust detector.
    """
    band = _phase_search_band(
        raw.shape,
        recipe,
    )

    scales = [float(PRIMARY_TEMPLATE_SCALE)]

    if (
        FAST_PHASE_PREFILTER_TRY_SCALES
        and TRY_FALLBACK_SCALES
    ):
        for s in TEMPLATE_SCALES:
            s = float(s)
            if all(
                abs(s - existing) > 1e-9
                for existing in scales
            ):
                scales.append(s)

    threshold = get_runtime_threshold(recipe)

    # PERFORMANCE ONLY: evaluate the first few scales completely (candidate
    # search + ROI2 checks) at the same time on separate cores. Results are
    # consumed below strictly in the original scale order with the original
    # stop rules, so the selected pair is identical to the sequential version.
    scale_futures = {}
    stop_event = threading.Event()
    if PARALLEL_SCALE_SEARCH and len(scales) > 1:
        executor = _get_scale_executor()
        for s in scales[:max(1, int(PARALLEL_SCALE_COUNT))]:
            scale_futures[s] = executor.submit(
                _fast_prefilter_evaluate_scale,
                raw,
                recipe,
                template_cache,
                band,
                s,
                threshold,
                stop_event,
            )

    try:
        return _consume_prefilter_scales(
            raw, recipe, template_cache, band, scales,
            threshold, scale_futures,
        )
    finally:
        # Tell still-running background scales to stop early.
        stop_event.set()
        for f in scale_futures.values():
            f.cancel()


def _consume_prefilter_scales(
    raw, recipe, template_cache, band, scales, threshold, scale_futures,
):
    """Use the per-scale results strictly in the original order."""
    best_pair = None
    best_pair_score = -1e9

    for scale in scales:
        future = scale_futures.pop(scale, None)
        if future is not None:
            strong, scale_best, scale_best_score = future.result()
        else:
            strong, scale_best, scale_best_score = _fast_prefilter_evaluate_scale(
                raw,
                recipe,
                template_cache,
                band,
                scale,
                threshold,
            )

        # Strong proven pair at this scale: same early return as before.
        if strong is not None:
            return strong

        if scale_best is not None and scale_best_score > best_pair_score:
            best_pair_score = scale_best_score
            best_pair = scale_best

        # As in the fast code, if exact scale already produced a normal-score
        # pair, do not pay for neighboring template scales.
        if (
            best_pair is not None
            and abs(
                scale - PRIMARY_TEMPLATE_SCALE
            ) < 1e-9
        ):
            top, bottom, _, _ = best_pair

            identity_ok, _ = _pair_identity_status(
                raw,
                top,
                bottom,
                template_cache,
                recipe,
            )

            if (
                top["score"] >= threshold
                and bottom["score"] >= threshold
                and identity_ok
            ):
                break

    if best_pair is None:
        return (
            None,
            None,
            "fast_phase_prefilter_failed",
            "fast_phase_prefilter_failed",
        )

    top, bottom, scale, _ = best_pair

    return (
        top,
        bottom,
        f"fast_phase_prefilter_scale_{scale:.2f}",
        "fast_phase_direct_one_rev",
    )


# ============================================================
# 16C-0. ROBUST PHASE MATCHING HELPERS
# ============================================================
def _phase_clahe(image: np.ndarray) -> np.ndarray:
    grid = max(2, int(IDENTITY_CLAHE_GRID))
    clahe = cv2.createCLAHE(
        clipLimit=float(IDENTITY_CLAHE_CLIP),
        tileGridSize=(grid, grid),
    )
    return clahe.apply(np.ascontiguousarray(image))


def _phase_safe_match_map(
    image: np.ndarray,
    template: np.ndarray,
) -> np.ndarray | None:
    """
    Structural candidate-ranking map.

    Always use CCOEFF_NORMED for the robust rank maps so raw/CLAHE/gradient
    components have the same higher-is-better scale. The final candidate's
    normal recipe score is still calculated with recipe["_method"].
    """
    if (
        image is None
        or template is None
        or image.ndim != 2
        or template.ndim != 2
        or image.shape[0] < template.shape[0]
        or image.shape[1] < template.shape[1]
    ):
        return None

    result = cv2.matchTemplate(
        np.ascontiguousarray(image),
        np.ascontiguousarray(template),
        cv2.TM_CCOEFF_NORMED,
    )

    if result is None or result.size == 0:
        return None

    return np.nan_to_num(
        result.astype(np.float32, copy=False),
        nan=-1.0,
        posinf=1.0,
        neginf=-1.0,
    )


def _phase_combined_rank_map(
    image: np.ndarray,
    template_gray: np.ndarray,
    template_clahe: np.ndarray | None = None,
    template_gradient: np.ndarray | None = None,
):
    """
    Build one higher-is-better map from:
      raw appearance + CLAHE appearance + gradient structure.

    This map is used ONLY to decide which peaks deserve full-resolution
    verification. It does not replace the existing recipe score/validation.
    """
    raw_map = _phase_safe_match_map(
        image,
        template_gray,
    )
    if raw_map is None:
        return None, None

    if not PHASE_ROBUST_CANDIDATE_RANKING:
        return raw_map, {
            "raw_map": raw_map,
            "clahe_map": None,
            "gradient_map": None,
        }

    clahe_image = _phase_clahe(image)

    if template_clahe is None:
        template_clahe = _phase_clahe(
            template_gray
        )

    clahe_map = _phase_safe_match_map(
        clahe_image,
        template_clahe,
    )

    gradient_image = _identity_gradient(image)

    if template_gradient is None:
        template_gradient = _identity_gradient(
            template_gray
        )

    gradient_map = _phase_safe_match_map(
        gradient_image,
        template_gradient,
    )

    # All match maps have identical dimensions because all template
    # representations retain the same size.
    combined = (
        float(PHASE_RANK_RAW_WEIGHT) * raw_map
    )

    total_weight = float(PHASE_RANK_RAW_WEIGHT)

    if clahe_map is not None:
        combined = combined + (
            float(PHASE_RANK_CLAHE_WEIGHT)
            * clahe_map
        )
        total_weight += float(PHASE_RANK_CLAHE_WEIGHT)

    if gradient_map is not None:
        combined = combined + (
            float(PHASE_RANK_GRADIENT_WEIGHT)
            * gradient_map
        )
        total_weight += float(PHASE_RANK_GRADIENT_WEIGHT)

    combined = combined / max(
        total_weight,
        1e-9,
    )

    return np.ascontiguousarray(combined), {
        "raw_map": raw_map,
        "clahe_map": clahe_map,
        "gradient_map": gradient_map,
    }


def _phase_recipe_score_at_patch(
    patch: np.ndarray,
    template: np.ndarray,
    method: int,
) -> float:
    """Normal recipe score at one exact candidate location."""
    if patch.shape != template.shape:
        return -1.0

    result = cv2.matchTemplate(
        np.ascontiguousarray(patch),
        np.ascontiguousarray(template),
        method,
    )

    min_val, max_val, _, _ = cv2.minMaxLoc(result)
    score, _ = normalize_match_score(
        method,
        min_val,
        max_val,
    )
    return float(score)


def _phase_robust_match_window(
    raw: np.ndarray,
    template_data: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    recipe: dict,
):
    """
    Brightness-robust full-resolution local refinement.

    Location is selected from the combined rank map; normal candidate score
    remains the recipe-method score at that exact location.
    """
    h, w = raw.shape[:2]

    x0 = max(0, min(int(x0), w - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(y0 + 1, min(int(y1), h))

    template = template_data["gray"]
    th, tw = template.shape[:2]

    roi = raw[y0:y1, x0:x1]

    if (
        roi.shape[0] < th
        or roi.shape[1] < tw
    ):
        return None

    rank_map, maps = _phase_combined_rank_map(
        np.ascontiguousarray(roi),
        template,
        template_clahe=_phase_clahe(template),
        template_gradient=_identity_gradient(template),
    )

    if rank_map is None:
        return None

    _, robust_score, _, loc = cv2.minMaxLoc(
        rank_map
    )

    x = int(x0 + loc[0])
    y = int(y0 + loc[1])

    patch = raw[
        y:y + th,
        x:x + tw,
    ]

    normal_score = _phase_recipe_score_at_patch(
        patch,
        template,
        recipe["_method"],
    )

    cy, cx = int(loc[1]), int(loc[0])

    def map_value(name):
        m = maps.get(name)
        if m is None:
            return -1.0
        return float(m[cy, cx])

    return {
        "score": float(normal_score),
        "x": x,
        "y": y,
        "template_w": int(tw),
        "template_h": int(th),
        "robust_score": float(robust_score),
        "robust_raw": map_value("raw_map"),
        "robust_clahe": map_value("clahe_map"),
        "robust_gradient": map_value("gradient_map"),
    }


def _phase_peak_indices(
    rank_map: np.ndarray,
    peak_pool: int,
):
    flat = rank_map.reshape(-1)

    pool_n = min(
        max(1, int(peak_pool)),
        int(flat.size),
    )

    if pool_n >= flat.size:
        return np.argsort(flat)[::-1]

    part = np.argpartition(
        flat,
        -pool_n,
    )[-pool_n:]

    return part[
        np.argsort(flat[part])[::-1]
    ]


def _phase_local_roi2_candidates(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    r1: dict,
    direction: int,
):
    """
    Return several robust ROI2 candidates near +/- one revolution.

    direction=+1:
        candidate is treated as upper occurrence and ROI2 is below it.

    direction=-1:
        candidate is treated as lower occurrence and the matching previous
        occurrence is searched one revolution above it.
    """
    h, _ = raw.shape[:2]
    band_x0, band_x1 = band

    direction = 1 if int(direction) >= 0 else -1

    scale = float(r1["template_scale"])
    data = template_cache.get(scale)
    if data is None:
        return []

    template = data["gray"]
    th, tw = template.shape[:2]

    one_rev = int(recipe["_one_rev_height"])
    expected_dx = int(
        recipe.get("_expected_roi_dx", 0)
    )

    predicted_y = (
        int(r1["y"])
        + direction * one_rev
    )
    predicted_x = (
        int(r1["x"])
        + direction * expected_dx
    )

    x_pad = int(
        recipe.get(
            "_fast_r2_x_pad",
            FAST_R2_JUMP_X_PAD,
        )
    )
    y_margin = int(
        recipe.get(
            "_fast_r2_y_margin",
            FAST_R2_JUMP_Y_MARGIN,
        )
    )

    x0 = max(
        int(band_x0),
        predicted_x - x_pad,
    )
    x1 = min(
        int(band_x1),
        predicted_x + tw + x_pad,
    )

    y0 = max(
        0,
        predicted_y - y_margin,
    )
    y1 = min(
        h,
        predicted_y + th + y_margin,
    )

    if (
        x1 <= x0
        or y1 <= y0
        or y1 - y0 < th
        or x1 - x0 < tw
    ):
        return []

    search_roi = np.ascontiguousarray(
        raw[y0:y1, x0:x1]
    )

    rank_map, maps = _phase_combined_rank_map(
        search_roi,
        template,
        template_clahe=_phase_clahe(template),
        template_gradient=_identity_gradient(template),
    )

    if rank_map is None:
        return []

    result_w = int(rank_map.shape[1])
    flat_indices = _phase_peak_indices(
        rank_map,
        PHASE_ROI2_PEAK_POOL,
    )

    nms_y = max(
        30,
        min(
            int(th),
            max(30, int(y_margin // 3)),
        ),
    )
    nms_x = max(
        15,
        int(tw // 4),
    )

    candidates = []

    for flat_index in flat_indices:
        cy = int(flat_index // result_w)
        cx = int(flat_index % result_w)

        x = int(x0 + cx)
        y = int(y0 + cy)

        duplicate = False
        for old in candidates:
            if (
                abs(y - old["y"]) < nms_y
                and abs(x - old["x"]) < nms_x
            ):
                duplicate = True
                break

        if duplicate:
            continue

        patch = raw[
            y:y + th,
            x:x + tw,
        ]

        if patch.shape != template.shape:
            continue

        normal_score = _phase_recipe_score_at_patch(
            patch,
            template,
            recipe["_method"],
        )

        robust_score = float(
            rank_map[cy, cx]
        )

        def map_value(name):
            m = maps.get(name)
            if m is None:
                return -1.0
            return float(m[cy, cx])

        candidate = {
            "name": (
                "ROI2-phase-forward"
                if direction > 0
                else "ROI2-phase-backward"
            ),
            "x": int(x),
            "y": int(y),
            "score": float(normal_score),
            "gray_score": float(normal_score),
            "edge_score": -1.0,
            "template_scale": float(scale),
            "template_w": int(tw),
            "template_h": int(th),
            "search_x1": int(x0),
            "search_x2": int(x1),
            "search_y1": int(y0),
            "search_y2": int(y1),
            "coarse_x": int(x),
            "coarse_y": int(y),
            "prior_score": float(robust_score),
            "robust_score": float(robust_score),
            "robust_raw": map_value("raw_map"),
            "robust_clahe": map_value("clahe_map"),
            "robust_gradient": map_value("gradient_map"),
            "phase_direction": int(direction),
            "predicted_x": int(predicted_x),
            "predicted_y": int(predicted_y),
        }

        candidates.append(candidate)

        if len(candidates) >= int(PHASE_ROI2_TOP_K):
            break

    return candidates


def _phase_find_best_pair_for_r1(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    r1: dict,
):
    """
    Test both one-revolution directions and return the best valid pair.
    """
    threshold = get_runtime_threshold(recipe)

    directions = [1]
    if PHASE_ALLOW_BACKWARD_PAIR:
        directions.append(-1)

    best = None
    best_score = -1e9

    for direction in directions:
        r2_candidates = _phase_local_roi2_candidates(
            raw,
            recipe,
            template_cache,
            band,
            r1,
            direction,
        )

        for r2 in r2_candidates:
            r2 = finalize_r_score(
                raw,
                r2,
                template_cache,
            )

            top, bottom = (
                (r1, r2)
                if r1["y"] <= r2["y"]
                else (r2, r1)
            )

            geometry_ok, _ = _geometry_status(
                top,
                bottom,
                recipe,
            )

            if not geometry_ok:
                continue

            identity_ok, identity_metrics = _pair_identity_status(
                raw,
                top,
                bottom,
                template_cache,
                recipe,
            )

            normal_score_ok = bool(
                top["score"] >= threshold
                and bottom["score"] >= threshold
            )

            if PHASE_REQUIRE_TEMPLATE_IDENTITY:
                pair_ok = bool(
                    identity_ok
                    or normal_score_ok
                )
            else:
                pair_ok = True

            if not pair_ok:
                continue

            top_robust = float(
                top.get(
                    "robust_score",
                    top.get("prior_score", top["score"]),
                )
            )
            bottom_robust = float(
                bottom.get(
                    "robust_score",
                    bottom.get("prior_score", bottom["score"]),
                )
            )

            id1 = float(
                identity_metrics["top"]["score"]
            )
            id2 = float(
                identity_metrics["bottom"]["score"]
            )

            predicted_y = int(
                r2.get(
                    "predicted_y",
                    r2["y"],
                )
            )
            predicted_x = int(
                r2.get(
                    "predicted_x",
                    r2["x"],
                )
            )

            position_error = (
                abs(int(r2["y"]) - predicted_y)
                + abs(int(r2["x"]) - predicted_x)
            )

            pair_score = (
                0.20 * float(top["score"])
                + 0.20 * float(bottom["score"])
                + 0.20 * top_robust
                + 0.20 * bottom_robust
                + 0.10 * id1
                + 0.10 * id2
                - float(PHASE_POSITION_PENALTY)
                * float(position_error)
            )

            if normal_score_ok:
                pair_score += 0.05

            if pair_score > best_score:
                best_score = pair_score
                best = (
                    top,
                    bottom,
                    identity_metrics,
                    normal_score_ok,
                    direction,
                    pair_score,
                )

    return best


# ============================================================
# 16C. PHASE-INDEPENDENT ROI1/ROI2 PAIR SEARCH
# ============================================================
def _phase_search_band(raw_shape, recipe) -> tuple[int, int]:
    """
    X is recipe-guided, but Y is completely phase-independent.

    SIDEWALL1 remains restricted to the left half.  This function deliberately
    does not use recipe["_r1_top_y"] because tyre rotation at capture start can
    change on every image.
    """
    _, w = raw_shape[:2]

    margin = int(
        recipe.get(
            "phase_search_x_margin",
            max(
                PHASE_SEARCH_X_MARGIN,
                int(recipe.get("_fast_r1_x_margin", FAST_R1_X_MARGIN)),
            ),
        )
    )

    left_limit = max(1, w // 2 + 1)

    x0 = int(recipe["_band_x1"]) - margin
    x1 = int(recipe["_band_x2"]) + margin

    x0 = max(0, min(x0, left_limit - 1))
    x1 = max(x0 + 1, min(x1, left_limit))

    return int(x0), int(x1)


def _phase_candidate_from_approx(
    raw: np.ndarray,
    template_data: dict,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    approx_x: int,
    approx_y: int,
    recipe: dict,
    label: str,
):
    """
    Full-resolution brightness-robust refinement for one coarse phase peak.
    """
    tw = int(template_data["width"])
    th = int(template_data["height"])

    rx0 = max(
        int(x0),
        int(approx_x) - REFINE_X_PAD,
    )
    rx1 = min(
        int(x1),
        int(approx_x) + tw + REFINE_X_PAD,
    )

    ry0 = max(
        int(y0),
        int(approx_y) - REFINE_Y_PAD,
    )
    ry1 = min(
        int(y1),
        int(approx_y) + th + REFINE_Y_PAD,
    )

    refined = _phase_robust_match_window(
        raw,
        template_data,
        rx0,
        rx1,
        ry0,
        ry1,
        recipe,
    )

    if refined is None:
        return None

    return {
        "name": label,
        "x": int(refined["x"]),
        "y": int(refined["y"]),
        "score": float(refined["score"]),
        "gray_score": float(refined["score"]),
        "edge_score": -1.0,
        "template_scale": float(template_data["scale"]),
        "template_w": int(template_data["width"]),
        "template_h": int(template_data["height"]),
        "search_x1": int(x0),
        "search_x2": int(x1),
        "search_y1": int(y0),
        "search_y2": int(y1),
        "coarse_x": int(approx_x),
        "coarse_y": int(approx_y),
        # Candidate ranking is brightness/structure robust.
        "prior_score": float(refined["robust_score"]),
        "robust_score": float(refined["robust_score"]),
        "robust_raw": float(refined["robust_raw"]),
        "robust_clahe": float(refined["robust_clahe"]),
        "robust_gradient": float(refined["robust_gradient"]),
    }


def _phase_top_candidates_for_scale(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    scale: float,
):
    """
    Search ALL vertical phases using a brightness-robust combined map.

    Unlike the older version, this does not require the matching second
    occurrence to be below the candidate.  A valid pair may be found either
    one revolution below OR one revolution above.
    """
    h, _ = raw.shape[:2]
    x0, x1 = band

    data = template_cache.get(float(scale))
    if data is None:
        return []

    tw = int(data["width"])
    th = int(data["height"])

    max_candidate_top = h - th

    if max_candidate_top < 0:
        return []

    search_y0 = 0
    search_y1 = h

    roi = raw[
        search_y0:search_y1,
        x0:x1,
    ]

    if (
        roi.shape[0] < th
        or roi.shape[1] < tw
    ):
        return []

    coarse_w = max(
        1,
        int(round(
            roi.shape[1] * FAST_SEARCH_SCALE
        )),
    )
    coarse_h = max(
        1,
        int(round(
            roi.shape[0] * FAST_SEARCH_SCALE
        )),
    )

    coarse_roi = cv2.resize(
        roi,
        (coarse_w, coarse_h),
        interpolation=cv2.INTER_AREA,
    )
    coarse_roi = np.ascontiguousarray(
        coarse_roi
    )

    tpl_gray = data["coarse_gray"]
    tpl_clahe = data.get("coarse_clahe")
    tpl_gradient = data.get(
        "coarse_gradient"
    )

    cth, ctw = tpl_gray.shape[:2]

    if (
        coarse_roi.shape[0] < cth
        or coarse_roi.shape[1] < ctw
    ):
        return []

    rank_map, component_maps = _phase_combined_rank_map(
        coarse_roi,
        tpl_gray,
        template_clahe=tpl_clahe,
        template_gradient=tpl_gradient,
    )

    if rank_map is None or rank_map.size == 0:
        return []

    flat_indices = _phase_peak_indices(
        rank_map,
        PHASE_RAW_PEAK_POOL,
    )

    result_w = int(
        rank_map.shape[1]
    )

    nms_y = max(
        int(PHASE_NMS_Y_MIN),
        int(th),
    )
    nms_x = max(
        int(PHASE_NMS_X_MIN),
        int(tw // 3),
    )

    selected_approx = []
    candidates = []

    for flat_index in flat_indices:
        cy = int(
            flat_index // result_w
        )
        cx = int(
            flat_index % result_w
        )

        approx_x = int(
            round(
                x0
                + cx / FAST_SEARCH_SCALE
            )
        )
        approx_y = int(
            round(
                search_y0
                + cy / FAST_SEARCH_SCALE
            )
        )

        if (
            approx_y < 0
            or approx_y > max_candidate_top
        ):
            continue

        duplicate = False

        for old_x, old_y in selected_approx:
            if (
                abs(approx_y - old_y) < nms_y
                and abs(approx_x - old_x) < nms_x
            ):
                duplicate = True
                break

        if duplicate:
            continue

        candidate = _phase_candidate_from_approx(
            raw,
            data,
            x0,
            x1,
            search_y0,
            search_y1,
            approx_x,
            approx_y,
            recipe,
            label="ROI1-phase-robust",
        )

        if candidate is None:
            continue

        final_duplicate = False

        for old in candidates:
            if (
                abs(candidate["y"] - old["y"]) < nms_y
                and abs(candidate["x"] - old["x"]) < nms_x
            ):
                final_duplicate = True
                break

        if final_duplicate:
            continue

        # Keep the coarse combined score as an additional diagnostic/rank term.
        candidate["coarse_robust_score"] = float(
            rank_map[cy, cx]
        )

        selected_approx.append(
            (approx_x, approx_y)
        )
        candidates.append(candidate)

        if (
            len(candidates)
            >= int(PHASE_TOP_K_CANDIDATES)
        ):
            break

    candidates.sort(
        key=lambda c: (
            c.get("robust_score", -1.0),
            c.get("score", -1.0),
        ),
        reverse=True,
    )

    return candidates


def detect_phase_independent_pair(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
):
    """
    Find the taught ROI pair independent of tyre start rotation and brightness.

    ROI1 candidate generation:
      raw + CLAHE + gradient combined ranking across the entire valid height.

    ROI2:
      search near +/- exactly one revolution,
      keep several local peaks,
      verify template identity + recipe geometry.

    Absolute taught ROI1 Y is never used for this normal production path.
    """
    band = _phase_search_band(
        raw.shape,
        recipe,
    )

    scales = [
        float(PRIMARY_TEMPLATE_SCALE)
    ]

    if (
        PHASE_TRY_FALLBACK_SCALES
        and TRY_FALLBACK_SCALES
    ):
        for s in TEMPLATE_SCALES:
            s = float(s)

            if all(
                abs(s - existing) > 1e-9
                for existing in scales
            ):
                scales.append(s)

    threshold = get_runtime_threshold(
        recipe
    )

    best_pair = None
    best_pair_score = -1e9

    for scale in scales:
        r1_candidates = _phase_top_candidates_for_scale(
            raw,
            recipe,
            template_cache,
            band,
            scale,
        )

        if VERBOSE_CANDIDATES:
            print(
                f"[PHASE ROBUST] "
                f"scale={scale:.2f} "
                f"ROI1 candidates="
                f"{len(r1_candidates)}"
            )

        for r1 in r1_candidates:
            r1 = finalize_r_score(
                raw,
                r1,
                template_cache,
            )

            r1_identity_ok, r1_identity = _candidate_identity_status(
                raw,
                r1,
                template_cache,
                recipe,
            )

            # A candidate can survive through either normal recipe appearance
            # or robust template identity.
            r1_usable = bool(
                r1["score"] >= threshold
                or r1_identity_ok
            )

            if not r1_usable:
                continue

            pair_result = _phase_find_best_pair_for_r1(
                raw,
                recipe,
                template_cache,
                band,
                r1,
            )

            if pair_result is None:
                continue

            (
                top,
                bottom,
                identity_metrics,
                normal_score_ok,
                direction,
                pair_score,
            ) = pair_result

            # Include ROI1 robust ranking evidence as a small tie-breaker.
            pair_score = float(pair_score) + (
                0.05
                * float(
                    r1.get(
                        "robust_score",
                        r1["score"],
                    )
                )
            )

            if pair_score > best_pair_score:
                best_pair_score = pair_score
                best_pair = (
                    top,
                    bottom,
                    scale,
                    direction,
                    pair_score,
                )

        # Stop after primary scale only when a genuinely strong pair has
        # already been found.  Otherwise existing fallback scales remain.
        if (
            best_pair is not None
            and abs(
                scale
                - PRIMARY_TEMPLATE_SCALE
            ) < 1e-9
        ):
            top, bottom, _, _, _ = best_pair

            top_id_ok, _ = _candidate_identity_status(
                raw,
                top,
                template_cache,
                recipe,
            )
            bottom_id_ok, _ = _candidate_identity_status(
                raw,
                bottom,
                template_cache,
                recipe,
            )

            if (
                top["score"] >= threshold
                and bottom["score"] >= threshold
                and top_id_ok
                and bottom_id_ok
            ):
                break

    if best_pair is None:
        return (
            None,
            None,
            "phase_robust_search_failed",
            "phase_robust_search_failed",
        )

    (
        top,
        bottom,
        scale,
        direction,
        _,
    ) = best_pair

    direction_name = (
        "forward"
        if direction > 0
        else "backward"
    )

    return (
        top,
        bottom,
        f"phase_robust_full_height_scale_{scale:.2f}",
        f"phase_robust_one_rev_{direction_name}",
    )


# ============================================================
# FAST DIRECT ROI2 JUMP
# ============================================================
def _fast_jump_roi2(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    r1: dict,
):
    """
    Recipe-driven fast ROI2 search.

    Runtime prediction:
        predicted_y = detected ROI1 Y + recipe one_rev_height
        predicted_x = detected ROI1 X + taught ROI1->ROI2 X shift

    This is important for multi-SKU operation because ROI2 does not have to sit
    at exactly the same absolute X position as ROI1.
    """
    h, _ = raw.shape[:2]
    band_x0, band_x1 = band

    scale = float(r1["template_scale"])
    data = template_cache.get(scale)
    if data is None:
        return None

    tw = int(data["width"])
    th = int(data["height"])

    predicted_y = int(r1["y"]) + int(recipe["_one_rev_height"])
    expected_dx = int(recipe.get("_expected_roi_dx", 0))
    predicted_x = int(r1["x"]) + expected_dx

    x_pad = int(
        recipe.get("_fast_r2_x_pad", FAST_R2_JUMP_X_PAD)
    )
    y_margin = int(
        recipe.get("_fast_r2_y_margin", FAST_R2_JUMP_Y_MARGIN)
    )

    x0 = max(
        int(band_x0),
        predicted_x - x_pad,
    )
    x1 = min(
        int(band_x1),
        predicted_x + tw + x_pad,
    )

    y0 = max(
        int(r1["y"]) + 1,
        predicted_y - y_margin,
    )
    y1 = min(
        h,
        predicted_y + th + y_margin,
    )

    if x1 <= x0 or y1 <= y0:
        return None

    matched = match_fullres_window(
        raw,
        data,
        x0,
        x1,
        y0,
        y1,
        recipe["_method"],
    )

    if matched is None:
        return None

    candidate = {
        "name": "ROI2-fast-jump",
        "x": int(matched["x"]),
        "y": int(matched["y"]),
        "score": float(matched["score"]),
        "gray_score": float(matched["score"]),
        "edge_score": -1.0,
        "template_scale": scale,
        "template_w": tw,
        "template_h": th,
        "search_x1": int(x0),
        "search_x2": int(x1),
        "search_y1": int(y0),
        "search_y2": int(y1),
        "coarse_x": None,
        "coarse_y": None,
    }

    expected_center_x = predicted_x + tw // 2
    dx = abs(
        candidate["x"]
        + candidate["template_w"] // 2
        - expected_center_x
    )
    dy = abs(candidate["y"] - predicted_y)

    candidate["prior_score"] = candidate["score"] - (
        0.00005 * dx + 0.000003 * dy
    )

    return candidate


# ============================================================
# 16A. FAST ROI1 - RECIPE LOCATION ONLY
# ============================================================
def _fast_detect_roi1_recipe_only(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    fast_band: tuple[int, int],
):
    """
    Fastest normal ROI1 path:
      - taught recipe X band only
      - small taught Y window only
      - primary template scale only
      - coarse locate + full-resolution local refinement

    No tyre boundary calculation.
    No whole-side search.
    No scale loop.
    """
    h = raw.shape[0]
    x0, x1 = fast_band

    margin = int(
        recipe.get("_fast_r1_y_margin", FAST_R1_Y_MARGIN)
    )

    y0 = max(0, int(recipe["_r1_top_y"]) - margin)
    y1 = min(h, int(recipe["_r1_top_y"]) + margin + 1)

    candidate = search_best_r_fast(
        raw,
        template_cache,
        x0,
        x1,
        y0,
        y1,
        recipe,
        expected_x=recipe["_expected_x"],
        expected_y=recipe["_r1_top_y"],
        label="ROI1-ultrafast-recipe",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=False,
    )

    return candidate


# ============================================================
# 17. ROI1 DETECTION - SIDEWALL1 LEFT-SIDE SEARCH
# ============================================================
def detect_r1(
    raw: np.ndarray,
    recipe: dict,
    template_cache: dict,
    band: tuple[int, int],
    side_band: tuple[int, int] | None = None,
):
    """
    FAST SIDEWALL1 ROI1 search.

    Normal production path:
        - recipe X band only
        - recipe Y anchor only
        - primary template scale only
        - return the candidate immediately, even if score is below recipe
          threshold, as long as it clears FAST_MIN_CANDIDATE_SCORE.

    Why this is safe for your crop flow:
        ROI2 is then checked at exactly one revolution away, and final geometry
        validation still checks X distance + revolution gap.

    Slow multi-scale/full-side search is used only if this fast anchor fails.
    """
    x0, x1 = band

    if side_band is None:
        side_band = band
    sx0, sx1 = side_band

    h = raw.shape[0]
    threshold = get_runtime_threshold(recipe)

    # ------------------------------------------------------------
    # FAST PATH: taught recipe location, PRIMARY SCALE ONLY.
    # ------------------------------------------------------------
    fast_margin = max(
        200,
        int(recipe.get("fast_r1_y_margin", FAST_R1_Y_MARGIN)),
    )

    fast_y0 = max(
        0,
        int(recipe["_r1_top_y"]) - fast_margin,
    )
    fast_y1 = min(
        h,
        int(recipe["_r1_top_y"]) + fast_margin + 1,
    )

    r1_fast = search_best_r_fast(
        raw,
        template_cache,
        x0,
        x1,
        fast_y0,
        fast_y1,
        recipe,
        expected_x=recipe["_expected_x"],
        expected_y=recipe["_r1_top_y"],
        label="ROI1-fast-recipe-anchor",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=False,
    )

    if r1_fast is not None:
        # Do not spend time on scale/full-side fallback if this is already a
        # usable candidate. Geometry with ROI2 will be the second confirmation.
        r1_identity_ok, _ = _candidate_identity_status(
            raw,
            r1_fast,
            template_cache,
            recipe,
        )

        if (
            r1_fast["score"] >= threshold
            or (
                FAST_GEOMETRY_FIRST
                and r1_fast["score"] >= FAST_MIN_CANDIDATE_SCORE
                and r1_identity_ok
            )
        ):
            return r1_fast, "fast_recipe_anchor_primary_scale"

    if not ENABLE_SLOW_FALLBACK:
        return (
            r1_fast,
            "fast_recipe_anchor_weak"
            if r1_fast is not None
            else "failed",
        )

    # ------------------------------------------------------------
    # SAFETY FALLBACK 1:
    # original wider recipe window + scales.
    # ------------------------------------------------------------
    primary_y0 = max(
        0,
        recipe["_r1_top_y"] - R1_PRIMARY_Y_MARGIN,
    )
    primary_y1 = min(
        h,
        recipe["_r1_top_y"] + R1_PRIMARY_Y_MARGIN + 1,
    )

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
        label="ROI1-left-recipe-band-fallback",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=True,
    )

    if r1 is not None and r1["score"] >= threshold:
        return r1, "left_recipe_band_fallback"

    # ------------------------------------------------------------
    # SAFETY FALLBACK 2:
    # whole LEFT side at anchor Y.
    # ------------------------------------------------------------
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
            label="ROI1-left-full-side-fallback",
            preferred_scale=PRIMARY_TEMPLATE_SCALE,
            allow_fallback_scales=True,
        )

        if r1_side is not None and r1_side["score"] >= threshold:
            return r1_side, "left_full_side_anchor_fallback"

    # ------------------------------------------------------------
    # SAFETY FALLBACK 3:
    # first revolution on LEFT side.
    # ------------------------------------------------------------
    template_h = template_cache[PRIMARY_TEMPLATE_SCALE]["height"]

    first_rev_start = max(1, template_h)
    first_rev_end = min(
        h,
        first_rev_start
        + recipe["_one_rev_height"]
        + template_h,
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
        label="ROI1-left-first-revolution-fallback",
        preferred_scale=PRIMARY_TEMPLATE_SCALE,
        allow_fallback_scales=True,
    )

    candidates = [
        c
        for c in (r1_fast, r1, r1_side, r1_fb)
        if c is not None
    ]

    if not candidates:
        return None, "failed"

    best = max(
        candidates,
        key=lambda c: c["score"],
    )

    if best is r1_fb:
        return best, "left_first_revolution_weak"
    if best is r1_side:
        return best, "left_full_side_weak"
    if best is r1:
        return best, "left_recipe_band_weak"
    return best, "fast_recipe_anchor_weak"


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
    """
    FAST ROI2 logic.

    First:
        jump to ROI1_Y + one_rev_height
        search a tiny local full-resolution window
        use the SAME scale as ROI1

    If that local candidate is usable, return immediately.

    The old +/-900px multi-scale search and broad 0.5..1.5 revolution fallback
    run only when the direct jump candidate is missing/very weak.
    """
    h, _ = raw.shape[:2]
    x0, x1 = band
    threshold = get_runtime_threshold(recipe)

    # ------------------------------------------------------------
    # FAST PATH: direct jump to second ROI.
    # ------------------------------------------------------------
    r2_fast = _fast_jump_roi2(
        raw,
        recipe,
        template_cache,
        band,
        r1,
    )

    if r2_fast is not None:
        r2_identity_ok, _ = _candidate_identity_status(
            raw,
            r2_fast,
            template_cache,
            recipe,
        )

        if (
            r2_fast["score"] >= threshold
            or (
                FAST_GEOMETRY_FIRST
                and r2_fast["score"] >= FAST_MIN_CANDIDATE_SCORE
                and r2_identity_ok
            )
        ):
            return r2_fast, "fast_direct_recipe_jump"

    if not ENABLE_SLOW_FALLBACK:
        return (
            r2_fast,
            "fast_direct_jump_weak"
            if r2_fast is not None
            else "failed",
        )

    # ------------------------------------------------------------
    # OLD PREDICTED FALLBACK:
    # +/-900px and multi-scale only when direct jump did not work.
    # ------------------------------------------------------------
    tw = r1["template_w"]

    expected_dx = int(recipe.get("_expected_roi_dx", 0))
    predicted_x = int(r1["x"]) + expected_dx

    x_left = max(
        x0,
        predicted_x - R2_X_PAD,
    )
    x_right = min(
        x1,
        predicted_x + tw + R2_X_PAD,
    )

    predicted_y = (
        r1["y"]
        + recipe["_one_rev_height"]
    )

    y0 = max(
        r1["y"] + 1,
        predicted_y - R2_PRIMARY_Y_MARGIN,
    )
    y1 = min(
        h,
        predicted_y + R2_PRIMARY_Y_MARGIN + 1,
    )

    r2, r2_scaled = _search_r2_predicted_reuse(
        raw,
        template_cache,
        x_left,
        x_right,
        y0,
        y1,
        recipe,
        expected_x=predicted_x + tw // 2,
        expected_y=predicted_y,
        preferred_scale=r1["template_scale"],
    )

    if r2 is not None:
        r2_identity_ok, _ = _candidate_identity_status(
            raw,
            r2,
            template_cache,
            recipe,
        )

        if (
            r2["score"] >= threshold
            or (
                FAST_GEOMETRY_FIRST
                and r2["score"] >= FAST_MIN_CANDIDATE_SCORE
                and r2_identity_ok
            )
        ):
            return r2, "predicted_coarse_to_fine_fallback"

    if r2_scaled is not None:
        r2_scaled_identity_ok, _ = _candidate_identity_status(
            raw,
            r2_scaled,
            template_cache,
            recipe,
        )

        if (
            r2_scaled["score"] >= threshold
            or (
                FAST_GEOMETRY_FIRST
                and r2_scaled["score"] >= FAST_MIN_CANDIDATE_SCORE
                and r2_scaled_identity_ok
            )
        ):
            return r2_scaled, "predicted_scaled_fallback"

    # ------------------------------------------------------------
    # LAST-RESORT broad geometry fallback.
    # This should be rare in normal production.
    # ------------------------------------------------------------
    fallback_y0 = max(
        r1["y"]
        + int(
            recipe["_one_rev_height"]
            * R2_FALLBACK_MIN_GAP_RATIO
        ),
        r1["y"] + 1,
    )

    fallback_y1 = min(
        h,
        r1["y"]
        + int(
            recipe["_one_rev_height"]
            * R2_FALLBACK_MAX_GAP_RATIO
        ),
    )

    r2_fb = search_best_r_fast(
        raw,
        template_cache,
        x_left,
        x_right,
        fallback_y0,
        fallback_y1,
        recipe,
        expected_x=predicted_x + tw // 2,
        expected_y=predicted_y,
        label="ROI2-last-resort-fallback",
        preferred_scale=r1["template_scale"],
        allow_fallback_scales=True,
    )

    candidates = [
        c
        for c in (
            r2_fast,
            r2,
            r2_scaled,
            r2_fb,
        )
        if c is not None
    ]

    if not candidates:
        return None, "failed"

    best = max(
        candidates,
        key=lambda c: c["score"],
    )

    if best is r2_fb:
        return best, "last_resort_geometry_fallback"
    if best is r2_scaled:
        return best, "predicted_scaled_weak"
    if best is r2:
        return best, "predicted_weak"
    return best, "fast_direct_jump_weak"


# ============================================================
# 19. PAIR VALIDATION
# ============================================================
def validate_pair(top: dict, bottom: dict, recipe: dict):
    if top["y"] >= bottom["y"]:
        return False, "ROI1/ROI2 ordering invalid."

    measured_dx = int(bottom["x"]) - int(top["x"])
    expected_dx = int(recipe.get("_expected_roi_dx", 0))
    x_error = abs(measured_dx - expected_dx)
    x_tolerance = int(
        recipe.get("_pair_x_tolerance", MAX_PAIR_X_DISTANCE)
    )

    gap = int(bottom["y"]) - int(top["y"])

    if x_error > x_tolerance:
        return False, (
            f"ROI X-shift mismatch: measured_dx={measured_dx}px, "
            f"recipe_dx={expected_dx}px, tolerance={x_tolerance}px."
        )

    expected_gap = int(recipe["_one_rev_height"])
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
            f"TOP ROI score too low: {top['score']:.4f}; "
            f"required={threshold:.4f}."
        )
    if bottom["score"] < threshold:
        return False, (
            f"BOTTOM ROI score too low: {bottom['score']:.4f}; "
            f"required={threshold:.4f}."
        )

    if USE_FINAL_EDGE_CHECK:
        if top["edge_score"] >= 0 and top["edge_score"] < FINAL_EDGE_MIN:
            return False, (
                f"TOP ROI edge verification too low: "
                f"{top['edge_score']:.4f}."
            )
        if bottom["edge_score"] >= 0 and bottom["edge_score"] < FINAL_EDGE_MIN:
            return False, (
                f"BOTTOM ROI edge verification too low: "
                f"{bottom['edge_score']:.4f}."
            )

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
    Validate pair geometry using the geometry taught for THIS SKU/ROI.

    The actual crop function is unchanged; this only decides whether the
    detected pair is geometrically consistent with the recipe.
    """
    if top is None or bottom is None:
        return False, "ROI1/ROI2 pair incomplete"

    if top["y"] >= bottom["y"]:
        return False, "ROI1/ROI2 ordering invalid"

    measured_dx = int(bottom["x"]) - int(top["x"])
    expected_dx = int(recipe.get("_expected_roi_dx", 0))
    x_error = abs(measured_dx - expected_dx)
    x_tolerance = int(
        recipe.get("_pair_x_tolerance", MAX_PAIR_X_DISTANCE)
    )

    if x_error > x_tolerance:
        return False, (
            f"ROI X-shift mismatch: measured_dx={measured_dx}px, "
            f"recipe_dx={expected_dx}px, tolerance={x_tolerance}px"
        )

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
        f"geometry OK: measured_dx={measured_dx}px, "
        f"recipe_dx={expected_dx}px, gap={gap}px, "
        f"expected_gap={expected_gap}px"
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
      3) Mark the exact taught ROI-region boundaries (recipe band_cols) vertically
         over the complete image/tyre height.
      4) Keep Sidewall2/search guides and ROI1/ROI2 candidate boxes.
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

        # Keep the same light green ROI-region marking as before.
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
    # RECIPE ROI1/ROI2 REFERENCE ROWS
    # --------------------------------------------------------
    for yy, label in [
        (recipe["_r1_top_y"], "RECIPE ROI1 Y"),
        (recipe["_r2_top_y"], "RECIPE ROI2 Y"),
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
        state = "SUCCESS - CROP OK / ROI MATCH PASS"
        state_color = (0, 255, 0)
    elif process_success:
        state = "SUCCESS - CROP OK / ROI MATCH LOW SCORE"
        state_color = (0, 255, 255)
    else:
        state = "FAILED - CROP NOT AVAILABLE"
        state_color = (0, 0, 255)

    _put_debug_text(dbg, state, 12, 28, state_color, 0.67, 2)
    _put_debug_text(
        dbg,
        f"RAW IMAGE KEPT  TYRE EDGE={tyre_left_x}..{tyre_right_x}  "
        f"ROI REGION={exact_r_x0}..{exact_r_x1}  Threshold={threshold:.3f}",
        12,
        57,
        (255, 255, 255),
        0.46,
        1,
    )
    _put_debug_text(
        dbg,
        "RED=tyre edges  GREEN=exact ROI region  YELLOW/CYAN=sidewall/search guides  "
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

    debug_path = debug_dir / f"{image_path.stem}_ROI_DETECTION_RAW.jpg"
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
    path = debug_dir / f"{image_path.stem}_ROI_VERIFICATION.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("SIDEWALL1 ANY-ROI DETECTION VERIFICATION\n")
        f.write("=" * 80 + "\n")
        f.write(f"IMAGE              : {image_path}\n")
        f.write(f"RAW SHAPE          : {raw.shape[1]} x {raw.shape[0]}\n")
        f.write(f"MODEL              : {recipe.get('_model', 'UNKNOWN')}\n")
        f.write(f"THRESHOLD          : {get_runtime_threshold(recipe):.6f}\n")
        f.write(f"TYRE X             : {boundary['left_edge']} -> {boundary['right_edge']}\n")
        f.write(f"MID                : {boundary['mid']}\n")
        f.write(f"SIDEWALL1 SEARCH X : {side_band[0]} -> {side_band[1]}\n")
        f.write(f"RECIPE PRIMARY X   : {recipe_band[0]} -> {recipe_band[1]}\n")
        f.write(f"RECIPE ROI1 Y        : {recipe['_r1_top_y']}\n")
        f.write(f"RECIPE ROI2 Y        : {recipe['_r2_top_y']}\n")
        f.write(f"ONE REVOLUTION     : {recipe['_one_rev_height']}\n")
        f.write(f"ROI1 MODE            : {r1_mode}\n")
        f.write(f"ROI2 MODE            : {r2_mode}\n")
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
        f.write(f"ROI DETECTION STATUS : {'PASS' if detection_passed else 'FAIL / LOW SCORE'}\n")
        f.write(f"CROP STATUS        : {'SUCCESS' if crop_path is not None else 'FAILED'}\n")
        f.write(f"PROCESS STATUS     : {'SUCCESS' if process_success else 'FAILED'}\n")
        f.write(f"CROP               : {crop_path if crop_path is not None else 'NOT SAVED'}\n")
    return path


# ============================================================
# 22. POST-CROP RESIZE
# ============================================================
def resize_crop_for_output(cropped: np.ndarray):
    """
    Resize an already-created crop using the required production dimensions.

    Width:
        always 4032

    Height:
        whole_blocks = int(cropped_height / 448)
        resized_height = whole_blocks * 448

    Because int() / // removes the decimal portion:
        24.98776 -> 24

    This function runs AFTER the normal crop has already been created.
    It does NOT change ROI detection, R1/R2 logic, crop coordinates,
    recipe geometry, or the original crop.
    """
    if cropped is None or cropped.size == 0:
        raise ValueError("Cannot resize an empty cropped image.")

    cropped_height, cropped_width = cropped.shape[:2]

    # Remove decimal/fractional part exactly as requested.
    whole_blocks = int(cropped_height // int(RESIZED_HEIGHT_BLOCK))

    if whole_blocks < 1:
        raise ValueError(
            f"Cropped height {cropped_height}px is smaller than "
            f"one {RESIZED_HEIGHT_BLOCK}px block."
        )

    resized_height = int(
        whole_blocks * int(RESIZED_HEIGHT_BLOCK)
    )
    resized_width = int(RESIZED_CROP_WIDTH)

    # INTER_AREA is suitable here because the normal operation is a reduction.
    resized = cv2.resize(
        cropped,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    return (
        resized,
        cropped_width,
        cropped_height,
        resized_width,
        resized_height,
        whole_blocks,
    )


def get_resized_crop_path(
    output_dir: Path,
    original_crop_path: Path,
) -> Path:
    """
    Store the resized copy in a separate folder under the same OUTPUT_DIR.

    Example:
        OUTPUT_DIR\image_ROI_CROPPED.png
        OUTPUT_DIR\Resized_Images\image_ROI_CROPPED.png
    """
    resized_dir = Path(output_dir) / RESIZED_OUTPUT_FOLDER
    resized_dir.mkdir(parents=True, exist_ok=True)

    return resized_dir / original_crop_path.name


# ============================================================
# 22A. ASYNC PNG WRITER
# ============================================================
_ASYNC_PNG_EXECUTOR = None
_ASYNC_PNG_PENDING = []


def _write_png_file(path: Path, image: np.ndarray) -> bool:
    # Fast lossless PNG writer (same pixels, standard PNG file).
    if (
        USE_FAST_PNG_IO
        and _FAST_PNG_AVAILABLE
        and PNG_COMPRESSION == 0
        and Path(path).suffix.lower() == ".png"
        and image.dtype == np.uint8
        and image.ndim == 2
    ):
        try:
            return bool(_write_png_gray_fast(str(path), image))
        except Exception:
            pass  # fall back to OpenCV below
    return bool(
        cv2.imwrite(
            str(path),
            image,
            [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
        )
    )


def _ensure_png_executor():
    global _ASYNC_PNG_EXECUTOR

    if ASYNC_PNG_SAVE and _ASYNC_PNG_EXECUTOR is None:
        _ASYNC_PNG_EXECUTOR = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="crop_png_writer",
        )


def _reap_completed_png_saves(wait_if_full: bool = False):
    """
    Remove completed writes and surface save errors.

    If too many images are waiting, wait only for the oldest one. This bounds
    memory while still overlapping save I/O with the next image.
    """
    global _ASYNC_PNG_PENDING

    if not _ASYNC_PNG_PENDING:
        return

    remaining = []

    for index, (path, future) in enumerate(_ASYNC_PNG_PENDING):
        should_wait = (
            wait_if_full
            and index == 0
            and len(_ASYNC_PNG_PENDING) >= ASYNC_SAVE_MAX_PENDING
        )

        if future.done() or should_wait:
            ok = bool(future.result())
            if not ok:
                raise RuntimeError(f"Failed to save crop PNG: {path}")
        else:
            remaining.append((path, future))

    _ASYNC_PNG_PENDING = remaining


def _save_crop_png_fast(path: Path, cropped: np.ndarray):
    """
    Queue PNG save without blocking the image-processing cycle.

    The NumPy crop view keeps its source raw image alive until encoding finishes,
    so no large extra crop copy is required.
    """
    if not ASYNC_PNG_SAVE:
        return _write_png_file(path, cropped), None

    _ensure_png_executor()
    _reap_completed_png_saves(wait_if_full=True)

    future = _ASYNC_PNG_EXECUTOR.submit(
        _write_png_file,
        path,
        cropped,
    )
    _ASYNC_PNG_PENDING.append((path, future))
    return True, future


def flush_async_png_saves():
    """Wait for all queued PNG files before program exit."""
    global _ASYNC_PNG_EXECUTOR, _ASYNC_PNG_PENDING

    errors = []

    for path, future in _ASYNC_PNG_PENDING:
        try:
            ok = bool(future.result())
            if not ok:
                errors.append(str(path))
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    _ASYNC_PNG_PENDING = []

    if _ASYNC_PNG_EXECUTOR is not None:
        _ASYNC_PNG_EXECUTOR.shutdown(wait=True)
        _ASYNC_PNG_EXECUTOR = None

    if errors:
        raise RuntimeError(
            "One or more asynchronous PNG saves failed:\n"
            + "\n".join(errors)
        )


# ============================================================
# ADD-ON: CROP ORGANIZED PLY USING EXACT EXISTING IMAGE ROI
# ============================================================
def _original_image_dimensions(image_path: Path):
    """Read the FULL source-image dimensions, even when partial PNG decoding is on."""
    if image_path.suffix.lower() == ".png":
        with image_path.open("rb") as fh:
            header = fh.read(24)
        if len(header) >= 24 and header[:8] == _PNG_SIG and header[12:16] == b"IHDR":
            width, height = struct.unpack(">II", header[16:24])
            return int(width), int(height)

    # Non-PNG formats: Pillow reads image dimensions without decoding pixels.
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is needed to check dimensions of non-PNG images: pip install pillow"
        ) from exc
    with Image.open(image_path) as image:
        return image.size


def _matching_ply_path(image_path: Path):
    """Pair Z-Trak 2D PNG and 3D PLY by camera serial + capture timestamp.

    PLY_INPUT_DIR accepts either a directory or an exact file path.
    """
    source = Path(PLY_INPUT_DIR)
    if source.is_file() and source.suffix.lower() == ".ply":
        return source
    if not source.is_dir():
        return None
    direct = source / f"{image_path.stem}.ply"
    if direct.is_file():
        return direct
    # Example: ztrak_M0006674_20260809_114856_2d_reflectance_16bit.png
    #          ztrak_M0006674_20260809_114856_pointcloud_fullres_binary_sapera_um.ply
    match = re.match(r"^(ztrak_[^_]+_\d{8}_\d{6})_", image_path.stem, re.I)
    if match:
        candidates = sorted(source.glob(match.group(1) + "_*pointcloud*.ply"))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(f"More than one PLY matches {image_path.name}: {candidates}")
    return None


def _save_ply_depth_preview(vertices, full_w, full_h, roi, preview_path):
    """Generate a viewable PNG from selected 3D XYZ coordinates.

    This is a diagnostic point-cloud depth map, not the 2D reflectance image.
    Horizontal alignment depends on the Z-Trak X-origin; full-width cropping
    is unaffected by this visualization offset.
    """
    x, y, crop_w, crop_h = roi
    preview = np.zeros((crop_h, crop_w), dtype=np.uint8)
    if len(vertices) == 0:
        return
    # On the supplied Z-Trak capture X increases in 140 um increments.
    xs = vertices['x'].astype(np.float64, copy=False)
    zs = vertices['z'].astype(np.float64, copy=False)
    ys = vertices['y'].astype(np.float64, copy=False)
    x0 = float(np.min(xs))
    step_x = 140.0
    col = np.rint((xs - x0) / step_x).astype(np.int32) - x
    row = np.rint(-ys / 265.0).astype(np.int32) - y
    good = ((col >= 0) & (col < crop_w) & (row >= 0) & (row < crop_h)
            & np.isfinite(zs))
    if np.any(good):
        lo, hi = np.percentile(zs[good][::max(1, int(np.sum(good))//300000)], [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        values = (np.clip((zs[good] - lo) / (hi-lo), 0, 1)*254 + 1).astype(np.uint8)
        preview[row[good], col[good]] = values
    if not cv2.imwrite(str(preview_path), preview):
        raise OSError(f"Cannot save PLY preview: {preview_path}")


def crop_matching_ply(image_path: Path, roi, output_dir: Path):
    """Crop Z-Trak PLY by the SAME profile rows as the existing PNG crop.

    IMPORTANT: Z-Trak exports one Y value per laser profile, with invalid
    samples excluded. Vertex count is therefore smaller than PNG pixel count.
    The supplied capture confirms Y= -265 * image_row (micrometres).
    Existing XYZ/RGB/reflectance vertex values are copied without changes.
    """
    ply_path = _matching_ply_path(image_path)
    if ply_path is None:
        message = f"No matching Z-Trak PLY for {image_path.name} in {PLY_INPUT_DIR}"
        if PLY_MISSING_IS_ERROR:
            raise FileNotFoundError(message)
        _ORIGINAL_PRINT("PLY SKIPPED: " + message)
        return None

    from plyfile import PlyData, PlyElement

    x, y, crop_w, crop_h = (int(v) for v in roi)
    full_w, full_h = _original_image_dimensions(image_path)
    if x < 0 or y < 0 or x + crop_w > full_w or y + crop_h > full_h:
        raise ValueError(f"Crop ROI {roi} exceeds image {full_w}x{full_h}")

    ply = PlyData.read(str(ply_path))
    if 'vertex' not in ply:
        raise ValueError(f"PLY lacks vertices: {ply_path}")
    vertices = ply['vertex'].data
    names = vertices.dtype.names or ()
    if not {'x','y','z'}.issubset(names):
        raise ValueError(f"PLY lacks x/y/z: {ply_path}")
    if len(vertices) == 0:
        raise ValueError(f"PLY has no points: {ply_path}")

    # The Z-Trak PLY is row-ordered: negative Y is in 265 micrometre steps.
    # Verify before using the mapping, to avoid silent wrong crops.
    first_y = float(vertices['y'][0])
    last_y = float(vertices['y'][-1])
    expected_last = -265.0 * (full_h - 1)
    if abs(first_y) > 0.5 or abs(last_y - expected_last) > 1.0:
        raise ValueError(
            f"PLY row geometry not aligned: first_y={first_y}, "
            f"last_y={last_y}, expected_last={expected_last}. "
            "An acquisition-specific mapping is required."
        )
    if len(vertices) > 1 and np.any(np.diff(vertices['y'][::max(1,len(vertices)//100000)]) > 0):
        raise ValueError("PLY profile rows are not sorted in capture order")

    # Y row mapping is exact for provided Z-Trak export, independent of
    # missing/invalid points. Binary searches avoid loading a dense point grid.
    yy = np.asarray(vertices['y'])
    i0 = int(np.searchsorted(-yy, 265.0 * y, side='left'))
    i1 = int(np.searchsorted(-yy, 265.0 * (y + crop_h), side='left'))
    chosen = vertices[i0:i1]
    if len(chosen) == 0:
        raise ValueError("No Z-Trak profile points within image crop rows")

    # The existing sidewall1 image crop uses CROP_FULL_WIDTH=True.
    # For partial-width cropping, a dedicated calibration is needed because
    # some X positions are missing in the point cloud; never guess an offset.
    if x != 0 or crop_w != full_w:
        raise ValueError(
            "Partial-width PLY crop needs a calibrated PNG-column to PLY-X "
            "mapping. Full-width Sidewall1 crops work without changing logic."
        )

    dest_folder = Path(PLY_OUTPUT_FOLDER) if PLY_OUTPUT_FOLDER else Path(output_dir)
    if not dest_folder.is_absolute():
        dest_folder = Path(output_dir) / dest_folder
    dest_folder.mkdir(parents=True, exist_ok=True)
    destination = dest_folder / f"{image_path.stem}_ROI_CROPPED.ply"
    comments = list(ply.comments)
    comments += [f"cropped_png_roi {x} {y} {crop_w} {crop_h}",
                 f"cropped_profile_rows {y} {y+crop_h}"]
    out = PlyData([PlyElement.describe(np.ascontiguousarray(chosen), 'vertex')],
                  text=ply.text, byte_order=ply.byte_order, comments=comments,
                  obj_info=list(ply.obj_info))
    out.write(str(destination))

    # Keep the saved PLY as a genuine 3D point cloud; no 2D preview.
    _CROPPED_PLY_FILES.append(destination)
    _ORIGINAL_PRINT(f"PLY SAVED: {destination} ({len(chosen):,} points)")
    return destination


def show_cropped_ply_pointcloud(ply_path: Path):
    """Full 3D inspection controls; does not modify the cropped point cloud.

    Mouse: left drag orbit, Ctrl+left drag or middle drag pan, wheel zoom.
    Keys: X/Y/Z view along that coordinate axis; 1/2/3 opposite direction;
          R reset, +/- point size, F fit. No XYZ color symbols or boxes.
    """
    try:
        import open3d as o3d
    except ImportError:
        _ORIGINAL_PRINT("Install 3D viewer: python -m pip install open3d")
        return

    _ORIGINAL_PRINT(f"OPENING 3D POINT CLOUD: {ply_path}")
    cloud = o3d.io.read_point_cloud(str(ply_path))
    n = len(cloud.points)
    if not n:
        _ORIGINAL_PRINT(f"Empty PLY: {ply_path}")
        return
    if n > PLY_VIEWER_MAX_POINTS:
        every = max(1, int(np.ceil(n / PLY_VIEWER_MAX_POINTS)))
        cloud = cloud.uniform_down_sample(every)
        _ORIGINAL_PRINT(
            f"Displaying {len(cloud.points):,} of {n:,} points; "
            "saved PLY unchanged"
        )
    if not cloud.has_colors():
        xyz = np.asarray(cloud.points)
        depth = xyz[:, 2]
        lo, hi = np.percentile(depth, [2, 98])
        t = np.clip((depth - lo) / max(float(hi - lo), 1e-9), 0, 1)
        cloud.colors = o3d.utility.Vector3dVector(
            np.repeat((0.20 + 0.75 * t)[:, None], 3, axis=1)
        )

    bbox = cloud.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extents = bbox.get_extent()

    _ORIGINAL_PRINT("\n" + "=" * 65)
    _ORIGINAL_PRINT("SIDEWALL1 - INTERACTIVE XYZ POINT CLOUD VIEWER")
    _ORIGINAL_PRINT("Left mouse drag: rotate freely in all 3D directions")
    _ORIGINAL_PRINT("Ctrl + left drag or middle mouse drag: move/pan")
    _ORIGINAL_PRINT("Mouse wheel: zoom in / out")
    _ORIGINAL_PRINT("X / Y / Z : look along the selected axis")
    _ORIGINAL_PRINT("1 / 2 / 3 : look along opposite X / Y / Z axis")
    _ORIGINAL_PRINT("R or F: reset / fit 3D view")
    _ORIGINAL_PRINT("+ / - : increase / decrease visible point size")
    _ORIGINAL_PRINT("Q or Esc: close point cloud window")
    _ORIGINAL_PRINT(f"Points: {n:,} (viewer renders {len(cloud.points):,})")
    _ORIGINAL_PRINT(f"XYZ min: {bbox.get_min_bound()}")
    _ORIGINAL_PRINT(f"XYZ max: {bbox.get_max_bound()}")
    _ORIGINAL_PRINT("=" * 65 + "\n")

    viewer = o3d.visualization.VisualizerWithKeyCallback()
    ok = viewer.create_window(
        window_name=f"Sidewall1 3D XYZ Inspector - {ply_path.name}",
        width=1400, height=900
    )
    if not ok:
        _ORIGINAL_PRINT("Open3D viewer window could not be created")
        return
    try:
        viewer.add_geometry(cloud)
        options = viewer.get_render_option()
        options.point_size = 2.0
        options.show_coordinate_frame = False
        state = {"point_size": 2.0}

        def axis_view(direction, up):
            def cb(vis):
                vc = vis.get_view_control()
                vc.set_lookat(center.tolist())
                vc.set_front(direction)
                vc.set_up(up)
                vc.set_zoom(0.65)
                return False
            return cb

        def reset_view(vis):
            vc = vis.get_view_control()
            vc.set_lookat(center.tolist())
            vc.set_front([0.0, 0.0, -1.0])
            vc.set_up([0.0, -1.0, 0.0])
            vc.set_zoom(0.65)
            return False

        def change_point_size(multiplier):
            def cb(vis):
                state["point_size"] = float(np.clip(
                    state["point_size"] * multiplier, 1.0, 12.0))
                vis.get_render_option().point_size = state["point_size"]
                _ORIGINAL_PRINT(f"Viewer point size: {state['point_size']:.1f}")
                return False
            return cb

        callbacks = {
            ord('X'): axis_view([1, 0, 0], [0, 0, 1]),
            ord('Y'): axis_view([0, 1, 0], [0, 0, 1]),
            ord('Z'): axis_view([0, 0, 1], [0, 1, 0]),
            ord('1'): axis_view([-1, 0, 0], [0, 0, 1]),
            ord('2'): axis_view([0, -1, 0], [0, 0, 1]),
            ord('3'): axis_view([0, 0, -1], [0, 1, 0]),
            ord('R'): reset_view,
            ord('F'): reset_view,
            ord('='): change_point_size(1.4),
            ord('+'): change_point_size(1.4),
            ord('-'): change_point_size(1 / 1.4),
        }
        for key, callback in callbacks.items():
            viewer.register_key_callback(key, callback)
        reset_view(viewer)
        viewer.run()
    finally:
        viewer.destroy_window()


def show_all_cropped_ply_pointclouds():
    if not OPEN_CROPPED_PLY_VIEWER:
        return
    for ply_path in _CROPPED_PLY_FILES:
        try:
            show_cropped_ply_pointcloud(ply_path)
        except Exception as exc:
            _ORIGINAL_PRINT(f"3D VIEWER FAILED for {ply_path}: {exc}")


# ============================================================
# 23. PROCESS ONE IMAGE
# ============================================================
def _prepare_sidewall1_style_output(output_dir: Path):
    """
    Match the Sidewall1 saving layout:
        OUTPUT_DIR/
            <image>_R_CROPPED.bmp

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
            if "_R_CROPPED" not in p.stem and "_ROI_CROPPED" not in p.stem:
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
    preloaded_raw: np.ndarray | None = None,
    preloaded_decode_time: float | None = None,
    image_index: int | None = None,
    total_images: int | None = None,
) -> bool:
    total_start = time.perf_counter()

    print("\n" + "#" * 80)
    print(f"PROCESSING: {image_path.name}")
    print("#" * 80)

    # --------------------------------------------------------
    # READ ORIGINAL RAW
    # --------------------------------------------------------
    # PERFORMANCE ONLY:
    # main() can decode the next raw image in parallel with current detection.
    # If no preloaded image is supplied, behavior is exactly the old behavior.
    if preloaded_raw is None:
        t0 = time.perf_counter()
        raw = read_gray(image_path)
        read_time = time.perf_counter() - t0
    else:
        raw = preloaded_raw
        read_time = (
            float(preloaded_decode_time)
            if preloaded_decode_time is not None
            else 0.0
        )

    h, w = raw.shape[:2]

    boundary_time = 0.0
    r1_time = 0.0
    r2_time = 0.0

    r1 = None
    r2 = None
    r1_mode = "not_run"
    r2_mode = "not_run"

    pair_found = False

    # --------------------------------------------------------
    # PHASE-INDEPENDENT NORMAL PRODUCTION PATH
    # --------------------------------------------------------
    # IMPORTANT:
    # The taught ROI1 absolute Y is NOT used here.
    # Every capture may begin at a different tyre rotation.
    if PHASE_INDEPENDENT_ROI1:
        # ----------------------------------------------------
        # STAGE A: LIGHTWEIGHT FAST PHASE PREFILTER
        # ----------------------------------------------------
        # This uses the faster second-code search strategy, but a pair can only
        # be returned after the FIRST code's geometry + identity validation.
        if FAST_PHASE_PREFILTER:
            t0 = time.perf_counter()

            (
                fast_phase_r1,
                fast_phase_r2,
                fast_phase_r1_mode,
                fast_phase_r2_mode,
            ) = detect_phase_fast_prefilter_pair(
                raw,
                recipe,
                template_cache,
            )

            fast_phase_time = time.perf_counter() - t0
            r1_time += fast_phase_time

            if (
                fast_phase_r1 is not None
                and fast_phase_r2 is not None
            ):
                r1 = fast_phase_r1
                r2 = fast_phase_r2
                r1_mode = fast_phase_r1_mode
                r2_mode = fast_phase_r2_mode
                pair_found = True

        # ----------------------------------------------------
        # STAGE B: COMPLETE ROBUST FIRST-CODE SEARCH
        # ----------------------------------------------------
        # No robust detection logic is removed. Difficult brightness/contrast,
        # ambiguous ROI, bottom-of-image and backward-revolution cases still
        # use the exact robust phase detector from the first code.
        if not pair_found:
            t0 = time.perf_counter()

            (
                phase_r1,
                phase_r2,
                phase_r1_mode,
                phase_r2_mode,
            ) = detect_phase_independent_pair(
                raw,
                recipe,
                template_cache,
            )

            phase_time = time.perf_counter() - t0
            r1_time += phase_time

            if (
                phase_r1 is not None
                and phase_r2 is not None
            ):
                r1 = phase_r1
                r2 = phase_r2
                r1_mode = phase_r1_mode
                r2_mode = phase_r2_mode
                pair_found = True

    # --------------------------------------------------------
    # EXISTING DETECTOR AS SAFETY FALLBACK
    # --------------------------------------------------------
    # Keep the previous anchored/boundary-aware logic available only if the
    # phase-independent search does not obtain a valid pair.
    if not pair_found:
        print(
            "PHASE-INDEPENDENT SEARCH DID NOT FIND A VALID PAIR "
            "-> USING EXISTING SAFETY FALLBACK"
        )

        fast_band = get_fast_recipe_band(
            raw.shape,
            recipe,
        )

        boundary = None
        side_band = (
            0,
            max(1, w // 2 + 1),
        )
        recipe_band = fast_band

        # Existing fast taught-anchor attempt.
        t0 = time.perf_counter()
        r1 = _fast_detect_roi1_recipe_only(
            raw,
            recipe,
            template_cache,
            fast_band,
        )
        r1_time += time.perf_counter() - t0
        r1_mode = "ultrafast_recipe_primary"

        fast_pair_ok = False
        r2 = None
        r2_mode = "not_run"

        r1_fast_identity_ok = False

        if r1 is not None:
            r1_fast_identity_ok, _ = _candidate_identity_status(
                raw,
                r1,
                template_cache,
                recipe,
            )

        if (
            r1 is not None
            and (
                r1["score"] >= get_runtime_threshold(recipe)
                or (
                    r1["score"] >= FAST_MIN_CANDIDATE_SCORE
                    and r1_fast_identity_ok
                )
            )
        ):
            r1 = finalize_r_score(
                raw,
                r1,
                template_cache,
            )

            t0 = time.perf_counter()
            r2 = _fast_jump_roi2(
                raw,
                recipe,
                template_cache,
                fast_band,
                r1,
            )
            r2_time += time.perf_counter() - t0
            r2_mode = "ultrafast_direct_one_rev_jump"

            if r2 is not None:
                r2 = finalize_r_score(
                    raw,
                    r2,
                    template_cache,
                )

                top_fast, bottom_fast = (
                    (r1, r2)
                    if r1["y"] <= r2["y"]
                    else (r2, r1)
                )

                fast_geometry_ok, _ = _geometry_status(
                    top_fast,
                    bottom_fast,
                    recipe,
                )

                fast_identity_ok, _ = _pair_identity_status(
                    raw,
                    top_fast,
                    bottom_fast,
                    template_cache,
                    recipe,
                )

                fast_pair_ok = bool(
                    fast_geometry_ok
                    and fast_identity_ok
                )

        if not fast_pair_ok:
            if not ENABLE_SLOW_FALLBACK:
                print(
                    "NO VALID ROI PAIR AND SLOW FALLBACK IS DISABLED"
                )
                return False

            t0 = time.perf_counter()
            boundary = detect_tyre_boundary(
                raw,
                recipe,
            )
            side_band = get_sidewall_band(
                raw.shape,
                recipe,
                boundary,
            )
            recipe_band = get_recipe_band(
                raw.shape,
                recipe,
                boundary,
            )
            boundary_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            r1, r1_mode = detect_r1(
                raw,
                recipe,
                template_cache,
                recipe_band,
                side_band=side_band,
            )
            r1_time += time.perf_counter() - t0

            if r1 is None:
                print(
                    "ROI1 DETECTION FAILED - no candidate returned"
                )
                return False

            r1 = finalize_r_score(
                raw,
                r1,
                template_cache,
            )

            t0 = time.perf_counter()
            r2, r2_mode = detect_r2(
                raw,
                recipe,
                template_cache,
                side_band,
                r1,
            )
            r2_time += time.perf_counter() - t0

            if r2 is None:
                print(
                    "ROI2 DETECTION FAILED - no candidate returned"
                )
                return False

            r2 = finalize_r_score(
                raw,
                r2,
                template_cache,
            )

    # Keep top/bottom ordering explicit.
    top, bottom = (
        (r1, r2)
        if r1["y"] <= r2["y"]
        else (r2, r1)
    )

    # --------------------------------------------------------
    # SAME GEOMETRY + VALIDATION
    # --------------------------------------------------------
    geometry_ok, geometry_reason = _geometry_status(
        top,
        bottom,
        recipe,
    )

    valid, validation_reason = validate_pair(
        top,
        bottom,
        recipe,
    )

    identity_ok, identity_metrics = _pair_identity_status(
        raw,
        top,
        bottom,
        template_cache,
        recipe,
    )

    crop_pair_ok = bool(
        geometry_ok
        and (
            valid
            or identity_ok
        )
    )

    # --------------------------------------------------------
    # CROP LOGIC - create_crop() ITSELF IS UNCHANGED
    # --------------------------------------------------------
    roi = (
        create_crop(raw, top, bottom)
        if crop_pair_ok
        else None
    )

    crop_path = None
    save_queue_time = 0.0

    if (
        crop_pair_ok
        and roi is not None
        and SAVE_CROP_ON_GEOMETRY_PASS
    ):
        x, y, cw, ch = roi
        cropped = raw[
            y:y + ch,
            x:x + cw,
        ]

        if cropped.size > 0:
            crop_path = output_dir / (
                f"{image_path.stem}_ROI_CROPPED"
                f"{CROP_OUTPUT_EXTENSION}"
            )

            t0 = time.perf_counter()

            # ------------------------------------------------
            # SAVE ORIGINAL CROP - EXISTING LOGIC
            # ------------------------------------------------
            ok, _ = _save_crop_png_fast(
                crop_path,
                cropped,
            )

            # ------------------------------------------------
            # MATCHING PLY CROP - ADDITION ONLY
            # ------------------------------------------------
            # Uses the UNMODIFIED original-image ROI, never the resized ROI.
            # PLY vertices must have the full original image's pixel layout.
            if ok and SAVE_MATCHING_PLY_CROP:
                crop_matching_ply(image_path, roi, output_dir)

            # ------------------------------------------------
            # SAVE RESIZED CROP - NEW POST-CROP STEP
            # ------------------------------------------------
            # Detection and crop geometry above are unchanged.
            # Only after the crop exists do we calculate the required
            # 4032 x N*448 output image.
            if ok and SAVE_RESIZED_CROP:
                (
                    resized_crop,
                    original_crop_width,
                    original_crop_height,
                    resized_width,
                    resized_height,
                    resized_blocks,
                ) = resize_crop_for_output(cropped)

                resized_crop_path = get_resized_crop_path(
                    output_dir,
                    crop_path,
                )

                resized_ok, _ = _save_crop_png_fast(
                    resized_crop_path,
                    resized_crop,
                )

                if not resized_ok:
                    raise RuntimeError(
                        f"Failed to save resized crop: "
                        f"{resized_crop_path}"
                    )

            save_queue_time = (
                time.perf_counter() - t0
            )

            if not ok:
                crop_path = None

    detection_passed = bool(valid)

    process_success = (
        bool(crop_path is not None)
        if COUNT_GEOMETRY_CROP_AS_SUCCESS
        else detection_passed
    )

    total_time = (
        time.perf_counter() - total_start
    )

    gap = bottom["y"] - top["y"]
    xdiff = abs(
        bottom["x"] - top["x"]
    )

    print("=" * 80)
    print(
        f"ROI1        : X={top['x']} Y={top['y']} "
        f"score={top['score']:.4f} "
        f"scale={top['template_scale']:.2f}"
    )
    print(
        f"ROI2        : X={bottom['x']} Y={bottom['y']} "
        f"score={bottom['score']:.4f} "
        f"scale={bottom['template_scale']:.2f}"
    )
    print(
        f"Gap         : {gap}px "
        f"(recipe={recipe['_one_rev_height']}px)"
    )
    print(f"X diff      : {xdiff}px")
    print(
        f"Geometry    : "
        f"{'PASS' if geometry_ok else 'FAIL'} "
        f"- {geometry_reason}"
    )
    print(
        f"ROI detect  : "
        f"{'PASS' if detection_passed else 'FAIL'} "
        f"- {validation_reason}"
    )
    print(
        "Template ID : "
        f"{'PASS' if identity_ok else 'FAIL'} | "
        f"ROI1={identity_metrics['top']['score']:.4f} "
        f"ROI2={identity_metrics['bottom']['score']:.4f} "
        f"required={identity_metrics['top']['required']:.4f}"
    )
    print(
        f"Crop status : "
        f"{'SUCCESS' if crop_path is not None else 'FAILED'}"
    )
    print(
        f"FINAL       : "
        f"{'SUCCESS' if process_success else 'FAILED'}"
    )
    print(
        f"Modes       : "
        f"{r1_mode} | {r2_mode}"
    )
    print(f"Decode time : {read_time:.3f} sec (background-prefetched when enabled)")
    print(f"Boundary    : {boundary_time:.3f} sec")
    print(f"ROI1/pair   : {r1_time:.3f} sec")
    print(f"ROI2 extra  : {r2_time:.3f} sec")
    print(f"PNG queue   : {save_queue_time:.3f} sec")
    print(f"CYCLE TOTAL : {total_time:.3f} sec")
    print(
        f"CROP        : "
        f"{crop_path if crop_path else 'NOT SAVED'}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # CONCISE PRODUCTION CONSOLE TIMING
    # --------------------------------------------------------
    display_index = image_index if image_index is not None else 1
    display_total = total_images if total_images is not None else 1

    _ORIGINAL_PRINT(
        f"Image {display_index}/{display_total}: {image_path.name}"
    )
    _ORIGINAL_PRINT(f"Image reading time : {read_time:.3f} sec")
    _ORIGINAL_PRINT(f"R1/pair time       : {r1_time:.3f} sec")
    _ORIGINAL_PRINT(f"R2 extra time      : {r2_time:.3f} sec")
    _ORIGINAL_PRINT(f"Crop/save time     : {save_queue_time:.3f} sec")

    if (
        crop_path is not None
        and SAVE_RESIZED_CROP
        and 'resized_height' in locals()
    ):
        _ORIGINAL_PRINT(
            f"Original crop size : "
            f"{original_crop_width} x {original_crop_height}"
        )
        _ORIGINAL_PRINT(
            f"Resized crop size  : "
            f"{resized_width} x {resized_height} "
            f"({resized_blocks} x {RESIZED_HEIGHT_BLOCK})"
        )
        _ORIGINAL_PRINT(
            f"Resized folder     : "
            f"{Path(output_dir) / RESIZED_OUTPUT_FOLDER}"
        )

    _ORIGINAL_PRINT(f"Cycle time         : {total_time:.3f} sec")
    _thr = get_runtime_threshold(recipe)
    _ORIGINAL_PRINT(
        f"Template score     : ROI1={top['score']:.3f} "
        f"({'PASS' if top['score'] >= _thr else 'LOW'})  "
        f"ROI2={bottom['score']:.3f} "
        f"({'PASS' if bottom['score'] >= _thr else 'LOW'})  "
        f"threshold={_thr:.2f}"
    )
    # If the image was read inside this function (no prefetch), total_time
    # already includes the read; only add read_time when it was prefetched.
    _single_tyre = (
        total_time if preloaded_raw is None else read_time + total_time
    )
    _ORIGINAL_PRINT(
        f"Single-tyre total  : {_single_tyre:.3f} sec "
        f"(read + detect, crop write runs in background)"
    )
    _ORIGINAL_PRINT(
        f"Detection path     : {r1_mode} | "
        f"ROI1={top['score']:.3f} ROI2={bottom['score']:.3f} "
        f"thr={get_runtime_threshold(recipe):.2f} | "
        f"ID {identity_metrics['top']['score']:.3f}/"
        f"{identity_metrics['bottom']['score']:.3f} "
        f"(need {identity_metrics['top']['required']:.2f}) | "
        f"y={top['y']}->{bottom['y']}"
    )
    _ORIGINAL_PRINT("")

    return bool(process_success)


# ============================================================
# 23A. MULTI-SKU TEMPLATE RESOLUTION
# ============================================================
def resolve_template_path(recipe: dict, recipe_path: Path) -> Path:
    """
    Resolve the template belonging to the CURRENT SKU/ROI.

    Priority:
      1) recipe template_path / roi_template_path / template_image
      2) configured TEMPLATE_IMAGE fallback

    Relative recipe template paths are resolved from the recipe directory.
    """
    recipe_value = ""
    for key in ("template_path", "roi_template_path", "template_image"):
        value = str(recipe.get(key, "")).strip()
        if value:
            recipe_value = value
            break

    candidates = []

    if PREFER_RECIPE_TEMPLATE and recipe_value:
        p = Path(recipe_value)
        if not p.is_absolute():
            p = recipe_path.parent / p
        candidates.append(("recipe", p))

    configured = str(TEMPLATE_IMAGE).strip()
    if configured:
        candidates.append(("configured", Path(configured)))

    if not PREFER_RECIPE_TEMPLATE and recipe_value:
        p = Path(recipe_value)
        if not p.is_absolute():
            p = recipe_path.parent / p
        candidates.append(("recipe", p))

    for source_name, path in candidates:
        if path.exists():
            recipe["_template_source"] = source_name
            return path

    attempted = "\n".join(
        f"  {name}: {path}"
        for name, path in candidates
    )

    if not attempted:
        attempted = "  no template path supplied"

    raise FileNotFoundError(
        "No valid template found for the current SKU/ROI.\n"
        "Checked:\n" + attempted
    )


# ============================================================
# 24. MAIN
# ============================================================
def main():
    recipe_path = Path(RECIPE_JSON)
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    print("=" * 80)
    print("FAST SIDEWALL1 RECIPE-GUIDED FULL-RESOLUTION ANY-ROI DETECTION")
    print("TYRE BOTH EDGES -> LEFT SIDE ROI -> ROI1/ROI2 -> ORIGINAL RAW CROP")
    print("=" * 80)

    if not recipe_path.exists():
        raise FileNotFoundError(f"Recipe not found:\n{recipe_path}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found:\n{input_dir}")

    recipe = load_recipe(recipe_path)

    # Always use the template taught for THIS SKU/ROI when the recipe provides it.
    # The configured TEMPLATE_IMAGE is only a backwards-compatible fallback.
    template_path = resolve_template_path(recipe, recipe_path)
    template = read_gray(template_path)

    # Sidewall1-style output: OUTPUT_DIR itself stores only cropped images.
    _prepare_sidewall1_style_output(output_dir)

    t0 = time.perf_counter()
    template_cache = build_template_cache(template, TEMPLATE_SCALES)
    template_cache_time = time.perf_counter() - t0

    # Fast PNG I/O set-up (once per batch, not per image).
    global _MAX_DECODE_ROWS
    if _fast_png_active():
        _fast_png_warmup()
        if PARTIAL_DECODE:
            _MAX_DECODE_ROWS = int(
                2 * recipe["_one_rev_height"]
                + template.shape[0]
                + PARTIAL_DECODE_MARGIN_ROWS
            )
        _ORIGINAL_PRINT(
            "PNG I/O            : FAST "
            f"(isal={_FAST_PNG_HAS_ISAL}, numba={_FAST_PNG_HAS_NUMBA}, "
            f"partial decode rows={_MAX_DECODE_ROWS or 'full image'})"
        )
    else:
        if PARTIAL_DECODE:
            _MAX_DECODE_ROWS = int(
                2 * recipe["_one_rev_height"]
                + template.shape[0]
                + PARTIAL_DECODE_MARGIN_ROWS
            )
        _ORIGINAL_PRINT(
            "PNG I/O            : OpenCV (fast reader not active - "
            "pip install numba isal)"
        )

    print(f"Recipe threshold  = {get_runtime_threshold(recipe):.4f}")
    print(f"Recipe method     = {recipe['_method']}")
    print(f"ROI side          = {recipe['_roi_side'].upper()} (SIDEWALL1)")
    print(f"Template          = {template_path}")
    print(f"Template source   = {recipe.get('_template_source', 'unknown')}")
    print(f"ROI name          = {recipe.get('_roi_name', 'ROI')}")
    print(f"ROI1 box          = {recipe.get('_roi1_box')}")
    print(f"ROI2 box          = {recipe.get('_roi2_box')}")
    print(f"ROI taught X shift= {recipe.get('_expected_roi_dx', 0)} px")
    print(f"One revolution   = {recipe['_one_rev_height']} px")
    print(f"Recipe band       = {recipe['_band_x1']} -> {recipe['_band_x2']}")
    print(f"X margin          = {EXTRA_X_MARGIN} px")
    print(f"Fast search scale = {FAST_SEARCH_SCALE:.2f}")
    print(f"Template scales   = {TEMPLATE_SCALES}")
    print(f"Fast geometry mode= {FAST_GEOMETRY_FIRST}")
    print(f"Phase-independent ROI1 = {PHASE_INDEPENDENT_ROI1}")
    print(f"Phase top-K candidates = {PHASE_TOP_K_CANDIDATES}")
    print(f"Phase X margin         = {PHASE_SEARCH_X_MARGIN}px")
    print(
        "Phase robust ranking    = "
        f"{PHASE_ROBUST_CANDIDATE_RANKING} "
        f"(raw={PHASE_RANK_RAW_WEIGHT:.2f}, "
        f"clahe={PHASE_RANK_CLAHE_WEIGHT:.2f}, "
        f"gradient={PHASE_RANK_GRADIENT_WEIGHT:.2f})"
    )
    print(f"Phase ROI2 top-K       = {PHASE_ROI2_TOP_K}")
    print(f"Phase backward pair    = {PHASE_ALLOW_BACKWARD_PAIR}")
    print(f"Fast phase prefilter   = {FAST_PHASE_PREFILTER}")
    print(f"Fast phase top-K       = {FAST_PHASE_PREFILTER_TOP_K}")
    print(f"Fast ROI1 Y margin= +/-{recipe.get('_fast_r1_y_margin', FAST_R1_Y_MARGIN)}px")
    print(f"Fast ROI1 X margin= +/-{recipe.get('_fast_r1_x_margin', FAST_R1_X_MARGIN)}px")
    print(f"Boundary deferred = {FAST_SKIP_BOUNDARY_UNTIL_FALLBACK}")
    print(f"Async PNG save    = {ASYNC_PNG_SAVE}")
    print(f"Input prefetch     = {PREFETCH_NEXT_IMAGE}")
    print("I/O strategy       = PARALLEL PNG DECODE PIPELINE")
    print(f"Prefetch workers   = {PREFETCH_WORKERS}")
    print(f"Prefetch ahead     = {PREFETCH_AHEAD}")
    print(
        f"Fast ROI2 jump    = +/-{recipe.get('_fast_r2_y_margin', FAST_R2_JUMP_Y_MARGIN)}px Y, "
        f"+/-{recipe.get('_fast_r2_x_pad', FAST_R2_JUMP_X_PAD)}px X"
    )
    print(f"Fast score floor  = {FAST_MIN_CANDIDATE_SCORE:.2f}")
    print(
        "Template identity = "
        f"{'ON' if REQUIRE_TEMPLATE_IDENTITY else 'OFF'} "
        f"(default min={max(IDENTITY_ABSOLUTE_MIN, get_runtime_threshold(recipe) - IDENTITY_THRESHOLD_RELAX):.2f})"
    )
    print(f"Template cache    = {template_cache_time:.3f} sec (once per batch)")
    print(f"Geometry crop success = {SAVE_CROP_ON_GEOMETRY_PASS}")
    print(f"Output            = {output_dir} (CROPPED PNG ONLY)")

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    images = []
    output_resolved = output_dir.resolve()

    for p in input_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in extensions:
            continue
        if p.resolve() == template_path.resolve():
            continue
        if "_ROI_CROPPED" in p.stem or "_ROI_DEBUG" in p.stem or "_ROI_FAILED_DEBUG" in p.stem:
            continue
        # If output is inside input, files under output are not returned by
        # iterdir() anyway, but keep filename guards above for safety.
        images.append(p)

    images.sort()
    print(f"Raw images found  = {len(images)}")

    if not images:
        _ORIGINAL_PRINT("Total images        : 0")
        _ORIGINAL_PRINT("Total processing    : 0.000 sec")
        return

    success_count = 0
    fail_count = 0
    batch_start = time.perf_counter()

    # --------------------------------------------------------
    # PERFORMANCE-ONLY INPUT PIPELINE
    # --------------------------------------------------------
    # The detector/crop code is unchanged. We only overlap source-image decoding
    # with processing of the previous image.
    if PREFETCH_NEXT_IMAGE and len(images) > 0:
        # ----------------------------------------------------
        # MULTI-IMAGE DECODE PIPELINE
        # ----------------------------------------------------
        # Keep multiple large PNG decodes running ahead of detection.
        #
        # IMPORTANT:
        #   - Detection logic is unchanged.
        #   - Crop logic is unchanged.
        #   - Images are still processed in the original sorted order.
        #   - Only RAW IMAGE DECODING is parallelized.
        #
        # With the user's observed ~3 sec/image PNG decode time and
        # ~0.4 sec/image detection time, a single prefetch worker still
        # limits batch throughput to ~3 sec/image. Two independent decode
        # workers can overlap those 3-second decodes.
        worker_count = max(1, int(PREFETCH_WORKERS))
        prefetch_ahead = max(worker_count, int(PREFETCH_AHEAD))

        pipeline_wait_total = 0.0

        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="raw_prefetch",
        ) as read_executor:

            # future_by_index contains only a bounded number of full raw images.
            # This prevents decoding the entire batch into RAM.
            future_by_index = {}

            initial_count = min(
                len(images),
                prefetch_ahead,
            )

            for submit_index in range(initial_count):
                future_by_index[submit_index] = read_executor.submit(
                    _read_gray_timed,
                    images[submit_index],
                )

            next_submit_index = initial_count

            for index, image_path in enumerate(images):
                try:
                    # Wait only if the required image has not finished decoding.
                    wait_start = time.perf_counter()

                    current_future = future_by_index.pop(index)
                    raw_preloaded, raw_decode_time = current_future.result()

                    pipeline_wait = time.perf_counter() - wait_start
                    pipeline_wait_total += pipeline_wait

                    # Refill the bounded decode window BEFORE running detection,
                    # so both decode workers remain busy while current detection runs.
                    if next_submit_index < len(images):
                        future_by_index[next_submit_index] = read_executor.submit(
                            _read_gray_timed,
                            images[next_submit_index],
                        )
                        next_submit_index += 1

                    # No detection/cropping changes below.
                    if process_image(
                        image_path,
                        template_cache,
                        recipe,
                        output_dir,
                        preloaded_raw=raw_preloaded,
                        preloaded_decode_time=raw_decode_time,
                        image_index=index + 1,
                        total_images=len(images),
                    ):
                        success_count += 1
                    else:
                        fail_count += 1

                    if not PERFORMANCE_QUIET_MODE:
                        print(
                            f"Pipeline wait : {pipeline_wait:.3f} sec | "
                            f"raw decode={raw_decode_time:.3f} sec"
                        )

                except Exception as exc:
                    fail_count += 1
                    print("\n" + "=" * 80)
                    print(f"ERROR: {image_path.name}")
                    print(f"{type(exc).__name__}: {exc}")
                    print("=" * 80)

        if images:
            print(
                f"Total input wait = {pipeline_wait_total:.3f} sec | "
                f"avg wait = {pipeline_wait_total / len(images):.3f} sec/image"
            )
    else:
        for index, image_path in enumerate(images):
            try:
                if process_image(
                    image_path,
                    template_cache,
                    recipe,
                    output_dir,
                    image_index=index + 1,
                    total_images=len(images),
                ):
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as exc:
                fail_count += 1
                print("\n" + "=" * 80)
                print(f"ERROR: {image_path.name}")
                print(f"{type(exc).__name__}: {exc}")
                print("=" * 80)

    # Finish all background PNG writes before declaring the batch complete.
    flush_start = time.perf_counter()
    flush_async_png_saves()
    png_flush_time = time.perf_counter() - flush_start

    batch_time = time.perf_counter() - batch_start

    _ORIGINAL_PRINT("=" * 55)
    _ORIGINAL_PRINT(f"Total images        : {len(images)}")
    _ORIGINAL_PRINT(f"Successful          : {success_count}")
    _ORIGINAL_PRINT(f"Failed              : {fail_count}")
    _ORIGINAL_PRINT(f"Total processing    : {batch_time:.3f} sec")
    if images:
        _ORIGINAL_PRINT(
            f"Average cycle time  : {batch_time / len(images):.3f} sec/image"
        )
    _ORIGINAL_PRINT("=" * 55)


if __name__ == "__main__":
    main()
    show_all_cropped_ply_pointclouds()
