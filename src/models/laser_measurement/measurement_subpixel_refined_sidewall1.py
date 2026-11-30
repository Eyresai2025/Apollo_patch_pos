import sys
import importlib
import json

import cv2
import numpy as np
import matplotlib.pyplot as plt
from plyfile import PlyData, PlyElement


# ============================================================
# HELPER MODULE
# ============================================================

mod = importlib.import_module("3d_63sec")

# ============================================================
# INPUT / OUTPUT PATHS
# ============================================================

PLY_PATH = (
    r"C:\Users\eyres\OneDrive - radometech.com\Desktop\Apollo\Laser\measurement\Automated_ply_calibration\Automated_ply_calibration\INPUT\ply_file\ztrak_M0006674_20260809_114856_pointcloud_fullres_binary_sapera_um.ply"
)

REFLECTANCE_PATH = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\ztrak_M0006674_20260809_130315_2d_reflectance_16bit.png"
)

DEFECT_STATS = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\defect_000_stats.json"
)

OUT_PLY = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\defect_on_reflectance_points.ply"
)

FULL_PREVIEW_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\defect_on_reflectance_full.png"
)

ZOOM_PREVIEW_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\defect_on_reflectance_zoom_2.png"
)

ROW_WIDTHS_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\xz_surface_widths_per_row.csv"
)

XZ_PROFILE_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\xz_surface_representative_profile.png"
)

XZ_ALL_ROWS_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\xz_surface_all_mask_rows.png"
)

XZ_CONTEXT_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\xz_surface_with_healthy_context.png"
)

Y_ARC_DIAGNOSTIC_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\y_arc_diagnostic.png"
)


Y_COLUMN_DIAGNOSTIC_CSV_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\y_arc_per_column.csv"
)

Y_CALIBRATION_JSON_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\y_radius_calibration.json"
)

DEPTH_RESIDUAL_MAP_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\depth_normal_residual_map.png"
)

DEPTH_HISTOGRAM_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\depth_normal_residual_histogram.png"
)

DEPTH_RING_PREVIEW_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\depth_healthy_ring_preview.png"
)

MEASUREMENT_SUMMARY_JSON_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130312_cycle_0002\01_laser_1_ztrak_2k_M0006674\output\measurement_xyz_summary.json"
)

SHOW_XZ_WINDOWS = True
SHOW_Y_DEPTH_WINDOWS = True
CONTEXT_MARGIN_COLS = 20

# Exact X lattice -> reflectance-column alignment.
# The PLY contains only valid 3D samples, so its x_min/x_max must NOT
# automatically be stretched over the complete reflectance width.
AUTO_INFER_X_OFFSET_FROM_REFLECTANCE = True
MANUAL_X_LEFT_OFFSET_COLS = None
X_ALIGNMENT_SAMPLE_COUNT = 200000
X_ALIGNMENT_MIN_CORRELATION = 0.20


MICRON_TO_MM = 0.001

# Known reference used in this validation image.
KNOWN_REFERENCE_MM = 6.0

# ============================================================
# Y / CIRCUMFERENTIAL MEASUREMENT
# ============================================================
#
# The tyre is rotating, so scan rows are angular samples.
#
# Recommended mode after running build_sidewall_radius_calibration.py:
#
#     Y_RADIUS_MODE = "calibration_map"
#
# This loads sidewall_radius_calibration.json and interpolates the local
# tyre radius independently for every ROI image column.
#
# A constant-radius manual mode is retained for diagnostics:
#
#     Y_RADIUS_MODE = "manual"
#     Y_LOCAL_RADIUS_MM = 241.696
#
# IMPORTANT:
# The calibration JSON is READ-ONLY in measurement mode. This script
# never overwrites it.
#

PROFILE_RATE_HZ = 7340.0
TYRE_RPM = 60.0

Y_RADIUS_MODE = "calibration_map"

# Permanent multi-sticker calibration created by:
#     build_sidewall_radius_calibration.py
Y_RADIUS_CALIBRATION_MAP_PATH = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001\run_20260809_130112_cycle_0001\01_laser_1_ztrak_2k_M0006674\output\sidewall_radius_calibration.json"
)

# Used only if Y_RADIUS_MODE == "manual".
Y_LOCAL_RADIUS_MM = 241.696

# Do not silently use a radius outside the calibrated sidewall range.
Y_ALLOW_CALIBRATION_EXTRAPOLATION = False

Y_SPAN_PERCENTILE = 95.0

# ============================================================
# SUB-PIXEL / SUB-SAMPLE EDGE REFINEMENT
# ============================================================
#
# The binary mask is used only as the INITIAL edge location.
# The true boundary is refined from the reflectance intensity
# transition around that mask edge.
#
# If you have the 16-bit reflectance image from the same capture,
# set SUBPIXEL_REFLECTANCE_PATH to that file for best edge precision.
# Leave it as None to use REFLECTANCE_PATH (the current 8-bit image).
#
SUBPIXEL_ENABLE = True
SUBPIXEL_REFLECTANCE_PATH = None

# Local edge-estimation parameters.
SUBPIXEL_SEARCH_RADIUS_PX = 3
SUBPIXEL_INSIDE_SAMPLES = 4
SUBPIXEL_OUTSIDE_SAMPLES = 4
SUBPIXEL_MIN_CONTRAST_FRACTION = 0.20
SUBPIXEL_MAX_SHIFT_PX = 2.0
SUBPIXEL_USE_GRADIENT_FALLBACK = True

# Do not interpolate X-Z surface distance across a very large missing
# 3D-data gap.
SUBPIXEL_MAX_SURFACE_GAP_COLS = 4

# Save edge diagnostics.
SUBPIXEL_X_ROW_CSV_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001"
    r"\run_20260809_130312_cycle_0002"
    r"\01_laser_1_ztrak_2k_M0006674"
    r"\output\subpixel_x_rows.csv"
)

SUBPIXEL_EDGE_OVERLAY_OUT = (
    r"C:\Users\eyres\Downloads\run_20260809_130112_cycle_0001"
    r"\run_20260809_130312_cycle_0002"
    r"\01_laser_1_ztrak_2k_M0006674"
    r"\output\subpixel_edge_overlay.png"
)

# ============================================================
# DEPTH / LOCAL HEALTHY-SURFACE FIT
# ============================================================
#
# Healthy points are collected from an annulus around the mask.
# The fit is done in a local physical 3D coordinate system:
#   X = real PLY X
#   Y = corrected circumferential arc using the calibrated radius
#   Z = real PLY Z
#
DEPTH_GUARD_MM = 1.0
DEPTH_RING_OUTER_MM = 5.0
DEPTH_MIN_HEALTHY_POINTS = 150
DEPTH_SIGMA_CLIP = 3.5
DEPTH_FIT_ITERATIONS = 5
DEPTH_MODEL = "quadratic"

# ============================================================
# SUB-PIXEL EDGE ESTIMATION
# ============================================================

def _collect_edge_samples(mask_line, edge_index, side, count):
    """
    Collect mask-inside or mask-outside sample indices near one edge.

    side:
        "inside_low"   -> move toward increasing index inside mask
        "inside_high"  -> move toward decreasing index inside mask
        "outside_low"  -> move toward decreasing index outside mask
        "outside_high" -> move toward increasing index outside mask
    """

    mask_line = np.asarray(mask_line, dtype=bool)
    n = len(mask_line)
    out = []

    if side == "inside_low":
        step = 1
        idx = int(edge_index)
        predicate = lambda i: mask_line[i]
    elif side == "inside_high":
        step = -1
        idx = int(edge_index)
        predicate = lambda i: mask_line[i]
    elif side == "outside_low":
        step = -1
        idx = int(edge_index) - 1
        predicate = lambda i: not mask_line[i]
    elif side == "outside_high":
        step = 1
        idx = int(edge_index) + 1
        predicate = lambda i: not mask_line[i]
    else:
        raise ValueError(f"Unknown edge sampling side: {side}")

    while 0 <= idx < n and len(out) < int(count):
        if predicate(idx):
            out.append(idx)
        else:
            # Stop when another mask region begins.
            break
        idx += step

    return np.asarray(out, dtype=np.int32)


def _parabolic_peak_offset(y_minus, y0, y_plus):
    """
    Sub-sample offset of a parabola fitted through three equally spaced
    samples around a local maximum. Result is clipped to [-0.5, 0.5].
    """

    denom = (
        float(y_minus)
        - 2.0 * float(y0)
        + float(y_plus)
    )

    if abs(denom) < 1e-12:
        return 0.0

    offset = 0.5 * (
        float(y_minus) - float(y_plus)
    ) / denom

    return float(
        np.clip(offset, -0.5, 0.5)
    )


def estimate_subpixel_edge_1d(
    signal,
    mask_line,
    edge_kind,
    search_radius_px=3,
    inside_samples=4,
    outside_samples=4,
    min_contrast_fraction=0.20,
    max_shift_px=2.0,
    use_gradient_fallback=True,
):
    """
    Refine one binary-mask edge to a fractional image coordinate.

    Parameters
    ----------
    signal:
        1-D reflectance profile.

    mask_line:
        Matching 1-D binary ROI mask.

    edge_kind:
        "low"  -> first mask sample (left edge for X, top edge for Y)
        "high" -> last mask sample  (right edge for X, bottom edge for Y)

    Method
    ------
    1. The binary mask gives the NOMINAL edge.
    2. Estimate robust inside and outside reflectance levels.
    3. Use the 50% intensity crossing:
           threshold = (inside + outside) / 2
    4. Linearly interpolate between the two image samples surrounding
       that crossing.
    5. If no clean threshold crossing exists, optionally fall back to a
       parabolically refined local gradient peak.

    This means the returned edge can be, for example:

        232.18 pixels

    rather than being forced to:
        232.0  (sample centre)
    or:
        231.5  (fixed half-cell assumption)

    Returns
    -------
    dict or None
    """

    signal = np.asarray(signal, dtype=np.float64)
    mask_line = np.asarray(mask_line, dtype=bool)

    active = np.flatnonzero(mask_line)

    if active.size == 0:
        return None

    if edge_kind == "low":
        edge_idx = int(active[0])
        nominal_boundary = float(edge_idx) - 0.5

        inside_idx = _collect_edge_samples(
            mask_line,
            edge_idx,
            "inside_low",
            inside_samples,
        )

        outside_idx = _collect_edge_samples(
            mask_line,
            edge_idx,
            "outside_low",
            outside_samples,
        )

        expected_gradient_sign_factor = +1.0

    elif edge_kind == "high":
        edge_idx = int(active[-1])
        nominal_boundary = float(edge_idx) + 0.5

        inside_idx = _collect_edge_samples(
            mask_line,
            edge_idx,
            "inside_high",
            inside_samples,
        )

        outside_idx = _collect_edge_samples(
            mask_line,
            edge_idx,
            "outside_high",
            outside_samples,
        )

        expected_gradient_sign_factor = -1.0

    else:
        raise ValueError(
            "edge_kind must be 'low' or 'high'."
        )

    if (
        inside_idx.size < 1
        or outside_idx.size < 1
    ):
        return None

    inside_values = signal[inside_idx]
    outside_values = signal[outside_idx]

    finite_inside = inside_values[
        np.isfinite(inside_values)
    ]
    finite_outside = outside_values[
        np.isfinite(outside_values)
    ]

    if (
        finite_inside.size == 0
        or finite_outside.size == 0
    ):
        return None

    inside_level = float(
        np.median(finite_inside)
    )

    outside_level = float(
        np.median(finite_outside)
    )

    threshold = 0.5 * (
        inside_level
        + outside_level
    )

    contrast = abs(
        inside_level
        - outside_level
    )

    lo = max(
        0,
        int(
            np.floor(
                nominal_boundary
                - search_radius_px
                - outside_samples
            )
        ),
    )

    hi = min(
        len(signal) - 1,
        int(
            np.ceil(
                nominal_boundary
                + search_radius_px
                + inside_samples
            )
        ),
    )

    local_values = signal[
        lo : hi + 1
    ]

    local_values = local_values[
        np.isfinite(local_values)
    ]

    if local_values.size < 2:
        return None

    local_low = float(
        np.percentile(
            local_values,
            5,
        )
    )

    local_high = float(
        np.percentile(
            local_values,
            95,
        )
    )

    local_range = max(
        local_high - local_low,
        1e-12,
    )

    contrast_fraction = (
        contrast / local_range
    )

    if (
        contrast_fraction
        < float(
            min_contrast_fraction
        )
    ):
        return None

    # Expected transition sign while moving in increasing index.
    # For a low edge: outside -> inside.
    # For a high edge: inside -> outside.
    inside_minus_outside = (
        inside_level
        - outside_level
    )

    expected_sign = np.sign(
        inside_minus_outside
        * expected_gradient_sign_factor
    )

    pair_lo = max(
        0,
        int(
            np.floor(
                nominal_boundary
                - search_radius_px
            )
        ),
    )

    pair_hi = min(
        len(signal) - 2,
        int(
            np.ceil(
                nominal_boundary
                + search_radius_px
            )
        ),
    )

    candidates = []

    for k in range(
        pair_lo,
        pair_hi + 1,
    ):
        a = float(signal[k])
        b = float(signal[k + 1])

        if not (
            np.isfinite(a)
            and np.isfinite(b)
        ):
            continue

        delta = b - a

        if abs(delta) < 1e-12:
            continue

        # Reject a strong transition with the wrong polarity.
        if (
            expected_sign != 0
            and np.sign(delta)
            != expected_sign
        ):
            continue

        da = a - threshold
        db = b - threshold

        if da == 0.0:
            edge_pos = float(k)
        elif db == 0.0:
            edge_pos = float(k + 1)
        elif da * db > 0.0:
            continue
        else:
            fraction = (
                threshold - a
            ) / delta

            if not (
                0.0
                <= fraction
                <= 1.0
            ):
                continue

            edge_pos = (
                float(k)
                + float(fraction)
            )

        shift = (
            edge_pos
            - nominal_boundary
        )

        if abs(shift) > float(
            max_shift_px
        ):
            continue

        candidates.append(
            (
                abs(shift),
                -abs(delta),
                edge_pos,
                k,
            )
        )

    if candidates:
        candidates.sort()

        _, _, edge_pos, pair_index = (
            candidates[0]
        )

        method = "intensity_midpoint"

    elif use_gradient_fallback:

        gradients = np.abs(
            np.diff(signal)
        )

        valid_pairs = np.arange(
            pair_lo,
            pair_hi + 1,
            dtype=np.int32,
        )

        if valid_pairs.size == 0:
            return None

        pair_gradient = gradients[
            valid_pairs
        ]

        if not np.any(
            np.isfinite(
                pair_gradient
            )
        ):
            return None

        best_local = int(
            np.nanargmax(
                pair_gradient
            )
        )

        pair_index = int(
            valid_pairs[
                best_local
            ]
        )

        base_edge = (
            float(pair_index)
            + 0.5
        )

        gradient_offset = 0.0

        if (
            1 <= pair_index
            < len(gradients) - 1
        ):
            gradient_offset = (
                _parabolic_peak_offset(
                    gradients[
                        pair_index - 1
                    ],
                    gradients[
                        pair_index
                    ],
                    gradients[
                        pair_index + 1
                    ],
                )
            )

        edge_pos = (
            base_edge
            + gradient_offset
        )

        if abs(
            edge_pos
            - nominal_boundary
        ) > float(
            max_shift_px
        ):
            return None

        method = "gradient_peak"

    else:
        return None

    # Local noise estimate for diagnostics.
    pooled = np.concatenate(
        (
            finite_inside,
            finite_outside,
        )
    )

    pooled_median = float(
        np.median(
            pooled
        )
    )

    mad = float(
        np.median(
            np.abs(
                pooled
                - pooled_median
            )
        )
    )

    robust_noise = max(
        1.4826 * mad,
        1e-9,
    )

    confidence = (
        contrast
        / robust_noise
    )

    return {
        "edge_position_px": float(
            edge_pos
        ),
        "nominal_boundary_px": float(
            nominal_boundary
        ),
        "shift_px": float(
            edge_pos
            - nominal_boundary
        ),
        "edge_index": int(
            edge_idx
        ),
        "inside_level": float(
            inside_level
        ),
        "outside_level": float(
            outside_level
        ),
        "threshold": float(
            threshold
        ),
        "contrast": float(
            contrast
        ),
        "contrast_fraction": float(
            contrast_fraction
        ),
        "confidence": float(
            confidence
        ),
        "method": method,
        "pair_index": int(
            pair_index
        ),
    }


def _interp_cumulative_surface_at_column(
    query_col,
    cols,
    cumulative_mm,
    max_gap_cols=4,
):
    """
    Interpolate cumulative X-Z surface distance at a FRACTIONAL image
    column. This turns a sub-pixel edge coordinate into a physical
    surface-distance coordinate.
    """

    cols = np.asarray(
        cols,
        dtype=np.float64,
    )

    cumulative_mm = np.asarray(
        cumulative_mm,
        dtype=np.float64,
    )

    if (
        len(cols) < 2
        or query_col
        < float(cols[0])
        or query_col
        > float(cols[-1])
    ):
        return np.nan

    idx = int(
        np.searchsorted(
            cols,
            query_col,
            side="left",
        )
    )

    if (
        idx < len(cols)
        and abs(
            float(cols[idx])
            - float(query_col)
        ) < 1e-12
    ):
        return float(
            cumulative_mm[idx]
        )

    if idx <= 0 or idx >= len(cols):
        return np.nan

    c0 = float(
        cols[
            idx - 1
        ]
    )

    c1 = float(
        cols[
            idx
        ]
    )

    if (
        c1 - c0
        > float(
            max_gap_cols
        )
    ):
        return np.nan

    s0 = float(
        cumulative_mm[
            idx - 1
        ]
    )

    s1 = float(
        cumulative_mm[
            idx
        ]
    )

    t = (
        float(query_col) - c0
    ) / (
        c1 - c0
    )

    return float(
        s0
        + t
        * (s1 - s0)
    )


def _interp_row_xz_point_at_column(
    query_col,
    row_pts_um,
    row_cols,
    max_gap_cols=4,
):
    """
    Interpolate one X-Z point on the measured laser profile at a
    fractional image-column coordinate.
    """

    row_pts_um, row_cols = (
        _unique_points_by_image_col(
            row_pts_um,
            row_cols,
        )
    )

    order = np.argsort(
        row_cols
    )

    row_cols = row_cols[
        order
    ].astype(np.float64)

    row_pts_um = row_pts_um[
        order
    ].astype(np.float64)

    if (
        len(row_cols) < 2
        or query_col
        < row_cols[0]
        or query_col
        > row_cols[-1]
    ):
        return None

    idx = int(
        np.searchsorted(
            row_cols,
            query_col,
            side="left",
        )
    )

    if (
        idx < len(row_cols)
        and abs(
            row_cols[idx]
            - query_col
        ) < 1e-12
    ):
        return row_pts_um[
            idx
        ]

    if idx <= 0 or idx >= len(row_cols):
        return None

    c0 = float(
        row_cols[
            idx - 1
        ]
    )

    c1 = float(
        row_cols[
            idx
        ]
    )

    if (
        c1 - c0
        > float(
            max_gap_cols
        )
    ):
        return None

    t = (
        float(query_col)
        - c0
    ) / (
        c1 - c0
    )

    return (
        row_pts_um[
            idx - 1
        ]
        + t
        * (
            row_pts_um[idx]
            - row_pts_um[
                idx - 1
            ]
        )
    )


# ============================================================
# Y / CIRCUMFERENTIAL ARC MEASUREMENT
# ============================================================

def load_sidewall_radius_calibration(
    calibration_json_path,
):
    """
    Load the permanent multi-sticker local-radius calibration.

    Expected structure:
        points:
            center_col
            center_x_mm
            local_radius_mm

    Calibration points are sorted again here rather than trusting file
    order.
    """

    path = str(calibration_json_path)

    if not path:
        raise ValueError(
            "Y_RADIUS_CALIBRATION_MAP_PATH is empty."
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    points = data.get(
        "points",
        [],
    )

    if len(points) < 2:
        raise RuntimeError(
            "Sidewall radius calibration must contain "
            "at least two points."
        )

    clean = []

    for p in points:
        try:
            x_mm = float(
                p["center_x_mm"]
            )
            col = float(
                p["center_col"]
            )
            radius_mm = float(
                p["local_radius_mm"]
            )
        except Exception as exc:
            raise RuntimeError(
                "Invalid point in sidewall radius calibration JSON."
            ) from exc

        if not (
            np.isfinite(x_mm)
            and np.isfinite(col)
            and np.isfinite(radius_mm)
            and radius_mm > 0
        ):
            raise RuntimeError(
                "Calibration contains a non-finite or invalid "
                "X/radius value."
            )

        clean.append(
            {
                "defect_id": p.get(
                    "defect_id",
                    "",
                ),
                "center_x_mm": x_mm,
                "center_col": col,
                "local_radius_mm": radius_mm,
                "selected_boundary_cells": p.get(
                    "selected_boundary_cells",
                    None,
                ),
            }
        )

    clean.sort(
        key=lambda p: p[
            "center_x_mm"
        ]
    )

    x_values = np.asarray(
        [
            p["center_x_mm"]
            for p in clean
        ],
        dtype=np.float64,
    )

    radius_values = np.asarray(
        [
            p["local_radius_mm"]
            for p in clean
        ],
        dtype=np.float64,
    )

    if np.any(
        np.diff(x_values) <= 0
    ):
        raise RuntimeError(
            "Calibration physical X positions must be unique "
            "and strictly increasing."
        )

    data["_sorted_points"] = clean
    data["_x_values_mm"] = x_values
    data["_radius_values_mm"] = radius_values

    return data


def interpolate_radius_from_calibration(
    physical_x_mm,
    calibration,
    allow_extrapolation=False,
):
    """
    Piecewise-linear interpolation of local rotational radius as a
    function of physical sidewall X.

    High-order polynomial extrapolation is intentionally avoided.
    """

    x = float(
        physical_x_mm
    )

    x_values = calibration[
        "_x_values_mm"
    ]
    radius_values = calibration[
        "_radius_values_mm"
    ]

    x_min = float(
        x_values[0]
    )
    x_max = float(
        x_values[-1]
    )

    if (
        x < x_min
        or x > x_max
    ):
        if not allow_extrapolation:
            raise RuntimeError(
                "ROI extends outside the calibrated sidewall X range. "
                f"X={x:.4f} mm, "
                f"calibrated=[{x_min:.4f}, {x_max:.4f}] mm. "
                "Select an ROI inside the calibrated range or add "
                "calibration stickers farther toward that side."
            )

        # Controlled linear extrapolation using the nearest two
        # calibration points.
        if x < x_min:
            x0, x1 = (
                float(x_values[0]),
                float(x_values[1]),
            )
            r0, r1 = (
                float(radius_values[0]),
                float(radius_values[1]),
            )
        else:
            x0, x1 = (
                float(x_values[-2]),
                float(x_values[-1]),
            )
            r0, r1 = (
                float(radius_values[-2]),
                float(radius_values[-1]),
            )

        t = (
            (x - x0)
            / (x1 - x0)
        )

        return float(
            r0 + t * (r1 - r0)
        )

    return float(
        np.interp(
            x,
            x_values,
            radius_values,
        )
    )


def build_image_column_x_lookup(
    image_width,
    x_min_um,
    x_step_um,
    left_offset_cols,
    x_direction,
    grid_positions,
):
    """
    Build reflectance-image-column -> physical PLY X (mm).

    This uses the already-verified exact X lattice mapping, so no PLY
    min/max stretching is introduced.
    """

    lookup = np.full(
        int(image_width),
        np.nan,
        dtype=np.float64,
    )

    for image_col in range(
        int(image_width)
    ):

        if int(x_direction) == 1:
            physical_col = (
                image_col
            )
        else:
            physical_col = (
                image_width - 1
                - image_col
            )

        lattice_col = (
            physical_col
            - int(left_offset_cols)
        )

        if (
            lattice_col < 0
            or lattice_col
            >= int(grid_positions)
        ):
            continue

        x_um = (
            float(x_min_um)
            + float(lattice_col)
            * float(x_step_um)
        )

        lookup[image_col] = (
            x_um * MICRON_TO_MM
        )

    return lookup


def measure_y_arc(
    mask_bool,
    reflectance_edge_img,
    profile_rate_hz,
    tyre_rpm,
    ply_y_step_mm,
    percentile=95.0,
    radius_mode="calibration_map",
    calibration_json_path=None,
    column_x_mm_lookup=None,
    manual_radius_mm=None,
    allow_extrapolation=False,
):
    """
    Measure ROI extent in the circumferential Y direction using
    SUB-PIXEL top and bottom boundaries.

    For each ROI image column:

        top_edge_row    = fractional reflectance edge
        bottom_edge_row = fractional reflectance edge

        angular_span_profiles
            = bottom_edge_row - top_edge_row

        Y_arc
            = angular_span_profiles
              * delta_theta
              * R(X_column)

    This replaces the old discrete choices:

        center intervals = r1 - r0
        full cells       = r1 - r0 + 1

    with a continuous, data-driven profile span.
    """

    if profile_rate_hz <= 0:
        raise ValueError(
            "PROFILE_RATE_HZ must be > 0."
        )

    if tyre_rpm <= 0:
        raise ValueError(
            "TYRE_RPM must be > 0."
        )

    rev_per_sec = (
        float(tyre_rpm)
        / 60.0
    )

    profiles_per_revolution = (
        float(profile_rate_hz)
        / rev_per_sec
    )

    delta_theta_rad = (
        2.0
        * np.pi
        * rev_per_sec
        / float(
            profile_rate_hz
        )
    )

    delta_theta_deg = float(
        np.degrees(
            delta_theta_rad
        )
    )

    ys, xs = np.where(
        mask_bool
    )

    if len(xs) == 0:
        raise RuntimeError(
            "Cannot measure Y: mask is empty."
        )

    radius_mode = str(
        radius_mode
    ).strip().lower()

    calibration = None

    if radius_mode == "calibration_map":

        if column_x_mm_lookup is None:
            raise ValueError(
                "column_x_mm_lookup is required "
                "for Y_RADIUS_MODE='calibration_map'."
            )

        calibration = (
            load_sidewall_radius_calibration(
                calibration_json_path
            )
        )

    elif radius_mode == "manual":

        if (
            manual_radius_mm is None
            or float(
                manual_radius_mm
            ) <= 0
        ):
            raise ValueError(
                "Set Y_LOCAL_RADIUS_MM to a positive value "
                "when Y_RADIUS_MODE='manual'."
            )

    else:
        raise ValueError(
            "Y_RADIUS_MODE must be either "
            "'calibration_map' or 'manual'."
        )

    rows_out = []

    for col in np.unique(xs):

        col = int(col)

        mask_line = (
            mask_bool[
                :,
                col,
            ]
        )

        active_rows = np.flatnonzero(
            mask_line
        )

        if active_rows.size < 2:
            continue

        r0 = int(
            active_rows[0]
        )

        r1 = int(
            active_rows[-1]
        )

        center_intervals = float(
            r1 - r0
        )

        full_cells = float(
            r1 - r0 + 1
        )

        signal = (
            reflectance_edge_img[
                :,
                col,
            ]
        )

        top_edge = estimate_subpixel_edge_1d(
            signal=signal,
            mask_line=mask_line,
            edge_kind="low",
            search_radius_px=SUBPIXEL_SEARCH_RADIUS_PX,
            inside_samples=SUBPIXEL_INSIDE_SAMPLES,
            outside_samples=SUBPIXEL_OUTSIDE_SAMPLES,
            min_contrast_fraction=SUBPIXEL_MIN_CONTRAST_FRACTION,
            max_shift_px=SUBPIXEL_MAX_SHIFT_PX,
            use_gradient_fallback=SUBPIXEL_USE_GRADIENT_FALLBACK,
        )

        bottom_edge = estimate_subpixel_edge_1d(
            signal=signal,
            mask_line=mask_line,
            edge_kind="high",
            search_radius_px=SUBPIXEL_SEARCH_RADIUS_PX,
            inside_samples=SUBPIXEL_INSIDE_SAMPLES,
            outside_samples=SUBPIXEL_OUTSIDE_SAMPLES,
            min_contrast_fraction=SUBPIXEL_MIN_CONTRAST_FRACTION,
            max_shift_px=SUBPIXEL_MAX_SHIFT_PX,
            use_gradient_fallback=SUBPIXEL_USE_GRADIENT_FALLBACK,
        )

        if (
            top_edge is None
            or bottom_edge is None
        ):
            continue

        top_row_subpx = float(
            top_edge[
                "edge_position_px"
            ]
        )

        bottom_row_subpx = float(
            bottom_edge[
                "edge_position_px"
            ]
        )

        subpixel_span_profiles = (
            bottom_row_subpx
            - top_row_subpx
        )

        if subpixel_span_profiles <= 0:
            continue

        if (
            column_x_mm_lookup is not None
            and 0 <= col
            < len(
                column_x_mm_lookup
            )
        ):
            physical_x_mm = float(
                column_x_mm_lookup[
                    col
                ]
            )
        else:
            physical_x_mm = np.nan

        if radius_mode == "calibration_map":

            if not np.isfinite(
                physical_x_mm
            ):
                raise RuntimeError(
                    "ROI column has no valid physical X mapping: "
                    f"column={col}"
                )

            local_radius_mm = (
                interpolate_radius_from_calibration(
                    physical_x_mm=(
                        physical_x_mm
                    ),
                    calibration=calibration,
                    allow_extrapolation=(
                        allow_extrapolation
                    ),
                )
            )

        else:
            local_radius_mm = float(
                manual_radius_mm
            )

        local_pitch_mm = (
            local_radius_mm
            * delta_theta_rad
        )

        center_arc_mm = (
            center_intervals
            * local_pitch_mm
        )

        full_cell_arc_mm = (
            full_cells
            * local_pitch_mm
        )

        subpixel_arc_mm = (
            subpixel_span_profiles
            * local_pitch_mm
        )

        rows_out.append(
            (
                float(col),                       # 0
                float(physical_x_mm),             # 1
                float(center_intervals),          # 2
                float(full_cells),                # 3
                float(local_radius_mm),           # 4
                float(local_pitch_mm),            # 5
                float(center_arc_mm),             # 6
                float(full_cell_arc_mm),          # 7
                float(top_row_subpx),             # 8
                float(bottom_row_subpx),          # 9
                float(subpixel_span_profiles),    # 10
                float(subpixel_arc_mm),           # 11
                float(top_edge["confidence"]),    # 12
                float(bottom_edge["confidence"]), # 13
                float(top_edge["shift_px"]),      # 14
                float(bottom_edge["shift_px"]),   # 15
            )
        )

    if not rows_out:
        raise RuntimeError(
            "Could not obtain reliable sub-pixel Y measurements."
        )

    column_results = np.asarray(
        rows_out,
        dtype=np.float64,
    )

    center_intervals_values = (
        column_results[
            :,
            2,
        ]
    )

    full_cells_values = (
        column_results[
            :,
            3,
        ]
    )

    radius_values = (
        column_results[
            :,
            4,
        ]
    )

    pitch_values = (
        column_results[
            :,
            5,
        ]
    )

    center_arc_values = (
        column_results[
            :,
            6,
        ]
    )

    full_cell_arc_values = (
        column_results[
            :,
            7,
        ]
    )

    subpixel_span_values = (
        column_results[
            :,
            10,
        ]
    )

    subpixel_arc_values = (
        column_results[
            :,
            11,
        ]
    )

    selected_center_intervals = float(
        np.percentile(
            center_intervals_values,
            percentile,
        )
    )

    selected_full_cells = float(
        np.percentile(
            full_cells_values,
            percentile,
        )
    )

    selected_subpixel_span = float(
        np.percentile(
            subpixel_span_values,
            percentile,
        )
    )

    selected_center_arc_mm = float(
        np.percentile(
            center_arc_values,
            percentile,
        )
    )

    selected_full_cell_arc_mm = float(
        np.percentile(
            full_cell_arc_values,
            percentile,
        )
    )

    selected_subpixel_arc_mm = float(
        np.percentile(
            subpixel_arc_values,
            percentile,
        )
    )

    representative_radius_mm = float(
        np.median(
            radius_values
        )
    )

    representative_pitch_mm = float(
        np.median(
            pitch_values
        )
    )

    ply_reference_radius_mm = (
        float(
            ply_y_step_mm
        )
        / delta_theta_rad
        if delta_theta_rad > 0
        else np.nan
    )

    result = {
        "profile_rate_hz": float(
            profile_rate_hz
        ),
        "tyre_rpm": float(
            tyre_rpm
        ),
        "rev_per_sec": float(
            rev_per_sec
        ),
        "profiles_per_revolution": float(
            profiles_per_revolution
        ),
        "angular_step_rad_per_profile": float(
            delta_theta_rad
        ),
        "angular_step_deg_per_profile": float(
            delta_theta_deg
        ),
        "percentile": float(
            percentile
        ),
        "radius_mode": radius_mode,
        "radius_source": (
            "sidewall_radius_calibration_map"
            if radius_mode
            == "calibration_map"
            else "manual_constant_radius"
        ),
        "calibration_json_path": (
            str(
                calibration_json_path
            )
            if radius_mode
            == "calibration_map"
            else None
        ),

        # Legacy diagnostics.
        "selected_center_intervals": float(
            selected_center_intervals
        ),
        "selected_boundary_cells": float(
            selected_full_cells
        ),
        "center_arc_mm": float(
            selected_center_arc_mm
        ),
        "full_cell_arc_mm": float(
            selected_full_cell_arc_mm
        ),

        # NEW final Y measurement.
        "selected_subpixel_span_profiles": float(
            selected_subpixel_span
        ),
        "subpixel_arc_mm": float(
            selected_subpixel_arc_mm
        ),

        # Keep this key for compatibility with the rest of the script.
        # It now means the refined sub-pixel result.
        "boundary_arc_mm": float(
            selected_subpixel_arc_mm
        ),

        "local_radius_mm": float(
            representative_radius_mm
        ),
        "radius_min_mm": float(
            np.min(
                radius_values
            )
        ),
        "radius_max_mm": float(
            np.max(
                radius_values
            )
        ),
        "radius_median_mm": float(
            representative_radius_mm
        ),
        "local_pitch_mm_per_profile": float(
            representative_pitch_mm
        ),
        "local_pitch_min_mm_per_profile": float(
            np.min(
                pitch_values
            )
        ),
        "local_pitch_max_mm_per_profile": float(
            np.max(
                pitch_values
            )
        ),
        "median_top_edge_confidence": float(
            np.median(
                column_results[
                    :,
                    12,
                ]
            )
        ),
        "median_bottom_edge_confidence": float(
            np.median(
                column_results[
                    :,
                    13,
                ]
            )
        ),
        "roi_physical_x_min_mm": (
            float(
                np.nanmin(
                    column_results[
                        :,
                        1,
                    ]
                )
            )
            if np.any(
                np.isfinite(
                    column_results[
                        :,
                        1,
                    ]
                )
            )
            else None
        ),
        "roi_physical_x_max_mm": (
            float(
                np.nanmax(
                    column_results[
                        :,
                        1,
                    ]
                )
            )
            if np.any(
                np.isfinite(
                    column_results[
                        :,
                        1,
                    ]
                )
            )
            else None
        ),
        "ply_y_step_mm": float(
            ply_y_step_mm
        ),
        "ply_reference_radius_mm": float(
            ply_reference_radius_mm
        ),
        "ply_boundary_span_mm": float(
            selected_full_cells
            * float(
                ply_y_step_mm
            )
        ),
    }

    if calibration is not None:
        result[
            "calibration_point_count"
        ] = int(
            len(
                calibration[
                    "_sorted_points"
                ]
            )
        )

        result[
            "calibrated_x_range_mm"
        ] = [
            float(
                calibration[
                    "_x_values_mm"
                ][0]
            ),
            float(
                calibration[
                    "_x_values_mm"
                ][-1]
            ),
        ]

    return (
        result,
        column_results,
    )

def visualize_y_arc(
    column_results,
    y_result,
    output_path,
    show_window=True,
):
    """
    Visualize position-aware Y measurement.

    Left axis:
        boundary-to-boundary physical Y arc

    Right axis:
        interpolated local rotational radius
    """

    if (
        column_results is None
        or len(
            column_results
        ) == 0
    ):
        return

    cols = (
        column_results[:, 0]
    )

    physical_x = (
        column_results[:, 1]
    )

    radius_mm = (
        column_results[:, 4]
    )

    boundary_arc = (
        column_results[:, 11]
    )

    fig = plt.figure(
        figsize=(11, 6)
    )

    ax = fig.add_subplot(
        111
    )

    line1 = ax.plot(
        cols,
        boundary_arc,
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Sub-pixel physical Y arc",
    )

    ax.axhline(
        y_result[
            "boundary_arc_mm"
        ],
        linestyle="--",
        linewidth=1.2,
        label=(
            f"{y_result['percentile']:.0f}th percentile "
            f"Y = "
            f"{y_result['boundary_arc_mm']:.4f} mm"
        ),
    )

    ax.set_title(
        "Circumferential Y arc with sub-pixel edges + local radius"
    )

    ax.set_xlabel(
        "Reflectance image column"
    )

    ax.set_ylabel(
        "Sub-pixel edge-to-edge Y arc (mm)"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax2 = ax.twinx()

    line2 = ax2.plot(
        cols,
        radius_mm,
        linestyle=":",
        linewidth=1.5,
        label="Interpolated local radius",
    )

    ax2.set_ylabel(
        "Local rotational radius (mm)"
    )

    handles = (
        line1
        + line2
    )

    labels = [
        h.get_label()
        for h in handles
    ]

    ax.legend(
        handles,
        labels,
        loc="lower left",
    )

    x_min_text = y_result.get(
        "roi_physical_x_min_mm",
        None,
    )
    x_max_text = y_result.get(
        "roi_physical_x_max_mm",
        None,
    )

    ax.text(
        0.02,
        0.98,
        (
            f"Mode: {y_result['radius_mode']}\n"
            f"Profile rate: "
            f"{y_result['profile_rate_hz']:.3f} Hz\n"
            f"Tyre speed: "
            f"{y_result['tyre_rpm']:.3f} RPM\n"
            f"Angular step/profile: "
            f"{y_result['angular_step_deg_per_profile']:.6f} deg\n"
            f"ROI X range: "
            f"{x_min_text:.3f} .. {x_max_text:.3f} mm\n"
            f"Radius range in ROI: "
            f"{y_result['radius_min_mm']:.3f} .. "
            f"{y_result['radius_max_mm']:.3f} mm\n"
            f"Median local pitch: "
            f"{y_result['local_pitch_mm_per_profile']:.6f} mm/profile"
        ),
        transform=ax.transAxes,
        va="top",
        bbox=dict(
            boxstyle="round",
            alpha=0.85,
        ),
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    print(
        f"Saved Y arc diagnostic: "
        f"{output_path}"
    )

    if show_window:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# DEPTH / LOCAL SURFACE NORMAL MEASUREMENT
# ============================================================

def _physical_ellipse_kernel(
    radius_mm,
    x_pitch_mm,
    y_pitch_mm,
):
    """
    Build an elliptical morphology kernel whose approximate radii
    correspond to physical millimetres in X and Y.
    """

    radius_mm = float(radius_mm)

    if radius_mm <= 0:
        return np.ones((1, 1), dtype=np.uint8)

    rx = max(
        1,
        int(np.ceil(radius_mm / max(x_pitch_mm, 1e-9))),
    )

    ry = max(
        1,
        int(np.ceil(radius_mm / max(y_pitch_mm, 1e-9))),
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            2 * rx + 1,
            2 * ry + 1,
        ),
    )

    return kernel


def build_healthy_depth_ring(
    mask_bool,
    x_surface_pitch_mm,
    y_local_pitch_mm,
    guard_mm,
    outer_mm,
):
    """
    Create a healthy annulus around the ROI.

    Pixels immediately beside the ROI are excluded by guard_mm.
    Points between guard_mm and outer_mm are used to estimate the
    underlying tyre surface.
    """

    if outer_mm <= guard_mm:
        raise ValueError(
            "DEPTH_RING_OUTER_MM must be greater than DEPTH_GUARD_MM."
        )

    mask_u8 = mask_bool.astype(np.uint8)

    guard_kernel = _physical_ellipse_kernel(
        guard_mm,
        x_surface_pitch_mm,
        y_local_pitch_mm,
    )

    outer_kernel = _physical_ellipse_kernel(
        outer_mm,
        x_surface_pitch_mm,
        y_local_pitch_mm,
    )

    guard_dilated = cv2.dilate(
        mask_u8,
        guard_kernel,
        iterations=1,
    ) > 0

    outer_dilated = cv2.dilate(
        mask_u8,
        outer_kernel,
        iterations=1,
    ) > 0

    ring = outer_dilated & (~guard_dilated)

    return ring, guard_dilated, outer_dilated


def _build_local_physical_points(
    pts_um,
    image_rows,
    row_origin,
    local_y_pitch_mm,
):
    """
    Convert PLY XYZ to a locally physical XYZ coordinate system.

    X and Z come directly from the PLY.
    Y is reconstructed from image-row angular sampling using the
    calibrated local circumferential pitch.
    """

    pts_um = np.asarray(
        pts_um,
        dtype=np.float64,
    )

    image_rows = np.asarray(
        image_rows,
        dtype=np.float64,
    )

    out = np.empty(
        (len(pts_um), 3),
        dtype=np.float64,
    )

    out[:, 0] = (
        pts_um[:, 0]
        * MICRON_TO_MM
    )

    out[:, 1] = (
        image_rows - float(row_origin)
    ) * float(local_y_pitch_mm)

    out[:, 2] = (
        pts_um[:, 2]
        * MICRON_TO_MM
    )

    return out


def _quadratic_design_matrix(u, v):
    return np.column_stack(
        (
            np.ones_like(u),
            u,
            v,
            u * u,
            u * v,
            v * v,
        )
    )


def _fit_quadratic_surface_robust(
    u,
    v,
    w,
    sigma_clip=3.5,
    iterations=5,
    min_points=100,
):
    """
    Robustly fit:
        w = a + b*u + c*v + d*u^2 + e*u*v + f*v^2
    using iterative MAD clipping.
    """

    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)

    A = _quadratic_design_matrix(u, v)

    keep = (
        np.isfinite(u)
        & np.isfinite(v)
        & np.isfinite(w)
    )

    if np.count_nonzero(keep) < min_points:
        raise RuntimeError(
            "Too few healthy points for quadratic surface fit: "
            f"{np.count_nonzero(keep)}"
        )

    coeff = None

    for _ in range(int(iterations)):

        if np.count_nonzero(keep) < min_points:
            break

        coeff, *_ = np.linalg.lstsq(
            A[keep],
            w[keep],
            rcond=None,
        )

        predicted = A @ coeff
        residual = w - predicted

        center = float(
            np.median(
                residual[keep]
            )
        )

        mad = float(
            np.median(
                np.abs(
                    residual[keep] - center
                )
            )
        )

        sigma = 1.4826 * mad

        if sigma < 1e-8:
            break

        new_keep = (
            keep
            & (
                np.abs(
                    residual - center
                )
                <= float(sigma_clip) * sigma
            )
        )

        if np.array_equal(
            new_keep,
            keep,
        ):
            break

        keep = new_keep

    coeff, *_ = np.linalg.lstsq(
        A[keep],
        w[keep],
        rcond=None,
    )

    predicted = A @ coeff
    residual = w - predicted

    return coeff, keep, residual


def measure_depth_normal_to_surface(
    all_pts_um,
    all_rows,
    all_cols,
    defect_selector,
    healthy_ring_mask,
    local_y_pitch_mm,
    min_healthy_points=150,
    sigma_clip=3.5,
    fit_iterations=5,
):
    """
    Measure ROI displacement NORMAL to the local tyre surface.

    Procedure:
      1. Use healthy 3D points from an annulus around the ROI.
      2. Build physical X/Y/Z coordinates.
      3. Estimate a local tangent frame with PCA.
      4. Fit a quadratic healthy surface in local U/V/W coordinates.
      5. Evaluate ROI residuals along local W (surface normal).

    Positive residual is in the fitted normal direction. The normal is
    oriented so that it has a positive global-Z component.
    """

    all_pts_um = np.asarray(all_pts_um)
    all_rows = np.asarray(all_rows)
    all_cols = np.asarray(all_cols)

    valid_image = (
        (all_rows >= 0)
        & (all_rows < healthy_ring_mask.shape[0])
        & (all_cols >= 0)
        & (all_cols < healthy_ring_mask.shape[1])
    )

    healthy_selector = np.zeros(
        len(all_pts_um),
        dtype=bool,
    )

    healthy_selector[valid_image] = (
        healthy_ring_mask[
            all_rows[valid_image],
            all_cols[valid_image],
        ]
    )

    healthy_selector &= ~defect_selector

    healthy_count = int(
        np.count_nonzero(
            healthy_selector
        )
    )

    defect_count = int(
        np.count_nonzero(
            defect_selector
        )
    )

    if healthy_count < int(min_healthy_points):
        raise RuntimeError(
            "Not enough healthy ring points for depth fit. "
            f"healthy_points={healthy_count}, "
            f"minimum={min_healthy_points}"
        )

    if defect_count == 0:
        raise RuntimeError(
            "No defect points available for depth measurement."
        )

    defect_rows_local = all_rows[
        defect_selector
    ]

    row_origin = float(
        np.median(
            defect_rows_local
        )
    )

    healthy_xyz = _build_local_physical_points(
        pts_um=all_pts_um[
            healthy_selector
        ],
        image_rows=all_rows[
            healthy_selector
        ],
        row_origin=row_origin,
        local_y_pitch_mm=local_y_pitch_mm,
    )

    defect_xyz = _build_local_physical_points(
        pts_um=all_pts_um[
            defect_selector
        ],
        image_rows=all_rows[
            defect_selector
        ],
        row_origin=row_origin,
        local_y_pitch_mm=local_y_pitch_mm,
    )

    # Robust-ish origin for local frame.
    origin = np.median(
        healthy_xyz,
        axis=0,
    )

    centered = healthy_xyz - origin

    # PCA/SVD tangent plane.
    _, _, vt = np.linalg.svd(
        centered,
        full_matrices=False,
    )

    u_axis = vt[0].astype(np.float64)
    normal = vt[-1].astype(np.float64)

    # Fix normal sign for repeatability.
    if normal[2] < 0:
        normal *= -1.0

    u_axis /= np.linalg.norm(u_axis)
    normal /= np.linalg.norm(normal)

    v_axis = np.cross(
        normal,
        u_axis,
    )

    v_axis /= np.linalg.norm(
        v_axis
    )

    # Prefer V to point roughly in positive reconstructed Y.
    if v_axis[1] < 0:
        v_axis *= -1.0

    # Rebuild U for a clean orthogonal right-handed frame.
    u_axis = np.cross(
        v_axis,
        normal,
    )

    u_axis /= np.linalg.norm(
        u_axis
    )

    def to_local(points):
        c = points - origin

        return np.column_stack(
            (
                c @ u_axis,
                c @ v_axis,
                c @ normal,
            )
        )

    healthy_local = to_local(
        healthy_xyz
    )

    defect_local = to_local(
        defect_xyz
    )

    hu = healthy_local[:, 0]
    hv = healthy_local[:, 1]
    hw = healthy_local[:, 2]

    coeff, inlier_keep, healthy_residual = (
        _fit_quadratic_surface_robust(
            hu,
            hv,
            hw,
            sigma_clip=sigma_clip,
            iterations=fit_iterations,
            min_points=min_healthy_points,
        )
    )

    du = defect_local[:, 0]
    dv = defect_local[:, 1]
    dw = defect_local[:, 2]

    defect_pred = (
        _quadratic_design_matrix(
            du,
            dv,
        )
        @ coeff
    )

    defect_residual = (
        dw - defect_pred
    )

    healthy_pred = (
        _quadratic_design_matrix(
            hu,
            hv,
        )
        @ coeff
    )

    healthy_residual = (
        hw - healthy_pred
    )

    # Remove any tiny remaining fit bias from healthy inliers.
    baseline = float(
        np.median(
            healthy_residual[
                inlier_keep
            ]
        )
    )

    healthy_residual = (
        healthy_residual - baseline
    )

    defect_residual = (
        defect_residual - baseline
    )

    p01, p05, p50, p95, p99 = np.percentile(
        defect_residual,
        [1, 5, 50, 95, 99],
    )

    abs95 = float(
        np.percentile(
            np.abs(
                defect_residual
            ),
            95,
        )
    )

    healthy_abs95 = float(
        np.percentile(
            np.abs(
                healthy_residual[
                    inlier_keep
                ]
            ),
            95,
        )
    )

    healthy_rms = float(
        np.sqrt(
            np.mean(
                healthy_residual[
                    inlier_keep
                ] ** 2
            )
        )
    )

    # Dominant signed 95% displacement.
    dominant_signed_95 = (
        float(p95)
        if abs(float(p95)) >= abs(float(p05))
        else float(p05)
    )

    result = {
        "healthy_points_total": int(healthy_count),
        "healthy_points_inlier": int(
            np.count_nonzero(
                inlier_keep
            )
        ),
        "roi_points": int(defect_count),
        "row_origin": float(row_origin),
        "surface_model": "quadratic",
        "normal_xyz": [
            float(v)
            for v in normal
        ],
        "u_axis_xyz": [
            float(v)
            for v in u_axis
        ],
        "v_axis_xyz": [
            float(v)
            for v in v_axis
        ],
        "fit_coefficients": [
            float(v)
            for v in coeff
        ],
        "healthy_rms_mm": float(
            healthy_rms
        ),
        "healthy_abs95_mm": float(
            healthy_abs95
        ),
        "roi_p01_mm": float(p01),
        "roi_p05_mm": float(p05),
        "roi_median_mm": float(p50),
        "roi_p95_mm": float(p95),
        "roi_p99_mm": float(p99),
        "roi_abs95_mm": float(abs95),
        "roi_robust_relief_p95_p05_mm": float(
            p95 - p05
        ),
        "dominant_signed_95_mm": float(
            dominant_signed_95
        ),
        "depth_magnitude_mm": float(
            abs(dominant_signed_95)
        ),
        "positive_95_mm": float(
            max(0.0, p95)
        ),
        "negative_95_mm": float(
            max(0.0, -p05)
        ),
    }

    diagnostics = {
        "healthy_selector": healthy_selector,
        "healthy_xyz": healthy_xyz,
        "defect_xyz": defect_xyz,
        "healthy_local": healthy_local,
        "defect_local": defect_local,
        "healthy_residual": healthy_residual,
        "defect_residual": defect_residual,
        "healthy_inlier_keep": inlier_keep,
        "origin": origin,
        "u_axis": u_axis,
        "v_axis": v_axis,
        "normal": normal,
        "coeff": coeff,
    }

    return result, diagnostics


def visualize_depth_results(
    reflectance_img,
    mask_bool,
    healthy_ring_mask,
    depth_result,
    depth_diag,
    residual_map_output,
    histogram_output,
    ring_preview_output,
    show_window=True,
):
    """
    Save depth diagnostics:
      1. ROI residual map in local U/V coordinates
      2. healthy-vs-ROI normal residual histogram
      3. reflectance preview of the healthy fitting ring
    """

    # --------------------------------------------------------
    # 1. Local residual map
    # --------------------------------------------------------
    defect_local = depth_diag[
        "defect_local"
    ]

    defect_residual = depth_diag[
        "defect_residual"
    ]

    fig1 = plt.figure(
        figsize=(8, 6)
    )

    ax1 = fig1.add_subplot(111)

    scatter = ax1.scatter(
        defect_local[:, 0],
        defect_local[:, 1],
        c=defect_residual,
        s=18,
    )

    ax1.set_title(
        "ROI displacement normal to fitted healthy surface"
    )

    ax1.set_xlabel("Local U (mm)")
    ax1.set_ylabel("Local V (mm)")
    ax1.grid(True, alpha=0.25)

    cb = fig1.colorbar(
        scatter,
        ax=ax1,
    )

    cb.set_label(
        "Normal residual (mm)"
    )

    ax1.text(
        0.02,
        0.98,
        (
            f"Median: {depth_result['roi_median_mm']:+.4f} mm\n"
            f"P05: {depth_result['roi_p05_mm']:+.4f} mm\n"
            f"P95: {depth_result['roi_p95_mm']:+.4f} mm\n"
            f"Abs95: {depth_result['roi_abs95_mm']:.4f} mm\n"
            f"Healthy fit RMS: {depth_result['healthy_rms_mm']:.4f} mm"
        ),
        transform=ax1.transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.85),
    )

    fig1.tight_layout()

    fig1.savefig(
        residual_map_output,
        dpi=180,
        bbox_inches="tight",
    )

    print(
        f"Saved depth residual map: "
        f"{residual_map_output}"
    )

    # --------------------------------------------------------
    # 2. Residual histogram
    # --------------------------------------------------------
    fig2 = plt.figure(
        figsize=(8, 5.5)
    )

    ax2 = fig2.add_subplot(111)

    healthy_residual = depth_diag[
        "healthy_residual"
    ][
        depth_diag[
            "healthy_inlier_keep"
        ]
    ]

    ax2.hist(
        healthy_residual,
        bins=60,
        alpha=0.6,
        label="Healthy fit residual",
    )

    ax2.hist(
        defect_residual,
        bins=60,
        alpha=0.6,
        label="ROI residual",
    )

    ax2.axvline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax2.set_title(
        "Normal displacement: healthy surface vs ROI"
    )

    ax2.set_xlabel(
        "Normal residual (mm)"
    )

    ax2.set_ylabel(
        "Point count"
    )

    ax2.grid(
        True,
        alpha=0.25,
    )

    ax2.legend()

    fig2.tight_layout()

    fig2.savefig(
        histogram_output,
        dpi=180,
        bbox_inches="tight",
    )

    print(
        f"Saved depth residual histogram: "
        f"{histogram_output}"
    )

    # --------------------------------------------------------
    # 3. Healthy ring preview
    # --------------------------------------------------------
    preview = cv2.cvtColor(
        mod.to_uint8_display(
            reflectance_img
        ),
        cv2.COLOR_GRAY2BGR,
    )

    # ROI overlay
    mod.draw_defect_overlay(
        preview,
        mask_bool,
        "",
    )

    # Draw ring contour.
    ring_u8 = (
        healthy_ring_mask.astype(
            np.uint8
        ) * 255
    )

    contours, _ = cv2.findContours(
        ring_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        preview,
        contours,
        -1,
        (0, 255, 255),
        1,
    )

    cv2.imwrite(
        ring_preview_output,
        preview,
    )

    print(
        f"Saved healthy-ring preview: "
        f"{ring_preview_output}"
    )

    if show_window:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)


# ============================================================
# X-Z SURFACE WIDTH MEASUREMENT
# ============================================================

def _unique_points_by_image_col(
    points_um,
    image_cols,
):
    """
    Sort one row by reflectance-image column and retain one 3D point
    per image column.
    """

    points_um = np.asarray(
        points_um
    )

    image_cols = np.asarray(
        image_cols,
        dtype=np.int32,
    )

    order = np.argsort(
        image_cols
    )

    points_um = points_um[
        order
    ]

    image_cols = image_cols[
        order
    ]

    unique_cols, unique_idx = np.unique(
        image_cols,
        return_index=True,
    )

    return (
        points_um[
            unique_idx
        ],
        unique_cols,
    )


def measure_surface_width_xz(
    defect_pts_um,
    defect_rows,
    defect_cols,
    all_pts_um,
    all_rows,
    all_cols,
    full_mask,
    reflectance_edge_img,
    x_step_mm,
    min_points_per_row=5,
    percentile=95.0,
    max_internal_gap_cols=4,
    max_neighbor_search_cols=6,
):
    """
    Measure X width along the REAL X-Z tyre surface using sub-pixel
    reflectance edges.

    The old method always added half a surface sample at both ends.
    That could be correct for one ROI and too large for another.

    New method
    ----------
    For every mask row:

      1. Find the nominal left/right mask edges.
      2. Refine those two edges from reflectance intensity to fractional
         image-column coordinates.
      3. Build cumulative X-Z arc length along the measured laser row.
      4. Interpolate that cumulative surface distance at the two
         fractional edge coordinates.
      5. Width = S(right_edge) - S(left_edge)

    No fixed +0.5 cell correction is applied.
    """

    row_results = []

    for row in np.unique(
        defect_rows
    ):

        row = int(row)

        mask_sel = (
            defect_rows
            == row
        )

        row_mask_pts = (
            defect_pts_um[
                mask_sel
            ]
        )

        row_mask_cols = (
            defect_cols[
                mask_sel
            ]
        )

        (
            row_mask_pts,
            row_mask_cols,
        ) = _unique_points_by_image_col(
            row_mask_pts,
            row_mask_cols,
        )

        if (
            len(
                row_mask_pts
            )
            < min_points_per_row
        ):
            continue

        mask_line = (
            full_mask[
                row
            ] > 0
        )

        signal = (
            reflectance_edge_img[
                row
            ]
        )

        left_edge = (
            estimate_subpixel_edge_1d(
                signal=signal,
                mask_line=mask_line,
                edge_kind="low",
                search_radius_px=SUBPIXEL_SEARCH_RADIUS_PX,
                inside_samples=SUBPIXEL_INSIDE_SAMPLES,
                outside_samples=SUBPIXEL_OUTSIDE_SAMPLES,
                min_contrast_fraction=SUBPIXEL_MIN_CONTRAST_FRACTION,
                max_shift_px=SUBPIXEL_MAX_SHIFT_PX,
                use_gradient_fallback=SUBPIXEL_USE_GRADIENT_FALLBACK,
            )
        )

        right_edge = (
            estimate_subpixel_edge_1d(
                signal=signal,
                mask_line=mask_line,
                edge_kind="high",
                search_radius_px=SUBPIXEL_SEARCH_RADIUS_PX,
                inside_samples=SUBPIXEL_INSIDE_SAMPLES,
                outside_samples=SUBPIXEL_OUTSIDE_SAMPLES,
                min_contrast_fraction=SUBPIXEL_MIN_CONTRAST_FRACTION,
                max_shift_px=SUBPIXEL_MAX_SHIFT_PX,
                use_gradient_fallback=SUBPIXEL_USE_GRADIENT_FALLBACK,
            )
        )

        if (
            left_edge is None
            or right_edge is None
        ):
            continue

        left_edge_col_subpx = float(
            left_edge[
                "edge_position_px"
            ]
        )

        right_edge_col_subpx = float(
            right_edge[
                "edge_position_px"
            ]
        )

        if (
            right_edge_col_subpx
            <= left_edge_col_subpx
        ):
            continue

        # ----------------------------------------------------
        # Center-to-center width retained as a diagnostic.
        # ----------------------------------------------------
        x_mm = (
            row_mask_pts[
                :,
                0,
            ].astype(
                np.float64
            )
            * MICRON_TO_MM
        )

        z_mm = (
            row_mask_pts[
                :,
                2,
            ].astype(
                np.float64
            )
            * MICRON_TO_MM
        )

        col_gap = np.diff(
            row_mask_cols
        ).astype(
            np.int32
        )

        if (
            len(
                col_gap
            ) == 0
            or np.any(
                col_gap <= 0
            )
            or np.any(
                col_gap
                > int(
                    max_internal_gap_cols
                )
            )
        ):
            continue

        center_segments = np.hypot(
            np.diff(
                x_mm
            ),
            np.diff(
                z_mm
            ),
        )

        if not np.all(
            np.isfinite(
                center_segments
            )
        ):
            continue

        center_width_mm = float(
            np.sum(
                center_segments
            )
        )

        # ----------------------------------------------------
        # Full X-Z surface including healthy context.
        # ----------------------------------------------------
        all_row_sel = (
            all_rows
            == row
        )

        all_row_pts = (
            all_pts_um[
                all_row_sel
            ]
        )

        all_row_cols = (
            all_cols[
                all_row_sel
            ]
        )

        if len(
            all_row_pts
        ) < 2:
            continue

        (
            all_row_pts,
            all_row_cols,
        ) = _unique_points_by_image_col(
            all_row_pts,
            all_row_cols,
        )

        order = np.argsort(
            all_row_cols
        )

        all_row_cols = (
            all_row_cols[
                order
            ].astype(
                np.float64
            )
        )

        all_row_pts = (
            all_row_pts[
                order
            ].astype(
                np.float64
            )
        )

        all_x_mm = (
            all_row_pts[
                :,
                0,
            ]
            * MICRON_TO_MM
        )

        all_z_mm = (
            all_row_pts[
                :,
                2,
            ]
            * MICRON_TO_MM
        )

        surface_segments = np.hypot(
            np.diff(
                all_x_mm
            ),
            np.diff(
                all_z_mm
            ),
        )

        cumulative_mm = np.concatenate(
            (
                np.array(
                    [0.0],
                    dtype=np.float64,
                ),
                np.cumsum(
                    surface_segments
                ),
            )
        )

        s_left = (
            _interp_cumulative_surface_at_column(
                query_col=left_edge_col_subpx,
                cols=all_row_cols,
                cumulative_mm=cumulative_mm,
                max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
            )
        )

        s_right = (
            _interp_cumulative_surface_at_column(
                query_col=right_edge_col_subpx,
                cols=all_row_cols,
                cumulative_mm=cumulative_mm,
                max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
            )
        )

        if not (
            np.isfinite(
                s_left
            )
            and np.isfinite(
                s_right
            )
            and s_right
            > s_left
        ):
            continue

        subpixel_width_mm = float(
            s_right
            - s_left
        )

        left_center_col = float(
            row_mask_cols[
                0
            ]
        )

        right_center_col = float(
            row_mask_cols[
                -1
            ]
        )

        s_left_center = (
            _interp_cumulative_surface_at_column(
                query_col=left_center_col,
                cols=all_row_cols,
                cumulative_mm=cumulative_mm,
                max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
            )
        )

        s_right_center = (
            _interp_cumulative_surface_at_column(
                query_col=right_center_col,
                cols=all_row_cols,
                cumulative_mm=cumulative_mm,
                max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
            )
        )

        left_correction_mm = float(
            s_left_center
            - s_left
        )

        right_correction_mm = float(
            s_right
            - s_right_center
        )

        row_results.append(
            (
                int(row),                         # 0
                float(subpixel_width_mm),         # 1
                float(center_width_mm),           # 2
                float(left_correction_mm),        # 3
                float(right_correction_mm),       # 4
                int(len(row_mask_pts)),           # 5
                int(row_mask_cols[0]),            # 6
                int(row_mask_cols[-1]),           # 7
                float(left_edge_col_subpx),       # 8
                float(right_edge_col_subpx),      # 9
                float(left_edge["confidence"]),   # 10
                float(right_edge["confidence"]),  # 11
                float(left_edge["shift_px"]),     # 12
                float(right_edge["shift_px"]),    # 13
            )
        )

    if not row_results:
        return (
            np.nan,
            np.nan,
            [],
        )

    subpixel_widths = np.asarray(
        [
            item[1]
            for item
            in row_results
        ],
        dtype=np.float64,
    )

    center_widths = np.asarray(
        [
            item[2]
            for item
            in row_results
        ],
        dtype=np.float64,
    )

    final_subpixel_width_mm = float(
        np.percentile(
            subpixel_widths,
            percentile,
        )
    )

    final_center_width_mm = float(
        np.percentile(
            center_widths,
            percentile,
        )
    )

    return (
        final_subpixel_width_mm,
        final_center_width_mm,
        row_results,
    )


# ============================================================
# X-Z SURFACE VISUALIZATION
# ============================================================

def visualize_xz_surface(
    defect_pts_um,
    defect_rows,
    row_results,
    surface_width_mm,
    profile_output_path,
    all_rows_output_path,
    show_windows=True,
):
    """
    Save two X-Z visualizations:

    1) Representative near-diameter profile:
       X versus Z for the mask row whose measured surface width is
       closest to the reported X-Z surface width.

    2) All mask rows:
       X-Z cross-sections for every row through the masked feature.

    Coordinates are shifted to a local origin so the graph is easy
    to read in millimetres.
    """

    if not row_results:
        print("[XZ VIEW] No valid row results; visualization skipped.")
        return

    # Pick the row whose width is closest to the final percentile width.
    representative = min(
        row_results,
        key=lambda item: abs(float(item[1]) - float(surface_width_mm)),
    )

    representative_row = int(representative[0])
    representative_width = float(representative[1])
    representative_center_width = float(representative[2])
    representative_left_half = float(representative[3])
    representative_right_half = float(representative[4])

    selector = defect_rows == representative_row
    profile_pts = defect_pts_um[selector].astype(np.float64)

    if len(profile_pts) < 2:
        print("[XZ VIEW] Representative row has too few points.")
        return

    profile_pts = profile_pts[np.argsort(profile_pts[:, 0])]

    x_mm = profile_pts[:, 0] * MICRON_TO_MM
    z_mm = profile_pts[:, 2] * MICRON_TO_MM

    # Local coordinates: first valid X = 0, median Z = 0.
    x_local = x_mm - x_mm.min()
    z_local = z_mm - np.median(z_mm)

    # --------------------------------------------------------
    # 1. Representative X-Z profile
    # --------------------------------------------------------
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)

    ax.plot(x_local, z_local, marker="o", markersize=3, linewidth=1.2)

    # Mark start/end samples used by the displayed cross-section.
    ax.scatter(
        [x_local[0], x_local[-1]],
        [z_local[0], z_local[-1]],
        s=55,
        zorder=3,
    )

    ax.set_title(
        f"X-Z tyre-surface cross-section | image row {representative_row}"
    )
    ax.set_xlabel("Local X (mm)")
    ax.set_ylabel("Local Z relative to median (mm)")
    ax.grid(True, alpha=0.3)

    ax.text(
        0.02,
        0.98,
        (
            f"Reported sub-pixel X-Z width: {surface_width_mm:.4f} mm\n"
            f"This row sub-pixel width: {representative_width:.4f} mm\n"
            f"This row center width: {representative_center_width:.4f} mm\n"
            f"Fractional edge correction: L={representative_left_half:+.4f}, "
            f"R={representative_right_half:+.4f} mm\n"
            f"Known reference diameter: {KNOWN_REFERENCE_MM:.4f} mm\n"
            f"Valid 3D samples: {len(profile_pts)}"
        ),
        transform=ax.transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.85),
    )

    fig.tight_layout()
    fig.savefig(profile_output_path, dpi=180, bbox_inches="tight")
    print(f"Saved X-Z representative profile: {profile_output_path}")

    # --------------------------------------------------------
    # 2. All X-Z rows through the mask
    # --------------------------------------------------------
    fig2 = plt.figure(figsize=(10, 7))
    ax2 = fig2.add_subplot(111)

    rows_sorted = sorted(int(r) for r in np.unique(defect_rows))

    global_x0 = float(defect_pts_um[:, 0].min()) * MICRON_TO_MM
    global_z0 = float(np.median(defect_pts_um[:, 2])) * MICRON_TO_MM

    for row in rows_sorted:
        row_sel = defect_rows == row
        row_pts = defect_pts_um[row_sel].astype(np.float64)

        if len(row_pts) < 2:
            continue

        row_pts = row_pts[np.argsort(row_pts[:, 0])]

        row_x = row_pts[:, 0] * MICRON_TO_MM - global_x0
        row_z = row_pts[:, 2] * MICRON_TO_MM - global_z0

        # Small vertical separation is NOT added; these are true X-Z values.
        # Alpha keeps overlapping profiles readable.
        ax2.plot(row_x, row_z, linewidth=0.8, alpha=0.35)

    # Draw representative row again with stronger line.
    rep_x = profile_pts[:, 0] * MICRON_TO_MM - global_x0
    rep_z = profile_pts[:, 2] * MICRON_TO_MM - global_z0
    ax2.plot(
        rep_x,
        rep_z,
        linewidth=2.2,
        label=(
            f"Representative row {representative_row} "
            f"subpixel={representative_width:.3f} mm"
        ),
    )

    ax2.set_title("X-Z cross-sections for all rows inside red mask")
    ax2.set_xlabel("Local X (mm)")
    ax2.set_ylabel("Local Z (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig2.tight_layout()
    fig2.savefig(all_rows_output_path, dpi=180, bbox_inches="tight")
    print(f"Saved X-Z all-row surface view: {all_rows_output_path}")

    if show_windows:
        plt.show()
    else:
        plt.close(fig)
        plt.close(fig2)



# ============================================================
# EXACT PLY X-LATTICE -> REFLECTANCE COLUMN ALIGNMENT
# ============================================================

def _find_ply_reflectance_property(vertex_data):
    """
    Return a likely reflectance/intensity property name from the
    original production PLY, if one exists.
    """

    names = tuple(vertex_data.dtype.names or ())

    preferred = (
        "reflectance",
        "Reflectance",
        "intensity",
        "Intensity",
        "r",
        "R",
    )

    for name in preferred:
        if name in names:
            return name

    return None


def infer_exact_x_mapping_from_reflectance(
    vertex_data,
    reflectance_img,
    x_um,
    y_um,
    x_min_um,
    y_max_um,
    x_step_um,
    y_step_um,
    image_width,
    image_height,
    sample_count=200000,
    min_correlation=0.20,
):
    """
    Infer how many reflectance columns exist to the LEFT of the first
    X coordinate that survives into the PLY.

    Why this is needed
    ------------------
    The production PLY removes invalid Z samples. Therefore the PLY can
    have, for example, only 855 populated X lattice positions while the
    reflectance image still has 880 columns.

    Mapping x_min -> column 0 and x_max -> column 879 stretches the X
    coordinate system. Instead:

        lattice_index = round((x - x_min) / x_step)
        image_col = lattice_index + left_offset

    The unknown left_offset is solved by matching the PLY reflectance
    property against the reflectance PNG.

    Both normal and horizontally reversed orientations are tested.
    """

    prop = _find_ply_reflectance_property(vertex_data)

    if prop is None:
        names = tuple(vertex_data.dtype.names or ())
        raise RuntimeError(
            "Could not auto-align X because the PLY has no recognized "
            "reflectance/intensity property.\n"
            f"PLY vertex properties: {names}\n"
            "Set MANUAL_X_LEFT_OFFSET_COLS from capture geometry/metadata "
            "instead of using min/max normalization."
        )

    ply_reflectance = np.asarray(vertex_data[prop], dtype=np.float64)

    grid_intervals = int(round((float(x_um.max()) - float(x_um.min())) / x_step_um))
    grid_positions = grid_intervals + 1
    missing_positions = int(image_width - grid_positions)

    if missing_positions < 0:
        raise RuntimeError(
            "PLY X lattice has more positions than the reflectance image. "
            f"grid_positions={grid_positions}, image_width={image_width}"
        )

    base_col = np.rint(
        (x_um.astype(np.float64) - x_min_um) / x_step_um
    ).astype(np.int32)

    row_idx = np.rint(
        (y_max_um - y_um.astype(np.float64)) / y_step_um
    ).astype(np.int32)

    n = len(x_um)
    take = min(int(sample_count), n)

    if take < n:
        sample_idx = np.linspace(
            0,
            n - 1,
            take,
            dtype=np.int64,
        )
    else:
        sample_idx = np.arange(n, dtype=np.int64)

    base_s = base_col[sample_idx]
    row_s = row_idx[sample_idx]
    ply_r_s = ply_reflectance[sample_idx]

    finite = (
        np.isfinite(ply_r_s)
        & (row_s >= 0)
        & (row_s < image_height)
    )

    base_s = base_s[finite]
    row_s = row_s[finite]
    ply_r_s = ply_r_s[finite]

    if len(ply_r_s) < 1000:
        raise RuntimeError(
            "Too few valid samples for automatic X alignment."
        )

    # Standardize PLY reflectance once.
    ply_std = float(np.std(ply_r_s))
    if ply_std <= 1e-12:
        raise RuntimeError(
            "PLY reflectance property has no usable variation for X alignment."
        )

    ply_norm = (ply_r_s - np.mean(ply_r_s)) / ply_std

    candidates = []

    for direction in (1, -1):
        for left_offset in range(missing_positions + 1):

            physical_col = base_s + left_offset

            if direction == 1:
                cols = physical_col
            else:
                cols = (image_width - 1) - physical_col

            valid = (
                (cols >= 0)
                & (cols < image_width)
            )

            if np.count_nonzero(valid) < 1000:
                continue

            img_values = reflectance_img[
                row_s[valid],
                cols[valid],
            ].astype(np.float64)

            ply_values = ply_norm[valid]

            img_std = float(np.std(img_values))
            if img_std <= 1e-12:
                continue

            img_norm = (
                img_values - np.mean(img_values)
            ) / img_std

            corr = float(
                np.mean(
                    ply_values * img_norm
                )
            )

            candidates.append(
                (
                    corr,
                    direction,
                    left_offset,
                    int(np.count_nonzero(valid)),
                )
            )

    if not candidates:
        raise RuntimeError(
            "No valid X-alignment candidates could be evaluated."
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    best_corr, best_direction, best_offset, used = candidates[0]

    print("\n" + "=" * 65)
    print("AUTOMATIC EXACT X ALIGNMENT")
    print("=" * 65)
    print(f"PLY reflectance property : {prop}")
    print(f"PLY X grid positions     : {grid_positions}")
    print(f"Reflectance columns      : {image_width}")
    print(f"Missing X positions      : {missing_positions}")
    print(f"Best left offset         : {best_offset} columns")
    print(
        f"X orientation            : "
        f"{'normal' if best_direction == 1 else 'reversed'}"
    )
    print(f"Reflectance correlation  : {best_corr:.6f}")
    print(f"Samples used             : {used}")

    print("\nTop alignment candidates:")
    for rank, candidate in enumerate(candidates[:5], start=1):
        corr, direction, offset, count = candidate
        print(
            f"  {rank}. corr={corr:.6f} "
            f"offset={offset} "
            f"orientation={'normal' if direction == 1 else 'reversed'} "
            f"samples={count}"
        )

    if best_corr < float(min_correlation):
        raise RuntimeError(
            "Automatic X alignment correlation is too low to trust. "
            f"best_correlation={best_corr:.6f}. "
            "Use capture metadata/x_origin or set MANUAL_X_LEFT_OFFSET_COLS."
        )

    print("=" * 65)

    return {
        "left_offset_cols": int(best_offset),
        "direction": int(best_direction),
        "correlation": float(best_corr),
        "reflectance_property": prop,
        "grid_positions": int(grid_positions),
        "missing_positions": int(missing_positions),
    }


def build_exact_pixel_mapping(
    x_um,
    y_um,
    x_min_um,
    y_max_um,
    x_step_um,
    y_step_um,
    image_width,
    image_height,
    left_offset_cols,
    x_direction=1,
):
    """
    Convert each valid PLY point back to its discrete reflectance
    row/column WITHOUT stretching the X lattice.
    """

    lattice_col = np.rint(
        (x_um.astype(np.float64) - x_min_um) / x_step_um
    ).astype(np.int32)

    physical_col = lattice_col + int(left_offset_cols)

    if int(x_direction) == 1:
        image_col = physical_col
    else:
        image_col = (image_width - 1) - physical_col

    image_row = np.rint(
        (y_max_um - y_um.astype(np.float64)) / y_step_um
    ).astype(np.int32)

    valid = (
        (image_col >= 0)
        & (image_col < image_width)
        & (image_row >= 0)
        & (image_row < image_height)
    )

    return image_col, image_row, valid


# ============================================================
# GRID / IMAGE MAPPING DIAGNOSTIC
# ============================================================

def print_grid_mapping_check(
    x_min_um,
    x_max_um,
    y_min_um,
    y_max_um,
    x_step_um,
    y_step_um,
    image_width,
    image_height,
):
    """
    Check whether normalizing valid PLY min/max to the full reflectance
    image size is geometrically safe.

    If the PLY coordinate span does not cover the same number of lattice
    positions as the image, min/max normalization stretches/compresses
    the point-to-pixel mapping.
    """

    x_intervals = (x_max_um - x_min_um) / x_step_um
    y_intervals = (y_max_um - y_min_um) / y_step_um

    x_positions = x_intervals + 1.0
    y_positions = y_intervals + 1.0

    # Number of image pixels produced by one real PLY lattice step when
    # the current min/max normalization formula is used.
    x_pixels_per_step = (
        (image_width - 1) / x_intervals
        if x_intervals > 0 else np.nan
    )

    y_pixels_per_step = (
        (image_height - 1) / y_intervals
        if y_intervals > 0 else np.nan
    )

    print("\n" + "=" * 65)
    print("PLY GRID -> REFLECTANCE IMAGE MAPPING CHECK")
    print("=" * 65)

    print(f"PLY X min                : {x_min_um:.3f} um")
    print(f"PLY X max                : {x_max_um:.3f} um")
    print(f"PLY X span               : {x_max_um - x_min_um:.3f} um")
    print(f"X lattice step           : {x_step_um:.3f} um")
    print(f"X grid intervals         : {x_intervals:.3f}")
    print(f"X grid positions         : {x_positions:.3f}")
    print(f"Reflectance columns      : {image_width}")
    print(f"Current map px/X-step    : {x_pixels_per_step:.6f}")

    print()

    print(f"PLY Y min                : {y_min_um:.3f} um")
    print(f"PLY Y max                : {y_max_um:.3f} um")
    print(f"PLY Y span               : {y_max_um - y_min_um:.3f} um")
    print(f"Y lattice step           : {y_step_um:.3f} um")
    print(f"Y grid intervals         : {y_intervals:.3f}")
    print(f"Y grid positions         : {y_positions:.3f}")
    print(f"Reflectance rows         : {image_height}")
    print(f"Current map px/Y-step    : {y_pixels_per_step:.6f}")

    x_match = abs(x_positions - image_width) < 0.25
    y_match = abs(y_positions - image_height) < 0.25

    print("\nInterpretation:")

    if x_match:
        print("  [PASS] X coordinate span matches reflectance width.")
    else:
        print(
            "  [CHECK] X coordinate span does NOT match reflectance width; "
            "the current min/max X normalization may be stretching the mapping."
        )

    if y_match:
        print("  [PASS] Y coordinate span matches reflectance height.")
    else:
        print(
            "  [CHECK] Y coordinate span does NOT match reflectance height; "
            "the current min/max Y normalization may be stretching the mapping."
        )

    print("=" * 65)


# ============================================================
# REPRESENTATIVE X-Z PROFILE WITH HEALTHY CONTEXT
# ============================================================

def visualize_xz_with_context(
    all_pts_um,
    all_rows,
    all_cols,
    full_mask,
    row_results,
    surface_width_mm,
    mask_x_min,
    mask_x_max,
    output_path,
    margin_cols=20,
    show_window=True,
):
    """
    Plot the representative X-Z row with the fractional reflectance
    boundaries used by the final sub-pixel measurement.
    """

    if not row_results:
        print(
            "[XZ CONTEXT] No valid row results; visualization skipped."
        )
        return

    representative = min(
        row_results,
        key=lambda item: abs(
            float(
                item[1]
            )
            - float(
                surface_width_mm
            )
        ),
    )

    representative_row = int(
        representative[0]
    )

    representative_width = float(
        representative[1]
    )

    representative_center_width = float(
        representative[2]
    )

    left_correction_mm = float(
        representative[3]
    )

    right_correction_mm = float(
        representative[4]
    )

    left_edge_subpx = float(
        representative[8]
    )

    right_edge_subpx = float(
        representative[9]
    )

    left_conf = float(
        representative[10]
    )

    right_conf = float(
        representative[11]
    )

    col0 = max(
        0,
        int(
            mask_x_min
        )
        - int(
            margin_cols
        ),
    )

    col1 = min(
        full_mask.shape[1]
        - 1,
        int(
            mask_x_max
        )
        + int(
            margin_cols
        ),
    )

    selector = (
        (
            all_rows
            == representative_row
        )
        & (
            all_cols
            >= col0
        )
        & (
            all_cols
            <= col1
        )
    )

    context_pts = (
        all_pts_um[
            selector
        ].astype(
            np.float64
        )
    )

    context_cols = (
        all_cols[
            selector
        ].astype(
            np.int32
        )
    )

    if len(
        context_pts
    ) < 2:
        print(
            "[XZ CONTEXT] Too few valid points in extended row."
        )
        return

    (
        context_pts,
        context_cols,
    ) = _unique_points_by_image_col(
        context_pts,
        context_cols,
    )

    x_mm = (
        context_pts[
            :,
            0,
        ]
        * MICRON_TO_MM
    )

    z_mm = (
        context_pts[
            :,
            2,
        ]
        * MICRON_TO_MM
    )

    global_x0_mm = float(
        x_mm.min()
    )

    global_z0_mm = float(
        np.median(
            z_mm
        )
    )

    x_local = (
        x_mm
        - global_x0_mm
    )

    z_local = (
        z_mm
        - global_z0_mm
    )

    is_mask = (
        full_mask[
            representative_row,
            np.clip(
                context_cols,
                0,
                full_mask.shape[1]
                - 1,
            ),
        ] > 0
    )

    left_pt_um = (
        _interp_row_xz_point_at_column(
            query_col=left_edge_subpx,
            row_pts_um=context_pts,
            row_cols=context_cols,
            max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
        )
    )

    right_pt_um = (
        _interp_row_xz_point_at_column(
            query_col=right_edge_subpx,
            row_pts_um=context_pts,
            row_cols=context_cols,
            max_gap_cols=SUBPIXEL_MAX_SURFACE_GAP_COLS,
        )
    )

    if (
        left_pt_um is None
        or right_pt_um is None
    ):
        print(
            "[XZ CONTEXT] Could not interpolate sub-pixel boundary points."
        )
        return

    left_boundary_x = (
        float(
            left_pt_um[0]
        )
        * MICRON_TO_MM
        - global_x0_mm
    )

    left_boundary_z = (
        float(
            left_pt_um[2]
        )
        * MICRON_TO_MM
        - global_z0_mm
    )

    right_boundary_x = (
        float(
            right_pt_um[0]
        )
        * MICRON_TO_MM
        - global_x0_mm
    )

    right_boundary_z = (
        float(
            right_pt_um[2]
        )
        * MICRON_TO_MM
        - global_z0_mm
    )

    mask_x_local = (
        x_local[
            is_mask
        ]
    )

    mask_z_local = (
        z_local[
            is_mask
        ]
    )

    fig = plt.figure(
        figsize=(
            11,
            6.5,
        )
    )

    ax = fig.add_subplot(
        111
    )

    ax.plot(
        x_local,
        z_local,
        marker=".",
        linewidth=1.0,
        label="Valid X-Z surface",
    )

    ax.scatter(
        mask_x_local,
        mask_z_local,
        s=30,
        marker="o",
        label="Mask sample centres",
        zorder=3,
    )

    ax.scatter(
        [
            left_boundary_x,
            right_boundary_x,
        ],
        [
            left_boundary_z,
            right_boundary_z,
        ],
        s=80,
        marker="x",
        linewidths=2.0,
        label="Sub-pixel physical edge",
        zorder=5,
    )

    ax.axvline(
        left_boundary_x,
        linestyle="--",
        linewidth=1.3,
        label="Sub-pixel left edge",
    )

    ax.axvline(
        right_boundary_x,
        linestyle="--",
        linewidth=1.3,
        label="Sub-pixel right edge",
    )

    ax.set_title(
        f"Representative X-Z row {representative_row} "
        f"with sub-pixel edge localization"
    )

    ax.set_xlabel(
        "Local X (mm)"
    )

    ax.set_ylabel(
        "Local Z relative to median (mm)"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.text(
        0.02,
        0.98,
        (
            f"Center-to-center X-Z width: "
            f"{representative_center_width:.4f} mm\n"
            f"Sub-pixel X-Z width: "
            f"{representative_width:.4f} mm\n"
            f"Left edge column: "
            f"{left_edge_subpx:.3f} px\n"
            f"Right edge column: "
            f"{right_edge_subpx:.3f} px\n"
            f"Edge corrections: "
            f"L={left_correction_mm:+.4f}, "
            f"R={right_correction_mm:+.4f} mm\n"
            f"Edge confidence: "
            f"L={left_conf:.2f}, "
            f"R={right_conf:.2f}\n"
            f"Reported 95th percentile: "
            f"{surface_width_mm:.4f} mm"
        ),
        transform=ax.transAxes,
        va="top",
        bbox=dict(
            boxstyle="round",
            alpha=0.85,
        ),
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    print(
        f"Saved X-Z sub-pixel context view: "
        f"{output_path}"
    )

    print(
        f"[XZ SUBPIXEL] representative_row="
        f"{representative_row} "
        f"center_width="
        f"{representative_center_width:.4f} mm "
        f"subpixel_width="
        f"{representative_width:.4f} mm "
        f"left_edge="
        f"{left_edge_subpx:.3f} px "
        f"right_edge="
        f"{right_edge_subpx:.3f} px"
    )

    if show_window:
        plt.show()
    else:
        plt.close(
            fig
        )


def save_subpixel_edge_overlay(
    reflectance_img,
    mask_bool,
    row_results,
    y_column_results,
    output_path,
    scale=8,
    margin=12,
):
    """
    Save a zoomed reflectance visualization showing the fractional X and
    Y edge locations used by the measurement.
    """

    ys, xs = np.where(
        mask_bool
    )

    if (
        len(xs) == 0
        or not row_results
        or y_column_results is None
        or len(y_column_results) == 0
    ):
        return

    x0 = max(
        0,
        int(
            xs.min()
        )
        - int(
            margin
        ),
    )

    x1 = min(
        reflectance_img.shape[1],
        int(
            xs.max()
        )
        + int(
            margin
        )
        + 1,
    )

    y0 = max(
        0,
        int(
            ys.min()
        )
        - int(
            margin
        ),
    )

    y1 = min(
        reflectance_img.shape[0],
        int(
            ys.max()
        )
        + int(
            margin
        )
        + 1,
    )

    base = mod.to_uint8_display(
        reflectance_img[
            y0:y1,
            x0:x1,
        ]
    )

    base = cv2.resize(
        base,
        (
            base.shape[1]
            * int(
                scale
            ),
            base.shape[0]
            * int(
                scale
            ),
        ),
        interpolation=cv2.INTER_CUBIC,
    )

    vis = cv2.cvtColor(
        base,
        cv2.COLOR_GRAY2BGR,
    )

    # X edge points: one pair per measured image row.
    for result in row_results:
        row = float(
            result[0]
        )

        left_edge = float(
            result[8]
        )

        right_edge = float(
            result[9]
        )

        for edge_col in (
            left_edge,
            right_edge,
        ):
            px = int(
                round(
                    (
                        edge_col
                        - x0
                    )
                    * scale
                )
            )

            py = int(
                round(
                    (
                        row
                        - y0
                    )
                    * scale
                )
            )

            cv2.circle(
                vis,
                (
                    px,
                    py,
                ),
                2,
                (
                    0,
                    0,
                    255,
                ),
                -1,
            )

    # Y edge points: one pair per measured image column.
    for result in y_column_results:
        col = float(
            result[0]
        )

        top_edge = float(
            result[8]
        )

        bottom_edge = float(
            result[9]
        )

        for edge_row in (
            top_edge,
            bottom_edge,
        ):
            px = int(
                round(
                    (
                        col
                        - x0
                    )
                    * scale
                )
            )

            py = int(
                round(
                    (
                        edge_row
                        - y0
                    )
                    * scale
                )
            )

            cv2.circle(
                vis,
                (
                    px,
                    py,
                ),
                2,
                (
                    0,
                    255,
                    255,
                ),
                -1,
            )

    cv2.putText(
        vis,
        "red = X sub-pixel edges | yellow = Y sub-pixel edges",
        (
            8,
            20,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (
            255,
            255,
            255,
        ),
        1,
        cv2.LINE_AA,
    )

    cv2.imwrite(
        output_path,
        vis,
    )

    print(
        f"Saved sub-pixel edge overlay: "
        f"{output_path}"
    )


# ============================================================
# LOAD POINT CLOUD
# ============================================================

print("\nLoading PLY...")

ply = PlyData.read(PLY_PATH)
data = ply["vertex"].data

x = np.asarray(data["x"], dtype=np.float32)
y = np.asarray(data["y"], dtype=np.float32)
z = np.asarray(data["z"], dtype=np.float32)

pts = np.column_stack((x, y, z))

x_min = float(x.min())
x_max = float(x.max())

y_min = float(y.min())
y_max = float(y.max())

print(f"Total points: {len(pts)}")


# ============================================================
# DETECT ACTUAL PLY X / Y SPACING
# ============================================================

unique_x = np.unique(x)
unique_y = np.unique(y)

dx_unique = np.diff(unique_x)
dy_unique = np.abs(np.diff(unique_y))

dx_unique = dx_unique[dx_unique > 0]
dy_unique = dy_unique[dy_unique > 0]

if len(dx_unique) == 0:
    raise RuntimeError("Could not determine X coordinate spacing.")

if len(dy_unique) == 0:
    raise RuntimeError("Could not determine Y coordinate spacing.")


X_STEP_UM = float(np.median(dx_unique))
Y_STEP_UM = float(np.median(dy_unique))

X_STEP_MM = X_STEP_UM * MICRON_TO_MM
Y_STEP_MM = Y_STEP_UM * MICRON_TO_MM


print("\n" + "=" * 65)
print("PLY ACTUAL COORDINATE SPACING CHECK")
print("=" * 65)

print(f"X unique coordinate count : {len(unique_x)}")
print(f"X minimum spacing         : {dx_unique.min():.3f} um")
print(f"X median spacing          : {X_STEP_UM:.3f} um")

print(f"Y unique coordinate count : {len(unique_y)}")
print(f"Y minimum spacing         : {dy_unique.min():.3f} um")
print(f"Y median spacing          : {Y_STEP_UM:.3f} um")

print("=" * 65)


# ============================================================
# LOAD REFLECTANCE IMAGE
# ============================================================

reflectance_img = cv2.imread(
    REFLECTANCE_PATH,
    cv2.IMREAD_UNCHANGED,
)

if reflectance_img is None:
    raise RuntimeError(
        f"Could not load reflectance image:\n{REFLECTANCE_PATH}"
    )

H_full, W_full = reflectance_img.shape[:2]

print(f"\nReflectance image: {W_full}x{H_full}")

if (
    SUBPIXEL_REFLECTANCE_PATH
    is not None
):
    edge_reflectance_img = cv2.imread(
        SUBPIXEL_REFLECTANCE_PATH,
        cv2.IMREAD_UNCHANGED,
    )

    if edge_reflectance_img is None:
        raise RuntimeError(
            "Could not load SUBPIXEL_REFLECTANCE_PATH:\n"
            f"{SUBPIXEL_REFLECTANCE_PATH}"
        )

    if (
        edge_reflectance_img.shape[:2]
        != (
            H_full,
            W_full,
        )
    ):
        raise RuntimeError(
            "Sub-pixel reflectance image geometry does not match "
            "the mask/reflectance geometry."
        )

    print(
        "[SUBPIXEL] Edge image: "
        f"{SUBPIXEL_REFLECTANCE_PATH} "
        f"dtype={edge_reflectance_img.dtype}"
    )

else:
    edge_reflectance_img = (
        reflectance_img
    )

    print(
        "[SUBPIXEL] Using REFLECTANCE_PATH for edge localization "
        f"(dtype={edge_reflectance_img.dtype})."
    )

# Verify whether the existing min/max normalization really maps the
# PLY lattice one-to-one onto this reflectance image.
print_grid_mapping_check(
    x_min_um=x_min,
    x_max_um=x_max,
    y_min_um=y_min,
    y_max_um=y_max,
    x_step_um=X_STEP_UM,
    y_step_um=Y_STEP_UM,
    image_width=W_full,
    image_height=H_full,
)


# ============================================================
# LOAD DEFECT MASK
# ============================================================

full_mask, defect_stats = mod.load_defect_mask_full_image(
    DEFECT_STATS,
    (H_full, W_full),
)

mask_bool = full_mask > 0
mask_pixel_count = int(mask_bool.sum())

print(f"Mask pixels: {mask_pixel_count}")

if mask_pixel_count == 0:
    raise RuntimeError("Defect mask is empty.")


# ============================================================
# MASK IMAGE-SPACE SIZE CHECK
# ============================================================

ys_mask, xs_mask = np.where(mask_bool)

mask_x_min = int(xs_mask.min())
mask_x_max = int(xs_mask.max())

mask_y_min = int(ys_mask.min())
mask_y_max = int(ys_mask.max())


mask_width_cols = mask_x_max - mask_x_min + 1
mask_height_rows = mask_y_max - mask_y_min + 1

unique_mask_cols = len(np.unique(xs_mask))
unique_mask_rows = len(np.unique(ys_mask))


# First sample centre -> last sample centre
mask_width_mm_center_span = (
    mask_width_cols - 1
) * X_STEP_MM

mask_height_mm_center_span = (
    mask_height_rows - 1
) * Y_STEP_MM


# Complete sampling-cell interpretation
mask_width_mm_cell_span = (
    mask_width_cols * X_STEP_MM
)

mask_height_mm_cell_span = (
    mask_height_rows * Y_STEP_MM
)


print("\n" + "=" * 65)
print("RED MASK IMAGE-SPACE CHECK")
print("=" * 65)

print(
    f"Image size               : "
    f"{W_full} columns x {H_full} rows"
)

print(
    f"Total mask pixels        : "
    f"{mask_pixel_count}"
)

print("\nMask coordinate limits:")

print(
    f"  X / columns            : "
    f"{mask_x_min} -> {mask_x_max}"
)

print(
    f"  Y / rows               : "
    f"{mask_y_min} -> {mask_y_max}"
)


print("\nMask bounding-box span:")

print(
    f"  Columns covered        : "
    f"{mask_width_cols}"
)

print(
    f"  Rows covered           : "
    f"{mask_height_rows}"
)


print("\nRows/columns containing mask:")

print(
    f"  Unique columns         : "
    f"{unique_mask_cols}"
)

print(
    f"  Unique rows            : "
    f"{unique_mask_rows}"
)


print("\nUsing ACTUAL PLY sampling:")

print(
    f"  X spacing              : "
    f"{X_STEP_MM:.3f} mm/sample"
)

print(
    f"  Y spacing              : "
    f"{Y_STEP_MM:.3f} mm/profile"
)


print(
    "\nPhysical span, first sample center "
    "-> last sample center:"
)

print(
    f"  Mask X span            : "
    f"{mask_width_mm_center_span:.3f} mm"
)

print(
    f"  Mask Y span            : "
    f"{mask_height_mm_center_span:.3f} mm"
)


print(
    "\nPhysical span if counting complete "
    "sampling cells:"
)

print(
    f"  Mask X cell span       : "
    f"{mask_width_mm_cell_span:.3f} mm"
)

print(
    f"  Mask Y cell span       : "
    f"{mask_height_mm_cell_span:.3f} mm"
)


print(
    f"\nExpected for a "
    f"{KNOWN_REFERENCE_MM:.3f} mm reference:"
)

print(
    f"  Expected X intervals   : "
    f"{KNOWN_REFERENCE_MM / X_STEP_MM:.2f}"
)

print(
    f"  Expected Y intervals   : "
    f"{KNOWN_REFERENCE_MM / Y_STEP_MM:.2f}"
)

print("=" * 65)


# ============================================================
# MAP PLY POINTS TO REFLECTANCE IMAGE - EXACT LATTICE MAPPING
# ============================================================

# Keep the OLD normalization only as a diagnostic comparison.
old_xi_all = np.rint(
    (x - x_min)
    * (W_full - 1)
    / (x_max - x_min)
).astype(np.int32)

old_yi_all = np.rint(
    (y_max - y)
    * (H_full - 1)
    / (y_max - y_min)
).astype(np.int32)

old_valid = (
    (old_xi_all >= 0)
    & (old_xi_all < W_full)
    & (old_yi_all >= 0)
    & (old_yi_all < H_full)
)

old_inside = np.zeros(len(pts), dtype=bool)
old_inside[old_valid] = (
    full_mask[
        old_yi_all[old_valid],
        old_xi_all[old_valid],
    ] > 0
)

# ------------------------------------------------------------
# Solve the missing-left-column offset.
# ------------------------------------------------------------

if MANUAL_X_LEFT_OFFSET_COLS is not None:

    alignment = {
        "left_offset_cols": int(MANUAL_X_LEFT_OFFSET_COLS),
        "direction": 1,
        "correlation": np.nan,
    }

    print(
        "\n[EXACT X MAP] Using manual left offset: "
        f"{MANUAL_X_LEFT_OFFSET_COLS}"
    )

elif AUTO_INFER_X_OFFSET_FROM_REFLECTANCE:

    alignment = infer_exact_x_mapping_from_reflectance(
        vertex_data=data,
        reflectance_img=reflectance_img,
        x_um=x,
        y_um=y,
        x_min_um=x_min,
        y_max_um=y_max,
        x_step_um=X_STEP_UM,
        y_step_um=Y_STEP_UM,
        image_width=W_full,
        image_height=H_full,
        sample_count=X_ALIGNMENT_SAMPLE_COUNT,
        min_correlation=X_ALIGNMENT_MIN_CORRELATION,
    )

else:

    raise RuntimeError(
        "Exact X mapping is required because PLY X grid positions "
        "do not equal reflectance width. Enable automatic alignment "
        "or set MANUAL_X_LEFT_OFFSET_COLS."
    )


xi_all, yi_all, exact_valid = build_exact_pixel_mapping(
    x_um=x,
    y_um=y,
    x_min_um=x_min,
    y_max_um=y_max,
    x_step_um=X_STEP_UM,
    y_step_um=Y_STEP_UM,
    image_width=W_full,
    image_height=H_full,
    left_offset_cols=alignment["left_offset_cols"],
    x_direction=alignment["direction"],
)


# Physical X coordinate corresponding to every reflectance column.
# This is used by the multi-point Y radius calibration map.
column_x_mm_lookup = build_image_column_x_lookup(
    image_width=W_full,
    x_min_um=x_min,
    x_step_um=X_STEP_UM,
    left_offset_cols=alignment["left_offset_cols"],
    x_direction=alignment["direction"],
    grid_positions=alignment.get(
        "grid_positions",
        int(
            round(
                (x_max - x_min)
                / X_STEP_UM
            )
            + 1
        ),
    ),
)


inside = np.zeros(len(pts), dtype=bool)

inside[exact_valid] = (
    full_mask[
        yi_all[exact_valid],
        xi_all[exact_valid],
    ] > 0
)


defect_pts = pts[inside]
defect_rows = yi_all[inside]
defect_cols = xi_all[inside]


print("\n" + "=" * 65)
print("OLD vs EXACT POINT-TO-PIXEL MAPPING")
print("=" * 65)

print(
    f"Old min/max-normalized mask points : "
    f"{int(np.count_nonzero(old_inside))}"
)

print(
    f"Exact lattice-mapped mask points   : "
    f"{len(defect_pts)}"
)

print(
    f"Exact X left offset                : "
    f"{alignment['left_offset_cols']} columns"
)

print(
    f"Exact X orientation                : "
    f"{'normal' if alignment['direction'] == 1 else 'reversed'}"
)

if np.isfinite(alignment.get("correlation", np.nan)):
    print(
        f"Alignment correlation              : "
        f"{alignment['correlation']:.6f}"
    )

print("=" * 65)

print(
    f"\nnum_3d_points = "
    f"{len(defect_pts)}"
)


# ============================================================
# MEASURE
# ============================================================

if len(defect_pts) > 0:

    # --------------------------------------------------------
    # OLD GLOBAL COORDINATE MEASUREMENTS
    # --------------------------------------------------------
    #
    # Diagnostic only.
    #
    # These should NOT be considered final physical tyre
    # surface dimensions.
    #

    global_x_mm = (
        defect_pts[:, 0].max()
        - defect_pts[:, 0].min()
    ) * MICRON_TO_MM

    global_y_mm = (
        defect_pts[:, 1].max()
        - defect_pts[:, 1].min()
    ) * MICRON_TO_MM

    global_z_mm = (
        defect_pts[:, 2].max()
        - defect_pts[:, 2].min()
    ) * MICRON_TO_MM


    # --------------------------------------------------------
    # NEW X-Z TYRE SURFACE WIDTH
    # --------------------------------------------------------

    (
        surface_width_mm,
        center_surface_width_mm,
        row_results,
    ) = measure_surface_width_xz(
        defect_pts_um=defect_pts,
        defect_rows=defect_rows,
        defect_cols=defect_cols,
        all_pts_um=pts,
        all_rows=yi_all,
        all_cols=xi_all,
        full_mask=full_mask,
        reflectance_edge_img=edge_reflectance_img,
        x_step_mm=X_STEP_MM,
        min_points_per_row=5,
        percentile=95.0,
        max_internal_gap_cols=4,
        max_neighbor_search_cols=6,
    )


    # --------------------------------------------------------
    # Y / CIRCUMFERENTIAL ARC
    # --------------------------------------------------------

    y_result, y_column_results = measure_y_arc(
        mask_bool=mask_bool,
        reflectance_edge_img=edge_reflectance_img,
        profile_rate_hz=PROFILE_RATE_HZ,
        tyre_rpm=TYRE_RPM,
        ply_y_step_mm=Y_STEP_MM,
        percentile=Y_SPAN_PERCENTILE,
        radius_mode=Y_RADIUS_MODE,
        calibration_json_path=Y_RADIUS_CALIBRATION_MAP_PATH,
        column_x_mm_lookup=column_x_mm_lookup,
        manual_radius_mm=Y_LOCAL_RADIUS_MM,
        allow_extrapolation=Y_ALLOW_CALIBRATION_EXTRAPOLATION,
    )

    print(
        "\n[Y CALIBRATION MAP] "
        "Measurement mode is read-only; calibration JSON was NOT overwritten."
    )

    visualize_y_arc(
        column_results=y_column_results,
        y_result=y_result,
        output_path=Y_ARC_DIAGNOSTIC_OUT,
        show_window=SHOW_Y_DEPTH_WINDOWS,
    )

    np.savetxt(
        Y_COLUMN_DIAGNOSTIC_CSV_OUT,
        y_column_results,
        delimiter=",",
        header=(
            "image_col,"
            "physical_x_mm,"
            "center_intervals,"
            "full_cells,"
            "local_radius_mm,"
            "local_pitch_mm_per_profile,"
            "center_arc_mm,"
            "full_cell_arc_mm,"
            "top_edge_row_subpx,"
            "bottom_edge_row_subpx,"
            "subpixel_span_profiles,"
            "subpixel_arc_mm,"
            "top_edge_confidence,"
            "bottom_edge_confidence,"
            "top_edge_shift_px,"
            "bottom_edge_shift_px"
        ),
        comments="",
        fmt="%.9f",
    )

    print(
        f"Saved Y per-column diagnostic: "
        f"{Y_COLUMN_DIAGNOSTIC_CSV_OUT}"
    )


    # --------------------------------------------------------
    # DEPTH / NORMAL DISPLACEMENT
    # --------------------------------------------------------

    # Estimate the actual across-sidewall surface pitch around this ROI
    # from the already-validated X-Z row measurements.
    x_surface_pitch_values = []

    for result in row_results:
        center_w = float(result[2])
        left_col = int(result[6])
        right_col = int(result[7])

        intervals = right_col - left_col

        if intervals > 0:
            x_surface_pitch_values.append(
                center_w / float(intervals)
            )

    if x_surface_pitch_values:
        local_x_surface_pitch_mm = float(
            np.median(
                x_surface_pitch_values
            )
        )
    else:
        local_x_surface_pitch_mm = float(
            X_STEP_MM
        )

    healthy_ring_mask, depth_guard_mask, depth_outer_mask = (
        build_healthy_depth_ring(
            mask_bool=mask_bool,
            x_surface_pitch_mm=local_x_surface_pitch_mm,
            y_local_pitch_mm=y_result[
                "local_pitch_mm_per_profile"
            ],
            guard_mm=DEPTH_GUARD_MM,
            outer_mm=DEPTH_RING_OUTER_MM,
        )
    )

    depth_result, depth_diag = (
        measure_depth_normal_to_surface(
            all_pts_um=pts,
            all_rows=yi_all,
            all_cols=xi_all,
            defect_selector=inside,
            healthy_ring_mask=healthy_ring_mask,
            local_y_pitch_mm=y_result[
                "local_pitch_mm_per_profile"
            ],
            min_healthy_points=DEPTH_MIN_HEALTHY_POINTS,
            sigma_clip=DEPTH_SIGMA_CLIP,
            fit_iterations=DEPTH_FIT_ITERATIONS,
        )
    )

    depth_result[
        "local_x_surface_pitch_mm"
    ] = float(
        local_x_surface_pitch_mm
    )

    depth_result[
        "local_y_pitch_mm"
    ] = float(
        y_result[
            "local_pitch_mm_per_profile"
        ]
    )

    depth_result[
        "guard_mm"
    ] = float(
        DEPTH_GUARD_MM
    )

    depth_result[
        "outer_ring_mm"
    ] = float(
        DEPTH_RING_OUTER_MM
    )

    visualize_depth_results(
        reflectance_img=reflectance_img,
        mask_bool=mask_bool,
        healthy_ring_mask=healthy_ring_mask,
        depth_result=depth_result,
        depth_diag=depth_diag,
        residual_map_output=DEPTH_RESIDUAL_MAP_OUT,
        histogram_output=DEPTH_HISTOGRAM_OUT,
        ring_preview_output=DEPTH_RING_PREVIEW_OUT,
        show_window=SHOW_Y_DEPTH_WINDOWS,
    )


    # --------------------------------------------------------
    # SAVE ROW-BY-ROW X-Z WIDTH RESULTS
    # --------------------------------------------------------

    if row_results:

        row_array = np.asarray(
            row_results,
            dtype=np.float64,
        )

        np.savetxt(
            ROW_WIDTHS_OUT,
            row_array,
            delimiter=",",
            header=(
                "image_row,"
                "xz_subpixel_width_mm,"
                "xz_center_width_mm,"
                "left_edge_correction_mm,"
                "right_edge_correction_mm,"
                "valid_3d_points,"
                "left_mask_center_col,"
                "right_mask_center_col,"
                "left_edge_col_subpx,"
                "right_edge_col_subpx,"
                "left_edge_confidence,"
                "right_edge_confidence,"
                "left_edge_shift_px,"
                "right_edge_shift_px"
            ),
            comments="",
            fmt=[
                "%.0f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.0f",
                "%.0f",
                "%.0f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
            ],
        )

        print(
            f"\nSaved row-width diagnostic: "
            f"{ROW_WIDTHS_OUT}"
        )


        np.savetxt(
            SUBPIXEL_X_ROW_CSV_OUT,
            row_array,
            delimiter=",",
            header=(
                "image_row,"
                "xz_subpixel_width_mm,"
                "xz_center_width_mm,"
                "left_edge_correction_mm,"
                "right_edge_correction_mm,"
                "valid_3d_points,"
                "left_mask_center_col,"
                "right_mask_center_col,"
                "left_edge_col_subpx,"
                "right_edge_col_subpx,"
                "left_edge_confidence,"
                "right_edge_confidence,"
                "left_edge_shift_px,"
                "right_edge_shift_px"
            ),
            comments="",
            fmt=[
                "%.0f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.0f",
                "%.0f",
                "%.0f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
                "%.6f",
            ],
        )

        print(
            f"Saved sub-pixel X diagnostic: "
            f"{SUBPIXEL_X_ROW_CSV_OUT}"
        )

        # ----------------------------------------------------
        # X-Z VISUALIZATION
        # ----------------------------------------------------
        visualize_xz_surface(
            defect_pts_um=defect_pts,
            defect_rows=defect_rows,
            row_results=row_results,
            surface_width_mm=surface_width_mm,
            profile_output_path=XZ_PROFILE_OUT,
            all_rows_output_path=XZ_ALL_ROWS_OUT,
            show_windows=SHOW_XZ_WINDOWS,
        )

        # ----------------------------------------------------
        # EXTENDED X-Z VIEW WITH HEALTHY SURFACE ON BOTH SIDES
        # ----------------------------------------------------
        visualize_xz_with_context(
            all_pts_um=pts,
            all_rows=yi_all,
            all_cols=xi_all,
            full_mask=full_mask,
            row_results=row_results,
            surface_width_mm=surface_width_mm,
            mask_x_min=mask_x_min,
            mask_x_max=mask_x_max,
            output_path=XZ_CONTEXT_OUT,
            margin_cols=CONTEXT_MARGIN_COLS,
            show_window=SHOW_XZ_WINDOWS,
        )


        save_subpixel_edge_overlay(
            reflectance_img=edge_reflectance_img,
            mask_bool=mask_bool,
            row_results=row_results,
            y_column_results=y_column_results,
            output_path=SUBPIXEL_EDGE_OVERLAY_OUT,
        )


    # --------------------------------------------------------
    # PRINT COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MEASUREMENT COMPARISON")
    print("=" * 65)

    print("\nKNOWN REFERENCE")

    print(
        f"Actual circle diameter    : "
        f"{KNOWN_REFERENCE_MM:.4f} mm"
    )


    print("\nOLD GLOBAL-AXIS METHOD")

    print(
        f"Global X projection       : "
        f"{global_x_mm:.4f} mm"
    )

    print(
        f"Global Y span             : "
        f"{global_y_mm:.4f} mm"
    )

    print(
        f"Global Z range            : "
        f"{global_z_mm:.4f} mm"
    )


    print("\nNEW X-Z SUB-PIXEL SURFACE METHOD")

    if np.isfinite(surface_width_mm):

        print(
            f"Center-to-center X-Z width: "
            f"{center_surface_width_mm:.4f} mm"
        )

        print(
            f"Sub-pixel X-Z width       : "
            f"{surface_width_mm:.4f} mm"
        )

        print(
            f"Sub-pixel correction      : "
            f"{surface_width_mm - center_surface_width_mm:+.4f} mm"
        )

        print(
            f"Error vs 6 mm             : "
            f"{surface_width_mm - KNOWN_REFERENCE_MM:+.4f} mm"
        )

        error_percent = (
            (
                surface_width_mm
                - KNOWN_REFERENCE_MM
            )
            / KNOWN_REFERENCE_MM
            * 100.0
        )

        print(
            f"Error percentage          : "
            f"{error_percent:+.2f}%"
        )

    else:

        print(
            "Sub-pixel X-Z width       : "
            "could not calculate"
        )


    if row_results:

        boundary_width_values = np.asarray(
            [result[1] for result in row_results],
            dtype=np.float64,
        )

        center_width_values = np.asarray(
            [result[2] for result in row_results],
            dtype=np.float64,
        )

        left_half_values = np.asarray(
            [result[3] for result in row_results],
            dtype=np.float64,
        )

        right_half_values = np.asarray(
            [result[4] for result in row_results],
            dtype=np.float64,
        )

        print(
            f"Rows measured             : "
            f"{len(boundary_width_values)}"
        )

        print(
            f"Median center width       : "
            f"{np.median(center_width_values):.4f} mm"
        )

        print(
            f"95th % center width       : "
            f"{np.percentile(center_width_values, 95):.4f} mm"
        )

        print(
            f"Median boundary width     : "
            f"{np.median(boundary_width_values):.4f} mm"
        )

        print(
            f"90th % boundary width     : "
            f"{np.percentile(boundary_width_values, 90):.4f} mm"
        )

        print(
            f"95th % boundary width     : "
            f"{np.percentile(boundary_width_values, 95):.4f} mm"
        )

        print(
            f"Maximum boundary width    : "
            f"{boundary_width_values.max():.4f} mm"
        )

        print(
            f"Median left half-cell     : "
            f"{np.median(left_half_values):.4f} mm"
        )

        print(
            f"Median right half-cell    : "
            f"{np.median(right_half_values):.4f} mm"
        )


    print("\nNEW Y / CIRCUMFERENTIAL ARC METHOD")

    print(
        f"Profile rate              : "
        f"{y_result['profile_rate_hz']:.4f} Hz"
    )

    print(
        f"Tyre RPM                  : "
        f"{y_result['tyre_rpm']:.4f}"
    )

    print(
        f"Profiles / revolution     : "
        f"{y_result['profiles_per_revolution']:.4f}"
    )

    print(
        f"Angular step / profile    : "
        f"{y_result['angular_step_deg_per_profile']:.6f} deg"
    )

    print(
        f"95th % boundary cells     : "
        f"{y_result['selected_boundary_cells']:.4f}"
    )

    print(
        f"Median local radius       : "
        f"{y_result['local_radius_mm']:.4f} mm"
    )

    print(
        f"ROI local radius range    : "
        f"{y_result['radius_min_mm']:.4f} -> "
        f"{y_result['radius_max_mm']:.4f} mm"
    )

    print(
        f"Y radius source           : "
        f"{y_result['radius_source']}"
    )

    print(
        f"Local physical Y pitch    : "
        f"{y_result['local_pitch_mm_per_profile']:.6f} mm/profile"
    )

    print(
        f"PLY reference Y pitch     : "
        f"{y_result['ply_y_step_mm']:.6f} mm/profile"
    )

    print(
        f"PLY-implied radius        : "
        f"{y_result['ply_reference_radius_mm']:.4f} mm"
    )

    print(
        f"Old PLY boundary Y span   : "
        f"{y_result['ply_boundary_span_mm']:.4f} mm"
    )

    print(
        f"Center-to-center Y arc    : "
        f"{y_result['center_arc_mm']:.4f} mm"
    )

    print(
        f"Old full-cell Y arc       : "
        f"{y_result['full_cell_arc_mm']:.4f} mm"
    )

    print(
        f"Sub-pixel profile span    : "
        f"{y_result['selected_subpixel_span_profiles']:.4f} profiles"
    )

    print(
        f"Sub-pixel Y arc           : "
        f"{y_result['subpixel_arc_mm']:.4f} mm"
    )

    print(
        f"Y error vs 6 mm           : "
        f"{y_result['boundary_arc_mm'] - KNOWN_REFERENCE_MM:+.4f} mm"
    )


    print("\nNEW DEPTH / LOCAL HEALTHY-SURFACE METHOD")

    print(
        f"Healthy ring points       : "
        f"{depth_result['healthy_points_total']}"
    )

    print(
        f"Healthy fit inliers       : "
        f"{depth_result['healthy_points_inlier']}"
    )

    print(
        f"ROI 3D points             : "
        f"{depth_result['roi_points']}"
    )

    print(
        f"Healthy fit RMS           : "
        f"{depth_result['healthy_rms_mm']:.4f} mm"
    )

    print(
        f"Healthy fit abs95         : "
        f"{depth_result['healthy_abs95_mm']:.4f} mm"
    )

    print(
        f"ROI median normal offset  : "
        f"{depth_result['roi_median_mm']:+.4f} mm"
    )

    print(
        f"ROI P05 normal offset     : "
        f"{depth_result['roi_p05_mm']:+.4f} mm"
    )

    print(
        f"ROI P95 normal offset     : "
        f"{depth_result['roi_p95_mm']:+.4f} mm"
    )

    print(
        f"ROI absolute 95% depth    : "
        f"{depth_result['roi_abs95_mm']:.4f} mm"
    )

    print(
        f"Dominant signed 95% depth : "
        f"{depth_result['dominant_signed_95_mm']:+.4f} mm"
    )

    print(
        f"Robust relief P95-P05     : "
        f"{depth_result['roi_robust_relief_p95_p05_mm']:.4f} mm"
    )

    print(
        f"Positive 95% displacement : "
        f"{depth_result['positive_95_mm']:.4f} mm"
    )

    print(
        f"Negative 95% displacement : "
        f"{depth_result['negative_95_mm']:.4f} mm"
    )

    print("=" * 65)


    # ========================================================
    # VALUES USED IN CURRENT VISUALIZATION
    # ========================================================

    if np.isfinite(surface_width_mm):
        width = surface_width_mm
    else:
        width = global_x_mm

    height = float(
        y_result[
            "boundary_arc_mm"
        ]
    )

    depth = float(
        depth_result[
            "depth_magnitude_mm"
        ]
    )


    # ========================================================
    # SAVE MEASUREMENT SUMMARY
    # ========================================================

    measurement_summary = {
        "known_reference_mm": float(
            KNOWN_REFERENCE_MM
        ),
        "x": {
            "global_projection_mm": float(
                global_x_mm
            ),
            "center_surface_width_mm": float(
                center_surface_width_mm
            ),
            "boundary_surface_width_mm": float(
                surface_width_mm
            ),
            "error_vs_reference_mm": float(
                surface_width_mm
                - KNOWN_REFERENCE_MM
            ),
        },
        "y": y_result,
        "depth": depth_result,
    }

    with open(
        MEASUREMENT_SUMMARY_JSON_OUT,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            measurement_summary,
            f,
            indent=2,
        )

    print(
        f"Saved XYZ measurement summary: "
        f"{MEASUREMENT_SUMMARY_JSON_OUT}"
    )


    # ========================================================
    # SAVE DEFECT-ONLY PLY
    # ========================================================

    vertex = np.empty(
        len(defect_pts),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )

    vertex["x"] = defect_pts[:, 0]
    vertex["y"] = defect_pts[:, 1]
    vertex["z"] = defect_pts[:, 2]

    vertex["red"] = 255
    vertex["green"] = 0
    vertex["blue"] = 0

    PlyData(
        [
            PlyElement.describe(
                vertex,
                "vertex",
            )
        ],
        text=False,
    ).write(OUT_PLY)

    print(
        f"\nSaved defect-only .ply: "
        f"{OUT_PLY}"
    )


    # ========================================================
    # 2D VISUALIZATION
    # ========================================================

    x1, y1, x2, y2 = defect_stats["bbox_xyxy"]


    # --------------------------------------------------------
    # FULL IMAGE
    # --------------------------------------------------------

    full_preview = cv2.cvtColor(
        mod.to_uint8_display(
            reflectance_img
        ),
        cv2.COLOR_GRAY2BGR,
    )

    mod.draw_defect_overlay(
        full_preview,
        mask_bool,
        "",
    )


    legend = [
        (
            f"XZ boundary width: {width:.2f}mm  "
            f"Y arc: {height:.2f}mm  "
            f"Normal depth95: {depth:.2f}mm"
        ),
        (
            f"bbox rows [{y1}:{y2}] "
            f"cols [{x1}:{x2}] "
            f"({len(defect_pts)} pts)"
        ),
    ]


    cv2.rectangle(
        full_preview,
        (5, 5),
        (760, 55),
        (0, 0, 0),
        -1,
    )


    for i, line in enumerate(legend):

        cv2.putText(
            full_preview,
            line,
            (12, 25 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )


    cv2.imwrite(
        FULL_PREVIEW_OUT,
        full_preview,
    )

    print(
        f"Saved full-tyre preview: "
        f"{FULL_PREVIEW_OUT}"
    )


    # --------------------------------------------------------
    # ZOOMED IMAGE
    # --------------------------------------------------------

    SCALE = 6
    margin = 40


    cy0 = max(
        0,
        y1 - margin,
    )

    cy1 = min(
        H_full,
        y2 + margin,
    )

    cx0 = max(
        0,
        x1 - margin,
    )

    cx1 = min(
        W_full,
        x2 + margin,
    )


    base = mod.to_uint8_display(
        reflectance_img[
            cy0:cy1,
            cx0:cx1,
        ]
    )


    base = cv2.resize(
        base,
        (
            base.shape[1] * SCALE,
            base.shape[0] * SCALE,
        ),
        interpolation=cv2.INTER_CUBIC,
    )


    zoom = cv2.cvtColor(
        base,
        cv2.COLOR_GRAY2BGR,
    )


    mask_crop = mask_bool[
        cy0:cy1,
        cx0:cx1,
    ].astype(np.uint8)


    mask_crop = cv2.resize(
        mask_crop,
        (
            mask_crop.shape[1] * SCALE,
            mask_crop.shape[0] * SCALE,
        ),
        interpolation=cv2.INTER_NEAREST,
    )


    mod.draw_defect_overlay(
        zoom,
        mask_crop > 0,
        "",
    )


    zx1 = (x1 - cx0) * SCALE
    zy1 = (y1 - cy0) * SCALE

    zx2 = (x2 - cx0) * SCALE
    zy2 = (y2 - cy0) * SCALE


    arrow_color = (
        0,
        255,
        255,
    )


    zh, zw = zoom.shape[:2]


    # --------------------------------------------------------
    # X-Z SURFACE WIDTH ARROW
    # --------------------------------------------------------

    ay = min(
        zh - 30,
        zy2 + 30,
    )


    cv2.arrowedLine(
        zoom,
        (zx1, ay),
        (zx2, ay),
        arrow_color,
        2,
        tipLength=0.08,
    )


    cv2.arrowedLine(
        zoom,
        (zx2, ay),
        (zx1, ay),
        arrow_color,
        2,
        tipLength=0.08,
    )


    cv2.putText(
        zoom,
        f"XZ boundary width {width:.2f}mm",
        (
            zx1,
            min(
                zh - 6,
                ay + 20,
            ),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        arrow_color,
        1,
        cv2.LINE_AA,
    )


    # --------------------------------------------------------
    # Y SPAN ARROW - STILL DIAGNOSTIC
    # --------------------------------------------------------

    ax = min(
        zw - 15,
        zx2 + 30,
    )


    cv2.arrowedLine(
        zoom,
        (ax, zy1),
        (ax, zy2),
        arrow_color,
        2,
        tipLength=0.08,
    )


    cv2.arrowedLine(
        zoom,
        (ax, zy2),
        (ax, zy1),
        arrow_color,
        2,
        tipLength=0.08,
    )


    y_label = (
        f"Y arc {height:.2f}mm"
    )


    (text_width, _), _ = cv2.getTextSize(
        y_label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        1,
    )


    text_x = min(
        zw - text_width - 4,
        ax + 8,
    )


    cv2.putText(
        zoom,
        y_label,
        (
            text_x,
            (zy1 + zy2) // 2,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        arrow_color,
        1,
        cv2.LINE_AA,
    )


    # --------------------------------------------------------
    # Z RANGE - DIAGNOSTIC ONLY
    # --------------------------------------------------------

    cv2.rectangle(
        zoom,
        (0, zh - 28),
        (zw, zh),
        (0, 0, 0),
        -1,
    )


    cv2.putText(
        zoom,
        (
            f"Normal depth95 {depth:.2f}mm"
        ),
        (8, zh - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )


    cv2.imwrite(
        ZOOM_PREVIEW_OUT,
        zoom,
    )


    print(
        f"Saved zoomed preview: "
        f"{ZOOM_PREVIEW_OUT}"
    )


else:

    print(
        "No points fell inside the mask -- "
        "check the mask/stats file paths."
    )