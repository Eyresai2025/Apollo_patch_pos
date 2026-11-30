"""
detect_and_crop_fast.py
------------------------
Adapter: exposes the new phase-independent ROI-pair detection
(r_locator_fast, ported from sidewall1_new_2.py) using the SAME return shape
as detect_and_crop_utils.detect_r_bands(), so the main pipeline's downstream
code (crop_between_first_two_r_bands, JSON building, cycle-time reporting)
needs no changes beyond choosing which detector populates
(r_match_boxes, r_bands, r_detection_metadata).

What changed versus the previous version
----------------------------------------
* Detection no longer assumes R1 sits near its taught Y. The tyre can start
  at any rotational phase, so ROI1 is searched over the full height and ROI2
  is found one revolution away (forward or backward).
* A pair is accepted on geometry + (recipe score OR template identity), the
  same rule sidewall1_new_2.py uses to decide a crop is valid.
* The recipe is the new-schema JSON written by teach_fast_recipe.py.
* `scale` is accepted for call-compatibility but no longer used: the engine
  already does its own coarse (FAST_SEARCH_SCALE) -> full-resolution refine,
  so down-scaling the whole image first would only lose accuracy.

Kept from the previous version
------------------------------
The contrast-crushing fix. 16-bit sources are percentile-stretched with the
existing detect_and_crop_utils.stretch_gray before matching, and the template
is cut from the same stretched domain at teach time. (A naive 16-bit ->
8-bit cv2.IMREAD_GRAYSCALE does a fixed /256 and crushes real tyre contrast
into the bottom third of the 8-bit range.)

Failure behaviour is unchanged: if a valid pair is not found, `bands` has
fewer than two entries and the caller's existing "fewer_than_two_R_bands"
path handles it.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from . import detect_and_crop_utils as dc
from . import r_locator_fast as rlf


def load_fast_recipe(recipe_path: str | Path) -> dict:
    """Load + normalise the taught recipe once at start-up and reuse it."""
    return rlf.load_recipe(recipe_path)


def detect_r_bands_fast(
    raw_image: np.ndarray,
    recipe: dict | str | Path,
    scale: int = 1,                 # accepted for compatibility; unused
    second_pad: int | None = None,  # optional override of ROI2 Y window
    x_pad: int | None = None,       # optional override of ROI2 X window
    verbose: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Locate the two ROI/R marks using the taught recipe.

    `recipe` may be the dict from load_fast_recipe() (preferred: load once) or
    a path to the recipe JSON.

    Returns (boxes, bands, metadata) in the exact shape
    detect_and_crop_utils.detect_r_bands() returns:
      - boxes: list of {box:[x1,y1,x2,y2], score, center_x, center_y,
        tile_offset_x, tile_offset_y}
      - bands: list of {top_y, bottom_y_inclusive, center_y, height}
      - metadata: same key set as the tiled detector's (keys that don't apply
        are None) plus additive traceability keys (see bottom of function).

    Boxes/bands are ordered top-to-bottom, so bands[0]/bands[1] are exactly
    what crop_between_first_two_r_bands() expects.
    """
    detection_start = perf_counter()

    recipe = rlf.load_recipe(recipe)

    # Overrides map onto the engine's own ROI2 window settings.
    if second_pad is not None or x_pad is not None:
        recipe = dict(recipe)
        if second_pad is not None:
            recipe["_fast_r2_y_margin"] = max(1, int(second_pad))
        if x_pad is not None:
            recipe["_fast_r2_x_pad"] = max(1, int(x_pad))

    # Percentile stretch -- the contrast-crushing fix (see module docstring).
    stretched = dc.to_detection_gray(raw_image)
    image_height, image_width = stretched.shape[:2]

    template, template_cache = rlf.get_runtime(recipe)
    template_height, template_width = template.shape[:2]

    result = rlf.detect_pair(stretched, recipe, template_cache)

    boxes: list[dict] = []
    bands: list[dict] = []

    if result["found"]:
        for cand in (result["top"], result["bottom"]):
            x, y = int(cand["x"]), int(cand["y"])
            w, h = int(cand["template_w"]), int(cand["template_h"])

            boxes.append({
                "box": [x, y, x + w, y + h],
                "score": float(cand["score"]),
                "center_x": x + w // 2,
                "center_y": y + h // 2,
                "tile_offset_x": 0,
                "tile_offset_y": 0,
            })

            bands.append({
                "top_y": y,
                "bottom_y_inclusive": y + h - 1,
                "center_y": y + h // 2,
                "height": h,
            })

    sx0, sx1 = result["search_band"]
    search_width = int(sx1 - sx0)
    top, bottom = result.get("top"), result.get("bottom")

    metadata = {
        "method": "phase_independent_roi_pair",
        "image_width": int(image_width),
        "image_height": int(image_height),
        "template_width": int(template_width),
        "template_height": int(template_height),
        "tile_height": int(template_height),
        "tile_width": int(template_width),
        "tile_count": 1,
        "matched_tile_count": len(boxes),
        "match_box_count": len(boxes),
        "R_band_count": len(bands),
        "match_threshold": float(result["threshold"]),
        "search_x_start_ratio": int(sx0) / float(image_width),
        "search_x_end_ratio": int(sx1) / float(image_width),
        "search_x_start": int(sx0),
        "search_x_end_exclusive": int(sx1),
        "search_width": search_width,
        "minimum_band_height": None,
        "row_gap": None,
        "detection_time": float(perf_counter() - detection_start),
        # ---- additive, non-breaking traceability fields ----
        "recipe_model": recipe.get("_model"),
        "scale": 1,
        "circumference_px_used": int(recipe["_one_rev_height"]),
        "second_via": result.get("r2_mode"),
        "r1_mode": result.get("r1_mode"),
        "r2_mode": result.get("r2_mode"),
        "measured_gap": result.get("gap"),
        "measured_x_diff": result.get("x_diff"),
        "geometry_ok": result.get("geometry_ok"),
        "geometry_reason": result.get("geometry_reason"),
        "failure_reason": result.get("reason"),     # None when a pair was accepted
        "score_pass": result.get("score_pass"),
        "identity_ok": result.get("identity_ok"),
        "identity_scores": (
            None
            if result.get("identity_metrics") is None
            else {
                "top": result["identity_metrics"]["top"]["score"],
                "bottom": result["identity_metrics"]["bottom"]["score"],
                "required": result["identity_metrics"]["top"]["required"],
            }
        ),
        "template_scale": None if top is None else float(top["template_scale"]),
        "engine_timing": result.get("timing"),
    }

    if verbose and top is not None:
        print(
            f"[detect_r_bands_fast] found={result['found']} "
            f"{result['r1_mode']} | {result['r2_mode']} "
            f"y={top['y']}->{bottom['y']} gap={result.get('gap')} "
            f"scores={top['score']:.3f}/{bottom['score']:.3f}"
        )

    return boxes, bands, metadata
