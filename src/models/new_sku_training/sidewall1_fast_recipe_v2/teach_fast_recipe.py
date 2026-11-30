"""
teach_fast_recipe.py
--------------------
Teach a recipe for the NEW detection logic (r_locator_fast, ported from
sidewall1_new_2.py) and ALSO save the sidewall R coordinates inside the same
recipe JSON for downstream calibration.

Why a bootstrap is still needed
-------------------------------
The new engine needs, per tyre model:
    template image, roi1_box, roi2_box, one_rev_height, score_threshold
The one-revolution height and the ROI2 box cannot be known from a single
template, so they are measured ONCE on the golden image with the existing
proven tiled detector. Everything at inspection time then uses the new
engine only.

Flow:
    golden sidewall image (16-bit)
    -> left-half tiled detector     : strong repeating R track, one_rev_height
    -> percentile stretch            : same domain as production
    -> cut template from stretched golden at the R1 box
    -> write recipe JSON in the sidewall1_new_2 schema (+ r_anchor block)
    -> VERIFY with the new engine on the golden image
    -> phase self-test (golden with rows removed from the top)
    -> debug overlay

The extra fields (r_anchor, r1_top_y, ...) are kept so calibration code that
reads them keeps working.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import detect_and_crop_utils as dc
from . import r_locator_fast as rlf


# ============================================================================
# PATHS - edit before running
# ============================================================================
GOLDEN_IMAGE_PATH = Path("golden.png")

R_TEMPLATE_PATH = Path("r_template.png")

RECIPE_OUT_DIR = Path("recipe_output")

MODEL_NAME = "SIDEWALL_TAUGHT_FROM_TILED"
ROI_NAME = "R"

# ============================================================================
# BOOTSTRAP SETTINGS - must match production tiled-detector settings
# ============================================================================
R_DETECTION_PATCH_HEIGHT = 1750
R_DETECTION_PATCH_WIDTH = 880
R_MATCH_THRESHOLD = 0.40
R_MIN_BAND_HEIGHT = 20
R_ROW_GAP = 5
R_BLUR_KERNEL = (5, 5)
# Sidewall1 production only searches the left half. Reject weak or spatially
# inconsistent bootstrap matches even when the UI threshold is very low.
BOOTSTRAP_MIN_PAIR_SCORE = 0.65
BOOTSTRAP_SCORE_DROP = 0.15
BOOTSTRAP_REPEAT_X_TOLERANCE = 100
BOOTSTRAP_GAP_TOLERANCE_RATIO = 0.01


# ============================================================================
# RECIPE SETTINGS for the new engine
# ============================================================================
# Same value sidewall1_new_2.py uses by default (FINAL_MIN_SCORE).
# NOTE: the previous fast recipe used 0.5. The new engine also accepts a pair
# by template identity (default floor = threshold - 0.08, min 0.28), so 0.40
# is the intended operating point. Raise it if you see false pairs.
RECIPE_SCORE_THRESHOLD = 0.40

PHASE_SEARCH_X_MARGIN = 250      # +/- px around the taught ROI X
PAIR_X_TOLERANCE = 250           # allowed error of ROI2.x - ROI1.x vs taught
FAST_R1_Y_MARGIN = 650           # anchored safety fallback only
SEARCH_MARGIN_Y = 2500           # wider anchored fallback only
FAST_R2_X_PAD = 100              # ROI2 search half-width around prediction
FIRST_HALF_THR = 0.18            # tyre-boundary threshold (slow fallback only)

# Verification tolerances (px) against the taught R1/R2 on the golden image.
VERIFY_Y_TOLERANCE = 5
PHASE_SELF_TEST_FRACTIONS = (0.35, 0.70)   # rows removed from top, as a fraction of R1_top_y
PHASE_SELF_TEST_MIN_R1_Y = 400

# ============================================================================
# DEBUG OUTPUT
# ============================================================================
SAVE_TEACH_DEBUG = True


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _box_for_band(boxes: list[dict], band: dict) -> dict:
    """The tiled match box that defines this band's top edge."""
    exact = [b for b in boxes if int(b["box"][1]) == int(band["top_y"])]
    if exact:
        return max(exact, key=lambda b: float(b.get("score", 0.0)))
    return min(boxes, key=lambda b: abs(int(b["box"][1]) - int(band["top_y"])))


def _select_repeating_r_track(boxes, image_shape):
    """Choose a strong, left-side repeating marker track, not the first two bands.

    Use adjacent observed matches; prefer corroborated tracks of 3+ occurrences.
    Never manufacture a missing coordinate or a revolution from a weak match.
    The two-match case still needs the independent runtime verification.
    """
    h, w = image_shape[:2]
    left_limit = w // 2 + 1
    left = [b for b in boxes if 0 <= int(b["box"][0]) < int(b["box"][2]) <= left_limit
            and 0 <= int(b["box"][1]) < int(b["box"][3]) <= h
            and np.isfinite(float(b["score"]))]
    if not left:
        raise RuntimeError("No bootstrap marker fits the Sidewall 1 left half.")
    floor = max(float(R_MATCH_THRESHOLD), BOOTSTRAP_MIN_PAIR_SCORE,
                max(float(b["score"]) for b in left) - BOOTSTRAP_SCORE_DROP)
    strong = sorted((b for b in left if float(b["score"]) >= floor),
                    key=lambda b: int(b["box"][1]))
    tracks = []
    for i, first in enumerate(strong):
        x, y, x2, y2 = map(int, first["box"])
        same_x = [b for b in strong[i+1:]
                  if abs(int(b["box"][0]) - x) <= BOOTSTRAP_REPEAT_X_TOLERANCE
                  and int(b["box"][1]) - y >= y2-y
                  and int(b["box"][2])-int(b["box"][0]) == x2-x
                  and int(b["box"][3])-int(b["box"][1]) == y2-y]
        if not same_x:
            continue
        # Only nearest non-overlapping occurrence at the same X can seed a
        # revolution; do not skip a detected marker to teach two revolutions.
        second = same_x[0]
        gap = int(second["box"][1]) - y
        track = [first, second]
        tolerance = max(10, int(round(gap * BOOTSTRAP_GAP_TOLERANCE_RATIO)))
        for b in same_x[1:]:
            step = int(b["box"][1]) - int(track[-1]["box"][1])
            if step < y2-y:
                continue
            if abs(step - gap) > tolerance:
                break
            track.append(b)
        tracks.append(track)
    if not tracks:
        raise RuntimeError(f"No strong repeating left-side R pair (score floor {floor:.3f}; "
                           f"{len(strong)} candidate(s)). Check the R template and golden image.")
    # A recurring track is stronger evidence than an isolated high-score pair.
    track = max(tracks, key=lambda t: (len(t), min(float(b["score"]) for b in t),
                                     sum(float(b["score"]) for b in t)/len(t),
                                     -int(t[0]["box"][1])))
    return track, floor


def _band_from_box(match):
    _, y, _, y2 = map(int, match["box"])
    return {"top_y": y, "bottom_y_inclusive": y2-1,
            "center_y": int(round((y+y2-1)/2)), "height": y2-y}


def build_recipe_payload(
    *,
    golden_image_path: Path,
    template_path: Path,
    r1_box: dict,
    r2_box: dict,
    top_band: dict,
    bottom_band: dict,
    one_rev_height: int,
    image_shape: tuple[int, int],
) -> dict:
    """Recipe JSON in the sidewall1_new_2 schema (+ calibration r_anchor)."""
    h, w = image_shape
    x1, y1, x2, y2 = [int(v) for v in r1_box["box"]]
    rx1, ry1, rx2, ry2 = [int(v) for v in r2_box["box"]]

    threshold = float(RECIPE_SCORE_THRESHOLD)

    payload = {
        "schema": "sidewall1_new_2",
        "model": MODEL_NAME,
        "roi_name": ROI_NAME,
        "roi_side": "left",
        "template_path": str(template_path),
        "template_file": template_path.name,

        # ---- taught geometry (golden image pixel space, stretched domain) ----
        "roi1_box": [x1, y1, x2, y2],
        "roi2_box": [rx1, ry1, rx2, ry2],
        "roi1_top_y": int(top_band["top_y"]),
        "roi2_top_y": int(bottom_band["top_y"]),
        "one_rev_height": int(one_rev_height),
        "band_cols": [x1, x2],
        "expected_center": [(x1 + x2) // 2, (y1 + y2) // 2],

        # ---- matching ----
        "method": int(cv2.TM_CCOEFF_NORMED),
        "score_threshold": threshold,
        "identity_min_score": float(
            max(rlf.IDENTITY_ABSOLUTE_MIN, threshold - rlf.IDENTITY_THRESHOLD_RELAX)
        ),

        # ---- search windows ----
        "phase_search_x_margin": int(PHASE_SEARCH_X_MARGIN),
        "pair_x_tolerance": int(PAIR_X_TOLERANCE),
        "fast_r1_y_margin": int(FAST_R1_Y_MARGIN),
        "search_margin_y": int(SEARCH_MARGIN_Y),
        "fast_r2_x_pad": int(FAST_R2_X_PAD),

        # ---- tyre boundary (slow fallback only) ----
        "first_half_thr": float(FIRST_HALF_THR),
        "use_image_mid_split": False,

        # ---- calibration anchor (unchanged contract) ----
        "r_anchor": {
            "source": "teach_fast_recipe",
            "coordinate_space": "golden_sidewall_image_pixels",
            "note": (
                "Saved from the golden sidewall image during teach. "
                "Calibration can use these directly and skip sidewall R detection."
            ),
            "golden_image": str(golden_image_path),
            "R1_top_y": int(top_band["top_y"]),
            "R2_top_y": int(bottom_band["top_y"]),
            "one_rev_height": int(one_rev_height),
            "R1_box_xyxy": [x1, y1, x2, y2],
            "R2_box_xyxy": [rx1, ry1, rx2, ry2],
            "R1_score": float(r1_box.get("score", 0.0)),
            "R2_score": float(r2_box.get("score", 0.0)),
            "R1_band": _json_safe(top_band),
            "R2_band": _json_safe(bottom_band),
            "teach_roi_xywh": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
        },
        "r1_top_y": int(top_band["top_y"]),
        "r2_top_y": int(bottom_band["top_y"]),
    }
    return payload


def verify_with_new_engine(
    stretched: np.ndarray,
    recipe_path: Path,
    taught_r1_y: int,
    taught_r2_y: int,
    debug_dir: Path | None,
    expected_pairs: list[tuple[int, int]] | None = None,
) -> dict:
    """Run the NEW engine on the golden image and compare with the taught Ys,
    then re-run on copies with rows removed from the top (different phase)."""
    recipe = rlf.load_recipe(recipe_path)
    _, cache = rlf.get_runtime(recipe)

    report: dict = {"ok": True, "cases": [], "y_tolerance_px": VERIFY_Y_TOLERANCE}

    known_pairs = expected_pairs or [(taught_r1_y, taught_r2_y)]

    def run_case(name: str, image: np.ndarray, exp_r1: int, exp_r2: int, shift: int = 0):
        res = rlf.detect_pair(image, recipe, cache)
        allowed = [(a-shift, b-shift) for a,b in known_pairs
                   if a-shift >= 0 and b-shift < image.shape[0]]
        # Production may choose either adjacent pair in a 3+ revolution image.
        # Verify against independently observed bootstrap positions, never against
        # a synthetic modulo or the engine's own predicted revolution.
        if res.get("found") and res.get("top") is not None and res.get("bottom") is not None and allowed:
            ya, yb = int(res["top"]["y"]), int(res["bottom"]["y"])
            exp_r1, exp_r2 = min(allowed, key=lambda p: max(abs(ya-p[0]), abs(yb-p[1])))
        case = {
            "allowed_expected_pairs": allowed,
            "name": name, "found": bool(res["found"]),
            "expected_r1_y": exp_r1, "expected_r2_y": exp_r2,
            "reason": res.get("reason"), "geometry_reason": res.get("geometry_reason"),
            "validation_reason": res.get("validation_reason"),
            "identity_metrics": _json_safe(res.get("identity_metrics")),
            "threshold": res.get("threshold"),
            "modes": f"{res['r1_mode']} | {res['r2_mode']}",
            "seconds": float(res["timing"]["total"]),
        }
        for label, key, expected in (("r1", "top", exp_r1), ("r2", "bottom", exp_r2)):
            candidate = res.get(key)
            if candidate is not None:
                case[f"{label}_y"] = int(candidate["y"])
                case[f"{label}_err"] = int(candidate["y"]) - expected
                case[f"{label}_score"] = float(candidate["score"])
        case["ok"] = bool(res["found"] and all(
            abs(case.get(f"{label}_err", float("inf"))) <= VERIFY_Y_TOLERANCE
            for label in ("r1", "r2")
        ))
        if res["found"] and not case["ok"]:
            case["reason"] = "Detected pair exceeds taught Y tolerance"
        report["cases"].append(case)
        report["ok"] = report["ok"] and case["ok"]
        return res

    full = run_case("golden", stretched, taught_r1_y, taught_r2_y)

    # Phase self-test: remove rows from the top so the taught Y is wrong.
    if taught_r1_y >= PHASE_SELF_TEST_MIN_R1_Y:
        for frac in PHASE_SELF_TEST_FRACTIONS:
            k = int(taught_r1_y * frac)
            if k < 1:
                continue
            run_case(
                f"phase_shift_-{k}px",
                np.ascontiguousarray(stretched[k:]),
                taught_r1_y - k,
                taught_r2_y - k,
                shift=k,
            )
    else:
        report["phase_self_test"] = (
            f"skipped (R1_top_y={taught_r1_y} < {PHASE_SELF_TEST_MIN_R1_Y}; "
            "not enough rows above R1 to shift the phase)"
        )

    # Persist the actual verification before attempting optional image output.
    report_path = recipe_path.parent / "V2_verification_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    if SAVE_TEACH_DEBUG and debug_dir is not None:
        try:
            out = rlf.save_debug_overlay(stretched, full, recipe, debug_dir / "P0_detection.jpg")
            report["overlay"] = str(out)
        except Exception as exc:
            report["overlay_warning"] = f"{type(exc).__name__}: {exc}"
        report_path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    return report


def teach(
    golden_image_path: Path = GOLDEN_IMAGE_PATH,
    r_template_path: Path = R_TEMPLATE_PATH,
    out_dir: Path = RECIPE_OUT_DIR,
    model: str = MODEL_NAME,
) -> tuple[Path, dict, dict]:
    global MODEL_NAME
    MODEL_NAME = model

    print("=" * 78)
    print("TEACH RECIPE FOR NEW ROI-PAIR DETECTION (sidewall1_new_2 logic)")
    print("=" * 78)

    if not golden_image_path.is_file():
        raise FileNotFoundError(f"Golden image not found: {golden_image_path}")

    raw_image = cv2.imread(str(golden_image_path), cv2.IMREAD_UNCHANGED)
    if raw_image is None:
        raise RuntimeError(f"Cannot read golden image: {golden_image_path}")

    r_template_blurred = dc.load_r_template(r_template_path, blur_kernel=R_BLUR_KERNEL)

    # ---------------------------------------------------------------- 1
    print("\n[1/6] Bootstrap: existing tiled detector, once, on the golden image...")
    r_match_boxes, r_bands, _ = dc.detect_r_bands(
        raw_image=raw_image,
        template_blurred=r_template_blurred,
        patch_height=R_DETECTION_PATCH_HEIGHT,
        patch_width=R_DETECTION_PATCH_WIDTH,
        match_threshold=R_MATCH_THRESHOLD,
        minimum_band_height=R_MIN_BAND_HEIGHT,
        row_gap=R_ROW_GAP,
        blur_kernel=R_BLUR_KERNEL,
        search_x_start_ratio=0.0,
        search_x_end_ratio=0.5,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = {
        "golden_image": str(golden_image_path), "image_shape": list(raw_image.shape),
        "dtype": str(raw_image.dtype), "band_count": len(r_bands),
        "bands": r_bands, "match_boxes": r_match_boxes,
        "match_threshold": R_MATCH_THRESHOLD,
    }
    (out_dir / "V2_bootstrap_report.json").write_text(
        json.dumps(_json_safe(bootstrap), indent=2), encoding="utf-8"
    )
    if len(r_bands) < 2:
        raise RuntimeError(
            f"Tiled detector found only {len(r_bands)} R band(s). "
            "Need 2 to measure one revolution and the ROI2 box."
        )

    track, score_floor = _select_repeating_r_track(r_match_boxes, raw_image.shape)
    r1_box, r2_box = track[:2]
    top_band, bottom_band = _band_from_box(r1_box), _band_from_box(r2_box)
    one_rev_height = int(bottom_band["top_y"] - top_band["top_y"])
    expected_pairs = [(int(a["box"][1]), int(b["box"][1]))
                      for a, b in zip(track, track[1:])]
    bootstrap.update(selection_policy="left_half_strong_repeating_track",
                     selection_score_floor=score_floor, selected_track=track,
                     expected_pairs=expected_pairs, one_rev_height=one_rev_height)
    (out_dir / "V2_bootstrap_report.json").write_text(
        json.dumps(_json_safe(bootstrap), indent=2), encoding="utf-8"
    )

    print(f"      R1_top_y={top_band['top_y']}  R2_top_y={bottom_band['top_y']}  "
          f"one_rev_height={one_rev_height}")
    print(f"      R1 box={r1_box['box']} score={r1_box['score']:.3f}")
    print(f"      R2 box={r2_box['box']} score={r2_box['score']:.3f}")

    # ---------------------------------------------------------------- 2
    print("\n[2/6] Percentile-stretching golden (same domain as production)...")
    out_dir.mkdir(parents=True, exist_ok=True)
    stretched = dc.to_detection_gray(raw_image)
    # Full-resolution debug PNG is not required by the detector.
    del raw_image
    H, W = stretched.shape

    # ---------------------------------------------------------------- 3
    print("\n[3/6] Cutting template from the stretched golden at the R1 box...")
    x1, y1, x2, y2 = [int(v) for v in r1_box["box"]]
    if x1 < 0 or y1 < 0 or x2 > W or y2 > H or x2 <= x1 or y2 <= y1:
        raise ValueError(f"R1 box {r1_box['box']} outside image {W}x{H}")
    template = np.ascontiguousarray(stretched[y1:y2, x1:x2])
    template_path = out_dir / f"{model}_R_template.png"
    if not cv2.imwrite(str(template_path), template):
        raise OSError(f"Unable to save template: {template_path}")
    print(f"      template {template.shape[1]}x{template.shape[0]} -> {template_path}")

    # ---------------------------------------------------------------- 4
    print("\n[4/6] Writing recipe JSON...")
    payload = build_recipe_payload(
        golden_image_path=golden_image_path,
        template_path=template_path,
        r1_box=r1_box,
        r2_box=r2_box,
        top_band=top_band,
        bottom_band=bottom_band,
        one_rev_height=one_rev_height,
        image_shape=(H, W),
    )
    recipe_path = out_dir / f"{model}_recipe.json"
    recipe_path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    print(f"      Recipe saved: {recipe_path}")

    # ---------------------------------------------------------------- 5
    print("\n[5/6] Verifying with the NEW engine on the golden image...")
    debug_dir = out_dir / f"{model}_debug" if SAVE_TEACH_DEBUG else None
    report = verify_with_new_engine(
        stretched,
        recipe_path,
        taught_r1_y=int(top_band["top_y"]),
        taught_r2_y=int(bottom_band["top_y"]),
        debug_dir=debug_dir,
        expected_pairs=expected_pairs,
    )
    for c in report["cases"]:
        if c["found"]:
            print(
                f"      [{'OK ' if c['ok'] else 'BAD'}] {c['name']:<20} "
                f"R1 y={c['r1_y']} (err {c['r1_err']:+d})  "
                f"R2 y={c['r2_y']} (err {c['r2_err']:+d})  "
                f"scores {c['r1_score']:.3f}/{c['r2_score']:.3f}  "
                f"{c['seconds']:.2f}s  {c['modes']}"
            )
        else:
            print(f"      [BAD] {c['name']:<20} NO PAIR  ({c.get('reason')})")
    if "phase_self_test" in report:
        print(f"      phase self-test: {report['phase_self_test']}")
    if "overlay" in report:
        print(f"      overlay: {report['overlay']}")

    # ---------------------------------------------------------------- 6
    print("\n[6/6] Result")
    print("=" * 78)
    print("RECIPE VERIFIED" if report["ok"]
          else "RECIPE FAILED VERIFICATION -- do not trust it; check the overlay")
    print("=" * 78)
    print(f"Recipe JSON : {recipe_path}")
    print("Saved R anchor:")
    print(json.dumps(payload["r_anchor"], indent=2))

    return recipe_path, payload, report


def main() -> None:
    _, _, report = teach()
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
