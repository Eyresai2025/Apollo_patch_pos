"""
MAIN -- CROP + PATCH + INFERENCE in one run

  raw tyre folder -> organise -> crop 5 sides -> resize to multiple of 448
                  -> cut 448x448 patches -> run anomaly inference on patches

Usage:
    python main.py                                  # everything, default tyre/sku from config.py
    python main.py --tyre-folder D:\\raw\\8261
    python main.py --sku sku4
    python main.py tread bead                       # only these sides
    python main.py --skip-crop                      # re-cut patches from existing crops, then infer
    python main.py --skip-patch                     # crop only (then infer on existing patches)
    python main.py --skip-inference                 # crop + patch only (old stage 01)
    python main.py --inference-only                 # inference only (old main_inference.py)

Note: sidewall1 is preferred when present; otherwise sidewall2 supplies
the R anchor for tread / innerwall / bead. Offset calibration must match the chosen reference.
"""
import argparse
import shutil
import sys
from pathlib import Path

import config as cfg  # sets OPENCV_IO_MAX_IMAGE_PIXELS before cv2 is imported

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "cropping"))


# ============================ ORGANISE ======================================
def organize_folders(tyre_folder: Path) -> None:
    """8260/bead.png -> 8260/bead/bead.png"""
    for side in cfg.SIDES:
        src = tyre_folder / f"{side}.png"
        dst_dir = tyre_folder / side
        dst = dst_dir / src.name
        if dst.is_file():
            print(f"[skip] {dst} already there")
            continue
        if not src.is_file():
            print(f"[warn] missing {src}")
            continue
        dst_dir.mkdir(exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"[moved] {src.name} -> {dst_dir}")


# ============================ CROP + RESIZE =================================
def nearest_multiple(value: int, base: int = cfg.MULTIPLE) -> int:
    return max(base, int(value / base + 0.5) * base)


def save_crop(result, out_root: Path, side: str) -> Path:
    out = out_root / side
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"{side}_cropped.png"

    img = cv2.imread(str(result.raw_crop_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not read crop: {result.raw_crop_path}")

    h, w = img.shape[:2]
    new_h, new_w = nearest_multiple(h), nearest_multiple(w)
    if (new_h, new_w) == (h, w):
        shutil.copy2(result.raw_crop_path, final)
    else:
        interp = cv2.INTER_AREA if new_h * new_w < h * w else cv2.INTER_LINEAR
        img = cv2.resize(img, (new_w, new_h), interpolation=interp)
        if not cv2.imwrite(str(final), img):
            raise RuntimeError(f"Failed to write {final}")
        print(f"[resize] {side}: {w}x{h} -> {new_w}x{new_h}")
    return final


def crop_sidewall(acm, tyre_folder: Path, out_root: Path, side: str, template: str, recipe: str):
    result = acm.crop_resize_sidewall_image(
        tyre_folder / side / f"{side}.png",
        out_root / "_temp" / side,
        side=side,
        r_template_path=template,
        resize_width=None,
        resize_height=None,
        r_detection_method="fast",
        r_recipe_path=recipe,
        r_fast_fallback_to_tiled=True,
        clear_output=True,
    )
    print(f"[ok] {side} cropped -> {save_crop(result, out_root, side)}")
    return result


def crop_offset(acm, tyre_folder: Path, out_root: Path, side: str, anchor: dict):
    result = acm.crop_resize_offset_image(
        tyre_folder / side / f"{side}.png",
        out_root / "_temp" / side,
        side=side,
        calibration_json_path=cfg.CALIBRATION[side],
        r_anchor=anchor,
        resize_width=None,
        resize_height=None,
        clear_output=True,
        allow_wrap=True,
    )
    print(f"[ok] {side} cropped -> {save_crop(result, out_root, side)}")
    return result


def crop_sides(tyre_folder: Path, out_root: Path, sides: list[str]) -> None:
    import apollo_crop_module as acm

    # Select the actual captured reference; never synthesize sidewall1 from sidewall2.
    # Preserve the original Sidewall 1 priority if both sides are provided.
    if "sidewall1" in sides:
        reference_side = "sidewall1"
    elif "sidewall2" in sides:
        reference_side = "sidewall2"
    else:
        raise RuntimeError(
            "An R-reference image is required: include sidewall1 or sidewall2 "
            "with the requested offset sides."
        )

    try:
        if reference_side == "sidewall1":
            reference_result = crop_sidewall(
                acm, tyre_folder, out_root, reference_side, cfg.SW1_TEMPLATE, cfg.SW1_RECIPE
            )
        else:
            reference_result = crop_sidewall(
                acm, tyre_folder, out_root, reference_side, cfg.SW2_TEMPLATE, cfg.SW2_RECIPE
            )
        anchor = dict(reference_result.r_anchor or {})
        if not anchor:
            raise RuntimeError(
                f"{reference_side} produced no R anchor; offset sides cannot be cropped."
            )
        print(f"[R REFERENCE] {reference_side} selected for offset cropping")

        # If both sidewalls were requested, crop the other one separately.
        other_side = "sidewall2" if reference_side == "sidewall1" else "sidewall1"
        if other_side in sides:
            template = cfg.SW2_TEMPLATE if other_side == "sidewall2" else cfg.SW1_TEMPLATE
            recipe = cfg.SW2_RECIPE if other_side == "sidewall2" else cfg.SW1_RECIPE
            crop_sidewall(acm, tyre_folder, out_root, other_side, template, recipe)

        for side in ("tread", "innerwall", "bead"):
            if side in sides:
                crop_offset(acm, tyre_folder, out_root, side, anchor)
    finally:
        shutil.rmtree(out_root / "_temp", ignore_errors=True)


# ============================ PATCHING ======================================
def patchify_side(out_root: Path, side: str) -> Path:
    """Cuts <side>_cropped.png into PATCH_SIZE x PATCH_SIZE patches named
    <side>_cropped__r000_c000.png (row/col parsed later by thresholds + inference)."""
    src = out_root / side / f"{side}_cropped.png"
    out = out_root / side / "patches_rtor1"

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read cropped image: {src}")

    H, W = img.shape[:2]
    P, S = cfg.PATCH_SIZE, cfg.PATCH_STEP
    if H < P or W < P:
        raise RuntimeError(f"{side}: image {W}x{H} is smaller than patch size {P}")

    if out.exists():
        shutil.rmtree(out)  # never mix old and new grids
    out.mkdir(parents=True)

    i_starts = list(range(0, H - P + 1, S))
    j_starts = list(range(0, W - P + 1, S))
    if i_starts[-1] != H - P:
        i_starts.append(H - P)
    if j_starts[-1] != W - P:
        j_starts.append(W - P)

    for r, i0 in enumerate(i_starts):
        for c, j0 in enumerate(j_starts):
            patch = img[i0:i0 + P, j0:j0 + P]
            if not cv2.imwrite(str(out / f"{src.stem}__r{r:03d}_c{c:03d}.png"), patch):
                raise RuntimeError(f"Failed to write patch r{r}_c{c} for {side}")

    print(f"[patch] {side}: {W}x{H} -> {len(i_starts)} rows x {len(j_starts)} cols "
          f"= {len(i_starts) * len(j_starts)} patches -> {out}")
    return out


# ============================ INFERENCE =====================================
def run_inference(tyre_id: str, sku: str, sides: list[str]) -> int:
    """Hands over to core.stages.all_main('inference'), which parses sys.argv
    itself (same as main_inference.py), so we rebuild argv for it."""
    from core.stages import all_main

    print(f"\n{'=' * 70}\nINFERENCE  tyre={tyre_id}  sku={sku}  sides={sides}\n{'=' * 70}")
    sys.argv = [sys.argv[0], *sides, "--tyre-id", tyre_id, "--sku", sku]
    return all_main("inference") or 0


# ================================= MAIN =====================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Crop raw tyre images, cut patches, run inference.")
    ap.add_argument("sides", nargs="*", help=f"sides to run (default: all). Choices: {', '.join(cfg.SIDES)}")
    ap.add_argument("--tyre-folder", type=Path, default=cfg.TYRE_FOLDER, help="raw tyre folder")
    ap.add_argument("--sku", default=cfg.SKU, help=f"SKU for memory bank + thresholds (default: {cfg.SKU})")
    ap.add_argument("--skip-crop", action="store_true", help="reuse existing <side>_cropped.png")
    ap.add_argument("--skip-patch", action="store_true", help="don't cut patches (use existing ones)")
    ap.add_argument("--skip-inference", action="store_true", help="crop + patch only")
    ap.add_argument("--inference-only", action="store_true", help="skip crop and patch, run inference only")
    args = ap.parse_args()

    bad = [s for s in args.sides if s not in cfg.SIDES]
    if bad:
        ap.error(f"unknown side(s): {bad}. Choose from {cfg.SIDES}")
    if args.inference_only and args.skip_inference:
        ap.error("--inference-only and --skip-inference contradict each other")
    sides = args.sides or cfg.SIDES

    tyre_id = args.tyre_folder.name
    out_root = cfg.RUNS_ROOT / tyre_id
    print(f"Tyre id: {tyre_id}\nSKU:     {args.sku}\nRaw:     {args.tyre_folder}\nOutput:  {out_root}")

    skip_crop = args.skip_crop or args.inference_only
    skip_patch = args.skip_patch or args.inference_only

    # ---- stage 1: crop ----
    if not skip_crop:
        organize_folders(args.tyre_folder)
        crop_sides(args.tyre_folder, out_root, sides)

    # ---- stage 2: patch ----
    if not skip_patch:
        for side in sides:
            if (out_root / side / f"{side}_cropped.png").is_file():
                patchify_side(out_root, side)
            else:
                print(f"[warn] {side}: no cropped image, cannot cut patches")

    # ---- stage 3: inference ----
    if args.skip_inference:
        print(f"\nCrop/patch done. Run inference later: python main.py --inference-only --tyre-folder {args.tyre_folder}")
        return 0

    # only infer sides that actually have patches
    ready = [s for s in sides if (out_root / s / "patches_rtor1").is_dir()]
    missing = [s for s in sides if s not in ready]
    if missing:
        print(f"[warn] no patches for {missing}; skipping inference on them")
    if not ready:
        print("[error] nothing to run inference on")
        return 1

    rc = run_inference(tyre_id, args.sku, ready)
    print("\nAll done." if rc == 0 else f"\nInference exited with code {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
