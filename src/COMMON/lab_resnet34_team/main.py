"""
main.py -- ONE-SHOT TYRE INSPECTION
    raw tyre folder -> organise -> crop 5 sides -> resize to multiple of 448
                    -> cut 448x448 patches -> run inference (all sides)

Put this file next to config.py, apollo_crop_module.py and the core/ package
(the one that provides core.stages used by main_inference.py).

Usage:
    python main.py                                   # everything, settings from config.py
    python main.py --tyre-folder D:\\raw\\8261        # another tyre
    python main.py --sku sku4                        # override SKU
    python main.py tread bead                        # only these sides
    python main.py --skip-crop                       # reuse existing crops, re-patch + infer
    python main.py --skip-crop --skip-patch          # inference only (patches already exist)
    python main.py --no-inference                    # crop + patch only

Note: Sidewall 1 is preferred when present; otherwise Sidewall 2 supplies
tread / innerwall / bead are cropped relative to.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import config as cfg  # sets OPENCV_IO_MAX_IMAGE_PIXELS before cv2 is imported

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cropping"))


# ============================ 1. ORGANISE ===================================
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


# ============================ 2. CROP + RESIZE ==============================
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


def crop_sides(tyre_folder: Path, out_root: Path, sides: list) -> None:
    import apollo_crop_module as acm

    # Prefer the previous Sidewall 1 reference when both images exist.
    # For two-camera lab captures, Sidewall 2 supplies the R anchor directly.
    if "sidewall1" in sides:
        reference_side = "sidewall1"
        template, recipe = cfg.SW1_TEMPLATE, cfg.SW1_RECIPE
    elif "sidewall2" in sides:
        reference_side = "sidewall2"
        template, recipe = cfg.SW2_TEMPLATE, cfg.SW2_RECIPE
    else:
        raise RuntimeError("Sidewall1 or Sidewall2 is required as the R reference")

    print(f"[R REFERENCE] {reference_side} selected for offset cropping", flush=True)
    reference = crop_sidewall(acm, tyre_folder, out_root, reference_side, template, recipe)
    anchor = dict(reference.r_anchor or {})
    if not anchor:
        raise RuntimeError(f"{reference_side} produced no R anchor; offset sides cannot be cropped")

    # When both sidewalls are requested, crop the other side independently.
    if "sidewall2" in sides and reference_side != "sidewall2":
        crop_sidewall(acm, tyre_folder, out_root, "sidewall2", cfg.SW2_TEMPLATE, cfg.SW2_RECIPE)

    for side in ("tread", "innerwall", "bead"):
        if side in sides:
            crop_offset(acm, tyre_folder, out_root, side, anchor)

    shutil.rmtree(out_root / "_temp", ignore_errors=True)


# ============================ 3. PATCHING ===================================
def patchify_side(out_root: Path, side: str) -> Path:
    """Cut <side>_cropped.png into PATCH_SIZE tiles named
    <side>_cropped__r000_c000.png (row/col are parsed later by inference)."""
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


# ============================ 4. INFERENCE ==================================
def run_inference(tyre_id: str, sku: str, sides: list) -> int:
    """Calls the existing core.stages pipeline exactly like main_inference.py,
    by building the same command line it would receive."""
    from core.stages import all_main

    old_argv = sys.argv
    sys.argv = ["main_inference.py", *sides, "--tyre-id", tyre_id, "--sku", sku]
    try:
        return all_main("inference") or 0
    finally:
        sys.argv = old_argv


# ================================= MAIN =====================================
def main() -> int:
    ap = argparse.ArgumentParser(description="All-in-one: crop -> resize -> patch -> inference.")
    ap.add_argument("sides", nargs="*", help=f"sides to run (default: all). Choices: {', '.join(cfg.SIDES)}")
    ap.add_argument("--tyre-folder", type=Path, default=cfg.TYRE_FOLDER, help="raw tyre folder")
    ap.add_argument("--sku", default=cfg.SKU, help="SKU whose memory bank + thresholds are used")
    ap.add_argument("--skip-crop", action="store_true", help="reuse existing <side>_cropped.png")
    ap.add_argument("--skip-patch", action="store_true", help="reuse existing patches_rtor1/")
    ap.add_argument("--no-inference", action="store_true", help="stop after cropping + patching")
    args = ap.parse_args()

    bad = [s for s in args.sides if s not in cfg.SIDES]
    if bad:
        ap.error(f"unknown side(s): {bad}. Choose from {cfg.SIDES}")
    sides = args.sides or list(cfg.SIDES)

    tyre_id = args.tyre_folder.name
    out_root = cfg.RUNS_ROOT / tyre_id
    print(f"Tyre id: {tyre_id}\nSKU:     {args.sku}\nSides:   {', '.join(sides)}\n"
          f"Raw:     {args.tyre_folder}\nOutput:  {out_root}\n")

    t0 = time.time()

    # ---- crop + resize
    if not args.skip_crop:
        print("=== [1/3] CROP + RESIZE ===")
        organize_folders(args.tyre_folder)
        crop_sides(args.tyre_folder, out_root, sides)

    # ---- patches
    if not args.skip_patch:
        print("\n=== [2/3] PATCHING ===")
        for side in sides:
            if (out_root / side / f"{side}_cropped.png").is_file():
                patchify_side(out_root, side)
            else:
                print(f"[warn] {side}: no cropped image, cannot cut patches")

    # ---- inference
    if args.no_inference:
        print(f"\nDone (no inference) in {time.time() - t0:.1f}s")
        return 0

    # only infer sides that actually have patches
    ready = [s for s in sides if (out_root / s / "patches_rtor1").is_dir()]
    skipped = [s for s in sides if s not in ready]
    if skipped:
        print(f"[warn] no patches for {skipped}; skipping their inference")
    if not ready:
        print("[error] nothing to run inference on.")
        return 1

    print("\n=== [3/3] INFERENCE ===")
    rc = run_inference(tyre_id, args.sku, ready)

    print(f"\nAll done in {time.time() - t0:.1f}s  ->  {out_root}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
