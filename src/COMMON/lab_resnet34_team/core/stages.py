"""
Shared stage logic used by every per-side script and every main_* script.

    train_side / threshold_side / infer_side   -> do ONE side
    run_sides(stage, sides, ...)               -> loop over sides, one shared model, summary table
    side_main(stage, side)                     -> CLI entry used by sw1_train.py, tread_inference.py, ...
"""
import argparse
import shutil
import time
import traceback

import torch

import config as cfg
from core.detection import run_row_column_detection, stitch_all_source_images
from core.patchcore import PatchCoreModel, build_memory_bank, load_memory_bank, now_s
from core.thresholds import compute_thresholds, load_thresholds

STAGES = ("train", "threshold", "inference")


def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------- TRAIN -------------------------------------
def train_side(model, sku, side, force=False, **_) -> str:
    out_path = cfg.bank_path(sku, side)
    if out_path.is_file() and not force:
        print(f"[skip] {out_path} exists (use --force to rebuild)")
        return "skipped (bank exists)"
    meta = build_memory_bank(model, cfg.train_good_dir(sku, side), out_path)
    _free_gpu()
    print("[reminder] bank rebuilt -> re-run the threshold step for this side.")
    return f"bank vectors={meta['num_vectors']}"


# ----------------------------- THRESHOLD -----------------------------------
def threshold_side(model, sku, side, **_) -> str:
    bank, bank_meta = load_memory_bank(cfg.bank_path(sku, side), model)
    payload = compute_thresholds(
        model, bank, bank_meta, sku=sku, side=side,
        threshold_folder=cfg.threshold_good_dir(sku, side),
        json_path=cfg.threshold_json_path(sku, side),
        csv_path=cfg.good_scores_csv_path(sku, side),
    )
    del bank
    _free_gpu()
    return f"{len(payload['columns'])} cols, {len(payload['rows'])} rows"


# ------------------------------ INFERENCE ----------------------------------
def collect_final(tyre_id, side):
    dst = cfg.RUNS_ROOT / tyre_id / "_final" / side
    dst.mkdir(parents=True, exist_ok=True)
    cropped = cfg.run_dir(tyre_id, side) / f"{side}_cropped.png"
    if cropped.is_file():
        shutil.copy2(cropped, dst / cropped.name)
    stitched_dir = cfg.run_dir(tyre_id, side) / "detection_results" / "stitched_detection"
    for f in sorted(stitched_dir.glob("*_detection.png")):
        shutil.copy2(f, dst / f.name)
        print(f"[final] {side}: {f.name} -> {dst}")


def infer_side(model, sku, side, tyre_id, **_) -> str:
    patches_dir = cfg.run_dir(tyre_id, side) / "patches_rtor1"
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"No patches for {side}: {patches_dir} (run 01_crop_and_patch.py first)")

    bank, bank_meta = load_memory_bank(cfg.bank_path(sku, side), model)
    thresholds = load_thresholds(cfg.threshold_json_path(sku, side), bank_meta)

    result_dir = cfg.run_dir(tyre_id, side) / "detection_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    results = run_row_column_detection(model, bank, thresholds,
                                       patches_dir=patches_dir, result_dir=result_dir)
    stitch_all_source_images(results, result_dir / "stitched_detection")
    collect_final(tyre_id, side)

    defective = sum(1 for r in results if r.is_defective)
    print(f"[done] {side}: {len(results)} patches, {defective} defective -> {result_dir}")
    del bank
    _free_gpu()
    return f"defective_patches={defective}"


_FUNCS = {"train": train_side, "threshold": threshold_side, "inference": infer_side}


# ------------------------------- RUNNER ------------------------------------
def run_sides(stage, sides, sku, tyre_id=None, force=False, stop_on_error=False) -> int:
    fn = _FUNCS[stage]
    model = PatchCoreModel()          # backbone loaded once, shared by all sides
    extra = f" | tyre: {tyre_id}" if stage == "inference" else ""
    print(f"[{now_s()}] {stage.upper()} | device: {model.device} | SKU: {sku}{extra}")

    summary = []
    for side in sides:
        print(f"\n{'#' * 76}\n# {stage.upper()} {side.upper()}\n{'#' * 76}", flush=True)
        start = time.perf_counter()
        try:
            detail = fn(model, sku, side, tyre_id=tyre_id, force=force)
            summary.append((side, True, detail, time.perf_counter() - start))
        except Exception as exc:      # one bad side shouldn't kill the others
            traceback.print_exc()
            summary.append((side, False, str(exc), time.perf_counter() - start))
            if stop_on_error:
                break

    print(f"\n{'=' * 76}\nSUMMARY  {stage}  (sku {sku}{extra})\n{'=' * 76}")
    for side, ok, detail, secs in summary:
        print(f"  {side:10s} {'OK    ' if ok else 'FAILED'}  {secs / 60:5.1f} min  {detail}")
    if stage == "inference":
        print("Results:", cfg.RUNS_ROOT / tyre_id)
    return 0 if all(ok for _, ok, _, _ in summary) else 1


# -------------------------------- CLI --------------------------------------
def _add_common(ap, stage):
    ap.add_argument("--sku", default=cfg.SKU, help="SKU whose data/models to use")
    if stage == "train":
        ap.add_argument("--force", action="store_true", help="rebuild even if a bank exists")
    if stage == "inference":
        ap.add_argument("--tyre-id", default=cfg.TYRE_FOLDER.name, help="folder name under RUNS_ROOT")
    ap.add_argument("--stop-on-error", action="store_true")


def side_main(stage: str, side: str) -> int:
    """Entry point for a single-side script (e.g. tread_inference.py)."""
    ap = argparse.ArgumentParser(description=f"{stage} for side '{side}'")
    _add_common(ap, stage)
    a = ap.parse_args()
    return run_sides(stage, [side], a.sku, getattr(a, "tyre_id", None),
                     getattr(a, "force", False), a.stop_on_error)


def all_main(stage: str) -> int:
    """Entry point for main_train.py / main_threshold.py / main_inference.py."""
    ap = argparse.ArgumentParser(description=f"{stage} for all sides (or a subset)")
    ap.add_argument("sides", nargs="*", help=f"subset of sides (default: all). Choices: {', '.join(cfg.SIDES)}")
    _add_common(ap, stage)
    a = ap.parse_args()
    bad = [s for s in a.sides if s not in cfg.SIDES]
    if bad:
        ap.error(f"unknown side(s): {bad}. Choose from {cfg.SIDES}")
    return run_sides(stage, a.sides or cfg.SIDES, a.sku, getattr(a, "tyre_id", None),
                     getattr(a, "force", False), a.stop_on_error)
