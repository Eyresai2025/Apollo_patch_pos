"""
Inference engine (stage 04): row/column-aware detection, false-positive filter,
sub-patch localisation, heatmap overlays and restitching.
Needs a trained memory bank + a thresholds payload -- never reads train/test good folders.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

import config as cfg
from core.patchcore import (PatchCoreModel, batched, list_images, now_s,
                            open_output_csv, parse_patch_metadata)


# ============================ HEATMAP OVERLAY =================================
def save_heatmap_overlay(patch_path: Path, heatmap: torch.Tensor, out_path: Path,
                         alpha: float = cfg.HEATMAP_ALPHA) -> None:
    hm = heatmap.numpy()
    norm = (hm - float(hm.min())) / (float(hm.max()) - float(hm.min()) + 1e-8)
    r = np.clip(1.5 - np.abs(4 * norm - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * norm - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * norm - 1), 0, 1)
    color_img = Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8), mode="RGB")
    with Image.open(patch_path) as base:
        base_rgb = base.convert("RGB").resize((norm.shape[1], norm.shape[0]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.blend(base_rgb, color_img, alpha).save(out_path)


# ============================ FALSE-POSITIVE FILTER ===========================
def largest_blob_area(mask: np.ndarray, connectivity8: bool) -> int:
    if not mask.any():
        return 0
    structure = np.ones((3, 3), dtype=int) if connectivity8 else None
    labeled, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return 0
    return int(np.max(ndimage.sum(mask, labeled, index=range(1, n + 1))))


def combined_pixel_mask(heatmap_np, column_threshold, row_threshold, mode) -> np.ndarray:
    mask_col = heatmap_np > column_threshold
    mask_row = heatmap_np > row_threshold
    return (mask_col & mask_row) if mode == "AND" else (mask_col | mask_row)


# ============================ SUB-PATCH DETECTION =============================
@dataclass
class SubPatchResult:
    grid_row: int
    grid_col: int
    score: float
    column_threshold: float
    row_threshold: float
    is_defective_column: bool
    is_defective_row: bool
    is_defective_raw: bool
    blob_area_px: int
    passes_area_filter: bool
    is_defective: bool
    local_x1: int
    local_y1: int
    local_x2: int
    local_y2: int


def compute_sub_patch_results(heatmap_np, grid_size, column_threshold, row_threshold,
                              mode, patch_width, patch_height) -> list[SubPatchResult]:
    h, w = heatmap_np.shape
    sx, sy = patch_width / w, patch_height / h
    row_bounds = [round(i * h / grid_size) for i in range(grid_size + 1)]
    col_bounds = [round(i * w / grid_size) for i in range(grid_size + 1)]

    results: list[SubPatchResult] = []
    for gr in range(grid_size):
        y0, y1 = row_bounds[gr], row_bounds[gr + 1]
        for gc in range(grid_size):
            x0, x1 = col_bounds[gc], col_bounds[gc + 1]
            cell = heatmap_np[y0:y1, x0:x1]
            flat = cell.reshape(-1)
            if cfg.SUB_PATCH_SCORE_AGGREGATION == "top_k_mean":
                k = max(1, int(cfg.SUB_PATCH_TOP_K_FRACTION * flat.size))
                score = float(np.partition(flat, -k)[-k:].mean())
            else:
                score = float(flat.max())

            col_hit = score > column_threshold
            row_hit = score > row_threshold
            raw = (col_hit and row_hit) if mode == "AND" else (col_hit or row_hit)

            blob, passes = 0, True
            if raw and cfg.ENABLE_MIN_AREA_FILTER:
                blob = largest_blob_area(combined_pixel_mask(cell, column_threshold, row_threshold, mode),
                                         cfg.CONNECTIVITY_8)
                passes = blob >= cfg.SUB_PATCH_MIN_DEFECT_AREA_PX

            results.append(SubPatchResult(
                grid_row=gr, grid_col=gc, score=score,
                column_threshold=column_threshold, row_threshold=row_threshold,
                is_defective_column=col_hit, is_defective_row=row_hit, is_defective_raw=raw,
                blob_area_px=blob, passes_area_filter=passes, is_defective=raw and passes,
                local_x1=int(round(x0 * sx)), local_y1=int(round(y0 * sy)),
                local_x2=max(int(round(x1 * sx)) - 1, int(round(x0 * sx))),
                local_y2=max(int(round(y1 * sy)) - 1, int(round(y0 * sy))),
            ))
    return results


# ============================ RESULT + STITCHING ==============================
@dataclass
class PatchResult:
    path: Path
    side: str
    source_image_key: str
    row: Optional[int]
    col: Optional[int]
    width: int
    height: int
    score: float
    column_threshold: float
    row_threshold: float
    is_defective_column: bool
    is_defective_row: bool
    is_defective_raw: bool = False
    blob_area_px: int = 0
    passes_area_filter: bool = True
    is_defective: bool = False
    x: int = 0
    y: int = 0
    sub_patches: list[SubPatchResult] = field(default_factory=list)


def apply_grid_coordinates(results: list[PatchResult]) -> None:
    rows = sorted({r.row for r in results if r.row is not None})
    cols = sorted({r.col for r in results if r.col is not None})

    if not rows or not cols or len(rows) * len(cols) < len(results):
        for i, r in enumerate(results):
            r.row = i // cfg.PATCHES_PER_ROW_FALLBACK
            r.col = i % cfg.PATCHES_PER_ROW_FALLBACK
        rows = sorted({r.row for r in results})
        cols = sorted({r.col for r in results})

    row_heights = {row: max(r.height for r in results if r.row == row) for row in rows}
    col_widths = {col: max(r.width for r in results if r.col == col) for col in cols}

    y_off, y = {}, 0
    for row in rows:
        y_off[row] = y
        y += row_heights[row]
    x_off, x = {}, 0
    for col in cols:
        x_off[col] = x
        x += col_widths[col]
    for r in results:
        r.x, r.y = x_off[r.col], y_off[r.row]


def create_stitched_image(results: list[PatchResult]) -> Image.Image:
    w = max(r.x + r.width for r in results)
    h = max(r.y + r.height for r in results)
    stitched = Image.new("RGB", (w, h), cfg.CANVAS_BACKGROUND)
    for r in results:
        with Image.open(r.path) as patch:
            stitched.paste(patch.convert("RGB"), (r.x, r.y))
    return stitched


def draw_detection_boxes(stitched: Image.Image, results: list[PatchResult]) -> Image.Image:
    output = stitched.copy()
    draw = ImageDraw.Draw(output)
    for r in results:
        if not r.is_defective:
            continue
        x1, y1 = r.x, r.y
        x2, y2 = r.x + r.width - 1, r.y + r.height - 1
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=cfg.BOX_WIDTH)
        if cfg.DRAW_SCORE_LABELS:
            tags = []
            if r.is_defective_column:
                tags.append(f"C>{r.column_threshold:.3f}")
            if r.is_defective_row:
                tags.append(f"R>{r.row_threshold:.3f}")
            label = f"{r.score:.3f} [{' & '.join(tags)}]"
            tx, ty = x1 + cfg.BOX_WIDTH + 2, y1 + cfg.BOX_WIDTH + 2
            box = draw.textbbox((tx, ty), label)
            draw.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2],
                           fill=(255, 255, 255), outline=(255, 0, 0))
            draw.text((tx, ty), label, fill=(255, 0, 0))

        if cfg.DRAW_SUB_PATCH_BOXES:
            for sp in r.sub_patches:
                if not sp.is_defective:
                    continue
                sx1, sy1 = r.x + sp.local_x1, r.y + sp.local_y1
                sx2, sy2 = r.x + sp.local_x2, r.y + sp.local_y2
                draw.rectangle([sx1, sy1, sx2, sy2], outline=cfg.SUB_PATCH_BOX_COLOR,
                               width=cfg.SUB_PATCH_BOX_WIDTH)
                if cfg.DRAW_SCORE_LABELS:
                    draw.text((sx1 + cfg.SUB_PATCH_BOX_WIDTH + 1, sy1 + cfg.SUB_PATCH_BOX_WIDTH + 1),
                              f"{sp.score:.3f}", fill=cfg.SUB_PATCH_BOX_COLOR)
    return output


def stitch_all_source_images(results: list[PatchResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, list[PatchResult]] = defaultdict(list)
    for r in results:
        by_source[r.source_image_key].append(r)

    print(f"[{now_s()}] Restitching {len(by_source)} source image(s) from {len(results)} patches...")
    for key, group in sorted(by_source.items()):
        apply_grid_coordinates(group)
        original = create_stitched_image(group)
        detection = draw_detection_boxes(original, group)

        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
        detection_path = out_dir / f"{safe}_detection.png"
        original.save(out_dir / f"{safe}_original.png")
        detection.save(detection_path)

        n_def = sum(1 for r in group if r.is_defective)
        n_sub = sum(1 for r in group for sp in r.sub_patches if sp.is_defective)
        print(f"[{now_s()}] {key}: {len(group)} patches, {n_def} defective, "
              f"{n_sub} defective sub-patches -> {detection_path}")


# ================= ROW + COLUMN-AWARE DETECTION ===============================
def run_row_column_detection(
    model: PatchCoreModel,
    memory_bank: torch.Tensor,
    thresholds: dict,
    *,
    patches_dir: Path,
    result_dir: Path,
) -> list[PatchResult]:
    column_thresholds = {int(c): v["threshold"] for c, v in thresholds["columns"].items()}
    row_thresholds = {int(r): v["threshold"] for r, v in thresholds["rows"].items()}
    fallback = thresholds["fallback_threshold"]
    mode = thresholds.get("combination_mode", cfg.COMBINATION_MODE)

    all_paths = list_images(patches_dir)
    print(f"[{now_s()}] {patches_dir}: {len(all_paths)} images")

    heatmap_dir: Optional[Path] = result_dir / "heatmaps" if cfg.SAVE_HEATMAPS else None
    det_csv = result_dir / "patch_detection.csv"
    sub_csv = result_dir / "sub_patch_detection.csv"

    n_def = n_sub_def = col_fb = row_fb = n_heat = n_suppressed = 0
    results: list[PatchResult] = []
    done = 0

    f, det_actual = open_output_csv(det_csv)
    sub_f, sub_actual = open_output_csv(sub_csv) if cfg.ENABLE_SUB_PATCH_DETECTION else (None, None)

    try:
        writer = csv.writer(f)
        writer.writerow(["side", "patch_path", "patch_name", "source_image_key", "row", "col",
                         "anomaly_score", "column_threshold", "row_threshold",
                         "is_defective_column", "is_defective_row", "is_defective_raw",
                         "blob_area_px", "passes_area_filter", "is_defective", "combination_mode"])
        sub_writer = None
        if sub_f is not None:
            sub_writer = csv.writer(sub_f)
            sub_writer.writerow(["side", "patch_path", "patch_name", "source_image_key", "row", "col",
                                 "grid_row", "grid_col", "sub_patch_score",
                                 "column_threshold", "row_threshold",
                                 "is_defective_column", "is_defective_row",
                                 "blob_area_px", "passes_area_filter", "is_defective",
                                 "local_x1", "local_y1", "local_x2", "local_y2", "combination_mode"])

        for batch in batched(all_paths, cfg.IMAGE_BATCH_SIZE):
            scores, heatmaps = model.score_batch_with_heatmap(batch, memory_bank)

            for path, score, heatmap in zip(batch, scores, heatmaps):
                meta = parse_patch_metadata(path)
                row, col = meta["row"], meta["col"]

                if col is not None and col in column_thresholds:
                    col_thr = column_thresholds[col]
                else:
                    col_thr, col_fb = fallback, col_fb + 1
                if row is not None and row in row_thresholds:
                    row_thr = row_thresholds[row]
                else:
                    row_thr, row_fb = fallback, row_fb + 1

                col_hit = score > col_thr
                row_hit = score > row_thr
                raw = (col_hit and row_hit) if mode == "AND" else (col_hit or row_hit)

                with Image.open(path) as im:
                    width, height = im.size

                heatmap_np = heatmap.numpy()
                blob, passes = 0, True
                if raw and cfg.ENABLE_MIN_AREA_FILTER:
                    blob = largest_blob_area(combined_pixel_mask(heatmap_np, col_thr, row_thr, mode),
                                             cfg.CONNECTIVITY_8)
                    passes = blob >= cfg.MIN_DEFECT_AREA_PX
                is_def = raw and passes
                if raw and not passes:
                    n_suppressed += 1

                sub_patches: list[SubPatchResult] = []
                if is_def:
                    n_def += 1
                    if heatmap_dir is not None:
                        save_heatmap_overlay(path, heatmap, heatmap_dir / f"{path.stem}_heatmap.png")
                        n_heat += 1
                    if cfg.ENABLE_SUB_PATCH_DETECTION:
                        sub_patches = compute_sub_patch_results(
                            heatmap_np, cfg.SUB_PATCH_GRID_SIZE, col_thr, row_thr, mode, width, height)
                        n_sub_def += sum(1 for sp in sub_patches if sp.is_defective)
                        for sp in sub_patches:
                            sub_writer.writerow([
                                meta["side"], str(path), path.name, meta["source_image_key"],
                                "" if row is None else row, "" if col is None else col,
                                sp.grid_row, sp.grid_col, f"{sp.score:.8f}",
                                f"{sp.column_threshold:.8f}", f"{sp.row_threshold:.8f}",
                                sp.is_defective_column, sp.is_defective_row,
                                sp.blob_area_px, sp.passes_area_filter, sp.is_defective,
                                sp.local_x1, sp.local_y1, sp.local_x2, sp.local_y2, mode])

                results.append(PatchResult(
                    path=path, side=meta["side"], source_image_key=meta["source_image_key"],
                    row=row, col=col, width=width, height=height, score=score,
                    column_threshold=col_thr, row_threshold=row_thr,
                    is_defective_column=col_hit, is_defective_row=row_hit,
                    is_defective_raw=raw, blob_area_px=blob, passes_area_filter=passes,
                    is_defective=is_def, sub_patches=sub_patches))

                writer.writerow([
                    meta["side"], str(path), path.name, meta["source_image_key"],
                    "" if row is None else row, "" if col is None else col,
                    f"{score:.8f}", f"{col_thr:.8f}", f"{row_thr:.8f}",
                    col_hit, row_hit, raw, blob, passes, is_def, mode])

            done += len(batch)
            print(f"[{now_s()}] Detection progress: {done}/{len(all_paths)}")
    finally:
        f.close()
        if sub_f is not None:
            sub_f.close()

    print(f"[{now_s()}] Detection CSV: {det_actual}")
    if sub_actual:
        print(f"[{now_s()}] Sub-patch CSV: {sub_actual}")
    print(f"[{now_s()}] Mode: {mode} | Total: {len(all_paths)} | Defective: {n_def} | "
          f"Normal: {len(all_paths) - n_def}")
    if cfg.ENABLE_MIN_AREA_FILTER:
        print(f"[{now_s()}] Area filter (min {cfg.MIN_DEFECT_AREA_PX}px): suppressed {n_suppressed} patch(es)")
    if cfg.ENABLE_SUB_PATCH_DETECTION:
        print(f"[{now_s()}] Defective sub-patches: {n_sub_def}")
    if heatmap_dir is not None:
        print(f"[{now_s()}] Saved {n_heat} heatmap overlays to {heatmap_dir}")
    if col_fb:
        print(f"[{now_s()}] NOTE: {col_fb} patches used the fallback COLUMN threshold.")
    if row_fb:
        print(f"[{now_s()}] NOTE: {row_fb} patches used the fallback ROW threshold.")
    return results
