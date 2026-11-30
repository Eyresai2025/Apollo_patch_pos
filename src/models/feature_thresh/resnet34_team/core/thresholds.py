"""
Per-column / per-row threshold calculation (stage 03) and loading (stage 04).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import config as cfg
from core.patchcore import (PatchCoreModel, feature_settings, list_images, now_s,
                            parse_patch_metadata, score_folder)


def compute_thresholds(
    model: PatchCoreModel,
    memory_bank: torch.Tensor,
    bank_meta: dict,
    *,
    sku: str,
    side: str,
    threshold_folder: Path,
    json_path: Path,
    csv_path: Path,
) -> dict:
    good_paths = list_images(threshold_folder)
    print(f"[{now_s()}] Good patches for threshold calc: {len(good_paths)} ({threshold_folder})")
    good_scores = score_folder(model, memory_bank, good_paths)

    rows_out = []
    scores_by_col: dict[int, list[float]] = defaultdict(list)
    scores_by_row: dict[int, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    unparsed_col = unparsed_row = 0

    for path, score in zip(good_paths, good_scores):
        meta = parse_patch_metadata(path)
        rows_out.append((path, meta["side"], meta["source_image_key"], meta["row"], meta["col"], score))
        all_scores.append(score)
        if meta["col"] is None:
            unparsed_col += 1
        else:
            scores_by_col[meta["col"]].append(score)
        if meta["row"] is None:
            unparsed_row += 1
        else:
            scores_by_row[meta["row"]].append(score)

    if unparsed_col:
        print(f"[{now_s()}] WARNING: {unparsed_col} patches had no parseable col (excluded from per-column thresholds).")
    if unparsed_row:
        print(f"[{now_s()}] WARNING: {unparsed_row} patches had no parseable row (excluded from per-row thresholds).")

    fallback_threshold = float(np.percentile(np.asarray(all_scores, dtype=np.float64), cfg.DEFAULT_PERCENTILE))

    def axis_payload(scores_by_key, percentile_by_key, axis_name) -> dict:
        out = {}
        for key in sorted(scores_by_key):
            pct = percentile_by_key.get(key, cfg.DEFAULT_PERCENTILE)
            arr = np.asarray(scores_by_key[key], dtype=np.float64)
            out[str(key)] = {
                "threshold": float(np.percentile(arr, pct)),
                "percentile": float(pct),
                "sample_count": int(arr.size),
                "min_score": float(arr.min()),
                "max_score": float(arr.max()),
                "mean_score": float(arr.mean()),
            }
            if arr.size < 20:
                print(f"[{now_s()}] WARNING: {axis_name} {key} has only {arr.size} good samples -- "
                      f"its {pct} percentile threshold may be unstable.")
        return out

    payload = {
        "sku": sku,
        "side": side,
        "created": now_s(),
        "memory_bank_id": bank_meta.get("bank_id"),
        "memory_bank_vectors": bank_meta.get("num_vectors"),
        "coreset_sampling_ratio": bank_meta.get("coreset_sampling_ratio"),
        "default_percentile": float(cfg.DEFAULT_PERCENTILE),
        "combination_mode": cfg.COMBINATION_MODE,
        "score_aggregation": cfg.SCORE_AGGREGATION,
        "heatmap_smoothing_kernel": cfg.HEATMAP_SMOOTHING_KERNEL,
        **feature_settings(),
        "percentile_by_column": {str(c): p for c, p in cfg.PERCENTILE_BY_COLUMN.items()},
        "percentile_by_row": {str(r): p for r, p in cfg.PERCENTILE_BY_ROW.items()},
        "threshold_good_folder": str(threshold_folder),
        "total_good_patches": len(good_paths),
        "columns_detected": sorted(scores_by_col),
        "rows_detected": sorted(scores_by_row),
        "columns": axis_payload(scores_by_col, cfg.PERCENTILE_BY_COLUMN, "column"),
        "rows": axis_payload(scores_by_row, cfg.PERCENTILE_BY_ROW, "row"),
        "fallback_threshold": fallback_threshold,
        "fallback_note": "Used for any column/row not present above (unseen or unparseable at detection time).",
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[{now_s()}] {len(scores_by_col)} columns, {len(scores_by_row)} rows -> {json_path}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patch_path", "patch_name", "side", "source_image_key", "row", "col",
                    "anomaly_score", "column_percentile_applied", "row_percentile_applied"])
        for path, s, source, row, col, score in rows_out:
            cp = cfg.PERCENTILE_BY_COLUMN.get(col, cfg.DEFAULT_PERCENTILE) if col is not None else cfg.DEFAULT_PERCENTILE
            rp = cfg.PERCENTILE_BY_ROW.get(row, cfg.DEFAULT_PERCENTILE) if row is not None else cfg.DEFAULT_PERCENTILE
            w.writerow([str(path), path.name, s, source,
                        "" if row is None else row, "" if col is None else col,
                        f"{score:.8f}", cp, rp])
    print(f"[{now_s()}] Good-score CSV saved to {csv_path}")
    return payload


def load_thresholds(json_path: Path, bank_meta: dict | None = None) -> dict:
    """Loads thresholds.json for inference and sanity-checks it against the memory bank."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Thresholds not found: {json_path}  (run 03_calculate_thresholds.py first)")
    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    current = feature_settings()
    for key, value in current.items():
        if key in payload and payload[key] != value:
            raise ValueError(
                f"thresholds.json was calculated with {key}={payload[key]} but config.py now has {value}. "
                "Re-run stage 03 (and 02 if the bank was built with the old value).")
    for key in ("score_aggregation", "heatmap_smoothing_kernel"):
        cur = getattr(cfg, key.upper())
        if key in payload and payload[key] != cur:
            raise ValueError(
                f"thresholds.json was calculated with {key}={payload[key]} but config.py now has {cur}. "
                "Scores would not be comparable -- re-run stage 03.")

    if bank_meta and payload.get("memory_bank_id") and bank_meta.get("bank_id"):
        if payload["memory_bank_id"] != bank_meta["bank_id"]:
            raise ValueError(
                "thresholds.json was calculated against a DIFFERENT memory bank than the one on disk "
                "(the bank was rebuilt after thresholds were calculated). Re-run 03_calculate_thresholds.py.")
    return payload
