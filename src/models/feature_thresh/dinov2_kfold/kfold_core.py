"""
Shared five-side DINOv2 GOOD-only K-fold calibration engine — BASELINE.

Preserves the supplied calibration design:
- GOOD1 + GOOD2 patch sets for the same side
- contiguous row folds
- when GOOD1 is held out:
      memory = ALL GOOD2 + non-held-out GOOD1 rows
- when GOOD2 is held out:
      memory = ALL GOOD1 + non-held-out GOOD2 rows
- token score = 1 - nearest cosine similarity
- percentile calculated independently for GOOD1 and GOOD2
- final threshold = max(GOOD1 percentile, GOOD2 percentile)
- GOOD component diagnostics are saved using the frozen threshold
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import glob
import json
import re
import time
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

VALID_SIDES = ("sidewall1", "sidewall2", "tread", "inner", "bead")
IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


@dataclass
class KFoldConfig:
    side_name: str
    good1_folder: str
    good2_folder: str
    output_folder: str
    image_width: int
    image_height: int

    model_name: str = "facebook/dinov2-small"
    tile_size: int = 672
    dino_patch_size: int = 14
    embedding_dim: int = 384

    folds: int = 5
    percentile: float = 99.9
    grouping_radius: int = 1

    query_chunk: int = 32
    memory_chunk: int = 50000
    device: str = "auto"


def _resolve_device(name: str) -> torch.device:
    name = name.lower().strip()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if name not in {"cuda", "cpu"}:
        raise ValueError("device must be 'auto', 'cuda', or 'cpu'.")
    return torch.device(name)


def _get_patch_paths(folder: str) -> list[str]:
    paths: list[str] = []
    for ext in IMAGE_PATTERNS:
        paths.extend(glob.glob(str(Path(folder) / ext)))
    paths.sort()
    if not paths:
        raise RuntimeError(f"No patch images found in:\n{folder}")
    return paths


def _get_row_col(path: str) -> tuple[int, int]:
    m = re.search(r"__r(\d+)_c(\d+)", Path(path).name)
    if not m:
        raise ValueError(
            "Could not parse row/column from patch filename:\n"
            f"{Path(path).name}\n"
            "Expected the filename to contain __rNNN_cNNN."
        )
    return int(m.group(1)), int(m.group(2))


def _get_patch_position(
    row: int,
    col: int,
    tile_size: int,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    return (
        min(col * tile_size, image_width - tile_size),
        min(row * tile_size, image_height - tile_size),
    )


def _validate_patch_grid(
    paths: list[str],
    expected_rows: int,
    expected_cols: int,
) -> None:
    seen = set()
    for path in paths:
        rc = _get_row_col(path)
        if rc in seen:
            raise RuntimeError(
                f"Duplicate patch coordinate: r{rc[0]:03d} c{rc[1]:03d}"
            )
        seen.add(rc)

    expected = {
        (r, c)
        for r in range(expected_rows)
        for c in range(expected_cols)
    }

    missing = sorted(expected - seen)
    extra = sorted(seen - expected)

    if missing or extra:
        raise RuntimeError(
            "Unexpected patch grid.\n"
            f"Missing: {missing[:20]}\n"
            f"Extra  : {extra[:20]}"
        )


def _pct(values, q):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return float(np.percentile(values, q))


def _component_records(
    score_map: np.ndarray,
    token_threshold: float,
    grouping_radius: int,
    source_name: str,
):
    raw_seed = (score_map > token_threshold).astype(np.uint8)

    if grouping_radius > 0:
        k = 2 * grouping_radius + 1
        kernel = np.ones((k, k), np.uint8)
        # Grouping only. Dilation-created pixels are not anomaly evidence.
        grouping_mask = cv2.dilate(raw_seed, kernel, iterations=1)
    else:
        grouping_mask = raw_seed.copy()

    n_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        grouping_mask,
        connectivity=8,
    )

    records = []

    for label_id in range(1, n_labels):
        raw_component = (labels == label_id) & (raw_seed > 0)
        ys, xs = np.where(raw_component)

        if len(xs) == 0:
            continue

        values = score_map[ys, xs]
        excess = np.maximum(values - token_threshold, 0.0)

        x1 = int(xs.min())
        y1 = int(ys.min())
        x2 = int(xs.max()) + 1
        y2 = int(ys.max()) + 1

        bbox_w = x2 - x1
        bbox_h = y2 - y1
        bbox_area = bbox_w * bbox_h
        raw_seed_count = int(len(xs))

        records.append({
            "source": source_name,
            "component_id": int(label_id),
            "raw_seed_count": raw_seed_count,
            "peak_score": float(values.max()),
            "mean_seed_score": float(values.mean()),
            "p90_seed_score": float(np.percentile(values, 90)),
            "p95_seed_score": float(np.percentile(values, 95)),
            "excess_mass": float(excess.sum()),
            "mean_excess": float(excess.mean()),
            "token_x1": x1,
            "token_y1": y1,
            "token_x2": x2,
            "token_y2": y2,
            "bbox_width_tokens": int(bbox_w),
            "bbox_height_tokens": int(bbox_h),
            "bbox_area_tokens": int(bbox_area),
            "seed_density": float(raw_seed_count / max(1, bbox_area)),
        })

    return (
        records,
        int(raw_seed.sum()),
        int((grouping_mask > 0).sum()),
    )


def run_kfold_calibration(
    cfg: KFoldConfig,
    side_feature_hook: Optional[Callable[[torch.Tensor, Path, int], torch.Tensor]] = None,
) -> Path:
    if cfg.side_name not in VALID_SIDES:
        raise ValueError(f"Unknown side_name: {cfg.side_name!r}")

    if cfg.folds < 2:
        raise ValueError("folds must be >= 2.")

    if not (0.0 < cfg.percentile < 100.0):
        raise ValueError("percentile must be between 0 and 100.")

    if cfg.grouping_radius < 0:
        raise ValueError("grouping_radius must be >= 0.")

    for value, name in (
        (cfg.image_width, "image_width"),
        (cfg.image_height, "image_height"),
        (cfg.tile_size, "tile_size"),
    ):
        if value <= 0 or value % cfg.dino_patch_size != 0:
            raise ValueError(
                f"{name}={value} must be positive and divisible by "
                f"dino_patch_size={cfg.dino_patch_size}."
            )

    output_folder = Path(cfg.output_folder).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    grid_size = cfg.tile_size // cfg.dino_patch_size
    expected_tokens = grid_size * grid_size
    token_width = cfg.image_width // cfg.dino_patch_size
    token_height = cfg.image_height // cfg.dino_patch_size

    # The current five-side pipeline uses width 4032 and 672 tiles -> 6 columns.
    expected_cols = cfg.image_width // cfg.tile_size

    good1_paths = _get_patch_paths(cfg.good1_folder)
    good2_paths = _get_patch_paths(cfg.good2_folder)

    good1_rows = [_get_row_col(p)[0] for p in good1_paths]
    good2_rows = [_get_row_col(p)[0] for p in good2_paths]
    expected_rows = max(max(good1_rows), max(good2_rows)) + 1

    _validate_patch_grid(good1_paths, expected_rows, expected_cols)
    _validate_patch_grid(good2_paths, expected_rows, expected_cols)

    if len(good1_paths) != len(good2_paths):
        raise RuntimeError(
            "GOOD tire patch counts are not equal:\n"
            f"GOOD1={len(good1_paths)} GOOD2={len(good2_paths)}"
        )

    device = _resolve_device(cfg.device)

    print("=" * 100)
    print("DINOv2 FIVE-SIDE GROUPED GOOD-ONLY K-FOLD — BASELINE")
    print("=" * 100)
    print("Side            :", cfg.side_name)
    print("Feature mode    : baseline")
    print("Device          :", device)
    if device.type == "cuda":
        print("GPU             :", torch.cuda.get_device_name(device))
        print("CUDA            :", torch.version.cuda)
    print("Model           :", cfg.model_name)
    print("GOOD1 folder    :", cfg.good1_folder)
    print("GOOD2 folder    :", cfg.good2_folder)
    print("Output folder   :", output_folder)
    print("Image geometry  :", f"{cfg.image_width} x {cfg.image_height}")
    print("Patch grid      :", f"{expected_rows} rows x {expected_cols} cols")
    print("Token map       :", f"{token_width} x {token_height}")
    print("Folds           :", cfg.folds)
    print("Percentile      :", cfg.percentile)
    print("Grouping radius :", cfg.grouping_radius)
    print("Neighbour       : DISABLED")
    print("=" * 100)

    model = AutoModel.from_pretrained(cfg.model_name).to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    def extract_patch_features(path: str) -> torch.Tensor:
        with Image.open(path) as im:
            image = im.convert("RGB")

        if image.size != (cfg.tile_size, cfg.tile_size):
            raise ValueError(f"Wrong patch size {image.size}: {path}")

        x = transform(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            output = model(pixel_values=x, interpolate_pos_encoding=True)
            features = output.last_hidden_state[:, 1:, :].squeeze(0)

            if tuple(features.shape) != (expected_tokens, cfg.embedding_dim):
                raise RuntimeError(
                    f"Unexpected feature shape: {tuple(features.shape)}"
                )

            features = F.normalize(features, p=2, dim=1)

            if side_feature_hook is not None:
                features = side_feature_hook(features, Path(path), grid_size)
                if tuple(features.shape) != (expected_tokens, cfg.embedding_dim):
                    raise RuntimeError(
                        "side_feature_hook changed feature shape: "
                        f"{tuple(features.shape)}"
                    )
                features = F.normalize(features, p=2, dim=1)

        return features.cpu().float()

    def extract_good_set(paths: list[str], name: str):
        feature_dict = {}
        started = time.perf_counter()
        print(f"\nExtracting features for {name}...")

        for index, path in enumerate(paths, start=1):
            row, col = _get_row_col(path)
            feature_dict[(row, col)] = extract_patch_features(path)

            if index == 1 or index % 20 == 0 or index == len(paths):
                print(f"  [{index:03d}/{len(paths):03d}] r{row:03d} c{col:03d}")

        print(f"{name} feature extraction: {time.perf_counter() - started:.2f} sec")
        return feature_dict

    good1_features = extract_good_set(good1_paths, "GOOD1")
    good2_features = extract_good_set(good2_paths, "GOOD2")

    all_rows = np.arange(expected_rows, dtype=np.int32)
    row_folds = [
        [int(x) for x in fold]
        for fold in np.array_split(all_rows, cfg.folds)
    ]

    print("\nROW FOLDS")
    for i, rows in enumerate(row_folds, start=1):
        print(f"  Fold {i}: {rows}")

    def calculate_anomaly_map(
        test_features_gpu: torch.Tensor,
        memory_bank_gpu: torch.Tensor,
    ) -> np.ndarray:
        number_queries = test_features_gpu.shape[0]

        global_best = torch.full(
            (number_queries,),
            -1.0,
            dtype=test_features_gpu.dtype,
            device=device,
        )

        with torch.inference_mode():
            for ms in range(0, memory_bank_gpu.shape[0], cfg.memory_chunk):
                mem = memory_bank_gpu[ms:min(ms + cfg.memory_chunk, memory_bank_gpu.shape[0])]

                for qs in range(0, number_queries, cfg.query_chunk):
                    qe = min(qs + cfg.query_chunk, number_queries)
                    similarities = test_features_gpu[qs:qe] @ mem.T
                    global_best[qs:qe] = torch.maximum(
                        global_best[qs:qe],
                        similarities.max(dim=1).values,
                    )

        global_best = torch.clamp(global_best, -1.0, 1.0)
        scores = torch.clamp(1.0 - global_best, min=0.0)

        return scores.reshape(grid_size, grid_size).cpu().numpy()

    def build_fold_bank(target_name: str, heldout_rows: list[int]) -> torch.Tensor:
        heldout = set(heldout_rows)
        tensors = []

        if target_name == "GOOD1":
            tensors.extend(good2_features[rc] for rc in sorted(good2_features))
            tensors.extend(
                good1_features[rc]
                for rc in sorted(good1_features)
                if rc[0] not in heldout
            )
        elif target_name == "GOOD2":
            tensors.extend(good1_features[rc] for rc in sorted(good1_features))
            tensors.extend(
                good2_features[rc]
                for rc in sorted(good2_features)
                if rc[0] not in heldout
            )
        else:
            raise ValueError(f"Unknown target_name: {target_name}")

        bank_cpu = torch.cat(tensors, dim=0)
        return F.normalize(bank_cpu, p=2, dim=1)

    def score_target(target_name: str, target_features: dict):
        score_sum = np.zeros((token_height, token_width), np.float32)
        score_count = np.zeros((token_height, token_width), np.uint16)
        fold_summaries = []

        for fold_index, heldout_rows in enumerate(row_folds, start=1):
            print("\n" + "=" * 100)
            print(f"{target_name} - FOLD {fold_index}/{cfg.folds}")
            print("Held-out rows:", heldout_rows)
            print("=" * 100)

            bank_cpu = build_fold_bank(target_name, heldout_rows)

            print("Temporary memory shape:", tuple(bank_cpu.shape))
            memory_mb = bank_cpu.numel() * bank_cpu.element_size() / 1024 / 1024
            print(f"Temporary memory size : {memory_mb:.2f} MB")

            try:
                memory_gpu = bank_cpu.to(device)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    "GPU OOM while moving the fold memory bank to CUDA. "
                    "Run fewer K-fold sides in parallel or use CPU."
                ) from exc

            del bank_cpu

            validation_rcs = [
                rc for rc in sorted(target_features)
                if rc[0] in set(heldout_rows)
            ]

            fold_values = []
            fold_started = time.perf_counter()

            for validation_index, rc in enumerate(validation_rcs, start=1):
                row, col = rc
                test_gpu = target_features[rc].to(device)
                anomaly_map = calculate_anomaly_map(test_gpu, memory_gpu)
                del test_gpu

                x, y = _get_patch_position(
                    row, col, cfg.tile_size, cfg.image_width, cfg.image_height
                )

                tx = x // cfg.dino_patch_size
                ty = y // cfg.dino_patch_size

                score_sum[ty:ty + grid_size, tx:tx + grid_size] += anomaly_map
                score_count[ty:ty + grid_size, tx:tx + grid_size] += 1
                fold_values.append(anomaly_map.ravel())

                print(
                    f"  [{validation_index:03d}/{len(validation_rcs):03d}] "
                    f"r{row:03d} c{col:03d} | "
                    f"mean={anomaly_map.mean():.6f} | "
                    f"p99={np.percentile(anomaly_map,99):.6f} | "
                    f"max={anomaly_map.max():.6f}"
                )

            if not fold_values:
                raise RuntimeError(
                    f"{target_name} fold {fold_index} has no validation patches."
                )

            fold_values_np = np.concatenate(fold_values)
            fold_elapsed = time.perf_counter() - fold_started

            summary = {
                "fold": int(fold_index),
                "heldout_rows": heldout_rows,
                "validation_patch_count": len(validation_rcs),
                "temporary_memory_shape": [
                    int(memory_gpu.shape[0]),
                    int(memory_gpu.shape[1]),
                ],
                "mean": float(fold_values_np.mean()),
                "p95": float(np.percentile(fold_values_np, 95)),
                "p99": float(np.percentile(fold_values_np, 99)),
                "selected_percentile": float(
                    np.percentile(fold_values_np, cfg.percentile)
                ),
                "max": float(fold_values_np.max()),
                "elapsed_seconds": float(fold_elapsed),
            }
            fold_summaries.append(summary)

            print(
                f"Fold summary: mean={summary['mean']:.9f}, "
                f"p99={summary['p99']:.9f}, "
                f"p{cfg.percentile:g}={summary['selected_percentile']:.9f}, "
                f"max={summary['max']:.9f}, time={fold_elapsed:.2f}s"
            )

            del memory_gpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        valid = score_count > 0
        if not np.all(valid):
            raise RuntimeError(
                f"{target_name}: {int((~valid).sum())} token cells "
                "were not covered by held-out validation."
            )

        score_map = np.zeros((token_height, token_width), np.float32)
        score_map[valid] = score_sum[valid] / score_count[valid]

        return score_map, fold_summaries

    overall_started = time.perf_counter()

    good1_map, good1_fold_summaries = score_target("GOOD1", good1_features)
    good2_map, good2_fold_summaries = score_target("GOOD2", good2_features)

    good1_score_path = output_folder / "good1_kfold_scores.npy"
    good2_score_path = output_folder / "good2_kfold_scores.npy"

    np.save(good1_score_path, good1_map)
    np.save(good2_score_path, good2_map)

    good1_values = good1_map.ravel()
    good2_values = good2_map.ravel()

    good1_threshold = float(np.percentile(good1_values, cfg.percentile))
    good2_threshold = float(np.percentile(good2_values, cfg.percentile))
    final_threshold = max(good1_threshold, good2_threshold)

    controlling_tire = "GOOD1" if good1_threshold >= good2_threshold else "GOOD2"

    threshold_cfg = {
        "side": cfg.side_name,
        "feature_mode": "baseline",
        "context_enabled": False,
        "method": "grouped_kfold_max_of_per_good_tire_percentiles",
        "fold_strategy": (
            "For each target tire, contiguous rows are held out. "
            "Temporary memory contains all patches from the other GOOD tire "
            "plus non-held-out patches from the target tire."
        ),
        "percentile": float(cfg.percentile),
        "score_threshold": float(final_threshold),
        "good1_percentile_value": float(good1_threshold),
        "good2_percentile_value": float(good2_threshold),
        "controlling_tire": controlling_tire,
        "image_width": int(cfg.image_width),
        "image_height": int(cfg.image_height),
        "tile_size": int(cfg.tile_size),
        "dino_patch_size": int(cfg.dino_patch_size),
        "embedding_dim": int(cfg.embedding_dim),
        "good1_statistics": {
            "mean": float(good1_values.mean()),
            "p95": float(np.percentile(good1_values, 95)),
            "p99": float(np.percentile(good1_values, 99)),
            "selected_percentile": float(good1_threshold),
            "max": float(good1_values.max()),
        },
        "good2_statistics": {
            "mean": float(good2_values.mean()),
            "p95": float(np.percentile(good2_values, 95)),
            "p99": float(np.percentile(good2_values, 99)),
            "selected_percentile": float(good2_threshold),
            "max": float(good2_values.max()),
        },
        "good1_fold_summaries": good1_fold_summaries,
        "good2_fold_summaries": good2_fold_summaries,
        "source_good_folders": [
            str(Path(cfg.good1_folder).resolve()),
            str(Path(cfg.good2_folder).resolve()),
        ],
        "note": (
            "GOOD-only calibration. No defective image contributes to the threshold."
        ),
    }

    threshold_path = output_folder / "threshold_kfold.json"
    threshold_path.write_text(
        json.dumps(threshold_cfg, indent=2),
        encoding="utf-8",
    )

    good1_components, good1_raw, good1_grouped = _component_records(
        good1_map, final_threshold, cfg.grouping_radius, "GOOD1_KFOLD"
    )
    good2_components, good2_raw, good2_grouped = _component_records(
        good2_map, final_threshold, cfg.grouping_radius, "GOOD2_KFOLD"
    )

    all_components = good1_components + good2_components

    component_fields = [
        "source", "component_id", "raw_seed_count",
        "peak_score", "mean_seed_score",
        "p90_seed_score", "p95_seed_score",
        "excess_mass", "mean_excess",
        "token_x1", "token_y1", "token_x2", "token_y2",
        "bbox_width_tokens", "bbox_height_tokens",
        "bbox_area_tokens", "seed_density",
    ]

    component_csv = output_folder / "good_kfold_components.csv"
    with component_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=component_fields)
        writer.writeheader()
        writer.writerows(all_components)

    def metric_distribution(records, field):
        if not records:
            return {}
        values = [r[field] for r in records]
        return {
            "p50": _pct(values, 50),
            "p90": _pct(values, 90),
            "p95": _pct(values, 95),
            "p99": _pct(values, 99),
            "max": float(max(values)),
        }

    spatial_cfg = {
        "side": cfg.side_name,
        "feature_mode": "baseline",
        "context_enabled": False,
        "method": "grouped_kfold_good_component_diagnostics",
        "token_score_threshold": float(final_threshold),
        "grouping_radius_tokens": int(cfg.grouping_radius),
        "good1_raw_above_threshold_tokens": int(good1_raw),
        "good2_raw_above_threshold_tokens": int(good2_raw),
        "good1_grouped_mask_tokens": int(good1_grouped),
        "good2_grouped_mask_tokens": int(good2_grouped),
        "good1_component_count": len(good1_components),
        "good2_component_count": len(good2_components),
        "all_good_component_count": len(all_components),
        "component_distribution": {
            "raw_seed_count": metric_distribution(all_components, "raw_seed_count"),
            "peak_score": metric_distribution(all_components, "peak_score"),
            "p95_seed_score": metric_distribution(all_components, "p95_seed_score"),
            "mean_excess": metric_distribution(all_components, "mean_excess"),
            "excess_mass": metric_distribution(all_components, "excess_mass"),
            "seed_density": metric_distribution(all_components, "seed_density"),
        },
    }

    spatial_path = output_folder / "spatial_diagnostics_kfold.json"
    spatial_path.write_text(
        json.dumps(spatial_cfg, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - overall_started

    print("\n" + "=" * 100)
    print("K-FOLD CALIBRATION COMPLETE")
    print("=" * 100)
    print("Side                  :", cfg.side_name)
    print("GOOD1 percentile      :", f"{good1_threshold:.9f}")
    print("GOOD2 percentile      :", f"{good2_threshold:.9f}")
    print("Final threshold       :", f"{final_threshold:.9f}")
    print("Controlling tire      :", controlling_tire)
    print("GOOD components       :", len(all_components))
    print("Threshold JSON        :", threshold_path)
    print("GOOD components CSV   :", component_csv)
    print("Spatial diagnostics   :", spatial_path)
    print("Elapsed               :", f"{elapsed:.2f} sec")
    print("=" * 100)

    return threshold_path
