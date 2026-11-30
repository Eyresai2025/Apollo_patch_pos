"""PatchCore V1 false-detection retraining backend for Apollo.

This module is the non-UI version of the supplied standalone workflow:

    Inference BEFORE
        -> review flagged patches
        -> save unchecked false detections + 4 illumination variants
        -> append their PatchCore vectors to the existing memory bank
        -> save a retrained .pth
        -> Inference AFTER
        -> compare before/after results

Heavy dependencies are imported lazily so Apollo can still start even if the
retraining dependencies are not installed yet.

Important
---------
This backend is for the supplied PatchCore V1 retraining workflow.  It does not
pretend to retrain the DINOv2 Version-2 memory bank.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


INPUT_HEIGHT_DEFAULT = 224
INPUT_WIDTH_DEFAULT = 224
FEATURE_PATCH_SIZE_DEFAULT = 3
FEATURE_PATCH_STRIDE_DEFAULT = 1

IMAGE_BATCH_SIZE = 16
MEMORY_BANK_CHUNK_SIZE = 10_000
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

BOX_WIDTH = 6
CANVAS_BACKGROUND = (0, 0, 0)
PATCHES_PER_ROW_FALLBACK = 8

BRIGHTNESS_UP_FACTOR = 1.04
BRIGHTNESS_DOWN_FACTOR = 0.96
GAMMA_UP = 1.2
GAMMA_DOWN = 0.8
AUG_TAGS = ("bright_p4", "bright_m4", "gamma_1p2", "gamma_0p8")

PATCH_NAME_PATTERNS = (
    re.compile(
        r"^(?P<source>.+?)_+r(?P<row>\d+)_c(?P<col>\d+)$",
        re.IGNORECASE,
    ),
)


def now_s() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _torch_deps():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision import models, transforms
    except Exception as exc:  # pragma: no cover - depends on target PC
        raise RuntimeError(
            "PatchCore retraining requires torch and torchvision in the Apollo "
            f"environment. Import failed: {exc}"
        ) from exc
    return torch, nn, F, models, transforms


def scipy_available() -> bool:
    try:
        from scipy import ndimage  # noqa: F401
    except Exception:
        return False
    return True


def natural_key(path: Path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=natural_key,
    )


def batched(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def parse_patch_metadata(path: Path) -> dict:
    stem = path.stem
    for pattern in PATCH_NAME_PATTERNS:
        match = pattern.match(stem)
        if match:
            groups = match.groupdict()
            return {
                "side": path.parent.name,
                "source_image_key": groups.get("source") or stem,
                "row": int(groups["row"]),
                "col": int(groups["col"]),
            }
    return {
        "side": path.parent.name,
        "source_image_key": stem,
        "row": None,
        "col": None,
    }


def open_output_csv(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return path.open("w", newline="", encoding="utf-8"), path
    except PermissionError:
        fallback = path.with_name(
            f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
        )
        return fallback.open("w", newline="", encoding="utf-8"), fallback


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def _gamma_lut(gamma: float) -> list[int]:
    inv = 1.0 / gamma
    return [
        min(255, max(0, int(round(255.0 * ((i / 255.0) ** inv)))))
        for i in range(256)
    ]


def apply_gamma(image: Image.Image, gamma: float) -> Image.Image:
    lut = _gamma_lut(gamma)
    if image.mode == "RGB":
        lut = lut * 3
    return image.point(lut)


def apply_brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def generate_augmentations(image: Image.Image) -> dict[str, Image.Image]:
    rgb = image.convert("RGB")
    return {
        "bright_p4": apply_brightness(rgb, BRIGHTNESS_UP_FACTOR),
        "bright_m4": apply_brightness(rgb, BRIGHTNESS_DOWN_FACTOR),
        "gamma_1p2": apply_gamma(rgb, GAMMA_UP),
        "gamma_0p8": apply_gamma(rgb, GAMMA_DOWN),
    }


class PatchCoreModel:
    """Feature extractor used by the supplied retraining workflow.

    It keeps the supplied fused layer2+layer3 + local average-pooling feature
    pipeline.  The dimension check performed during retraining prevents a
    memory bank built with an incompatible feature extractor from being
    silently corrupted.
    """

    def __init__(
        self,
        input_h: int = INPUT_HEIGHT_DEFAULT,
        input_w: int = INPUT_WIDTH_DEFAULT,
        patch_size: int = FEATURE_PATCH_SIZE_DEFAULT,
        patch_stride: int = FEATURE_PATCH_STRIDE_DEFAULT,
        score_aggregation: str = "max",
        top_k_fraction: float = 0.01,
        smoothing_kernel: int = 0,
        log_fn: Callable[[str], None] = print,
    ):
        torch, nn, F, models, transforms = _torch_deps()
        self.torch = torch
        self.F = F
        self.log = log_fn
        self.input_h = int(input_h)
        self.input_w = int(input_w)
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.score_aggregation = str(score_aggregation)
        self.top_k_fraction = float(top_k_fraction)
        self.smoothing_kernel = int(smoothing_kernel)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.log(f"[{now_s()}] Feature model device: {self.device}")

        backbone = models.wide_resnet50_2(
            weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        )

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        ).to(self.device).eval()
        self.layer1 = backbone.layer1.to(self.device).eval()
        self.layer2 = backbone.layer2.to(self.device).eval()
        self.layer3 = backbone.layer3.to(self.device).eval()

        for module in (self.stem, self.layer1, self.layer2, self.layer3):
            for param in module.parameters():
                param.requires_grad = False

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.input_h, self.input_w)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self.config = (
            self.input_h,
            self.input_w,
            self.patch_size,
            self.patch_stride,
        )

    def _load_batch_tensor(self, image_paths: list[Path]):
        tensors = []
        for path in image_paths:
            with Image.open(path) as image:
                tensors.append(
                    self.transform(image.convert("RGB"))
                )
        return self.torch.stack(tensors, dim=0).to(self.device)

    def extract_patch_features(self, image_batch):
        x = self.stem(image_batch)
        x = self.layer1(x)
        layer2 = self.layer2(x)
        layer3 = self.layer3(layer2)

        layer3_up = self.F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self.torch.cat([layer2, layer3_up], dim=1)
        pooled = self.F.avg_pool2d(
            fused,
            kernel_size=self.patch_size,
            stride=self.patch_stride,
            padding=self.patch_size // 2,
        )
        batch, channels, height, width = pooled.shape
        patches = (
            pooled.permute(0, 2, 3, 1)
            .reshape(batch, height * width, channels)
        )
        return patches, (height, width)

    def nearest_memory_distance(self, query_patches, memory_bank):
        best = self.torch.full(
            (query_patches.shape[0],),
            float("inf"),
            device=self.device,
            dtype=self.torch.float32,
        )
        for start in range(
            0,
            memory_bank.shape[0],
            MEMORY_BANK_CHUNK_SIZE,
        ):
            chunk = memory_bank[
                start : start + MEMORY_BANK_CHUNK_SIZE
            ]
            distance = self.torch.cdist(
                query_patches,
                chunk,
                p=2,
            )
            best = self.torch.minimum(
                best,
                distance.min(dim=1).values,
            )
        return best

    def _raw_heatmaps(self, image_paths, memory_bank):
        with self.torch.inference_mode():
            image_batch = self._load_batch_tensor(image_paths)
            patches, (height, width) = self.extract_patch_features(
                image_batch
            )
            batch, count, channels = patches.shape
            if channels != memory_bank.shape[1]:
                raise ValueError(
                    "Feature dimension mismatch: "
                    f"extracted {channels}, memory bank {memory_bank.shape[1]}. "
                    "Input size / feature-patch settings must match how the "
                    "existing bank was built."
                )

            query = self.F.normalize(
                patches.reshape(-1, channels).float(),
                p=2,
                dim=1,
            )
            nearest = self.nearest_memory_distance(
                query,
                memory_bank,
            )
            nearest_map = nearest.view(batch, height, width)
            heatmap = self.F.interpolate(
                nearest_map.unsqueeze(1),
                size=(self.input_h, self.input_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            if self.smoothing_kernel > 1:
                kernel = self.smoothing_kernel
                heatmap = self.F.avg_pool2d(
                    heatmap.unsqueeze(1),
                    kernel_size=kernel,
                    stride=1,
                    padding=kernel // 2,
                ).squeeze(1)
            return heatmap

    def _aggregate_score(self, heatmap):
        batch = heatmap.shape[0]
        flat = heatmap.reshape(batch, -1)
        if self.score_aggregation == "top_k_mean":
            count = max(
                1,
                int(self.top_k_fraction * flat.shape[1]),
            )
            topk, _ = flat.topk(count, dim=1)
            return topk.mean(dim=1)
        return flat.max(dim=1).values

    def score_batch(self, image_paths, memory_bank) -> list[float]:
        if not image_paths:
            return []
        heatmap = self._raw_heatmaps(
            image_paths,
            memory_bank,
        )
        scores = self._aggregate_score(heatmap)
        return [
            float(value)
            for value in scores.cpu().tolist()
        ]

    def score_batch_with_heatmap(self, image_paths, memory_bank):
        if not image_paths:
            return [], self.torch.empty(
                0,
                self.input_h,
                self.input_w,
            )
        heatmap = self._raw_heatmaps(
            image_paths,
            memory_bank,
        )
        scores = self._aggregate_score(heatmap)
        return (
            [float(value) for value in scores.cpu().tolist()],
            heatmap.cpu(),
        )

    def extract_flat_vectors(self, image_paths: list[Path]):
        with self.torch.inference_mode():
            image_batch = self._load_batch_tensor(image_paths)
            patches, _ = self.extract_patch_features(image_batch)
            batch, count, channels = patches.shape
            flat = self.F.normalize(
                patches.reshape(-1, channels).float(),
                p=2,
                dim=1,
            )
            return flat.cpu()


def load_memory_bank_from(path: Path, model: PatchCoreModel):
    torch = model.torch
    F = model.F
    try:
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(path, map_location="cpu")

    bank_cpu = (
        payload["memory_bank"]
        if isinstance(payload, dict)
        else payload
    )
    if not torch.is_tensor(bank_cpu):
        bank_cpu = torch.as_tensor(bank_cpu)
    return F.normalize(
        bank_cpu.detach().float(),
        p=2,
        dim=1,
    ).to(model.device)


def load_memory_bank_cpu(path: Path):
    torch, _, _, _, _ = _torch_deps()
    try:
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(path, map_location="cpu")

    bank = (
        payload["memory_bank"]
        if isinstance(payload, dict)
        else payload
    )
    if not torch.is_tensor(bank):
        bank = torch.as_tensor(bank)
    return bank.detach().float()


def largest_blob_area(
    binary_mask: np.ndarray,
    connectivity8: bool = True,
) -> int:
    if not binary_mask.any():
        return 0
    try:
        from scipy import ndimage
    except Exception as exc:
        raise RuntimeError(
            "Area filtering is enabled, but scipy is not installed. "
            "Install scipy or turn off Area Filter."
        ) from exc

    structure = (
        np.ones((3, 3), dtype=int)
        if connectivity8
        else None
    )
    labeled, count = ndimage.label(
        binary_mask,
        structure=structure,
    )
    if count == 0:
        return 0
    areas = ndimage.sum(
        binary_mask,
        labeled,
        index=range(1, count + 1),
    )
    return int(np.max(areas))


def combined_pixel_mask(
    heatmap_np,
    column_threshold,
    row_threshold,
    mode,
):
    mask_col = heatmap_np > column_threshold
    mask_row = heatmap_np > row_threshold
    return (
        mask_col & mask_row
        if mode == "AND"
        else mask_col | mask_row
    )


@dataclass
class PatchResult:
    path: Path
    side: str
    source_image_key: str
    row: int | None
    col: int | None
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


@dataclass
class InferenceRunResult:
    results: list[PatchResult]
    stitched_paths: dict[str, Path]
    total_patches: int
    defective_patches: int
    result_folder: Path
    thresholds_path: Path


@dataclass
class SaveFalseResult:
    false_folder: Path
    originals_saved: int
    augmented_saved: int
    saved_paths: list[Path]


@dataclass
class RetrainRunResult:
    output_model: Path
    images_used: int
    existing_bank_shape: tuple[int, ...]
    new_vector_shape: tuple[int, ...]
    merged_bank_shape: tuple[int, ...]


def compute_thresholds(
    model: PatchCoreModel,
    memory_bank,
    good_folder: Path,
    default_percentile: float,
    result_subdir: Path,
    log_fn: Callable[[str], None] = print,
) -> dict:
    good_paths = list_images(good_folder)
    if not good_paths:
        raise RuntimeError(
            f"No good patches found in {good_folder}"
        )

    log_fn(
        f"[{now_s()}] Threshold calibration: "
        f"{len(good_paths)} good patches from {good_folder}"
    )

    good_scores = []
    for batch in batched(good_paths, IMAGE_BATCH_SIZE):
        good_scores.extend(
            model.score_batch(batch, memory_bank)
        )

    scores_by_col: dict[int, list[float]] = defaultdict(list)
    scores_by_row: dict[int, list[float]] = defaultdict(list)
    all_scores: list[float] = []

    for path, score in zip(good_paths, good_scores):
        metadata = parse_patch_metadata(path)
        all_scores.append(score)
        if metadata["col"] is not None:
            scores_by_col[metadata["col"]].append(score)
        if metadata["row"] is not None:
            scores_by_row[metadata["row"]].append(score)

    fallback_threshold = float(
        np.percentile(
            np.asarray(all_scores, dtype=np.float64),
            default_percentile,
        )
    )

    def build_axis(scores_by_key):
        output = {}
        for key in sorted(scores_by_key):
            values = np.asarray(
                scores_by_key[key],
                dtype=np.float64,
            )
            output[str(key)] = {
                "threshold": float(
                    np.percentile(
                        values,
                        default_percentile,
                    )
                ),
                "percentile": float(default_percentile),
                "sample_count": int(values.size),
            }
        return output

    payload = {
        "default_percentile": float(default_percentile),
        "fallback_threshold": fallback_threshold,
        "columns": build_axis(scores_by_col),
        "rows": build_axis(scores_by_row),
        "total_good_patches": len(good_paths),
        "good_folder": str(good_folder),
    }

    result_subdir.mkdir(parents=True, exist_ok=True)
    thresholds_path = result_subdir / "thresholds_used.json"
    thresholds_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    log_fn(
        f"[{now_s()}] Fallback threshold: "
        f"{fallback_threshold:.5f} | "
        f"{len(scores_by_col)} column(s), "
        f"{len(scores_by_row)} row(s) calibrated."
    )
    return payload


def run_detection(
    model: PatchCoreModel,
    memory_bank,
    thresholds_payload: dict,
    detection_folders: list[Path],
    result_subdir: Path,
    combination_mode: str,
    area_filter_enabled: bool,
    min_area_px: int,
    log_fn: Callable[[str], None] = print,
) -> list[PatchResult]:
    if area_filter_enabled and not scipy_available():
        raise RuntimeError(
            "Area Filter is enabled, but scipy is not available."
        )

    column_thresholds = {
        int(column): value["threshold"]
        for column, value in thresholds_payload[
            "columns"
        ].items()
    }
    row_thresholds = {
        int(row): value["threshold"]
        for row, value in thresholds_payload[
            "rows"
        ].items()
    }
    fallback_threshold = thresholds_payload[
        "fallback_threshold"
    ]

    all_paths: list[Path] = []
    for folder in detection_folders:
        folder_paths = list_images(folder)
        log_fn(
            f"[{now_s()}] {folder}: "
            f"{len(folder_paths)} images"
        )
        all_paths.extend(folder_paths)

    if not all_paths:
        raise RuntimeError(
            "No images found across the detection folder(s)."
        )

    results: list[PatchResult] = []
    result_subdir.mkdir(parents=True, exist_ok=True)
    csv_file, actual_csv = open_output_csv(
        result_subdir / "patch_detection.csv"
    )

    defective_count = 0
    try:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "side",
                "patch_path",
                "patch_name",
                "source_image_key",
                "row",
                "col",
                "anomaly_score",
                "column_threshold",
                "row_threshold",
                "is_defective_column",
                "is_defective_row",
                "is_defective_raw",
                "blob_area_px",
                "passes_area_filter",
                "is_defective",
            ]
        )

        processed = 0
        for batch in batched(
            all_paths,
            IMAGE_BATCH_SIZE,
        ):
            scores, heatmaps = (
                model.score_batch_with_heatmap(
                    batch,
                    memory_bank,
                )
            )

            for path, score, heatmap in zip(
                batch,
                scores,
                heatmaps,
            ):
                metadata = parse_patch_metadata(path)
                row = metadata["row"]
                col = metadata["col"]

                column_threshold = (
                    column_thresholds.get(
                        col,
                        fallback_threshold,
                    )
                    if col is not None
                    else fallback_threshold
                )
                row_threshold = (
                    row_thresholds.get(
                        row,
                        fallback_threshold,
                    )
                    if row is not None
                    else fallback_threshold
                )

                is_col = score > column_threshold
                is_row = score > row_threshold
                is_raw = (
                    is_col and is_row
                    if combination_mode == "AND"
                    else is_col or is_row
                )

                with Image.open(path) as image:
                    width, height = image.size

                blob_area_px = 0
                passes = True
                if is_raw and area_filter_enabled:
                    mask = combined_pixel_mask(
                        heatmap.numpy(),
                        column_threshold,
                        row_threshold,
                        combination_mode,
                    )
                    blob_area_px = largest_blob_area(mask)
                    passes = blob_area_px >= min_area_px

                is_defective = bool(is_raw and passes)
                if is_defective:
                    defective_count += 1

                result = PatchResult(
                    path=path,
                    side=metadata["side"],
                    source_image_key=metadata[
                        "source_image_key"
                    ],
                    row=row,
                    col=col,
                    width=width,
                    height=height,
                    score=float(score),
                    column_threshold=float(
                        column_threshold
                    ),
                    row_threshold=float(row_threshold),
                    is_defective_column=bool(is_col),
                    is_defective_row=bool(is_row),
                    is_defective_raw=bool(is_raw),
                    blob_area_px=int(blob_area_px),
                    passes_area_filter=bool(passes),
                    is_defective=is_defective,
                )
                results.append(result)

                writer.writerow(
                    [
                        result.side,
                        str(result.path),
                        result.path.name,
                        result.source_image_key,
                        "" if result.row is None else result.row,
                        "" if result.col is None else result.col,
                        f"{result.score:.8f}",
                        f"{result.column_threshold:.8f}",
                        f"{result.row_threshold:.8f}",
                        result.is_defective_column,
                        result.is_defective_row,
                        result.is_defective_raw,
                        result.blob_area_px,
                        result.passes_area_filter,
                        result.is_defective,
                    ]
                )

            processed += len(batch)
            log_fn(
                f"[{now_s()}] Detection progress: "
                f"{processed}/{len(all_paths)}"
            )
    finally:
        csv_file.close()

    log_fn(
        f"[{now_s()}] Detection CSV -> {actual_csv}"
    )
    log_fn(
        f"[{now_s()}] Total patches: {len(all_paths)} | "
        f"Defective: {defective_count} | "
        f"Normal: {len(all_paths) - defective_count}"
    )
    return results


def apply_grid_coordinates(
    results: list[PatchResult],
) -> None:
    rows = sorted(
        {
            result.row
            for result in results
            if result.row is not None
        }
    )
    cols = sorted(
        {
            result.col
            for result in results
            if result.col is not None
        }
    )

    if (
        not rows
        or not cols
        or len(rows) * len(cols) < len(results)
    ):
        for index, result in enumerate(results):
            result.row = (
                index // PATCHES_PER_ROW_FALLBACK
            )
            result.col = (
                index % PATCHES_PER_ROW_FALLBACK
            )
        rows = sorted({result.row for result in results})
        cols = sorted({result.col for result in results})

    row_heights = {
        row: max(
            result.height
            for result in results
            if result.row == row
        )
        for row in rows
    }
    col_widths = {
        col: max(
            result.width
            for result in results
            if result.col == col
        )
        for col in cols
    }

    y_offsets = {}
    running_y = 0
    for row in rows:
        y_offsets[row] = running_y
        running_y += row_heights[row]

    x_offsets = {}
    running_x = 0
    for col in cols:
        x_offsets[col] = running_x
        running_x += col_widths[col]

    for result in results:
        result.x = x_offsets[result.col]
        result.y = y_offsets[result.row]


def create_stitched_image(
    results: list[PatchResult],
) -> Image.Image:
    canvas_width = max(
        result.x + result.width
        for result in results
    )
    canvas_height = max(
        result.y + result.height
        for result in results
    )
    stitched = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        CANVAS_BACKGROUND,
    )

    for result in results:
        with Image.open(result.path) as patch:
            stitched.paste(
                patch.convert("RGB"),
                (result.x, result.y),
            )
    return stitched


def draw_detection_boxes(
    stitched: Image.Image,
    results: list[PatchResult],
) -> Image.Image:
    output = stitched.copy()
    draw = ImageDraw.Draw(output)

    for result in results:
        if not result.is_defective:
            continue

        x1 = result.x
        y1 = result.y
        x2 = result.x + result.width - 1
        y2 = result.y + result.height - 1

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=(255, 0, 0),
            width=BOX_WIDTH,
        )

        label = f"{result.score:.3f}"
        text_x = x1 + BOX_WIDTH + 2
        text_y = y1 + BOX_WIDTH + 2
        box = draw.textbbox((text_x, text_y), label)
        draw.rectangle(
            [
                box[0] - 3,
                box[1] - 2,
                box[2] + 3,
                box[3] + 2,
            ],
            fill=(255, 255, 255),
            outline=(255, 0, 0),
        )
        draw.text(
            (text_x, text_y),
            label,
            fill=(255, 0, 0),
        )

    return output


def stitch_all_source_images(
    results: list[PatchResult],
    stitch_dir: Path,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Path]:
    stitch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    by_source: dict[
        str,
        list[PatchResult],
    ] = defaultdict(list)

    for result in results:
        by_source[result.source_image_key].append(
            result
        )

    detection_paths: dict[str, Path] = {}
    for source_key, group in sorted(
        by_source.items()
    ):
        apply_grid_coordinates(group)
        original = create_stitched_image(group)
        detection = draw_detection_boxes(
            original,
            group,
        )

        safe_name = re.sub(
            r"[^A-Za-z0-9_.-]",
            "_",
            source_key,
        )
        detection_path = (
            stitch_dir
            / f"{safe_name}_detection.png"
        )
        original.save(
            stitch_dir
            / f"{safe_name}_original.png"
        )
        detection.save(detection_path)
        detection_paths[source_key] = detection_path

    log_fn(
        f"[{now_s()}] Restitched {len(by_source)} "
        f"source image(s) -> {stitch_dir}"
    )
    return detection_paths


def run_full_inference(
    model: PatchCoreModel,
    bank_path: Path,
    good_folder: Path,
    detection_folders: list[Path],
    result_subdir: Path,
    default_percentile: float,
    combination_mode: str,
    area_filter_enabled: bool,
    min_area_px: int,
    log_fn: Callable[[str], None] = print,
) -> InferenceRunResult:
    bank_path = Path(bank_path)
    good_folder = Path(good_folder)
    detection_folders = [
        Path(folder)
        for folder in detection_folders
    ]
    result_subdir = Path(result_subdir)

    if not bank_path.is_file():
        raise FileNotFoundError(
            f"PatchCore memory bank not found: {bank_path}"
        )
    if not good_folder.is_dir():
        raise NotADirectoryError(
            f"Good patch folder not found: {good_folder}"
        )
    if not detection_folders:
        raise RuntimeError(
            "Add at least one detection folder."
        )

    log_fn(
        f"[{now_s()}] Loading memory bank: "
        f"{bank_path}"
    )
    memory_bank = load_memory_bank_from(
        bank_path,
        model,
    )
    log_fn(
        f"[{now_s()}] Memory bank shape: "
        f"{tuple(memory_bank.shape)}"
    )

    thresholds_payload = compute_thresholds(
        model,
        memory_bank,
        good_folder,
        default_percentile,
        result_subdir,
        log_fn=log_fn,
    )
    results = run_detection(
        model,
        memory_bank,
        thresholds_payload,
        detection_folders,
        result_subdir,
        combination_mode,
        area_filter_enabled,
        min_area_px,
        log_fn=log_fn,
    )
    stitched_paths = stitch_all_source_images(
        results,
        result_subdir / "stitched",
        log_fn=log_fn,
    )

    defective = sum(
        1
        for result in results
        if result.is_defective
    )
    return InferenceRunResult(
        results=results,
        stitched_paths=stitched_paths,
        total_patches=len(results),
        defective_patches=defective,
        result_folder=result_subdir,
        thresholds_path=(
            result_subdir / "thresholds_used.json"
        ),
    )


def save_false_and_augment(
    false_paths: Iterable[Path],
    false_dir: Path,
    log_fn: Callable[[str], None] = print,
) -> SaveFalseResult:
    false_paths = [
        Path(path)
        for path in false_paths
    ]
    if not false_paths:
        raise RuntimeError(
            "No unchecked false detections were selected."
        )

    false_dir = Path(false_dir)
    false_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_fn(
        f"[{now_s()}] Saving {len(false_paths)} "
        f"false-detection patch(es) to {false_dir} "
        f"and generating {len(AUG_TAGS)} illumination "
        "variants each..."
    )

    originals_saved = 0
    augmented_saved = 0
    saved_paths: list[Path] = []

    for source in false_paths:
        try:
            destination = unique_path(
                false_dir / source.name
            )
            shutil.copy2(source, destination)
            originals_saved += 1
            saved_paths.append(destination)

            with Image.open(destination) as image:
                variants = generate_augmentations(image)

            for tag, variant in variants.items():
                variant_path = unique_path(
                    false_dir
                    / f"{destination.stem}_{tag}"
                    f"{destination.suffix}"
                )
                variant.save(variant_path)
                saved_paths.append(variant_path)
                augmented_saved += 1
        except Exception as exc:
            log_fn(
                f"[{now_s()}] WARNING: failed on "
                f"{source.name}: {exc}"
            )

    if originals_saved == 0:
        raise RuntimeError(
            "No false-detection patches could be saved."
        )

    log_fn(
        f"[{now_s()}] Done. Saved "
        f"{originals_saved} original(s) + "
        f"{augmented_saved} augmented variant(s) "
        f"-> {false_dir}"
    )

    return SaveFalseResult(
        false_folder=false_dir,
        originals_saved=originals_saved,
        augmented_saved=augmented_saved,
        saved_paths=saved_paths,
    )


def retrain_and_save(
    model: PatchCoreModel,
    bank_path: Path,
    false_dir: Path,
    output_path: Path,
    max_bank_size: int | None,
    include_augmented: bool,
    log_fn: Callable[[str], None] = print,
) -> RetrainRunResult:
    torch = model.torch

    bank_path = Path(bank_path)
    false_dir = Path(false_dir)
    output_path = Path(output_path)

    if not bank_path.is_file():
        raise FileNotFoundError(
            f"Existing memory bank not found: {bank_path}"
        )
    if not false_dir.is_dir():
        raise NotADirectoryError(
            f"False-detection folder not found: {false_dir}"
        )

    log_fn(
        f"[{now_s()}] Loading existing memory bank "
        f"from {bank_path} ..."
    )
    existing_bank = load_memory_bank_cpu(bank_path)
    log_fn(
        f"[{now_s()}] Existing bank: "
        f"{tuple(existing_bank.shape)}"
    )

    all_images = sorted(
        path
        for path in false_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not include_augmented:
        all_images = [
            path
            for path in all_images
            if not any(
                f"_{tag}" in path.stem
                for tag in AUG_TAGS
            )
        ]

    if not all_images:
        raise RuntimeError(
            f"No images found in {false_dir} to retrain on."
        )

    log_fn(
        f"[{now_s()}] Extracting features from "
        f"{len(all_images)} false-detection image(s)..."
    )

    collected = []
    for batch_index, batch in enumerate(
        batched(all_images, IMAGE_BATCH_SIZE)
    ):
        vectors = model.extract_flat_vectors(batch)
        collected.append(vectors)
        log_fn(
            f"[{now_s()}]   feature extraction: "
            f"{min((batch_index + 1) * IMAGE_BATCH_SIZE, len(all_images))}"
            f"/{len(all_images)}"
        )

    new_vectors = torch.cat(collected, dim=0)
    if existing_bank.shape[1] != new_vectors.shape[1]:
        raise RuntimeError(
            "Feature dimension mismatch: existing bank dim "
            f"{existing_bank.shape[1]} vs new vectors dim "
            f"{new_vectors.shape[1]}. Check the original "
            "PatchCore training/inference feature settings before "
            "using this retrain workflow."
        )

    merged = torch.cat(
        [existing_bank, new_vectors],
        dim=0,
    )
    log_fn(
        f"[{now_s()}] Merged bank (before cap): "
        f"{tuple(merged.shape)}"
    )

    if (
        max_bank_size is not None
        and max_bank_size > 0
        and merged.shape[0] > max_bank_size
    ):
        indices = torch.randperm(
            merged.shape[0]
        )[:max_bank_size]
        merged = merged[indices]
        log_fn(
            f"[{now_s()}] Subsampled merged bank to "
            f"{merged.shape[0]} "
            f"(cap={max_bank_size})."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    torch.save(
        {"memory_bank": merged},
        output_path,
    )

    log_fn(
        f"[{now_s()}] Retrained memory bank saved "
        f"-> {output_path} "
        f"shape={tuple(merged.shape)}"
    )

    return RetrainRunResult(
        output_model=output_path,
        images_used=len(all_images),
        existing_bank_shape=tuple(
            int(value)
            for value in existing_bank.shape
        ),
        new_vector_shape=tuple(
            int(value)
            for value in new_vectors.shape
        ),
        merged_bank_shape=tuple(
            int(value)
            for value in merged.shape
        ),
    )


class PatchCoreRetrainSession:
    """Keeps one feature extractor alive across BEFORE/retrain/AFTER."""

    def __init__(self):
        self._model: Optional[PatchCoreModel] = None

    def get_model(
        self,
        log_fn: Callable[[str], None] = print,
    ) -> PatchCoreModel:
        if self._model is None:
            self._model = PatchCoreModel(
                INPUT_HEIGHT_DEFAULT,
                INPUT_WIDTH_DEFAULT,
                FEATURE_PATCH_SIZE_DEFAULT,
                FEATURE_PATCH_STRIDE_DEFAULT,
                log_fn=log_fn,
            )
        else:
            self._model.log = log_fn
        return self._model

    def run_inference(
        self,
        *,
        bank_path: Path,
        good_folder: Path,
        detection_folders: list[Path],
        result_subdir: Path,
        percentile: float,
        combination_mode: str,
        area_filter_enabled: bool,
        min_area_px: int,
        log_fn: Callable[[str], None] = print,
    ) -> InferenceRunResult:
        model = self.get_model(log_fn)
        return run_full_inference(
            model,
            bank_path,
            good_folder,
            detection_folders,
            result_subdir,
            percentile,
            combination_mode,
            area_filter_enabled,
            min_area_px,
            log_fn=log_fn,
        )

    def retrain(
        self,
        *,
        bank_path: Path,
        false_dir: Path,
        output_path: Path,
        max_bank_size: int | None,
        include_augmented: bool,
        log_fn: Callable[[str], None] = print,
    ) -> RetrainRunResult:
        model = self.get_model(log_fn)
        return retrain_and_save(
            model,
            bank_path,
            false_dir,
            output_path,
            max_bank_size,
            include_augmented,
            log_fn=log_fn,
        )
