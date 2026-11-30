"""
Shared PatchCore engine: file helpers, feature model, memory-bank build/load.
Used by stages 02 (train), 03 (thresholds) and 04 (inference).
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import config as cfg


# ============================ FILENAME PARSING ===============================
# g1__r000_c002.png -> source_image_key=g1, row=0, col=2
PATCH_NAME_PATTERN = re.compile(r"^(?P<source>.+?)_+r(?P<row>\d+)_c(?P<col>\d+)$", re.IGNORECASE)


def parse_patch_metadata(path: Path) -> dict:
    stem = path.stem
    m = PATCH_NAME_PATTERN.match(stem)
    if m:
        g = m.groupdict()
        return {"side": path.parent.name, "source_image_key": g.get("source") or stem,
                "row": int(g["row"]), "col": int(g["col"])}
    return {"side": path.parent.name, "source_image_key": stem, "row": None, "col": None}


# ============================ SMALL HELPERS ==================================
def now_s() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def natural_key(path: Path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")
    paths = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in cfg.IMAGE_EXTENSIONS),
        key=natural_key,
    )
    if not paths:
        raise RuntimeError(f"No images found in {folder}")
    return paths


def batched(items: list, batch_size: int) -> Iterable[list]:
    for start in range(0, len(items), batch_size):
        yield items[start: start + batch_size]


def load_torch_file(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def open_output_csv(path: Path):
    """Opens `path` for writing; falls back to a timestamped name if it is locked (e.g. open in Excel)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return path.open("w", newline="", encoding="utf-8"), path
    except PermissionError as e:
        fallback = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        print(f"[{now_s()}] WARNING: couldn't open {path} ({e}); writing to {fallback} instead.")
        return fallback.open("w", newline="", encoding="utf-8"), fallback


# ============================== FEATURE MODEL ================================
class PatchCoreModel:
    """
    Fuses layer2 (fine) + layer3 (semantic) WideResNet50 features, then applies
    OVERLAPPING local aggregation (avg_pool2d, stride=1) so small defects aren't
    averaged away. One feature vector per feature-map pixel.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool).to(self.device).eval()
        self.layer1 = backbone.layer1.to(self.device).eval()
        self.layer2 = backbone.layer2.to(self.device).eval()
        self.layer3 = backbone.layer3.to(self.device).eval()

        for module in (self.stem, self.layer1, self.layer2, self.layer3):
            for p in module.parameters():
                p.requires_grad = False

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.transform = transforms.Compose([
            transforms.Resize((cfg.INPUT_HEIGHT, cfg.INPUT_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        with torch.no_grad():  # warm-up
            dummy = torch.zeros(1, 3, cfg.INPUT_HEIGHT, cfg.INPUT_WIDTH).to(self.device)
            x = self.layer2(self.layer1(self.stem(dummy)))
            self.layer3(x)

    def _load_batch_tensor(self, image_paths: list[Path]) -> torch.Tensor:
        tensors = []
        for image_path in image_paths:
            with Image.open(image_path) as image:
                tensors.append(self.transform(image.convert("RGB")))
        return torch.stack(tensors, dim=0).to(self.device)

    @torch.inference_mode()
    def extract_patch_features(self, image_batch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Returns (patches: (B, H*W, C), (H, W))."""
        x = self.layer1(self.stem(image_batch))
        l2 = self.layer2(x)
        l3 = self.layer3(l2)
        l3_up = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([l2, l3_up], dim=1)
        pooled = F.avg_pool2d(fused, kernel_size=cfg.FEATURE_PATCH_SIZE,
                              stride=cfg.FEATURE_PATCH_STRIDE, padding=cfg.FEATURE_PATCH_SIZE // 2)
        b, c, h, w = pooled.shape
        return pooled.permute(0, 2, 3, 1).reshape(b, h * w, c), (h, w)

    def nearest_memory_distance(self, query: torch.Tensor, memory_bank: torch.Tensor) -> torch.Tensor:
        best = torch.full((query.shape[0],), float("inf"), device=self.device, dtype=torch.float32)
        for start in range(0, memory_bank.shape[0], cfg.MEMORY_BANK_CHUNK_SIZE):
            chunk = memory_bank[start: start + cfg.MEMORY_BANK_CHUNK_SIZE]
            best = torch.minimum(best, torch.cdist(query, chunk, p=2).min(dim=1).values)
        return best

    @torch.inference_mode()
    def _raw_heatmaps(self, image_paths: list[Path], memory_bank: torch.Tensor) -> torch.Tensor:
        image_batch = self._load_batch_tensor(image_paths)
        patches, (h, w) = self.extract_patch_features(image_batch)
        b, n, c = patches.shape

        if c != memory_bank.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: extracted {c}, memory bank {memory_bank.shape[1]}. "
                "The memory bank was built with a different feature pipeline -- re-run stage 02.")

        query = F.normalize(patches.reshape(-1, c).float(), p=2, dim=1)
        nearest_map = self.nearest_memory_distance(query, memory_bank).view(b, h, w)
        heatmap = F.interpolate(nearest_map.unsqueeze(1), size=(cfg.INPUT_HEIGHT, cfg.INPUT_WIDTH),
                                mode="bilinear", align_corners=False).squeeze(1)

        # Smoothing happens BEFORE aggregation so thresholds (stage 03) and
        # detection (stage 04) see identical heatmap statistics.
        k = cfg.HEATMAP_SMOOTHING_KERNEL
        if k and k > 1:
            heatmap = F.avg_pool2d(heatmap.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2).squeeze(1)
        return heatmap

    @staticmethod
    def _aggregate_score(heatmap: torch.Tensor) -> torch.Tensor:
        flat = heatmap.reshape(heatmap.shape[0], -1)
        if cfg.SCORE_AGGREGATION == "top_k_mean":
            k = max(1, int(cfg.TOP_K_FRACTION * flat.shape[1]))
            return flat.topk(k, dim=1).values.mean(dim=1)
        return flat.max(dim=1).values

    def score_batch(self, image_paths: list[Path], memory_bank: torch.Tensor) -> list[float]:
        if not image_paths:
            return []
        scores = self._aggregate_score(self._raw_heatmaps(image_paths, memory_bank))
        return [float(v) for v in scores.cpu().tolist()]

    def score_batch_with_heatmap(self, image_paths: list[Path], memory_bank: torch.Tensor):
        if not image_paths:
            return [], torch.empty(0, cfg.INPUT_HEIGHT, cfg.INPUT_WIDTH)
        heatmap = self._raw_heatmaps(image_paths, memory_bank)
        scores = self._aggregate_score(heatmap)
        return [float(v) for v in scores.cpu().tolist()], heatmap.cpu()


# ============================== MEMORY BANK ==================================
def feature_settings() -> dict:
    """Settings that must match between training and inference."""
    return {
        "input_size": [cfg.INPUT_HEIGHT, cfg.INPUT_WIDTH],
        "feature_patch_size": cfg.FEATURE_PATCH_SIZE,
        "feature_patch_stride": cfg.FEATURE_PATCH_STRIDE,
        "layers": "layer2+layer3",
    }


@torch.inference_mode()
def build_memory_bank(model: PatchCoreModel, train_folder: Path, out_path: Path) -> dict:
    """Builds the bank from `train_folder` and saves it (with metadata) to `out_path`."""
    good_paths = list_images(train_folder)
    print(f"[{now_s()}] Building memory bank from {len(good_paths)} good patches ({train_folder})...")

    collected: list[torch.Tensor] = []
    done = 0
    for batch in batched(good_paths, cfg.IMAGE_BATCH_SIZE):
        patches, _ = model.extract_patch_features(model._load_batch_tensor(batch))
        c = patches.shape[-1]
        collected.append(F.normalize(patches.reshape(-1, c).float(), p=2, dim=1).cpu())
        done += len(batch)
        print(f"[{now_s()}] Memory bank build progress: {done}/{len(good_paths)}")

    bank = torch.cat(collected, dim=0)
    total = bank.shape[0]
    print(f"[{now_s()}] Collected {total} raw patch vectors (dim={bank.shape[1]}).")

    if cfg.MEMORY_BANK_MAX_PATCHES is not None and total > cfg.MEMORY_BANK_MAX_PATCHES:
        bank = bank[torch.randperm(total)[: cfg.MEMORY_BANK_MAX_PATCHES]]
        print(f"[{now_s()}] Randomly subsampled memory bank: {total} -> {bank.shape[0]}")

    meta = {
        "bank_id": uuid.uuid4().hex,   # thresholds.json records this so stale thresholds are detectable
        "created": now_s(),
        "train_folder": str(train_folder),
        "num_train_images": len(good_paths),
        "num_vectors": int(bank.shape[0]),
        **feature_settings(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"memory_bank": bank, "meta": meta}, out_path)
    print(f"[{now_s()}] Memory bank saved: {tuple(bank.shape)} -> {out_path}")
    return meta


def load_memory_bank(path: Path, model: PatchCoreModel) -> tuple[torch.Tensor, dict]:
    """Loads a saved bank onto the model's device. Returns (bank, meta).
    Raises if the saved feature settings differ from the current config."""
    if not path.is_file():
        raise FileNotFoundError(f"Memory bank not found: {path}  (run 02_train_memory_bank.py first)")
    payload = load_torch_file(path)
    bank_cpu = payload["memory_bank"] if isinstance(payload, dict) else payload
    meta: dict = payload.get("meta", {}) if isinstance(payload, dict) else {}

    current = feature_settings()
    for key, value in current.items():
        if key in meta and meta[key] != value:
            raise ValueError(
                f"Memory bank was built with {key}={meta[key]} but config.py now has {value}. "
                "Restore the old value or re-run stages 02 and 03.")

    bank = F.normalize(bank_cpu.detach().float(), p=2, dim=1).to(model.device)
    print(f"[{now_s()}] Memory bank loaded: {tuple(bank.shape)} from {path}")
    return bank, meta


def score_folder(model: PatchCoreModel, memory_bank: torch.Tensor, paths: list[Path]) -> list[float]:
    scores: list[float] = []
    done = 0
    for batch in batched(paths, cfg.IMAGE_BATCH_SIZE):
        scores.extend(model.score_batch(batch, memory_bank))
        done += len(batch)
        print(f"[{now_s()}] Scoring progress: {done}/{len(paths)}")
    return scores
