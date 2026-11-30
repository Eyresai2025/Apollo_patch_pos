"""
Shared DINOv2 baseline GOOD-memory-bank engine.

The five side-specific wrappers contain all user-editable paths/settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import glob
import time
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

VALID_SIDES = ("sidewall1", "sidewall2", "tread", "inner", "bead")
IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


@dataclass
class MemoryBankConfig:
    side_name: str
    good_folder: str
    output_path: str
    model_name: str = "facebook/dinov2-small"
    tile_size: int = 672
    dino_patch_size: int = 14
    embedding_dim: int = 384
    device: str = "auto"
    save_as_fp16: bool = False
    recursive: bool = False
    progress_every: int = 20
    overwrite: bool = False


def _resolve_device(name: str) -> torch.device:
    name = name.lower().strip()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if name not in {"cuda", "cpu"}:
        raise ValueError("device must be 'auto', 'cuda', or 'cpu'.")
    return torch.device(name)


def _get_images(folder: Path, recursive: bool) -> list[Path]:
    paths: list[Path] = []
    for pattern in IMAGE_PATTERNS:
        if recursive:
            paths.extend(Path(p) for p in glob.glob(str(folder / "**" / pattern), recursive=True))
        else:
            paths.extend(Path(p) for p in glob.glob(str(folder / pattern)))
    paths = sorted({p.resolve() for p in paths}, key=lambda p: str(p).lower())
    if not paths:
        raise RuntimeError(f"No GOOD patch images found in:\n{folder}")
    return paths


def build_memory_bank(
    cfg: MemoryBankConfig,
    side_feature_hook: Optional[Callable[[torch.Tensor, Path, int], torch.Tensor]] = None,
) -> Path:
    """
    Build one side-specific baseline memory bank.

    Optional side_feature_hook:
        hook(features, image_path, grid_size) -> features

    The hook is intentionally provided so a future change can be made only in,
    for example, build_memory_bank_tread.py without altering the other sides.
    By default no side-specific transformation is applied.
    """
    if cfg.side_name not in VALID_SIDES:
        raise ValueError(f"Unknown side_name: {cfg.side_name!r}")

    good_folder = Path(cfg.good_folder).resolve()
    output_path = Path(cfg.output_path).resolve()

    if not good_folder.is_dir():
        raise FileNotFoundError(f"GOOD folder does not exist:\n{good_folder}")

    if output_path.exists() and not cfg.overwrite:
        raise FileExistsError(
            f"Output already exists:\n{output_path}\n"
            "Set overwrite=True only when replacement is intentional."
        )

    if cfg.tile_size <= 0 or cfg.dino_patch_size <= 0:
        raise ValueError("tile_size and dino_patch_size must be positive.")

    if cfg.tile_size % cfg.dino_patch_size != 0:
        raise ValueError(
            f"tile_size={cfg.tile_size} must be divisible by "
            f"dino_patch_size={cfg.dino_patch_size}."
        )

    device = _resolve_device(cfg.device)
    grid_size = cfg.tile_size // cfg.dino_patch_size
    expected_tokens = grid_size * grid_size

    image_paths = _get_images(good_folder, cfg.recursive)
    n_images = len(image_paths)
    total_features = n_images * expected_tokens

    print("=" * 92)
    print("DINOv2 FIVE-SIDE GOOD MEMORY BANK — BASELINE")
    print("=" * 92)
    print("Side                :", cfg.side_name)
    print("Device              :", device)
    if device.type == "cuda":
        print("GPU                 :", torch.cuda.get_device_name(device))
        print("CUDA                :", torch.version.cuda)
    print("Model               :", cfg.model_name)
    print("GOOD folder         :", good_folder)
    print("Output              :", output_path)
    print("GOOD patches        :", n_images)
    print("Tile size           :", f"{cfg.tile_size} x {cfg.tile_size}")
    print("DINO grid           :", f"{grid_size} x {grid_size}")
    print("Tokens / patch      :", expected_tokens)
    print("Embedding dimension :", cfg.embedding_dim)
    print("Neighbour context   : DISABLED")
    print("=" * 92)

    model = AutoModel.from_pretrained(cfg.model_name).to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    storage_dtype = torch.float16 if cfg.save_as_fp16 else torch.float32
    storage_name = "float16" if cfg.save_as_fp16 else "float32"

    memory_bank = torch.empty(
        (total_features, cfg.embedding_dim),
        dtype=storage_dtype,
        device="cpu",
    )

    started = time.perf_counter()

    for index, image_path in enumerate(image_paths, start=1):
        image_started = time.perf_counter()

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        if image.size != (cfg.tile_size, cfg.tile_size):
            raise ValueError(
                "Incorrect GOOD patch size.\n"
                f"Image    : {image_path}\n"
                f"Found    : {image.size}\n"
                f"Expected : ({cfg.tile_size}, {cfg.tile_size})"
            )

        x = transform(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            output = model(pixel_values=x, interpolate_pos_encoding=True)
            features = output.last_hidden_state[:, 1:, :].squeeze(0)

            if tuple(features.shape) != (expected_tokens, cfg.embedding_dim):
                raise RuntimeError(
                    f"Unexpected feature shape {tuple(features.shape)}; "
                    f"expected ({expected_tokens}, {cfg.embedding_dim})."
                )

            features = F.normalize(features, p=2, dim=1)

            if side_feature_hook is not None:
                features = side_feature_hook(features, image_path, grid_size)
                if tuple(features.shape) != (expected_tokens, cfg.embedding_dim):
                    raise RuntimeError(
                        "side_feature_hook changed the feature shape. "
                        f"Found {tuple(features.shape)}."
                    )
                features = F.normalize(features, p=2, dim=1)

        features = features.detach().cpu().float()
        if cfg.save_as_fp16:
            features = features.half()

        start = (index - 1) * expected_tokens
        end = start + expected_tokens
        memory_bank[start:end] = features

        if (
            index == 1
            or index == n_images
            or (cfg.progress_every > 0 and index % cfg.progress_every == 0)
        ):
            print(
                f"[{index:04d}/{n_images:04d}] {image_path.name} "
                f"-> {tuple(features.shape)} | total={end:,} "
                f"| {time.perf_counter() - image_started:.2f}s"
            )

        del x, output, features

    elapsed = time.perf_counter() - started

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "features": memory_bank,
            "side": cfg.side_name,
            "feature_mode": "baseline",
            "model_name": cfg.model_name,
            "image_size": int(cfg.tile_size),
            "tile_size": int(cfg.tile_size),
            "patch_size": int(cfg.dino_patch_size),
            "dino_patch_size": int(cfg.dino_patch_size),
            "grid_size": int(grid_size),
            "embedding_dimension": int(cfg.embedding_dim),
            "source_folder": str(good_folder),
            "source_images": int(n_images),
            "features_per_image": int(expected_tokens),
            "total_features": int(memory_bank.shape[0]),
            "sampling": "none",
            "full_patch_memory": True,
            "normalized": True,
            "distance_method": "cosine",
            "storage_dtype": storage_name,
            "context_enabled": False,
            "cls_token_used": False,
            "resizing_inside_memory_builder": False,
        },
        output_path,
    )

    memory_mb = memory_bank.numel() * memory_bank.element_size() / 1024 / 1024

    print("\n" + "=" * 92)
    print("BASELINE MEMORY BANK COMPLETE")
    print("=" * 92)
    print("Side               :", cfg.side_name)
    print("Final memory shape :", tuple(memory_bank.shape))
    print("Storage dtype      :", storage_name)
    print("Approx memory size :", f"{memory_mb:.2f} MB")
    print("Elapsed            :", f"{elapsed:.2f} sec")
    print("Saved to           :", output_path)
    print("=" * 92)

    return output_path
