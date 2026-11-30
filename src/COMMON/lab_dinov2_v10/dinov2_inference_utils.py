from __future__ import annotations

import csv
import io
import itertools
import glob
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# V9: cache ONLY the frozen DINO backbone, never an anomaly engine or a GOOD bank.
# Same-process reuse is possible because max_parallel_workers=1 runs side jobs
# sequentially in the same Python worker in the current Apollo orchestrator.
# The single-entry cache avoids retaining several backbone copies on 4-GB GPUs.
_V9_BACKBONE_CACHE: dict[tuple[str, str, str], torch.nn.Module] = {}


def v9_clear_backbone_cache() -> None:
    """Explicitly drop the one-model cache; does not affect existing engines."""
    _V9_BACKBONE_CACHE.clear()


def v9_load_backbone(model_name: str, device: torch.device,
                     attention_implementation: str = "default",
                     reuse_model: bool = True):
    """Return frozen DINO model, cache-hit bool, load seconds, actual HF attention.

    `default` exactly preserves the old AutoModel.from_pretrained call.
    `sdpa` requests the HF-native SDPA implementation; unsupported installs
    raise a clear error, rather than silently producing an uncontrolled A/B.
    """
    attention = str(attention_implementation).strip().lower()
    if attention not in {"default", "sdpa"}:
        raise ValueError(f"attention_implementation must be default or sdpa: {attention!r}")
    key = (str(model_name), str(device), attention)
    t0 = time.perf_counter()
    if reuse_model and key in _V9_BACKBONE_CACHE:
        model = _V9_BACKBONE_CACHE[key]
        cache_hit = True
    else:
        # Clear an outdated cached model before requesting a different backend.
        _V9_BACKBONE_CACHE.clear()
        args = {} if attention == "default" else {"attn_implementation": "sdpa"}
        try:
            model = AutoModel.from_pretrained(str(model_name), **args).to(device)
        except Exception as exc:
            if attention == "sdpa":
                raise RuntimeError(
                    "The installed Transformers/DINOv2 build cannot load SDPA. "
                    "Use attention_implementation=default until the backend is "
                    f"confirmed. Original error: {type(exc).__name__}: {exc}"
                ) from exc
            raise
        model.eval()
        if reuse_model:
            _V9_BACKBONE_CACHE[key] = model
        cache_hit = False
    model.eval()
    actual_attention = getattr(getattr(model, "config", None), "_attn_implementation", "unknown")
    return model, cache_hit, time.perf_counter() - t0, str(actual_attention)



def resolve_device(device: str = "auto") -> torch.device:
    value = str(device).strip().lower()
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if value not in {"cuda", "cpu"}:
        raise ValueError(f"DEVICE must be 'auto', 'cuda', or 'cpu'. Got: {device!r}")
    return torch.device(value)


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def axis_starts(length: int, tile_size: int, cover_edges: bool = True) -> list[int]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if length < tile_size:
        raise ValueError(
            f"Image axis length {length} is smaller than DINO tile size {tile_size}."
        )

    starts = list(range(0, length - tile_size + 1, tile_size))
    if not starts:
        starts = [0]

    if cover_edges and starts[-1] != length - tile_size:
        starts.append(length - tile_size)

    return starts


def generate_dino_patch_grid(
    image: np.ndarray,
    patch_folder: Path,
    tile_size: int = 672,
    cover_edges: bool = True,
    save_png_compression: int = 0,
) -> list[Path]:
    """
    Create the same row/column-addressable patch folder expected by the
    standalone DINOv2 inference script.

    Patches are non-overlapping at tile_size stride, except the final row/column
    may be shifted to the image edge to guarantee complete coverage.
    """
    patch_folder = Path(patch_folder)
    if patch_folder.exists():
        shutil.rmtree(patch_folder)
    patch_folder.mkdir(parents=True, exist_ok=True)

    height, width = image.shape[:2]
    x_starts = axis_starts(width, tile_size, cover_edges)
    y_starts = axis_starts(height, tile_size, cover_edges)

    paths: list[Path] = []
    for row, y in enumerate(y_starts):
        for col, x in enumerate(x_starts):
            tile = image[y:y + tile_size, x:x + tile_size]
            if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                raise RuntimeError(
                    f"Unexpected tile shape at row={row}, col={col}: {tile.shape}"
                )

            path = patch_folder / f"patch__r{row:03d}_c{col:03d}.png"
            ok = cv2.imwrite(
                str(path),
                tile,
                [cv2.IMWRITE_PNG_COMPRESSION, int(save_png_compression)],
            )
            if not ok:
                raise OSError(f"Unable to save DINO patch: {path}")
            paths.append(path)

    return paths


def to_preview_bgr(image: np.ndarray) -> np.ndarray:
    """Convert source data to uint8 BGR only for operator/result visualization."""
    if image.dtype == np.uint16:
        image = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        data = image.astype(np.float32)
        lo = float(np.nanpercentile(data, 0.5))
        hi = float(np.nanpercentile(data, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        image = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported preview image shape: {image.shape}")


def save_result_preview(
    path: Path,
    image: np.ndarray,
    scale: float = 1.0,
    jpeg_quality: int = 90,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview = to_preview_bgr(image)

    scale = float(scale)
    if scale <= 0:
        raise ValueError("Preview scale must be > 0")
    if abs(scale - 1.0) > 1e-9:
        preview = cv2.resize(
            preview,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )

    suffix = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if suffix in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(path), preview, params):
        raise OSError(f"Unable to save result image: {path}")


def draw_components_on_crop(
    source_image: np.ndarray,
    components: list[dict],
    resized_width: int,
    resized_height: int,
    box_width: int = 5,
    draw_labels: bool = False,
) -> np.ndarray:
    canvas = to_preview_bgr(source_image)
    source_h, source_w = source_image.shape[:2]
    sx = source_w / float(resized_width)
    sy = source_h / float(resized_height)

    for det in components:
        x1 = int(round(float(det["x1"]) * sx))
        y1 = int(round(float(det["y1"]) * sy))
        x2 = int(round(float(det["x2"]) * sx))
        y2 = int(round(float(det["y2"]) * sy))

        x1 = max(0, min(source_w - 1, x1))
        y1 = max(0, min(source_h - 1, y1))
        x2 = max(0, min(source_w - 1, x2))
        y2 = max(0, min(source_h - 1, y2))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), int(box_width))

        if draw_labels:
            label = (
                f"E={float(det.get('excess_mass', 0.0)):.3f} "
                f"N={int(det.get('raw_seed_count', 0))} "
                f"P={float(det.get('peak_score', 0.0)):.3f}"
            )
            cv2.putText(
                canvas,
                label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    return canvas


def save_timing_report(path: Path, timings: dict[str, float | bool | str], total_key: str) -> None:
    total = float(timings.get(total_key, 0.0) or 0.0)
    numeric = {
        key: float(value)
        for key, value in timings.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    percentages = {
        key: (value / total * 100.0 if total > 0.0 and key != total_key else 100.0 if key == total_key else 0.0)
        for key, value in numeric.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seconds": numeric,
                "percentage_of_total": percentages,
                "metadata": {k: v for k, v in timings.items() if k not in numeric},
            },
            f,
            indent=2,
        )


def list_images(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path not found: {path}")
    items = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    items.sort(key=lambda p: p.name.lower())
    if not items:
        raise RuntimeError(f"No supported images found in: {path}")
    return items


def empirical_percentile(value: float, reference_values: np.ndarray) -> float:
    ref = np.asarray(reference_values, dtype=np.float64)
    if ref.size == 0:
        return 0.0
    return float(100.0 * np.mean(ref <= float(value)))


@dataclass
class DinoV2Config:
    model_name: str = "facebook/dinov2-small"
    tile_size: int = 672
    dino_patch_size: int = 14
    embedding_dim: int = 384
    query_chunk: int = 32
    memory_chunk: int = 50000
    grouping_radius: int = 1
    box_margin_tokens: int = 1
    top_k: int = 20
    strength_rescue_k: int = 10
    device: str = "auto"
    # FP32 exact backends preserve feature vectors and full memory;
    # threshold_gate is an EXPERIMENTAL exception: GOOD token scores are bounded, not exact.
    # Conservative defaults for the RTX 3050 4 GB.
    image_batch_size: int = 1          # DINO forward batch; 2 only if VRAM permits
    score_batch_tiles: int = 1         # Memory-first: one tile minimizes GPU pressure
    progress_every: int = 0           # Disable expensive per-tile logging by default
    search_backend: str = "memory_first"  # memory_first | query_first | threshold_gate | faiss_cpu | faiss_gpu | faiss_gpu_auto
    threshold_gate_margin: float = 0.002  # conservative safety interval; NEGATIVE token scores no longer exact
    faiss_gpu_device: int = 0  # CUDA device within CUDA_VISIBLE_DEVICES
    faiss_temp_memory_mb: int = 64  # keep GPU scratch small on 4-GB hardware
    reuse_similarity_buffer: bool = True  # Reuse GEMM output on the 4-GB GPU
    # Windows CUDA-only experimental two-stage proof-of-normal scoring.
    # Matches seed masks/components, not full numeric scores on proven-normal tokens.
    witness_size: int = 8192
    witness_margin: float = 0.002
    witness_auto_fallback_min_fraction: float = 0.50
    witness_auto_fallback_after_tiles: int = 12
    witness_overlap_mode: str = "whole_tile"  # whole_tile | precise | stitched_bound (V10 experiment)
    v10_overlap_safety_margin: float = 0.002  # extra guard below stitched threshold
    v10_overlap_exact_batch: int = 512  # memory-bounded exact replay for ambiguous overlap cells
    # v7 EXPERIMENTAL: within unresolved witness queries, progressively certify
    # additional normal tokens from full-bank slabs. Force-exact overlaps are
    # never early-stopped; any possibly anomalous token searches the full bank.
    witness_refine_mode: str = "full"   # full (v6) | progressive (v7)
    witness_refine_check_chunks: int = 4  # prune only every N memory slabs
    # V9: model persistence is the safe default. SDPA requires A/B validation.
    reuse_dino_model: bool = True
    attention_implementation: str = "default"  # default (V8 semantics) | sdpa (experimental)


class DinoV2AnomalyEngine:
    """
    Callable form of inference_component_analysis_dual_rank.py.

    The anomaly evidence is unchanged:
      1. Frozen DINOv2 spatial token features.
      2. L2 normalization.
      3. 1 - maximum cosine similarity to the GOOD memory bank.
      4. GOOD-only frozen token threshold.
      5. Dilation only for component grouping, not for creating anomaly evidence.
      6. No hard component rejection.
      7. Legacy excess-mass Top-K + optional GOOD-relative strength ranking.
    """

    def __init__(
        self,
        memory_path: Path,
        threshold_json: Path,
        config: DinoV2Config | None = None,
        good_components_csv: Path | None = None,
    ) -> None:
        self.memory_path = Path(memory_path)
        self.threshold_json = Path(threshold_json)
        self.config = config or DinoV2Config()
        self.good_components_csv = Path(good_components_csv) if good_components_csv else None
        self.device = resolve_device(self.config.device)
        print("[DINO SCORER] backend=%s query_chunk=%s memory_chunk=%s "
              "score_batch_tiles=%s reuse_similarity_buffer=%s" % (
                  self.config.search_backend, self.config.query_chunk,
                  self.config.memory_chunk, self.config.score_batch_tiles,
                  self.config.reuse_similarity_buffer))

        if not self.memory_path.is_file():
            raise FileNotFoundError(f"DINO memory bank not found: {self.memory_path}")
        if not self.threshold_json.is_file():
            raise FileNotFoundError(f"DINO threshold JSON not found: {self.threshold_json}")

        with self.threshold_json.open("r", encoding="utf-8") as f:
            self.threshold_metadata = json.load(f)

        if "score_threshold" in self.threshold_metadata:
            self.token_threshold = float(self.threshold_metadata["score_threshold"])
        elif "threshold" in self.threshold_metadata:
            # Compatibility only. New DINO calibration files should use score_threshold.
            self.token_threshold = float(self.threshold_metadata["threshold"])
        else:
            raise KeyError(
                f"Threshold JSON must contain 'score_threshold'. File: {self.threshold_json}"
            )

        synchronize_cuda()
        load_start = time.perf_counter()
        (self.model, self.v9_cache_hit, self.v9_model_load_seconds,
         self.v9_attention_actual) = v9_load_backbone(
            self.config.model_name, self.device,
            attention_implementation=self.config.attention_implementation,
            reuse_model=bool(self.config.reuse_dino_model),
        )
        print("[V9 MODEL] "
              f"cache={'HIT' if self.v9_cache_hit else 'MISS'} "
              f"reuse={bool(self.config.reuse_dino_model)} "
              f"attention_requested={self.config.attention_implementation} "
              f"attention_actual={self.v9_attention_actual} "
              f"model_load_s={self.v9_model_load_seconds:.3f}", flush=True)

        checkpoint = torch.load(self.memory_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "features" not in checkpoint:
            raise KeyError(
                "DINO memory bank must be a torch checkpoint dictionary containing key 'features'."
            )

        features = checkpoint["features"]
        if not torch.is_tensor(features):
            features = torch.as_tensor(features)
        if features.ndim != 2:
            raise ValueError(f"Memory features must be 2-D. Got shape: {tuple(features.shape)}")
        if int(features.shape[1]) != int(self.config.embedding_dim):
            raise ValueError(
                "Memory feature dimension does not match configured DINO embedding dimension: "
                f"memory={features.shape[1]}, configured={self.config.embedding_dim}"
            )

        # Normalize exactly as before. FAISS builds an FP32 flat index from
        # this same complete memory. Do not retain a second GPU memory copy.
        memory_cpu = torch.nn.functional.normalize(features.float(), p=2, dim=1).contiguous()
        self._faiss = None
        self._faiss_index = None
        self._faiss_resources = None
        self._active_backend = str(getattr(self.config, "search_backend", "memory_first")).lower()
        allowed = {"memory_first", "query_first", "threshold_gate", "witness_gate", "faiss_cpu", "faiss_gpu", "faiss_gpu_auto"}
        if self._active_backend not in allowed:
            raise ValueError(f"Unknown DINO backend: {self._active_backend}. Choose {sorted(allowed)}")
        if self._active_backend.startswith("faiss"):
            try:
                self._initialize_faiss_index(memory_cpu)
            except Exception as exc:
                if self._active_backend != "faiss_gpu_auto":
                    raise RuntimeError(
                        f"FAISS backend {self._active_backend!r} unavailable: {exc}. "
                        "Use search_backend=memory_first as the exact fallback."
                    ) from exc
                print(f"[FAISS AUTO] Cannot start FAISS GPU: {type(exc).__name__}: {exc}", flush=True)
                print("[FAISS AUTO] Falling back to memory_first FP32 PyTorch.", flush=True)
                self._faiss_index = None
                self._faiss_resources = None
                self._faiss = None
                self._active_backend = "memory_first"
        self.memory = memory_cpu if self._faiss_index is not None else memory_cpu.to(self.device)
        if str(self.config.witness_overlap_mode).lower() not in {"whole_tile", "precise", "stitched_bound"}:
            raise ValueError("witness_overlap_mode must be whole_tile, precise, or stitched_bound")
        if float(self.config.v10_overlap_safety_margin) < 0:
            raise ValueError("v10_overlap_safety_margin must be nonnegative")
        if int(self.config.v10_overlap_exact_batch) < 1:
            raise ValueError("v10_overlap_exact_batch must be >= 1")
        self.witness_bank = None
        if str(self.config.witness_refine_mode).lower() not in {"full", "progressive"}:
            raise ValueError("witness_refine_mode must be 'full' or 'progressive'")
        if int(self.config.witness_refine_check_chunks) < 1:
            raise ValueError("witness_refine_check_chunks must be positive")
        self.witness_stats = {
            "total_queries": 0, "proven_normal": 0, "full_exact_queries": 0,
            "witness_queries": 0,
            "overlap_protected": 0, "scored_groups": 0, "fallback_groups": 0,
            "progressive_normal": 0, "progressive_slab_queries": 0,
            "v10_overlap_cached": 0, "v10_overlap_certified": 0,
            "v10_overlap_exact": 0, "v10_overlap_cells_certified": 0,
        }
        self._witness_fallback = False
        if self._active_backend == "witness_gate":
            # Deterministic, evenly distributed witnesses from the ORIGINAL full bank.
            # This subset is used ONLY to PROVE that a query is normal;
            # every unresolved query still visits the entire full bank.
            n = int(self.memory.shape[0])
            count = min(n, max(1, int(self.config.witness_size)))
            indexes = torch.linspace(0, n - 1, count, device=self.device).long()
            self.witness_bank = self.memory.index_select(0, indexes).contiguous()
            print(f"[WITNESS] bank={count}/{n} margin={self.config.witness_margin} "
                  f"auto_fallback_after={self.config.witness_auto_fallback_after_tiles} tiles", flush=True)
        synchronize_cuda()
        print(f"[DINO BACKEND] requested={self.config.search_backend} active={self._active_backend} "
              f"GOOD_vectors={int(memory_cpu.shape[0])} features={int(memory_cpu.shape[1])}", flush=True)
        self.load_seconds = time.perf_counter() - load_start
        self.memory_metadata = {
            key: value
            for key, value in checkpoint.items()
            if key != "features" and isinstance(value, (str, int, float, bool, type(None), list, dict))
        }

        # V8: instrumentation for actual DINO execution and auto-split on CUDA OOM.
        self.v8_forward_calls = 0
        self.v8_forward_tiles = 0
        self.v8_oom_splits = 0
        self.v8_requested_batches = 0
        self.v8_safe_image_batch = max(1, int(self.config.image_batch_size))

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self.good_reference = self._load_good_reference(self.good_components_csv)

    def _initialize_faiss_index(self, memory_cpu: torch.Tensor) -> None:
        """Build a *flat/exhaustive* FP32 inner-product index, with no subsampling.

        FAISS CPU and GPU implementations can have small floating-point differences
        versus torch.mm. Neither is an approximate index. For GPU, index memory
        REPLACES rather than duplicates the CUDA PyTorch GOOD memory.
        """
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("FAISS is not installed. Optional backend only; see README.") from exc

        bank = memory_cpu.contiguous().numpy()  # always float32 normalized
        dim = int(bank.shape[1])
        if self._active_backend in {"faiss_gpu", "faiss_gpu_auto"}:
            if self.device.type != "cuda":
                raise RuntimeError("FAISS GPU requires CUDA; 'device' resolved to CPU")
            if not all(hasattr(faiss, attr) for attr in ("StandardGpuResources", "index_cpu_to_gpu")):
                raise RuntimeError("This FAISS installation is CPU-only; CUDA-enabled FAISS required")
            resources = faiss.StandardGpuResources()
            scratch = max(0, int(self.config.faiss_temp_memory_mb)) * 1024 * 1024
            resources.setTempMemory(scratch)
            cpu_index = faiss.IndexFlatIP(dim)
            cpu_index.add(bank)
            gpu_id = int(self.config.faiss_gpu_device)
            if hasattr(faiss, "GpuClonerOptions"):
                options = faiss.GpuClonerOptions()
                options.useFloat16 = False
                index = faiss.index_cpu_to_gpu(resources, gpu_id, cpu_index, options)
            else:
                index = faiss.index_cpu_to_gpu(resources, gpu_id, cpu_index)
            self._faiss_resources = resources
            self._faiss_index = index
            self._active_backend = "faiss_gpu"
            del cpu_index
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(bank)
            self._faiss_index = index
            self._active_backend = "faiss_cpu"
        if int(self._faiss_index.ntotal) != int(memory_cpu.shape[0]):
            raise RuntimeError("FAISS index did not receive every GOOD vector")
        self._faiss = faiss

    def _score_queries_threshold_gate(self, features: torch.Tensor) -> torch.Tensor:
        """EXPERIMENTAL: mathematically retain ALL above-threshold anomaly evidence.

        After a query has a similarity > (1-threshold + safety_margin), its
        final *exact* score is proven below the threshold, and that query can
        be removed from all subsequent memory comparisons. The returned
        numerical score for a pruned GOOD token is only an upper bound, not
        the full exact 1-NN score. Never use this backend if exact per-token
        scores/heatmaps are part of your acceptance requirements.
        """
        if features.ndim != 2 or features.dtype != torch.float32:
            raise ValueError("threshold_gate expects normalized FP32 DINO features")
        if features.device != self.memory.device:
            raise ValueError("threshold_gate requires CUDA/CPU queries and bank on same device")
        q = features.contiguous()
        device = q.device
        n_queries = int(q.shape[0])
        best = torch.full((n_queries,), -1.0, dtype=torch.float32, device=device)
        active = torch.arange(n_queries, dtype=torch.long, device=device)
        cut = float(1.0 - self.token_threshold + max(float(self.config.threshold_gate_margin), 0.0))
        mem_step = max(1, int(self.config.memory_chunk))
        query_step = max(1, int(self.config.query_chunk))
        with torch.inference_mode():
            for ms in range(0, int(self.memory.shape[0]), mem_step):
                if not active.numel():
                    break
                mem = self.memory[ms:ms+mem_step]
                # Only still-undecided queries require remaining GOOD comparisons.
                for qs in range(0, int(active.numel()), query_step):
                    sel = active[qs:qs+query_step]
                    maxima = (q.index_select(0, sel) @ mem.T).amax(dim=1)
                    best[sel] = torch.maximum(best[sel], maxima)
                # Strictly safe: if one GOOD witness already beats the threshold
                # by margin, subsequent memory cannot make that query anomalous.
                active = active[best.index_select(0, active) < cut]
            return torch.clamp(1.0-torch.clamp(best, -1.0, 1.0), min=0.0)

    @staticmethod
    def _tile_has_shift_overlap(row: int, col: int, width: int,
                                height: int, tile_size: int) -> bool:
        """Conservatively score overlapping trailing tiles FULLY EXACT.

        When the last tile is shifted to cover an image edge, token scores
        are AVERAGED between two tiles before applying the GOOD threshold.
        A proven-normal UPPER BOUND could change that average; therefore both
        overlapping tiles are scored fully exactly instead of being gated.
        """
        def affected(length: int, tile_index: int) -> bool:
            last = length - tile_size
            if last % tile_size == 0:
                return False
            preceding = last // tile_size
            return tile_index in (preceding, preceding + 1)
        return affected(width, col) or affected(height, row)

    @staticmethod
    def _precise_overlap_mask(row: int, col: int, width: int, height: int,
                              tile_size: int, patch_size: int) -> np.ndarray:
        """Protect only DINO tokens whose pixels overlap *another shifted tile*.

        Trailing grid tiles may be shifted to cover a non-multiple image edge.
        Scores for overlapping token positions are averaged in _analyze_tiles;
        they MUST remain fully exact to prevent a witness upper bound from
        changing the final threshold/mass/ranking there. Nonoverlap tokens
        have exactly one contribution, so the normal-token proof is sufficient.

        Returned vector is in row-major feature order (48x48 for 672/14).
        Geometry intentionally matches axis_starts/_get_patch_position.
        """
        if tile_size <= 0 or patch_size <= 0 or tile_size % patch_size:
            raise ValueError("Invalid DINO tile/patch sizes")
        grid = tile_size // patch_size

        def axis_mask(length: int, index: int) -> np.ndarray:
            mask = np.zeros((grid,), dtype=np.bool_)
            final_start = length - tile_size
            if final_start < 0 or final_start % tile_size == 0:
                return mask
            previous_index = final_start // tile_size
            # Only the last two tiles can overlap in the non-overlap grid.
            if index not in (previous_index, previous_index + 1):
                return mask
            preceding_start = previous_index * tile_size
            tile_start = min(index * tile_size, final_start)
            overlap_start = final_start
            overlap_end = preceding_start + tile_size
            token_starts = tile_start + np.arange(grid) * patch_size
            # Protect any feature cell whose pixel footprint intersects overlap.
            return ((token_starts < overlap_end) &
                    (token_starts + patch_size > overlap_start))

        xx = axis_mask(int(width), int(col))
        yy = axis_mask(int(height), int(row))
        return (yy[:, None] | xx[None, :]).reshape(-1)

    def _score_unresolved_progressive(self, features: torch.Tensor,
                                     force_exact: torch.Tensor) -> torch.Tensor:
        """Memory-bounded FP32 search with a mathematical early-normal proof.

        `features` contains only witness-unresolved queries. For each full GOOD
        memory slab, update max similarity for every query that still requires
        scoring. An unprotected query can stop ONLY if one of the inspected
        GOOD vectors proves score < (token threshold - witness margin).
        Overlap-protected queries always read every GOOD slab. Anomalous tokens
        also always read every GOOD slab, giving full-memory exact evidence.

        Returned normal scores are upper bounds. Do not use this method to
        claim complete raw score-map equivalence. No FP16 / TF32 enabled.
        """
        n = int(features.shape[0])
        if n == 0:
            return torch.empty((0,), dtype=torch.float32, device=features.device)
        if force_exact.shape != (n,):
            raise ValueError("force_exact mask must match unresolved query shape")
        query_step = max(1, int(self.config.query_chunk))
        memory_step = max(1, int(self.config.memory_chunk))
        check_every = max(1, int(self.config.witness_refine_check_chunks))
        similarity_cutoff = 1.0 - float(self.token_threshold) + max(
            0.0, float(self.config.witness_margin))
        best = torch.full((n,), -1.0, dtype=torch.float32, device=features.device)
        active = torch.arange(n, device=features.device)
        slabs = (int(self.memory.shape[0]) + memory_step - 1) // memory_step
        total_query_slab_ops = 0
        early_certified = 0
        with torch.inference_mode():
            for slab_no, memory_begin in enumerate(range(0, int(self.memory.shape[0]), memory_step), 1):
                if active.numel() == 0:
                    break
                memory_end = min(memory_begin + memory_step, int(self.memory.shape[0]))
                bank = self.memory[memory_begin:memory_end]
                for start in range(0, int(active.numel()), query_step):
                    indices = active[start:start+query_step]
                    similarities = features.index_select(0, indices) @ bank.T
                    maxima = similarities.amax(dim=1)
                    best[indices] = torch.maximum(best.index_select(0, indices), maxima)
                total_query_slab_ops += int(active.numel())
                if slab_no % check_every == 0 and slab_no != slabs:
                    vals = best.index_select(0, active)
                    forced = force_exact.index_select(0, active)
                    keep = forced | (vals < similarity_cutoff)
                    early_certified += int((~keep).sum().item())
                    active = active[keep]
        # Count only queries actually pruned before the end of full memory.
        self.witness_stats["progressive_normal"] += early_certified
        self.witness_stats["progressive_slab_queries"] += total_query_slab_ops
        return (1.0 - best.clamp(-1.0, 1.0)).clamp_min(0.0)

    def _v10_witness_upper_bounds(self, features: torch.Tensor) -> torch.Tensor:
        """Upper bound on anomaly score against FULL bank, using only a subset.

        Does NOT certify individual overlapped contributions, since their
        stitch average is the relevant threshold statistic. Therefore never
        returns a defect classification by itself.
        """
        if self.witness_bank is None:
            raise RuntimeError("V10 stitched_bound requires witness_gate")
        parts = []
        query_step = max(1, int(self.config.query_chunk))
        with torch.inference_mode():
            for begin in range(0, int(features.shape[0]), query_step):
                q = features[begin:begin + query_step]
                best_witness = (q @ self.witness_bank.T).amax(dim=1)
                parts.append((1.0 - best_witness.clamp(-1.0, 1.0)).clamp_min(0.0))
        return (torch.cat(parts) if parts else
                torch.empty((0,), device=features.device, dtype=torch.float32))

    def _v10_resolve_overlap_bounds(self, token_sum: np.ndarray,
                                    token_count: np.ndarray,
                                    records: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
        """Replay exact GOOD matching ONLY where stitched upper bound is inconclusive.

        records are (global_flat_token_ids, witness_upper_scores, FP32 features)
        for every overlapped contribution, in original tile traversal order.
        All contributions to an ambiguous token cell must be EXACT to preserve
        the original averaged score and component evidence. The 4-GB GPU sees
        only v10_overlap_exact_batch queries at a time.
        """
        if not records:
            return {"cached": 0, "certified": 0, "exact": 0,
                    "cells_certified": 0, "cells_exact": 0}
        ids = np.concatenate([r[0] for r in records])
        upper = np.concatenate([r[1] for r in records])
        features_cpu = np.concatenate([r[2] for r in records], axis=0)
        if features_cpu.shape != (len(ids), int(self.config.embedding_dim)):
            raise RuntimeError("V10 overlap buffer shape mismatch")
        unique, inverse = np.unique(ids, return_inverse=True)
        flat_sum = token_sum.reshape(-1)
        flat_count = token_count.reshape(-1)
        if np.any(flat_count[unique] < 2):
            raise RuntimeError("V10 overlap buffer contains non-overlapping cell")
        safety = max(float(self.config.witness_margin),
                     float(self.config.v10_overlap_safety_margin))
        # Stitched UPPER bound is >= exact stitched score (FP32 roundoff aside).
        safe_cell = (flat_sum[unique] / flat_count[unique]) < (float(self.token_threshold) - safety)
        exact_contrib = ~safe_cell[inverse]
        exact_indices = np.flatnonzero(exact_contrib)
        # Reset ONLY ambiguous cells, then rebuild their stitched score from
        # full exact per-tile scores in original traversal order.
        if exact_indices.size:
            flat_sum[unique[~safe_cell]] = 0.0
            step = max(1, int(self.config.v10_overlap_exact_batch))
            for begin in range(0, len(exact_indices), step):
                batch_ids = exact_indices[begin:begin + step]
                q = torch.from_numpy(np.ascontiguousarray(features_cpu[batch_ids])).to(self.device)
                with torch.inference_mode():
                    exact = self._score_queries_exact(q, _force_full=True).detach().cpu().numpy()
                np.add.at(flat_sum, ids[batch_ids], exact)
        stats = {"cached": int(len(ids)),
                 "certified": int((~exact_contrib).sum()),
                 "exact": int(exact_contrib.sum()),
                 "cells_certified": int(safe_cell.sum()),
                 "cells_exact": int((~safe_cell).sum())}
        self.witness_stats["v10_overlap_cached"] += stats["cached"]
        self.witness_stats["v10_overlap_certified"] += stats["certified"]
        self.witness_stats["v10_overlap_exact"] += stats["exact"]
        self.witness_stats["v10_overlap_cells_certified"] += stats["cells_certified"]
        return stats

    def _score_queries_witness(self, features: torch.Tensor,
                               force_exact: torch.Tensor | None = None) -> torch.Tensor:
        """Reduce full-bank comparisons while preserving anomaly evidence.

        Witness similarity > (1 - threshold + margin) proves that the exact
        score cannot be above threshold. Only these already-known GOOD tokens
        bypass the full bank. ALL remaining tokens receive exact FP32 search.

        Proven normal continuous scores are upper bounds, not full NN scores;
        force_exact protects overlapping-tile averaging from such differences.
        """
        q = features.contiguous()
        if q.ndim != 2 or q.dtype != torch.float32:
            raise ValueError("Witness gate requires [N,384] FP32 features")
        if self.witness_bank is None:
            raise RuntimeError("Witness bank was not initialized")
        n = int(q.shape[0])
        self.witness_stats["total_queries"] += n
        self.witness_stats["scored_groups"] += 1
        if force_exact is None:
            force_exact = torch.zeros((n,), dtype=torch.bool, device=q.device)
        else:
            force_exact = force_exact.to(device=q.device, dtype=torch.bool)
            if force_exact.shape != (n,):
                raise ValueError("force_exact shape does not match query count")
        protect_count = int(force_exact.sum().item())
        self.witness_stats["overlap_protected"] += protect_count
        if protect_count == n:
            # No extra witness GEMM for entirely overlap-protected tiles.
            self.witness_stats["full_exact_queries"] += n
            return self._score_queries_exact(q, _force_full=True)
        if self._witness_fallback:
            self.witness_stats["full_exact_queries"] += n
            self.witness_stats["fallback_groups"] += 1
            return self._score_queries_exact(q, _force_full=True)
        threshold_similarity = 1.0 - float(self.token_threshold) + max(0.0, float(self.config.witness_margin))
        step = max(1, int(self.config.query_chunk))
        with torch.inference_mode():
            eligible_index = torch.nonzero(~force_exact, as_tuple=True)[0]
            eligible_n = int(eligible_index.numel())
            self.witness_stats["witness_queries"] = self.witness_stats.get("witness_queries", 0) + eligible_n
            # Skip witness GEMM entirely for overlap-protected tokens.
            eligible_features = q.index_select(0, eligible_index)
            eligible_maxima = torch.empty((eligible_n,), dtype=torch.float32, device=q.device)
            for i in range(0, eligible_n, step):
                j = min(eligible_n, i + step)
                eligible_maxima[i:j] = (eligible_features[i:j] @ self.witness_bank.T).amax(dim=1)
            maxima = torch.full((n,), -1.0, dtype=torch.float32, device=q.device)
            maxima.index_copy_(0, eligible_index, eligible_maxima)
            proven = maxima > threshold_similarity
            normal_index = torch.where(proven)[0]
            unresolved_index = torch.where(~proven)[0]
            confirmed = int(normal_index.numel())
            unresolved = int(unresolved_index.numel())
            self.witness_stats["proven_normal"] += confirmed
            self.witness_stats["full_exact_queries"] += unresolved
            out = torch.empty((n,), dtype=torch.float32, device=q.device)
            if confirmed:
                normal_cos = maxima.index_select(0, normal_index).clamp(-1.0, 1.0)
                out[normal_index] = (1.0 - normal_cos).clamp_min(0.0)
            if unresolved:
                exact_q = q.index_select(0, unresolved_index)
                if str(self.config.witness_refine_mode).lower() == "progressive":
                    forced_unresolved = force_exact.index_select(0, unresolved_index)
                    out[unresolved_index] = self._score_unresolved_progressive(
                        exact_q, forced_unresolved)
                else:
                    out[unresolved_index] = self._score_queries_exact(exact_q, _force_full=True)
        # If proof-rate is poor, stop paying for the witness prepass.
        # Count only unprotected queries when evaluating its usefulness.
        eligible = int(self.witness_stats["total_queries"] - self.witness_stats["overlap_protected"])
        if (int(self.witness_stats["scored_groups"]) >= max(1, int(self.config.witness_auto_fallback_after_tiles))
                and eligible > 0 and not self._witness_fallback):
            frac = self.witness_stats["proven_normal"] / eligible
            if frac < float(self.config.witness_auto_fallback_min_fraction):
                self._witness_fallback = True
                print(f"[WITNESS] Auto fallback to full exact scoring; "
                      f"normal proof rate={frac:.1%}", flush=True)
        return out

    def _score_queries_faiss(self, features: torch.Tensor) -> torch.Tensor:
        """Return FP32 anomaly scores for all query features, using FAISS FlatIP.

        FAISS Python search accepts contiguous NumPy FP32 queries. Features are
        copied from CUDA to CPU for FAISS, then FAISS performs the chosen exact
        search. Returned tensor is CPU-resident (avoids unnecessary GPU roundtrip).
        """
        if self._faiss_index is None:
            raise RuntimeError("FAISS backend was not initialized")
        if features.ndim != 2 or int(features.shape[1]) != int(self.config.embedding_dim):
            raise ValueError(f"Invalid DINO query feature dimensions {tuple(features.shape)}")
        queries = np.ascontiguousarray(features.detach().float().cpu().numpy())
        output = np.empty((len(queries),), dtype=np.float32)
        step = max(1, int(self.config.query_chunk))
        for begin in range(0, len(queries), step):
            end = min(begin + step, len(queries))
            similarities, _ = self._faiss_index.search(queries[begin:end], 1)
            output[begin:end] = np.maximum(1.0 - np.clip(similarities[:, 0], -1.0, 1.0), 0.0)
        return torch.from_numpy(output)

    @staticmethod
    def _load_good_reference(path: Path | None) -> dict[str, np.ndarray] | None:
        if path is None:
            return None
        if not path.is_file():
            raise FileNotFoundError(f"GOOD component CSV not found: {path}")

        required = {
            "raw_seed_count",
            "excess_mass",
            "mean_excess",
            "p95_seed_score",
            "peak_score",
        }
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            missing = sorted(required - fields)
            if missing:
                raise ValueError(
                    "GOOD component CSV is missing required columns: " + ", ".join(missing)
                )
            rows = list(reader)

        if not rows:
            raise ValueError("GOOD component CSV contains no component rows.")

        return {
            key: np.asarray([float(row[key]) for row in rows], dtype=np.float64)
            for key in required
        }

    @staticmethod
    def _get_row_col(path: Path) -> tuple[int, int]:
        match = re.search(r"__r(\d+)_c(\d+)", path.name)
        if not match:
            raise ValueError(f"Could not parse row/column from filename: {path}")
        return int(match.group(1)), int(match.group(2))

    def _get_patch_position(
        self,
        row: int,
        col: int,
        image_width: int,
        image_height: int,
    ) -> tuple[int, int]:
        tile = int(self.config.tile_size)
        return (
            min(col * tile, image_width - tile),
            min(row * tile, image_height - tile),
        )

    def _extract_features(self, image: Image.Image, expected_tokens: int) -> torch.Tensor:
        """Original compatible API: return one FP32-normalized tile's tokens."""
        return self._extract_features_batch([image], expected_tokens)[0]

    def _extract_features_batch(
        self, images: list[Image.Image], expected_tokens: int
    ) -> torch.Tensor:
        """V8: same frozen FP32 DINO features, with batch-splitting on CUDA OOM.

        A 4 GB GPU may have enough free memory for some two-image forwards but
        not others. If a CUDA allocation fails, recursively process the exact
        same ordered images in smaller batches. This is NOT mixed precision.
        """
        if not images:
            raise ValueError("Empty DINO tile batch")
        if len(images) > self.v8_safe_image_batch:
            step = self.v8_safe_image_batch
            return torch.cat([
                self._extract_features_batch(images[i:i+step], expected_tokens)
                for i in range(0, len(images), step)
            ], dim=0)
        self.v8_requested_batches += 1
        try:
            # Kept separate so the exception handler holds no live data/model
            # intermediates from the failed forward.
            return self._extract_features_batch_once(images, expected_tokens)
        except torch.cuda.OutOfMemoryError:
            if len(images) < 2:
                raise
            self.v8_oom_splits += 1
            self.v8_safe_image_batch = min(self.v8_safe_image_batch, max(1, len(images)//2))
            print(f"[V8 DINO OOM] requested={len(images)}: retrying smaller "
                  f"FP32 batches; future_batch={self.v8_safe_image_batch} "
                  "(original image order preserved)", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(images) // 2
            a = self._extract_features_batch(images[:mid], expected_tokens)
            b = self._extract_features_batch(images[mid:], expected_tokens)
            return torch.cat((a, b), dim=0)

    def _extract_features_batch_once(
        self, images: list[Image.Image], expected_tokens: int
    ) -> torch.Tensor:
        """Original FP32 transformer execution path (unchanged semantics)."""
        data = torch.stack([self.transform(image) for image in images], dim=0).to(self.device)
        with torch.inference_mode():
            out = self.model(pixel_values=data, interpolate_pos_encoding=True)
            features = out.last_hidden_state[:, 1:, :]
            expected_shape = (len(images), expected_tokens, int(self.config.embedding_dim))
            if tuple(features.shape) != expected_shape:
                raise RuntimeError(
                    f"Unexpected DINO features {tuple(features.shape)}; expected {expected_shape}"
                )
            result = torch.nn.functional.normalize(features, p=2, dim=2)
        self.v8_forward_calls += 1
        self.v8_forward_tiles += len(images)
        return result

    def _score_queries_exact(self, features: torch.Tensor, _force_full: bool = False) -> torch.Tensor:
        """Full-memory FP32 cosine search; two equivalent execution schedules.

        "memory_first" matches the original best-performing script's loop order.
        "query_first" retains the previous optimized release as an A/B control.
        No feature dropping, no ANN, no mixed-precision conversion.
        """
        if not _force_full and getattr(self, "_faiss_index", None) is not None:
            return self._score_queries_faiss(features)
        if not _force_full and str(getattr(self, "_active_backend", self.config.search_backend)).lower() == "threshold_gate":
            return self._score_queries_threshold_gate(features)
        if not _force_full and str(getattr(self, "_active_backend", self.config.search_backend)).lower() == "witness_gate":
            return self._score_queries_witness(features)
        cfg = self.config
        query_chunk = int(cfg.query_chunk)
        memory_chunk = int(cfg.memory_chunk)
        if query_chunk < 1 or memory_chunk < 1:
            raise ValueError("DINO query_chunk and memory_chunk must be positive")
        if features.ndim != 2 or features.shape[1] != self.memory.shape[1]:
            raise ValueError("Bad DINO query feature shape")
        if features.device != self.memory.device:
            raise ValueError("DINO features and memory must be on same device")
        if features.dtype != torch.float32 or self.memory.dtype != torch.float32:
            raise ValueError("Exact DINO backend requires FP32 features and memory")
        backend = str(getattr(cfg, "search_backend", "memory_first")).lower()
        if _force_full and backend == "witness_gate":
            backend = "memory_first"
        if backend not in {"memory_first", "query_first"}:
            raise ValueError(f"Unknown exact search backend: {backend}")

        queries = features.contiguous()
        total_q = queries.shape[0]
        total_m = self.memory.shape[0]
        best = torch.full((total_q,), -1.0, dtype=torch.float32, device=queries.device)
        use_buffer = bool(getattr(cfg, "reuse_similarity_buffer", True))
        reusable = None
        # Only one temporary similarity matrix; for 256x50000 this is about 51 MB.
        if use_buffer:
            reusable = torch.empty(
                (min(query_chunk, total_q), min(memory_chunk, total_m)),
                dtype=torch.float32, device=queries.device,
            )

        def update(qs: int, qe: int, ms: int, me: int) -> None:
            q = queries[qs:qe]
            m = self.memory[ms:me]
            # Use torch.mm(out=...) only for the full-sized blocks. Edge blocks
            # keep standard torch.mm to avoid noncontiguous/subview resizing.
            if reusable is not None and tuple(reusable.shape) == (qe-qs, me-ms):
                torch.mm(q, m.T, out=reusable)
                maxima = reusable.amax(dim=1)
            else:
                sim = torch.mm(q, m.T)
                maxima = sim.amax(dim=1)
            # Same max reductions and clipping as original full-memory scoring.
            best[qs:qe] = torch.maximum(best[qs:qe], maxima)

        with torch.inference_mode():
            if backend == "memory_first":
                # Original ordering: each memory slab is reused for all query slabs.
                for ms in range(0, total_m, memory_chunk):
                    me = min(ms + memory_chunk, total_m)
                    for qs in range(0, total_q, query_chunk):
                        update(qs, min(qs + query_chunk, total_q), ms, me)
            else:
                for qs in range(0, total_q, query_chunk):
                    qe = min(qs + query_chunk, total_q)
                    for ms in range(0, total_m, memory_chunk):
                        update(qs, qe, ms, min(ms + memory_chunk, total_m))
            return torch.clamp(1.0 - torch.clamp(best, -1.0, 1.0), min=0.0)

    def _calculate_anomaly_map(self, features: torch.Tensor, grid: int) -> np.ndarray:
        # Retained for compatibility with callers using the original API.
        return self._score_queries_exact(features).reshape(grid, grid).detach().cpu().numpy()

    @staticmethod
    def _image_from_cv_tile(tile: np.ndarray) -> Image.Image:
        """
        Match cv2.imwrite(PNG) -> PIL.open(...).convert('RGB') pixel data.

        For standard 8-bit line-scan images use a zero-disk conversion.
        Non-8-bit input goes through lossless in-memory PNG to preserve the
        legacy PIL decoding semantics exactly.
        """
        if tile.dtype == np.uint8:
            if tile.ndim == 2:
                return Image.fromarray(np.ascontiguousarray(tile)).convert("RGB")
            if tile.ndim == 3 and tile.shape[2] == 1:
                return Image.fromarray(np.ascontiguousarray(tile[:, :, 0])).convert("RGB")
            if tile.ndim == 3 and tile.shape[2] == 3:
                return Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            if tile.ndim == 3 and tile.shape[2] == 4:
                return Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGRA2RGB))
        success, encoded = cv2.imencode('.png', tile, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        if not success:
            raise RuntimeError(f"Cannot losslessly encode DINO tile with shape {tile.shape} and dtype {tile.dtype}")
        with Image.open(io.BytesIO(encoded.tobytes())) as im:
            return im.convert("RGB")

    @staticmethod
    def _chunked(items, size: int):
        if size < 1:
            raise ValueError("DINO score_batch_tiles must be >= 1")
        iterator = iter(items)
        while True:
            block = list(itertools.islice(iterator, size))
            if not block:
                break
            yield block

    def _build_components(
        self,
        token_scores: np.ndarray,
        token_w: int,
        token_h: int,
    ) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict], list[dict], list[dict]]:
        threshold = float(self.token_threshold)
        raw_seed = (token_scores > threshold).astype(np.uint8)

        radius = int(self.config.grouping_radius)
        if radius < 0:
            raise ValueError("grouping_radius must be >= 0")
        if radius > 0:
            k = 2 * radius + 1
            kernel = np.ones((k, k), np.uint8)
            grouping_mask = cv2.dilate(raw_seed, kernel, iterations=1)
        else:
            grouping_mask = raw_seed.copy()

        n_labels, labels, _, _ = cv2.connectedComponentsWithStats(
            grouping_mask, connectivity=8
        )

        candidate_components: list[dict] = []
        dino_patch = int(self.config.dino_patch_size)
        margin = int(self.config.box_margin_tokens)

        for label_id in range(1, n_labels):
            raw_component = (labels == label_id) & (raw_seed > 0)
            ys, xs = np.where(raw_component)
            if len(xs) == 0:
                continue

            values = token_scores[ys, xs]
            excess = np.maximum(values - threshold, 0.0)
            raw_seed_count = int(len(xs))
            evidence = float(excess.sum())
            peak = float(values.max())
            mean_seed = float(values.mean())

            x1_t = int(xs.min())
            y1_t = int(ys.min())
            x2_t = int(xs.max()) + 1
            y2_t = int(ys.max()) + 1
            bbox_w = x2_t - x1_t
            bbox_h = y2_t - y1_t
            bbox_area = bbox_w * bbox_h
            density = float(raw_seed_count / max(1, bbox_area))

            bx1_t = max(0, x1_t - margin)
            by1_t = max(0, y1_t - margin)
            bx2_t = min(token_w, x2_t + margin)
            by2_t = min(token_h, y2_t + margin)

            candidate_components.append(
                {
                    "component_id": int(label_id),
                    "keep": 1,
                    "raw_seed_count": raw_seed_count,
                    "peak_score": peak,
                    "mean_seed_score": mean_seed,
                    "excess_mass": evidence,
                    "token_x1": x1_t,
                    "token_y1": y1_t,
                    "token_x2": x2_t,
                    "token_y2": y2_t,
                    "bbox_width_tokens": int(bbox_w),
                    "bbox_height_tokens": int(bbox_h),
                    "bbox_area_tokens": int(bbox_area),
                    "seed_density": density,
                    "x1": int(bx1_t * dino_patch),
                    "y1": int(by1_t * dino_patch),
                    "x2": int(min(token_w * dino_patch, bx2_t * dino_patch)),
                    "y2": int(min(token_h * dino_patch, by2_t * dino_patch)),
                    "mean_excess": float(excess.mean()),
                    "p90_seed_score": float(np.percentile(values, 90)),
                    "p95_seed_score": float(np.percentile(values, 95)),
                }
            )

        candidate_components.sort(key=lambda d: d["excess_mass"], reverse=True)
        for rank, det in enumerate(candidate_components, 1):
            det["excess_mass_rank"] = int(rank)
            det["good_pct_raw_seed_count"] = -1.0
            det["good_pct_excess_mass"] = -1.0
            det["good_pct_mean_excess"] = -1.0
            det["good_pct_p95_seed_score"] = -1.0
            det["good_pct_peak_score"] = -1.0
            det["strength_score"] = -1.0
            det["strength_rank"] = -1
            det["priority_source"] = ""

        strength_components: list[dict] = []
        if self.good_reference is not None:
            for det in candidate_components:
                det["good_pct_raw_seed_count"] = empirical_percentile(
                    det["raw_seed_count"], self.good_reference["raw_seed_count"]
                )
                det["good_pct_excess_mass"] = empirical_percentile(
                    det["excess_mass"], self.good_reference["excess_mass"]
                )
                det["good_pct_mean_excess"] = empirical_percentile(
                    det["mean_excess"], self.good_reference["mean_excess"]
                )
                det["good_pct_p95_seed_score"] = empirical_percentile(
                    det["p95_seed_score"], self.good_reference["p95_seed_score"]
                )
                det["good_pct_peak_score"] = empirical_percentile(
                    det["peak_score"], self.good_reference["peak_score"]
                )
                det["strength_score"] = float(
                    np.mean(
                        [
                            det["good_pct_mean_excess"],
                            det["good_pct_p95_seed_score"],
                            det["good_pct_peak_score"],
                        ]
                    )
                )

            strength_components = sorted(
                candidate_components,
                key=lambda d: (
                    d["strength_score"],
                    d["good_pct_mean_excess"],
                    d["good_pct_p95_seed_score"],
                    d["good_pct_peak_score"],
                ),
                reverse=True,
            )
            for rank, det in enumerate(strength_components, 1):
                det["strength_rank"] = int(rank)

        legacy_topk = candidate_components[:max(0, int(self.config.top_k))]
        priority_by_id: dict[int, dict] = {}

        for det in legacy_topk:
            det["priority_source"] = "excess_mass_topk"
            priority_by_id[int(det["component_id"])] = det

        if self.good_reference is not None:
            for det in strength_components[:max(0, int(self.config.strength_rescue_k))]:
                cid = int(det["component_id"])
                if cid in priority_by_id:
                    priority_by_id[cid]["priority_source"] = "both"
                else:
                    det["priority_source"] = "strength_rescue"
                    priority_by_id[cid] = det

        priority_components = sorted(
            priority_by_id.values(), key=lambda d: d["excess_mass_rank"]
        )

        return (
            raw_seed,
            grouping_mask,
            candidate_components,
            legacy_topk,
            strength_components,
            priority_components,
        )

    @staticmethod
    def _write_component_csv(path: Path, rows: list[dict]) -> None:
        fields = [
            "component_id", "keep", "excess_mass_rank", "strength_rank",
            "strength_score", "priority_source", "good_pct_raw_seed_count",
            "good_pct_excess_mass", "good_pct_mean_excess",
            "good_pct_p95_seed_score", "good_pct_peak_score", "raw_seed_count",
            "peak_score", "mean_seed_score", "excess_mass", "mean_excess",
            "p90_seed_score", "p95_seed_score", "token_x1", "token_y1",
            "token_x2", "token_y2", "bbox_width_tokens", "bbox_height_tokens",
            "bbox_area_tokens", "seed_density", "x1", "y1", "x2", "y2",
        ]
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _draw_components(canvas: np.ndarray, components: list[dict]) -> np.ndarray:
        result = canvas.copy()
        for det in components:
            cv2.rectangle(
                result,
                (int(det["x1"]), int(det["y1"])),
                (int(det["x2"]), int(det["y2"])),
                (0, 0, 255),
                5,
            )
            label = (
                f"E={det['excess_mass']:.3f} "
                f"N={det['raw_seed_count']} "
                f"P={det['peak_score']:.3f}"
            )
            cv2.putText(
                result,
                label,
                (int(det["x1"]), max(25, int(det["y1"]) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return result

    def analyze_patch_folder(
        self,
        patch_folder: Path,
        image_width: int,
        image_height: int,
        output_folder: Path,
        save_visuals: bool = True,
    ) -> dict:
        """Compatibility path: process existing saved patches, unchanged input semantics."""
        patch_folder = Path(patch_folder)
        paths: list[Path] = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
            paths.extend(Path(p) for p in glob.glob(str(patch_folder / ext)))
        paths.sort(key=lambda p: p.name)
        if not paths:
            raise RuntimeError(f"No DINO patches found in {patch_folder}")

        def iter_patches():
            for path in paths:
                row, col = self._get_row_col(path)
                with Image.open(path) as im:
                    img = im.convert("RGB")
                yield row, col, img

        return self._analyze_tiles(
            tile_iterator=iter_patches(), patch_count=len(paths),
            image_width=image_width, image_height=image_height,
            output_folder=output_folder, save_visuals=save_visuals,
        )

    def analyze_resized_image(
        self,
        resized_image: np.ndarray,
        output_folder: Path,
        cover_edges: bool = True,
        save_visuals: bool = True,
    ) -> dict:
        """
        Fast path: identical tile geometry and RGB pixels without disk writes.
        Never changes crop/resize or tile positions.
        """
        height, width = resized_image.shape[:2]
        tile = int(self.config.tile_size)
        xs = axis_starts(width, tile, cover_edges)
        ys = axis_starts(height, tile, cover_edges)

        def iter_patches():
            for row, y in enumerate(ys):
                for col, x in enumerate(xs):
                    fragment = resized_image[y:y + tile, x:x + tile]
                    yield row, col, self._image_from_cv_tile(fragment)

        return self._analyze_tiles(
            tile_iterator=iter_patches(), patch_count=len(xs) * len(ys),
            image_width=width, image_height=height,
            output_folder=output_folder, save_visuals=save_visuals,
        )

    def _analyze_tiles(
        self,
        tile_iterator,
        patch_count: int,
        image_width: int,
        image_height: int,
        output_folder: Path,
        save_visuals: bool,
    ) -> dict:
        cfg = self.config
        image_width = int(image_width)
        image_height = int(image_height)
        tile_size = int(cfg.tile_size)
        dino_patch_size = int(cfg.dino_patch_size)
        if any(v % dino_patch_size for v in (image_width, image_height, tile_size)):
            raise ValueError(
                "DINO image width, height, and tile must be divisible by "
                f"{dino_patch_size}. Got {image_width}x{image_height}, tile={tile_size}."
            )

        grid = tile_size // dino_patch_size
        expected_tokens = grid * grid
        token_w = image_width // dino_patch_size
        token_h = image_height // dino_patch_size
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        token_sum = np.zeros((token_h, token_w), np.float32)
        token_count = np.zeros((token_h, token_w), np.uint16)
        stitched_rgb = np.zeros((image_height, image_width, 3), np.uint8) if save_visuals else None

        stage_timings = {
            "tile_decode": 0.0,
            "dino_forward": 0.0,
            "exact_nn_cosine": 0.0,
            "gpu_to_cpu": 0.0,
            "map_stitch": 0.0,
        }
        start = time.perf_counter()
        seen = 0
        score_group_size = max(1, int(cfg.score_batch_tiles))
        image_batch_size = max(1, int(cfg.image_batch_size))
        progress_every = max(0, int(cfg.progress_every))
        v10_stitched = (getattr(self, "_active_backend", cfg.search_backend) == "witness_gate"
                        and str(cfg.witness_overlap_mode).lower() == "stitched_bound")
        v10_overlap_records = []  # CPU only: all overlapping tile token contributions
        if image_batch_size > score_group_size:
            raise ValueError(
                "image_batch_size must be <= score_batch_tiles. "
                "Otherwise the original loop silently prevents DINO batching; "
                f"got {image_batch_size=} and {score_group_size=}"
            )
        print(f"[V8 DINO BATCH] requested_image_batch={image_batch_size} "
              f"scoring_group={score_group_size} device={self.device}", flush=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        # Time image/patch decoding separately from DINO execution.
        source_iterator = iter(tile_iterator)
        def timed_source():
            while True:
                start_decode = time.perf_counter()
                try:
                    item = next(source_iterator)
                except StopIteration:
                    break
                stage_timings["tile_decode"] += time.perf_counter() - start_decode
                yield item

        for group in self._chunked(timed_source(), score_group_size):
            group_features = []
            for batch in self._chunked(group, self.v8_safe_image_batch):
                for row, col, image in batch:
                    if image.size != (tile_size, tile_size):
                        raise ValueError(
                            f"Invalid DINO tile size at r{row}c{col}: {image.size}"
                        )
                sync_start = time.perf_counter()
                feats = self._extract_features_batch([entry[2] for entry in batch], expected_tokens)
                synchronize_cuda()
                stage_timings["dino_forward"] += time.perf_counter() - sync_start
                group_features.append(feats.reshape(-1, int(cfg.embedding_dim)))
            queries = torch.cat(group_features, dim=0)

            t0 = time.perf_counter()
            if getattr(self, "_active_backend", cfg.search_backend) == "witness_gate":
                if v10_stitched:
                    # Protect averaged anomaly evidence, not every individual
                    # overlap contribution. Buffer ONLY overlap features in CPU RAM.
                    flags = [self._precise_overlap_mask(row, col, image_width,
                                                       image_height, tile_size, dino_patch_size)
                             for row, col, _ in group]
                    flat_flags = np.concatenate(flags)
                    overlap_mask = torch.from_numpy(flat_flags).to(device=queries.device)
                    normal_mask = ~overlap_mask
                    scores_on_gpu = torch.empty((int(queries.shape[0]),), device=queries.device,
                                                dtype=torch.float32)
                    if bool(normal_mask.any()):
                        scores_on_gpu[normal_mask] = self._score_queries_witness(queries[normal_mask])
                    if bool(overlap_mask.any()):
                        overlap_features = queries[overlap_mask].contiguous()
                        bounds = self._v10_witness_upper_bounds(overlap_features)
                        scores_on_gpu[overlap_mask] = bounds
                        # Preserve tile traversal order for exact-score replay.
                        global_cells = []
                        for (row, col, _), mask in zip(group, flags):
                            local_indices = np.flatnonzero(mask)
                            if len(local_indices):
                                x, y = self._get_patch_position(row, col, image_width, image_height)
                                local_y, local_x = divmod(local_indices, grid)
                                global_cells.append(((y // dino_patch_size + local_y) * token_w
                                                     + x // dino_patch_size + local_x).astype(np.int64))
                        v10_overlap_records.append((
                            np.concatenate(global_cells),
                            bounds.detach().cpu().numpy().copy(),
                            overlap_features.detach().cpu().numpy().copy(),
                        ))
                elif str(cfg.witness_overlap_mode).lower() == "precise":
                    flags = [self._precise_overlap_mask(row, col, image_width,
                                                       image_height, tile_size, dino_patch_size)
                             for row, col, _ in group]
                    protection = torch.from_numpy(np.concatenate(flags)).to(device=queries.device)
                    scores_on_gpu = self._score_queries_witness(queries, force_exact=protection)
                else:
                    flags = [self._tile_has_shift_overlap(row, col, image_width,
                                                          image_height, tile_size)
                             for row, col, _ in group]
                    protection = torch.as_tensor(flags, dtype=torch.bool,
                                                 device=queries.device).repeat_interleave(expected_tokens)
                    scores_on_gpu = self._score_queries_witness(queries, force_exact=protection)
            else:
                scores_on_gpu = self._score_queries_exact(queries)
            synchronize_cuda()
            stage_timings["exact_nn_cosine"] += time.perf_counter() - t0
            del queries, group_features

            t0 = time.perf_counter()
            scores_on_cpu = scores_on_gpu.reshape(len(group), grid, grid).detach().cpu().numpy()
            synchronize_cuda()
            stage_timings["gpu_to_cpu"] += time.perf_counter() - t0
            del scores_on_gpu

            t0 = time.perf_counter()
            for item_index, (row, col, image) in enumerate(group):
                x, y = self._get_patch_position(row, col, image_width, image_height)
                tx, ty = x // dino_patch_size, y // dino_patch_size
                fmap = scores_on_cpu[item_index]
                token_sum[ty:ty + grid, tx:tx + grid] += fmap
                token_count[ty:ty + grid, tx:tx + grid] += 1
                if stitched_rgb is not None:
                    stitched_rgb[y:y + tile_size, x:x + tile_size] = np.asarray(image, dtype=np.uint8)
                seen += 1
                if progress_every > 0 and (seen == 1 or seen % progress_every == 0 or seen == patch_count):
                    print(
                        f"[{seen:03d}/{patch_count:03d}] r{row:03d} c{col:03d} | "
                        f"mean={fmap.mean():.6f} p99={np.percentile(fmap,99):.6f} "
                        f"max={fmap.max():.6f}", flush=True,
                    )
            stage_timings["map_stitch"] += time.perf_counter() - t0

        gpu_peak_mib = (torch.cuda.max_memory_allocated(self.device) / 2**20
                        if self.device.type == "cuda" else 0.0)
        print("[V8 DINO SUMMARY] "
              f"forward_calls={self.v8_forward_calls} "
              f"forward_tiles={self.v8_forward_tiles} "
              f"oom_splits={self.v8_oom_splits} "
              f"final_image_batch={self.v8_safe_image_batch} "
              f"gpu_peak_allocated_mib={gpu_peak_mib:.1f}", flush=True)
        if seen != patch_count:
            raise RuntimeError(f"Patch count mismatch, expected {patch_count}, got {seen}")

        if not np.all(token_count > 0):
            raise RuntimeError(f"Uncovered DINO token cells: {int((token_count == 0).sum())}")

        if v10_stitched:
            v10_start = time.perf_counter()
            overlap_stats = self._v10_resolve_overlap_bounds(
                token_sum, token_count, v10_overlap_records)
            synchronize_cuda()
            stage_timings["exact_nn_cosine"] += time.perf_counter() - v10_start
            print(f"[V10 STITCHED BOUND] {overlap_stats} "
                  f"margin={max(cfg.witness_margin, cfg.v10_overlap_safety_margin):.6f}", flush=True)
            v10_overlap_records.clear()

        token_scores = token_sum / token_count
        component_start = time.perf_counter()
        (
            raw_seed,
            grouping_mask,
            candidate_components,
            legacy_topk,
            strength_components,
            priority_components,
        ) = self._build_components(token_scores, token_w, token_h)
        component_elapsed = time.perf_counter() - component_start

        elapsed = time.perf_counter() - start
        stage_timings["component_build"] = float(component_elapsed)

        original_bgr = (cv2.cvtColor(stitched_rgb, cv2.COLOR_RGB2BGR)
                        if save_visuals else None)

        paths_out = {
            "raw_token_scores": output_folder / "raw_token_scores.npy",
            "raw_seed_mask": output_folder / "raw_anomaly_seed_mask.png",
            "grouping_mask": output_folder / "grouping_mask.png",
            "candidate_raw_seed_mask": output_folder / "candidate_raw_seed_mask.png",
            "all_components_csv": output_folder / "candidate_components.csv",
            "priority_components_csv": output_folder / "candidate_components_priority.csv",
            "stitched_original": output_folder / "stitched_original.png",
            "all_boxes": output_folder / "candidate_bboxes_all.png",
            "topk_boxes": output_folder / "candidate_bboxes_topk.png",
            "strength_boxes": output_folder / "candidate_bboxes_strength_topk.png",
            "priority_boxes": output_folder / "candidate_bboxes_priority.png",
            "heatmap": output_folder / "anomaly_heatmap.png",
            "overlay": output_folder / "anomaly_overlay.png",
        }

        save_start = time.perf_counter()
        np.save(paths_out["raw_token_scores"], token_scores.astype(np.float32))
        cv2.imwrite(str(paths_out["raw_seed_mask"]), raw_seed * 255)
        cv2.imwrite(str(paths_out["grouping_mask"]), grouping_mask * 255)
        # With no hard component rejection, every raw seed belongs to a retained candidate.
        cv2.imwrite(str(paths_out["candidate_raw_seed_mask"]), raw_seed * 255)
        self._write_component_csv(paths_out["all_components_csv"], candidate_components)
        self._write_component_csv(paths_out["priority_components_csv"], priority_components)

        if save_visuals:
            cv2.imwrite(str(paths_out["stitched_original"]), original_bgr)
            cv2.imwrite(str(paths_out["all_boxes"]), self._draw_components(original_bgr, candidate_components))
            cv2.imwrite(str(paths_out["topk_boxes"]), self._draw_components(original_bgr, legacy_topk))
            strength_selected = (
                strength_components[:max(0, int(cfg.strength_rescue_k))]
                if self.good_reference is not None
                else []
            )
            cv2.imwrite(str(paths_out["strength_boxes"]), self._draw_components(original_bgr, strength_selected))
            cv2.imwrite(str(paths_out["priority_boxes"]), self._draw_components(original_bgr, priority_components))

            v_low = float(np.percentile(token_scores, 1))
            v_high = float(np.percentile(token_scores, 99.9))
            visual = np.clip(
                (token_scores - v_low) / (v_high - v_low + 1e-8), 0.0, 1.0
            )
            visual_u8 = (visual * 255).astype(np.uint8)
            visual_full = cv2.resize(
                visual_u8,
                (image_width, image_height),
                interpolation=cv2.INTER_LINEAR,
            )
            heatmap = cv2.applyColorMap(visual_full, cv2.COLORMAP_JET)
            cv2.imwrite(str(paths_out["heatmap"]), heatmap)
            overlay = cv2.addWeighted(original_bgr, 0.65, heatmap, 0.35, 0)
            cv2.imwrite(str(paths_out["overlay"]), overlay)

        stage_timings["outputs_save"] = time.perf_counter() - save_start
        stage_timings["analysis_total"] = time.perf_counter() - start
        if getattr(self, "_active_backend", cfg.search_backend) == "witness_gate":
            stats = self.witness_stats
            eligible = max(1, stats["total_queries"] - stats["overlap_protected"])
            print(f"[WITNESS SUMMARY] normal_proven={stats['proven_normal']} "
                  f"eligible={eligible} fraction={stats['proven_normal']/eligible:.1%} "
                  f"exact_queries={stats['full_exact_queries']} "
                  f"overlap_protected={stats['overlap_protected']} "
                  f"witness_queries={stats.get('witness_queries',0)} "
                  f"overlap_mode={cfg.witness_overlap_mode} "
                  f"refine_mode={cfg.witness_refine_mode} "
                  f"progressive_normal={stats.get('progressive_normal',0)} "
                  f"progressive_slab_queries={stats.get('progressive_slab_queries',0)} "
                  f"fallback={self._witness_fallback}", flush=True)
        print(
            "[DINO TIMING] " + " | ".join(
                f"{key}={seconds:.2f}s" for key, seconds in stage_timings.items()
            )
        )
        return {
            "stage_timings": {k: float(v) for k, v in stage_timings.items()},
            "v9_model_cache_hit": bool(self.v9_cache_hit),
            "v9_attention_requested": str(cfg.attention_implementation),
            "v9_attention_actual": str(self.v9_attention_actual),
            "v9_model_load_seconds": float(self.v9_model_load_seconds),
            "search_backend_active": str(getattr(self, "_active_backend", cfg.search_backend)),
            "score_map_fully_exact": str(getattr(self, "_active_backend", cfg.search_backend)) not in {"threshold_gate", "witness_gate"},
            "witness_stats": dict(self.witness_stats) if getattr(self, "_active_backend", cfg.search_backend) == "witness_gate" else None,
            "has_defect": len(candidate_components) > 0,
            "token_threshold": float(self.token_threshold),
            "raw_above_threshold_token_count": int(raw_seed.sum()),
            "candidate_component_count": len(candidate_components),
            "priority_component_count": len(priority_components),
            "candidate_components": candidate_components,
            "legacy_topk_components": legacy_topk,
            "strength_components": strength_components,
            "priority_components": priority_components,
            "patch_count": int(patch_count),
            "token_map_width": token_w,
            "token_map_height": token_h,
            "elapsed_seconds": float(elapsed),
            "outputs": {key: str(value) for key, value in paths_out.items()},
        }
