from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2

from dinov2_inference_utils import (
    DinoV2AnomalyEngine,
    DinoV2Config,
    draw_components_on_crop,
    generate_dino_patch_grid,
    list_images,
    save_result_preview,
    save_timing_report,
    synchronize_cuda,
)


@dataclass
class SidewallPipelineSettings:
    raw_input: Path
    output_root: Path
    r_template_path: Path
    memory_bank_path: Path
    threshold_json_path: Path
    r_recipe_path: Path
    resized_width: int
    resized_height: int
    tile_size: int
    cover_complete: bool
    r_detection_method: str = "fast"
    r_detection_patch_height: int = 4200
    r_detection_patch_width: int = 4096
    r_match_threshold: float = 0.70
    r_min_band_height: int = 20
    r_row_gap: int = 5
    r_blur_kernel: tuple[int, int] = (5, 5)
    dino_model_name: str = "facebook/dinov2-small"
    dino_patch_size: int = 14
    embedding_dim: int = 384
    query_chunk: int = 32
    memory_chunk: int = 50000
    grouping_radius: int = 1
    box_margin_tokens: int = 1
    top_k: int = 20
    strength_rescue_k: int = 10
    good_components_csv: Path | None = None
    device: str = "auto"
    in_memory_tiles: bool = True      # avoid PNG tile write/read (same pixels)
    image_batch_size: int = 1         # 4-GB CUDA safe start
    score_batch_tiles: int = 4        # concatenate exact-NN query tiles
    progress_every: int = 0
    search_backend: str = "memory_first"
    reuse_similarity_buffer: bool = True
    threshold_gate_margin: float = 0.002
    witness_size: int = 8192
    witness_margin: float = 0.002
    witness_auto_fallback_min_fraction: float = 0.50
    witness_auto_fallback_after_tiles: int = 12
    witness_overlap_mode: str = "whole_tile"
    v10_overlap_safety_margin: float = 0.002
    v10_overlap_exact_batch: int = 512
    witness_refine_mode: str = "full"
    witness_refine_check_chunks: int = 4
    reuse_dino_model: bool = True
    attention_implementation: str = "default"
    faiss_gpu_device: int = 0
    faiss_temp_memory_mb: int = 64
    save_r_detection_preview: bool = False
    save_raw_r_crop: bool = False
    save_resized_r_crop: bool = True
    save_cropped_detection: bool = True
    save_all_generated_patches: bool = False
    save_dino_visuals: bool = True
    result_preview_scale: float = 0.5
    result_jpeg_quality: int = 90
    draw_score_labels: bool = False
    side_name: str = "sidewall"
    side_label: str = "SIDEWALL"


def _validate_geometry(settings: SidewallPipelineSettings) -> None:
    if settings.tile_size <= 0:
        raise ValueError("DINO tile size must be positive.")
    if settings.resized_width < settings.tile_size or settings.resized_height < settings.tile_size:
        raise ValueError(
            f"{settings.side_name}: resized image must be at least one DINO tile. "
            f"resize={settings.resized_width}x{settings.resized_height}, tile={settings.tile_size}"
        )
    if settings.resized_width % settings.dino_patch_size != 0:
        raise ValueError(
            f"{settings.side_name}: resized width {settings.resized_width} must be divisible "
            f"by DINO patch size {settings.dino_patch_size}."
        )
    if settings.resized_height % settings.dino_patch_size != 0:
        raise ValueError(
            f"{settings.side_name}: resized height {settings.resized_height} must be divisible "
            f"by DINO patch size {settings.dino_patch_size}."
        )
    if settings.tile_size % settings.dino_patch_size != 0:
        raise ValueError(
            f"DINO tile size {settings.tile_size} must be divisible by patch size "
            f"{settings.dino_patch_size}."
        )


def run_sidewall_pipeline(
    settings: SidewallPipelineSettings,
    dc: Any,
    dcf: Any,
    rlf: Any,
) -> None:
    pipeline_start = perf_counter()
    settings.output_root.mkdir(parents=True, exist_ok=True)
    _validate_geometry(settings)

    raw_images = list_images(settings.raw_input)
    r_template = dc.load_r_template(
        settings.r_template_path,
        blur_kernel=settings.r_blur_kernel,
    )

    detection_method = str(settings.r_detection_method).strip().lower()
    fast_recipe = None
    if detection_method == "fast":
        fast_recipe = rlf.Recipe.load(settings.r_recipe_path)
    elif detection_method != "tiled":
        raise ValueError(
            f"R detection method must be 'fast' or 'tiled'. Got: {settings.r_detection_method!r}"
        )

    dino_cfg = DinoV2Config(
        model_name=settings.dino_model_name,
        tile_size=settings.tile_size,
        dino_patch_size=settings.dino_patch_size,
        embedding_dim=settings.embedding_dim,
        query_chunk=settings.query_chunk,
        memory_chunk=settings.memory_chunk,
        grouping_radius=settings.grouping_radius,
        box_margin_tokens=settings.box_margin_tokens,
        top_k=settings.top_k,
        strength_rescue_k=settings.strength_rescue_k,
        device=settings.device,
        image_batch_size=settings.image_batch_size,
        score_batch_tiles=settings.score_batch_tiles,
        progress_every=settings.progress_every,
        search_backend=settings.search_backend,
        reuse_similarity_buffer=settings.reuse_similarity_buffer,
        threshold_gate_margin=settings.threshold_gate_margin,
        witness_size=settings.witness_size,
        witness_margin=settings.witness_margin,
        witness_auto_fallback_min_fraction=settings.witness_auto_fallback_min_fraction,
        witness_auto_fallback_after_tiles=settings.witness_auto_fallback_after_tiles,
        witness_overlap_mode=settings.witness_overlap_mode,
        v10_overlap_safety_margin=settings.v10_overlap_safety_margin,
        v10_overlap_exact_batch=settings.v10_overlap_exact_batch,
        witness_refine_mode=settings.witness_refine_mode,
        witness_refine_check_chunks=settings.witness_refine_check_chunks,
        reuse_dino_model=settings.reuse_dino_model,
        attention_implementation=settings.attention_implementation,
        faiss_gpu_device=settings.faiss_gpu_device,
        faiss_temp_memory_mb=settings.faiss_temp_memory_mb,
    )

    engine = DinoV2AnomalyEngine(
        memory_path=settings.memory_bank_path,
        threshold_json=settings.threshold_json_path,
        config=dino_cfg,
        good_components_csv=settings.good_components_csv,
    )

    print("=" * 90)
    print(f"{settings.side_label}: RAW -> R CROP -> 672 TILE GRID -> DINOv2 -> COMPONENTS")
    print("=" * 90)
    print(f"Input              : {settings.raw_input}")
    print(f"Images             : {len(raw_images)}")
    print(f"Memory bank        : {settings.memory_bank_path}")
    print(f"Threshold          : {engine.token_threshold:.9f}")
    print(f"DINO model         : {settings.dino_model_name}")
    print(f"Resize             : {settings.resized_width} x {settings.resized_height}")
    print(f"Tile size          : {settings.tile_size} x {settings.tile_size}")
    print(f"Device             : {engine.device}")

    successful = 0
    failed = 0

    for image_index, raw_path in enumerate(raw_images, 1):
        cycle_wall_start = perf_counter()
        item_dir = settings.output_root / f"i{image_index:03d}_{raw_path.stem[:40]}"
        if item_dir.exists():
            shutil.rmtree(item_dir)
        item_dir.mkdir(parents=True, exist_ok=True)

        timings: dict[str, float | bool | str] = {
            "model_loading_included": False,
            "backend": "dinov2_good_memory_1nn_cosine",
        }

        try:
            stage = perf_counter()
            raw_image = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
            if raw_image is None:
                raise RuntimeError(f"Cannot read raw image: {raw_path}")
            timings["raw_image_loading"] = perf_counter() - stage

            stage = perf_counter()
            if detection_method == "fast":
                if fast_recipe is None:
                    raise RuntimeError("Fast R detection selected but recipe was not loaded.")
                r_match_boxes, r_bands, r_metadata = dcf.detect_r_bands_fast(
                    raw_image, fast_recipe
                )
            else:
                r_match_boxes, r_bands, r_metadata = dc.detect_r_bands(
                    raw_image=raw_image,
                    template_blurred=r_template,
                    patch_height=settings.r_detection_patch_height,
                    patch_width=settings.r_detection_patch_width,
                    match_threshold=settings.r_match_threshold,
                    minimum_band_height=settings.r_min_band_height,
                    row_gap=settings.r_row_gap,
                    blur_kernel=settings.r_blur_kernel,
                )
            timings["r_detection"] = perf_counter() - stage

            if len(r_bands) < 2:
                raise RuntimeError(f"Only {len(r_bands)} valid R band(s) found.")

            stage = perf_counter()
            (
                raw_r_crop,
                raw_y_start,
                raw_y_end,
                top_r_band,
                bottom_r_band,
            ) = dc.crop_between_first_two_r_bands(raw_image, r_bands)
            timings["r_crop"] = perf_counter() - stage

            r_anchor = {
                "R1_top_y": int(raw_y_start),
                "R2_top_y": int(raw_y_end),
                "one_rev_height": int(raw_y_end - raw_y_start),
            }

            r_preview_path = None
            if settings.save_r_detection_preview:
                r_preview = dc.draw_r_detection_preview(
                    raw_image,
                    r_match_boxes,
                    y_start=raw_y_start,
                    y_end=raw_y_end,
                )
                r_preview_path = item_dir / "r_detection_preview.jpg"
                save_result_preview(
                    r_preview_path,
                    r_preview,
                    settings.result_preview_scale,
                    settings.result_jpeg_quality,
                )

            raw_crop_path = None
            if settings.save_raw_r_crop:
                raw_crop_path = item_dir / "raw_r_crop.png"
                if not cv2.imwrite(
                    str(raw_crop_path), raw_r_crop, [cv2.IMWRITE_PNG_COMPRESSION, 0]
                ):
                    raise OSError(f"Unable to save R crop: {raw_crop_path}")

            stage = perf_counter()
            resized = cv2.resize(
                raw_r_crop,
                (int(settings.resized_width), int(settings.resized_height)),
            )
            timings["resize"] = perf_counter() - stage

            resized_path = None
            if settings.save_resized_r_crop:
                resized_path = item_dir / "resized_r_crop.png"
                if not cv2.imwrite(
                    str(resized_path), resized, [cv2.IMWRITE_PNG_COMPRESSION, 0]
                ):
                    raise OSError(f"Unable to save resized crop: {resized_path}")

            patch_folder = item_dir / "dino_patches"
            stage = perf_counter()
            use_memory_tiles = bool(settings.in_memory_tiles) and not bool(settings.save_all_generated_patches)
            if use_memory_tiles:
                from dinov2_inference_utils import axis_starts
                patch_count = (
                    len(axis_starts(settings.resized_width, settings.tile_size, settings.cover_complete))
                    * len(axis_starts(settings.resized_height, settings.tile_size, settings.cover_complete))
                )
                patch_paths = [None] * patch_count  # count-only, never creates PNG files
            else:
                patch_paths = generate_dino_patch_grid(
                    resized, patch_folder,
                    tile_size=settings.tile_size,
                    cover_edges=settings.cover_complete,
                    save_png_compression=0,
                )
            timings["patchify"] = perf_counter() - stage

            synchronize_cuda()
            stage = perf_counter()
            if use_memory_tiles:
                analysis = engine.analyze_resized_image(
                    resized_image=resized,
                    output_folder=item_dir / "dino_analysis",
                    cover_edges=settings.cover_complete,
                    save_visuals=settings.save_dino_visuals,
                )
            else:
                analysis = engine.analyze_patch_folder(
                    patch_folder=patch_folder,
                    image_width=settings.resized_width,
                    image_height=settings.resized_height,
                    output_folder=item_dir / "dino_analysis",
                    save_visuals=settings.save_dino_visuals,
                )
            synchronize_cuda()
            timings["dinov2_inference"] = perf_counter() - stage
            for step, seconds in analysis.get("stage_timings", {}).items():
                timings[f"dino_{step}"] = float(seconds)

            candidates = analysis["candidate_components"]
            priority = analysis["priority_components"]

            detection_path = None
            priority_detection_path = None
            if settings.save_cropped_detection:
                stage = perf_counter()
                detection = draw_components_on_crop(
                    raw_r_crop,
                    candidates,
                    resized_width=settings.resized_width,
                    resized_height=settings.resized_height,
                    draw_labels=settings.draw_score_labels,
                )
                detection_path = item_dir / f"{settings.side_name}_crop_detection_all.jpg"
                save_result_preview(
                    detection_path,
                    detection,
                    settings.result_preview_scale,
                    settings.result_jpeg_quality,
                )

                priority_detection = draw_components_on_crop(
                    raw_r_crop,
                    priority,
                    resized_width=settings.resized_width,
                    resized_height=settings.resized_height,
                    draw_labels=settings.draw_score_labels,
                )
                priority_detection_path = item_dir / f"{settings.side_name}_crop_detection_priority.jpg"
                save_result_preview(
                    priority_detection_path,
                    priority_detection,
                    settings.result_preview_scale,
                    settings.result_jpeg_quality,
                )
                timings["result_image_save"] = perf_counter() - stage

            if not settings.save_all_generated_patches and patch_folder.exists():
                shutil.rmtree(patch_folder, ignore_errors=True)

            summary = {
                "status": "success",
                "backend": "dinov2_good_memory_1nn_cosine",
                "side": settings.side_name,
                "cycle_key": raw_path.stem,
                "raw_image": str(raw_path),
                "R_detection_method": r_metadata.get("method", settings.r_detection_method),
                "R_match_boxes": r_match_boxes,
                "R_bands": r_bands,
                "R_detection_metadata": r_metadata,
                "top_R_band": top_r_band,
                "bottom_R_band": bottom_r_band,
                "R_crop_y_start": int(raw_y_start),
                "R_crop_y_end_exclusive": int(raw_y_end),
                "R_anchor": r_anchor,
                "R_crop_width": int(raw_r_crop.shape[1]),
                "R_crop_height": int(raw_r_crop.shape[0]),
                "resized_R_crop_width": int(settings.resized_width),
                "resized_R_crop_height": int(settings.resized_height),
                "tile_size": int(settings.tile_size),
                "total_patch_count": int(len(patch_paths)),
                "defective_component_count": int(analysis["candidate_component_count"]),
                # Legacy key retained so the existing maincycle.py does not need a logic rewrite.
                "defective_patch_count": int(analysis["candidate_component_count"]),
                "raw_above_threshold_token_count": int(
                    analysis["raw_above_threshold_token_count"]
                ),
                "priority_component_count": int(analysis["priority_component_count"]),
                "has_defect": bool(analysis["has_defect"]),
                "threshold": float(engine.token_threshold),
                "threshold_file": str(settings.threshold_json_path),
                "threshold_metadata": engine.threshold_metadata,
                "memory_bank": str(settings.memory_bank_path),
                "dino_model": settings.dino_model_name,
                "good_components_csv": (
                    str(settings.good_components_csv) if settings.good_components_csv else None
                ),
                "raw_R_crop": str(raw_crop_path) if raw_crop_path else None,
                "resized_R_crop": str(resized_path) if resized_path else None,
                "R_detection_preview": str(r_preview_path) if r_preview_path else None,
                "R_crop_detection_all": str(detection_path) if detection_path else None,
                "R_crop_detection_priority": (
                    str(priority_detection_path) if priority_detection_path else None
                ),
                "dino_outputs": analysis["outputs"],
                "timing_breakdown": str(item_dir / "cycle_time.json"),
            }

            with (item_dir / "inference_summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            timings["wall_clock_cycle_time"] = perf_counter() - cycle_wall_start
            save_timing_report(
                item_dir / "cycle_time.json", timings, total_key="wall_clock_cycle_time"
            )

            print(
                f"[{settings.side_label}] {raw_path.name}: "
                f"components={analysis['candidate_component_count']} "
                f"raw_tokens={analysis['raw_above_threshold_token_count']} "
                f"R={r_anchor}"
            )
            successful += 1

        except Exception as error:
            failed += 1
            timings["wall_clock_cycle_time"] = perf_counter() - cycle_wall_start
            with (item_dir / "inference_summary.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "status": "failed",
                        "backend": "dinov2_good_memory_1nn_cosine",
                        "side": settings.side_name,
                        "cycle_key": raw_path.stem,
                        "raw_image": str(raw_path),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                    f,
                    indent=2,
                )
            save_timing_report(
                item_dir / "cycle_time.json", timings, total_key="wall_clock_cycle_time"
            )
            print(f"[FAILED] {raw_path.name}: {type(error).__name__}: {error}")

    pipeline_seconds = perf_counter() - pipeline_start
    with (settings.output_root / "pipeline_timing.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seconds": {
                    "model_load": float(engine.load_seconds),
                    "pipeline_total": float(pipeline_seconds),
                },
                "metadata": {
                    "successful": successful,
                    "failed": failed,
                    "backend": "dinov2_good_memory_1nn_cosine",
                },
            },
            f,
            indent=2,
        )

    print("=" * 90)
    print(f"{settings.side_label} COMPLETE | successful={successful} failed={failed}")
    print(f"Output: {settings.output_root}")
    print("=" * 90)
