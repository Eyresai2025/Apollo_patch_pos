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
    save_result_preview,
    save_timing_report,
    synchronize_cuda,
)


@dataclass
class OffsetPipelineSettings:
    reference_sidewall_dir: Path
    target_dir: Path
    output_root: Path
    calibration_json: Path
    memory_bank_path: Path
    threshold_json_path: Path
    resize_width: int
    resize_height: int
    tile_size: int
    cover_complete: bool
    external_r_anchors: dict[str, dict]
    r_source_job_name: str
    side_name: str
    side_label: str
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
    save_resized_crop: bool = True
    save_cropped_detection: bool = True
    save_all_generated_patches: bool = False
    save_dino_visuals: bool = True
    result_preview_scale: float = 0.5
    result_jpeg_quality: int = 90
    draw_score_labels: bool = False


def _validate_geometry(settings: OffsetPipelineSettings) -> None:
    if settings.resize_width < settings.tile_size or settings.resize_height < settings.tile_size:
        raise ValueError(
            f"{settings.side_name}: resized crop must be at least one DINO tile. "
            f"resize={settings.resize_width}x{settings.resize_height}, tile={settings.tile_size}"
        )
    if settings.resize_width % settings.dino_patch_size != 0:
        raise ValueError(
            f"{settings.side_name}: resize width {settings.resize_width} must be divisible "
            f"by DINO patch size {settings.dino_patch_size}."
        )
    if settings.resize_height % settings.dino_patch_size != 0:
        raise ValueError(
            f"{settings.side_name}: resize height {settings.resize_height} must be divisible "
            f"by DINO patch size {settings.dino_patch_size}."
        )
    if settings.tile_size % settings.dino_patch_size != 0:
        raise ValueError(
            f"DINO tile size {settings.tile_size} must be divisible by patch size "
            f"{settings.dino_patch_size}."
        )


def _resolve_anchor(settings: OffsetPipelineSettings, cycle_key: str) -> dict:
    anchors = settings.external_r_anchors
    if cycle_key in anchors:
        source = anchors[cycle_key]
    elif "__default__" in anchors:
        source = anchors["__default__"]
    else:
        raise KeyError(
            f"{settings.side_name}: no R anchor for cycle key {cycle_key!r}. "
            f"Available keys: {sorted(anchors.keys())}"
        )

    r1 = int(source["R1_top_y"])
    r2 = int(source["R2_top_y"])
    if r2 <= r1:
        raise ValueError(f"Invalid R anchor: R1={r1}, R2={r2}")
    return {
        "R1_top_y": r1,
        "R2_top_y": r2,
        "one_rev_height": int(source.get("one_rev_height", r2 - r1)),
    }


def run_offset_pipeline(settings: OffsetPipelineSettings, tu: Any) -> None:
    pipeline_start = perf_counter()
    settings.output_root.mkdir(parents=True, exist_ok=True)
    inference_root = settings.output_root / "inference"
    inference_root.mkdir(parents=True, exist_ok=True)
    _validate_geometry(settings)

    if not isinstance(settings.external_r_anchors, dict) or not settings.external_r_anchors:
        raise RuntimeError(
            f"{settings.side_name}: external R anchors were not supplied by maincycle.py"
        )

    calib = tu.load_tread_calibration(str(settings.calibration_json))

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

    pairs, _, _ = tu.build_matched_pairs(
        str(settings.reference_sidewall_dir),
        str(settings.target_dir),
        exclude_sw=None,
        exclude_tr=[str(settings.target_dir / "roi.png")],
    )

    print("=" * 90)
    print(
        f"{settings.side_label}: SHARED R -> OFFSET CROP -> 672 TILE GRID -> "
        "DINOv2 -> COMPONENTS"
    )
    print("=" * 90)
    print(f"R source job       : {settings.r_source_job_name}")
    print(f"Target input       : {settings.target_dir}")
    print(f"Pairs              : {len(pairs)}")
    print(f"Memory bank        : {settings.memory_bank_path}")
    print(f"Threshold          : {engine.token_threshold:.9f}")
    print(f"Resize             : {settings.resize_width} x {settings.resize_height}")
    print(f"Tile size          : {settings.tile_size}")
    print(f"Device             : {engine.device}")

    successful = 0
    failed = 0
    defective_pairs = 0

    for pair_index, pair in enumerate(pairs, 1):
        pair_start = perf_counter()
        cycle_key = str(pair["cycle_key"])
        pair_dir = inference_root / f"p{pair_index:03d}_{cycle_key[:40]}"
        if pair_dir.exists():
            shutil.rmtree(pair_dir)
        pair_dir.mkdir(parents=True, exist_ok=True)

        timings: dict[str, float | bool | str] = {
            "model_loading_included": False,
            "backend": "dinov2_good_memory_1nn_cosine",
            "r_detection_reused": True,
        }

        try:
            sidewall_path = str(pair["sidewall_path"])
            target_path = str(pair["tread_path"])
            r_anchor = _resolve_anchor(settings, cycle_key)

            stage = perf_counter()
            target_img = cv2.imread(target_path, cv2.IMREAD_UNCHANGED)
            if target_img is None:
                raise RuntimeError(f"Cannot read {settings.side_name}: {target_path}")
            timings["image_loading"] = perf_counter() - stage

            stage = perf_counter()
            start_y, end_y = tu.calculate_offset_crop_window(
                r_anchor=r_anchor,
                target_img_height=target_img.shape[0],
                offset_ratio=calib["offset_ratio"],
                one_rev_target_px=calib["one_rev_tread_px"],
                target_name=settings.side_name,
            )
            timings["offset_calculation"] = perf_counter() - stage

            stage = perf_counter()
            target_crop = target_img[start_y:end_y, :].copy()
            expected_height = end_y - start_y
            if target_crop.size == 0 or target_crop.shape[0] != expected_height:
                raise RuntimeError(
                    f"{settings.side_name}: invalid phase-safe crop {start_y}:{end_y}; "
                    f"actual_shape={target_crop.shape}, image_height={target_img.shape[0]}"
                )
            if expected_height != int(calib["one_rev_tread_px"]):
                raise RuntimeError(
                    f"{settings.side_name}: crop height {expected_height} does not match "
                    f"calibration one_rev_tread_px={calib['one_rev_tread_px']}"
                )
            timings["crop_creation"] = perf_counter() - stage

            stage = perf_counter()
            resized = cv2.resize(
                target_crop,
                (int(settings.resize_width), int(settings.resize_height)),
            )
            timings["resize"] = perf_counter() - stage

            resized_path = None
            if settings.save_resized_crop:
                resized_path = pair_dir / f"{settings.side_name}_resized_crop.png"
                if not cv2.imwrite(
                    str(resized_path), resized, [cv2.IMWRITE_PNG_COMPRESSION, 0]
                ):
                    raise OSError(f"Cannot save resized crop: {resized_path}")

            patch_folder = pair_dir / "dino_patches"
            stage = perf_counter()
            use_memory_tiles = bool(settings.in_memory_tiles) and not bool(settings.save_all_generated_patches)
            if use_memory_tiles:
                from dinov2_inference_utils import axis_starts
                patch_count = (
                    len(axis_starts(settings.resize_width, settings.tile_size, settings.cover_complete))
                    * len(axis_starts(settings.resize_height, settings.tile_size, settings.cover_complete))
                )
                patch_paths = [None] * patch_count  # count-only, no PNG IO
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
                    output_folder=pair_dir / "dino_analysis",
                    cover_edges=settings.cover_complete,
                    save_visuals=settings.save_dino_visuals,
                )
            else:
                analysis = engine.analyze_patch_folder(
                    patch_folder=patch_folder,
                    image_width=settings.resize_width,
                    image_height=settings.resize_height,
                    output_folder=pair_dir / "dino_analysis",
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
                    target_crop,
                    candidates,
                    resized_width=settings.resize_width,
                    resized_height=settings.resize_height,
                    draw_labels=settings.draw_score_labels,
                )
                detection_path = pair_dir / f"{settings.side_name}_crop_detection_all.jpg"
                save_result_preview(
                    detection_path,
                    detection,
                    settings.result_preview_scale,
                    settings.result_jpeg_quality,
                )

                priority_detection = draw_components_on_crop(
                    target_crop,
                    priority,
                    resized_width=settings.resize_width,
                    resized_height=settings.resize_height,
                    draw_labels=settings.draw_score_labels,
                )
                priority_detection_path = pair_dir / f"{settings.side_name}_crop_detection_priority.jpg"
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
                "pair_index": pair_index,
                "cycle_key": cycle_key,
                "r_source_job": settings.r_source_job_name,
                "sidewall_reference_image": sidewall_path,
                "sidewall_image": sidewall_path,
                "target_image": target_path,
                "tread_image": target_path,
                "R1_top_y": r_anchor["R1_top_y"],
                "R2_top_y": r_anchor["R2_top_y"],
                "one_rev_height": r_anchor["one_rev_height"],
                "R_anchor": r_anchor,
                "R_detection_reused": True,
                "crop_start_y": int(start_y),
                "crop_end_y": int(end_y),
                "crop_height": int(end_y - start_y),
                "raw_target_shape": list(target_img.shape),
                "target_crop_shape": list(target_crop.shape),
                "resized_crop_shape": list(resized.shape),
                "tile_size": int(settings.tile_size),
                "total_patch_count": int(len(patch_paths)),
                "defective_component_count": int(analysis["candidate_component_count"]),
                # Legacy maincycle compatibility key.
                "defective_patch_count": int(analysis["candidate_component_count"]),
                "raw_above_threshold_token_count": int(
                    analysis["raw_above_threshold_token_count"]
                ),
                "priority_component_count": int(analysis["priority_component_count"]),
                "has_defect": bool(analysis["has_defect"]),
                "threshold": float(engine.token_threshold),
                "threshold_metadata": engine.threshold_metadata,
                "offset_ratio": calib["offset_ratio"],
                "one_rev_tread_px": calib["one_rev_tread_px"],
                "memory_bank": str(settings.memory_bank_path),
                "dino_model": settings.dino_model_name,
                "good_components_csv": (
                    str(settings.good_components_csv) if settings.good_components_csv else None
                ),
                "outputs": {
                    "resized_crop": str(resized_path) if resized_path else None,
                    "detection_cropped_all": str(detection_path) if detection_path else None,
                    "detection_cropped_priority": (
                        str(priority_detection_path) if priority_detection_path else None
                    ),
                    "dino_analysis": analysis["outputs"],
                    "timing_breakdown": str(pair_dir / "timing_breakdown.json"),
                },
            }

            with (pair_dir / "inference_summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            timings["pair_total"] = perf_counter() - pair_start
            save_timing_report(
                pair_dir / "timing_breakdown.json", timings, total_key="pair_total"
            )

            successful += 1
            if analysis["has_defect"]:
                defective_pairs += 1

            print(
                f"[{settings.side_label}] {cycle_key}: "
                f"components={analysis['candidate_component_count']} "
                f"raw_tokens={analysis['raw_above_threshold_token_count']} "
                f"crop={start_y}:{end_y}"
            )

        except Exception as error:
            failed += 1
            timings["pair_total"] = perf_counter() - pair_start
            with (pair_dir / "inference_summary.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "status": "failed",
                        "backend": "dinov2_good_memory_1nn_cosine",
                        "side": settings.side_name,
                        "pair_index": pair_index,
                        "cycle_key": cycle_key,
                        "r_source_job": settings.r_source_job_name,
                        "sidewall_reference_image": pair.get("sidewall_path"),
                        "target_image": pair.get("tread_path"),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                    f,
                    indent=2,
                )
            save_timing_report(
                pair_dir / "timing_breakdown.json", timings, total_key="pair_total"
            )
            print(f"[FAILED] {settings.side_name} {cycle_key}: {type(error).__name__}: {error}")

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
                    "defective_pairs": defective_pairs,
                    "backend": "dinov2_good_memory_1nn_cosine",
                },
            },
            f,
            indent=2,
        )

    print("=" * 90)
    print(
        f"{settings.side_label} COMPLETE | successful={successful} "
        f"failed={failed} defective={defective_pairs}"
    )
    print(f"Output: {settings.output_root}")
    print("=" * 90)
