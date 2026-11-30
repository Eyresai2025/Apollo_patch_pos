from __future__ import annotations

from pathlib import Path

import tread_offset_utils as tu

from offset_dinov2_common import OffsetPipelineSettings, run_offset_pipeline


# Existing maincycle.py-compatible module globals.
INFERENCE_SIDEWALL_DIR = Path(r"input/sidewall1")
INFERENCE_TREAD_DIR = Path(r"input/tread")
MODEL_PATH = Path(r"artifacts/tread/baseline/dinov2_memory_bank_full.pt")
THRESHOLD_JSON_PATH = Path(r"artifacts/tread/baseline/kfold_calibration/threshold_kfold.json")
CALIBRATION_JSON_PATH = Path(r"artifacts/tread/crop_calibration.json")
OUTPUT_ROOT = Path(r"output/tread")

EXTERNAL_R_ANCHORS: dict[str, dict] | None = None
R_SOURCE_JOB_NAME: str | None = None

RESIZE_WIDTH = 4032
RESIZE_HEIGHT = 23296
PATCH_WIDTH = 672
PATCH_HEIGHT = 672
PATCH_STRIDE_X = 672
PATCH_STRIDE_Y = 672
COVER_COMPLETE = True

# IMPORTANT: these three artifacts must come from the SAME side and SAME feature version:
#   MODEL_PATH             -> GOOD DINO memory bank
#   THRESHOLD_JSON_PATH    -> GOOD-only K-fold threshold
#   GOOD_COMPONENTS_CSV    -> GOOD-only component reference distribution
#
DINO_MODEL_NAME = "facebook/dinov2-small"
DINO_PATCH_SIZE = 14
DINO_EMBEDDING_DIM = 384
DINO_QUERY_CHUNK = 32
DINO_MEMORY_CHUNK = 50000
# Optimized exact inference, same DINO features, memory, threshold, boxes.
DINO_IN_MEMORY_TILES = True
DINO_IMAGE_BATCH_SIZE = 1   # safe on a 4GB GPU
DINO_SCORE_BATCH_TILES = 4  # score multiple tiles' tokens together
DINO_PROGRESS_EVERY = 0
DINO_SEARCH_BACKEND = "memory_first"   # restore previously faster memory-outer schedule
DINO_REUSE_SIMILARITY_BUFFER = True
DINO_THRESHOLD_GATE_MARGIN = 0.002
DINO_WITNESS_SIZE = 8192
DINO_WITNESS_MARGIN = 0.002
DINO_WITNESS_AUTO_FALLBACK_MIN_FRACTION = 0.50
DINO_WITNESS_AUTO_FALLBACK_AFTER_TILES = 12
DINO_WITNESS_OVERLAP_MODE = "whole_tile"
DINO_V10_OVERLAP_SAFETY_MARGIN = 0.002
DINO_V10_OVERLAP_EXACT_BATCH = 512
DINO_WITNESS_REFINE_MODE = "full"
DINO_WITNESS_REFINE_CHECK_CHUNKS = 4
DINO_REUSE_MODEL = True
DINO_ATTENTION_IMPLEMENTATION = "default"
DINO_FAISS_GPU_DEVICE = 0
DINO_FAISS_TEMP_MEMORY_MB = 64
DINO_GROUPING_RADIUS = 1
DINO_BOX_MARGIN_TOKENS = 1
DINO_TOP_K = 20
DINO_STRENGTH_RESCUE_K = 10
GOOD_COMPONENTS_CSV = r"artifacts/tread/baseline/kfold_calibration/good_kfold_components.csv"
DEVICE = "auto"

SAVE_RESIZED_CROP = True
SAVE_CROPPED_DETECTION = True
SAVE_ALL_GENERATED_PATCHES = False
SAVE_DINO_VISUALS = True
RESULT_JPEG_QUALITY = 90
RESULT_PREVIEW_SCALE = 0.5
DRAW_SCORE_LABELS = False


def main() -> None:
    if not isinstance(EXTERNAL_R_ANCHORS, dict) or not EXTERNAL_R_ANCHORS:
        raise RuntimeError("tread: EXTERNAL_R_ANCHORS was not supplied by maincycle.py")
    if int(PATCH_WIDTH) != int(PATCH_HEIGHT):
        raise ValueError("DINOv2 requires square inference tiles.")
    if int(PATCH_STRIDE_X) != int(PATCH_WIDTH) or int(PATCH_STRIDE_Y) != int(PATCH_HEIGHT):
        raise ValueError("DINOv2 patch stride must equal tile size in this exact standalone-compatible grid.")

    settings = OffsetPipelineSettings(
        reference_sidewall_dir=Path(INFERENCE_SIDEWALL_DIR),
        target_dir=Path(INFERENCE_TREAD_DIR),
        output_root=Path(OUTPUT_ROOT),
        calibration_json=Path(CALIBRATION_JSON_PATH),
        memory_bank_path=Path(MODEL_PATH),
        threshold_json_path=Path(THRESHOLD_JSON_PATH),
        resize_width=int(RESIZE_WIDTH),
        resize_height=int(RESIZE_HEIGHT),
        tile_size=int(PATCH_WIDTH),
        cover_complete=bool(COVER_COMPLETE),
        external_r_anchors=EXTERNAL_R_ANCHORS,
        r_source_job_name=str(R_SOURCE_JOB_NAME or "sidewall1"),
        side_name="tread",
        side_label="TREAD",
        dino_model_name=str(DINO_MODEL_NAME),
        dino_patch_size=int(DINO_PATCH_SIZE),
        embedding_dim=int(DINO_EMBEDDING_DIM),
        query_chunk=int(DINO_QUERY_CHUNK),
        memory_chunk=int(DINO_MEMORY_CHUNK),
        in_memory_tiles=bool(DINO_IN_MEMORY_TILES),
        image_batch_size=int(DINO_IMAGE_BATCH_SIZE),
        score_batch_tiles=int(DINO_SCORE_BATCH_TILES),
        progress_every=int(DINO_PROGRESS_EVERY),
        search_backend=str(DINO_SEARCH_BACKEND),
        reuse_similarity_buffer=bool(DINO_REUSE_SIMILARITY_BUFFER),
        threshold_gate_margin=float(DINO_THRESHOLD_GATE_MARGIN),
        witness_size=int(DINO_WITNESS_SIZE),
        witness_margin=float(DINO_WITNESS_MARGIN),
        witness_auto_fallback_min_fraction=float(DINO_WITNESS_AUTO_FALLBACK_MIN_FRACTION),
        witness_auto_fallback_after_tiles=int(DINO_WITNESS_AUTO_FALLBACK_AFTER_TILES),
        witness_overlap_mode=str(DINO_WITNESS_OVERLAP_MODE),
        v10_overlap_safety_margin=float(DINO_V10_OVERLAP_SAFETY_MARGIN),
        v10_overlap_exact_batch=int(DINO_V10_OVERLAP_EXACT_BATCH),
        witness_refine_mode=str(DINO_WITNESS_REFINE_MODE),
        witness_refine_check_chunks=int(DINO_WITNESS_REFINE_CHECK_CHUNKS),
        reuse_dino_model=bool(DINO_REUSE_MODEL),
        attention_implementation=str(DINO_ATTENTION_IMPLEMENTATION),
        faiss_gpu_device=int(DINO_FAISS_GPU_DEVICE),
        faiss_temp_memory_mb=int(DINO_FAISS_TEMP_MEMORY_MB),
        grouping_radius=int(DINO_GROUPING_RADIUS),
        box_margin_tokens=int(DINO_BOX_MARGIN_TOKENS),
        top_k=int(DINO_TOP_K),
        strength_rescue_k=int(DINO_STRENGTH_RESCUE_K),
        good_components_csv=(Path(GOOD_COMPONENTS_CSV) if GOOD_COMPONENTS_CSV else None),
        device=str(DEVICE),
        save_resized_crop=bool(SAVE_RESIZED_CROP),
        save_cropped_detection=bool(SAVE_CROPPED_DETECTION),
        save_all_generated_patches=bool(SAVE_ALL_GENERATED_PATCHES),
        save_dino_visuals=bool(SAVE_DINO_VISUALS),
        result_preview_scale=float(RESULT_PREVIEW_SCALE),
        result_jpeg_quality=int(RESULT_JPEG_QUALITY),
        draw_score_labels=bool(DRAW_SCORE_LABELS),
    )
    run_offset_pipeline(settings, tu=tu)


if __name__ == "__main__":
    main()
