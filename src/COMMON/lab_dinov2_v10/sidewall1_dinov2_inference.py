from __future__ import annotations

from pathlib import Path

import detect_and_crop_utils as dc
import detect_and_crop_fast as dcf
import r_locator_fast as rlf

from sidewall_dinov2_common import SidewallPipelineSettings, run_sidewall_pipeline


# ---------------------------------------------------------------------------
# These module-level names intentionally match the existing maincycle.py
# configuration contract. MODEL_PATH is now the DINO GOOD memory bank .pt file.
# ---------------------------------------------------------------------------
RAW_INPUT = Path(r"input/sidewall1")
OUTPUT_ROOT = Path(r"output/sidewall1")
R_TEMPLATE_PATH = Path(r"roi_sidewall1.png")
MODEL_PATH = Path(r"artifacts/sidewall1/baseline/dinov2_memory_bank_full.pt")
THRESHOLD_JSON_PATH = Path(r"artifacts/sidewall1/baseline/kfold_calibration/threshold_kfold.json")
R_RECIPE_PATH = Path(r"recipes_fast/SIDEWALL1_recipe.json")

RESIZED_R_WIDTH = 4032
RESIZED_R_HEIGHT = 17920
PATCH_WIDTH = 672
PATCH_HEIGHT = 672
PATCH_STRIDE_X = 672
PATCH_STRIDE_Y = 672
COVER_COMPLETE_R_CROP = True

R_DETECTION_PATCH_HEIGHT = 4200
R_DETECTION_PATCH_WIDTH = 4096
R_MATCH_THRESHOLD = 0.70
R_MIN_BAND_HEIGHT = 20
R_ROW_GAP = 5
R_BLUR_KERNEL = (5, 5)
R_SEARCH_X_START_RATIO = 0.00
R_SEARCH_X_END_RATIO = 0.60
R_DETECTION_METHOD = "fast"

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
GOOD_COMPONENTS_CSV = r"artifacts/sidewall1/baseline/kfold_calibration/good_kfold_components.csv"
DEVICE = "auto"

SAVE_R_DETECTION_PREVIEW = False
SAVE_RAW_R_CROP = False
SAVE_RESIZED_R_CROP = True
SAVE_CROPPED_DETECTION = True
SAVE_ALL_GENERATED_PATCHES = False
SAVE_DINO_VISUALS = True
RESULT_JPEG_QUALITY = 90
RESULT_PREVIEW_SCALE = 0.5
DRAW_SCORE_LABELS = False


def main() -> None:
    if int(PATCH_WIDTH) != int(PATCH_HEIGHT):
        raise ValueError("DINOv2 requires square inference tiles.")
    if int(PATCH_STRIDE_X) != int(PATCH_WIDTH) or int(PATCH_STRIDE_Y) != int(PATCH_HEIGHT):
        raise ValueError(
            "This pipeline preserves the standalone DINOv2 grid: patch stride must equal tile size."
        )

    good_csv = Path(GOOD_COMPONENTS_CSV) if GOOD_COMPONENTS_CSV else None

    settings = SidewallPipelineSettings(
        raw_input=Path(RAW_INPUT),
        output_root=Path(OUTPUT_ROOT),
        r_template_path=Path(R_TEMPLATE_PATH),
        memory_bank_path=Path(MODEL_PATH),
        threshold_json_path=Path(THRESHOLD_JSON_PATH),
        r_recipe_path=Path(R_RECIPE_PATH),
        resized_width=int(RESIZED_R_WIDTH),
        resized_height=int(RESIZED_R_HEIGHT),
        tile_size=int(PATCH_WIDTH),
        cover_complete=bool(COVER_COMPLETE_R_CROP),
        r_detection_method=str(R_DETECTION_METHOD),
        r_detection_patch_height=int(R_DETECTION_PATCH_HEIGHT),
        r_detection_patch_width=int(R_DETECTION_PATCH_WIDTH),
        r_match_threshold=float(R_MATCH_THRESHOLD),
        r_min_band_height=int(R_MIN_BAND_HEIGHT),
        r_row_gap=int(R_ROW_GAP),
        r_blur_kernel=tuple(R_BLUR_KERNEL),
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
        good_components_csv=good_csv,
        device=str(DEVICE),
        save_r_detection_preview=bool(SAVE_R_DETECTION_PREVIEW),
        save_raw_r_crop=bool(SAVE_RAW_R_CROP),
        save_resized_r_crop=bool(SAVE_RESIZED_R_CROP),
        save_cropped_detection=bool(SAVE_CROPPED_DETECTION),
        save_all_generated_patches=bool(SAVE_ALL_GENERATED_PATCHES),
        save_dino_visuals=bool(SAVE_DINO_VISUALS),
        result_preview_scale=float(RESULT_PREVIEW_SCALE),
        result_jpeg_quality=int(RESULT_JPEG_QUALITY),
        draw_score_labels=bool(DRAW_SCORE_LABELS),
        side_name="sidewall1",
        side_label="SIDEWALL 1",
    )

    run_sidewall_pipeline(settings, dc=dc, dcf=dcf, rlf=rlf)


if __name__ == "__main__":
    main()
