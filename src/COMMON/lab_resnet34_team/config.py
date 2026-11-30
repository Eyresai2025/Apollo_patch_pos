"""
Central configuration for the tyre inspection project  --  RESNET34 (384-d) BACKBONE.

Same pipeline as the WideResNet50_2 version; only the feature backbone and the
memory-bank sampling (greedy coreset) differ. Banks/thresholds/results are written
to separate folders (models_resnet34 / runs_resnet34) so both versions can coexist.

This is the ONLY file you normally need to edit. All four stage scripts
(01_crop_and_patch, 02_train_memory_bank, 03_calculate_thresholds,
04_run_inference) import their settings from here.

Folder layout this config expects
---------------------------------
DATA_ROOT/<sku>/<side>/train_good/     good patches  -> builds the memory bank   (stage 02)
DATA_ROOT/<sku>/<side>/test_good/      held-out good -> calculates thresholds    (stage 03)

MODELS_ROOT/<sku>/<side>/
    model_resnet34_384.pth             memory bank                               (written by 02)
    thresholds.json                    per-column / per-row thresholds           (written by 03)
    good_scores.csv                    score of every threshold patch            (written by 03)

RUNS_ROOT/<tyre_id>/<side>/
    <side>_cropped.png                 resized crop                              (written by 01)
    patches_rtor1/                     448x448 patches                           (written by 01)
    detection_results/                 CSVs, heatmaps, stitched images           (written by 04)
RUNS_ROOT/<tyre_id>/_final/<side>/     cropped + restitched detection image      (written by 04)
"""
import os

# Must be set BEFORE cv2 is imported anywhere.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2 ** 40))

from pathlib import Path

# Apollo runtime overrides are injected by the Lab adapter process.
from typing import Optional

# =============================================================================
# 1. WHICH SKU / SIDES
# =============================================================================
# The SKU whose memory bank + thresholds are used. NOTE: your old per-side
# scripts used "sku4" while main.py said "sku3" -- check this matches the tyre
# you are inspecting. Can be overridden on the command line with --sku.
SKU = "sku4"

SIDES = ["sidewall1", "sidewall2", "tread", "innerwall", "bead"]

# =============================================================================
# 2. FOLDERS
# =============================================================================
DATA_ROOT = Path(r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\train_test_data")
MODELS_ROOT = Path(r"C:\Users\DELL\Downloads\val\models_resnet34")
RUNS_ROOT = Path(r"C:\Users\DELL\Downloads\val\runs_resnet34")

# Raw tyre folder (contains sidewall1.png, sidewall2.png, tread.png, ...).
# Its folder NAME (e.g. "8260") becomes the tyre id under RUNS_ROOT.
# Can be overridden with --tyre-folder.
TYRE_FOLDER = Path(r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\8324")

# =============================================================================
# 3. CROPPING (stage 01 only)
# =============================================================================
SW1_TEMPLATE = r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\0199\sidewall1\roi.png"
SW1_RECIPE = r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\calibration\sidewall1_recipe.json"      # <-- TODO: set real path
SW2_TEMPLATE = r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\0199\sidewall2\roi.png"
SW2_RECIPE = r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\calibration\sidewall2_recipe.json"      # <-- TODO: set real path

CALIBRATION = {
    "tread": r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\calibration\SKU_004_tread_calibration.json",
    "innerwall": r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\calibration\SKU_004_innerwall_calibration.json",
    "bead": r"C:\Users\DELL\Downloads\SUBPATCH_LEVEL\SKU_004_raw\calibration\SKU_004_bead_calibration.json",
}

# Crops are resized so height and width are multiples of MULTIPLE.
MULTIPLE = 448
PATCH_SIZE = 448
PATCH_STEP = 448

# =============================================================================
# 3b. BACKBONE  (ResNet34: layer2 128 + layer3 256 = 384-d, no reduction needed)
# =============================================================================
BACKBONE = "resnet34"
SEED = 0                           # reset before every bank build -> reproducible sampling

# =============================================================================
# 4. FEATURE PIPELINE  (must be IDENTICAL for training, thresholds, inference)
# =============================================================================
# These are saved inside the memory bank file. If you change them you must
# re-run stage 02 AND stage 03 -- inference refuses to run on a mismatch.
INPUT_HEIGHT = 224
INPUT_WIDTH = 224
FEATURE_PATCH_SIZE = 3
FEATURE_PATCH_STRIDE = 1
SCORE_AGGREGATION = "max"          # "max" or "top_k_mean"
TOP_K_FRACTION = 0.01
HEATMAP_SMOOTHING_KERNEL = 3       # odd int, 0 = off

IMAGE_BATCH_SIZE = 16
MEMORY_BANK_CHUNK_SIZE = 10_000
QUERY_CHUNK_SIZE = 4096
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# =============================================================================
# 5. TRAINING (stage 02)
# =============================================================================
# Memory bank = greedy k-center coreset (PatchCore paper, section 3.3).
CORESET_SAMPLING_RATIO = 0.01      # keep 1% of the collected vectors
MEMORY_BANK_MAX_PATCHES: Optional[int] = 50_000   # hard cap on bank size. None = no cap
CORESET_PRESAMPLE_MAX = 400_000    # random per-image presample before coreset (speed/memory)
CORESET_PROJ_DIM = 128             # random projection used only while selecting the coreset

# =============================================================================
# 6. THRESHOLDS (stage 03)
# =============================================================================
DEFAULT_PERCENTILE = 99.0
# Optional per-column / per-row overrides, e.g. {0: 99.5, 8: 98.0}.
# Anything not listed uses DEFAULT_PERCENTILE. (Your old scripts listed
# columns 0-8 and rows 0-63 all at 99.0, which is identical to leaving
# these empty.)
PERCENTILE_BY_COLUMN: dict[int, float] = {}
PERCENTILE_BY_ROW: dict[int, float] = {}

# How the row and column verdicts are combined. Frozen into thresholds.json,
# so inference uses whatever was set when stage 03 last ran.
#   "AND" -> defective only if score exceeds BOTH thresholds
#   "OR"  -> defective if score exceeds EITHER threshold
COMBINATION_MODE = "AND"

# =============================================================================
# 7. INFERENCE (stage 04) -- none of these need re-training or re-thresholding
# =============================================================================
# Sub-patch (fine-grained) localisation inside flagged patches
ENABLE_SUB_PATCH_DETECTION = True
SUB_PATCH_GRID_SIZE = 4
SUB_PATCH_SCORE_AGGREGATION = "max"        # "max" or "top_k_mean"
SUB_PATCH_TOP_K_FRACTION = 0.05

# Connected-component false-positive filter
ENABLE_MIN_AREA_FILTER = True
MIN_DEFECT_AREA_PX = 9
SUB_PATCH_MIN_DEFECT_AREA_PX = 4
CONNECTIVITY_8 = True

# Drawing
BOX_WIDTH = 6
DRAW_SCORE_LABELS = True
CANVAS_BACKGROUND = (0, 0, 0)
DRAW_SUB_PATCH_BOXES = True
SUB_PATCH_BOX_COLOR = (255, 140, 0)
SUB_PATCH_BOX_WIDTH = 2
PATCHES_PER_ROW_FALLBACK = 8
SAVE_HEATMAPS = True
HEATMAP_ALPHA = 0.5


# Apollo Lab override layer: only active for Lab subprocesses.
if os.environ.get('APOLLO_RESNET34_MEDIA'):
    _media = Path(os.environ['APOLLO_RESNET34_MEDIA'])
    SKU = os.environ.get('APOLLO_RESNET34_SKU', SKU)
    MODELS_ROOT = _media / 'training_resnet34_assets'
    RUNS_ROOT = Path(os.environ['APOLLO_RESNET34_OUTPUT'])
    TYRE_FOLDER = Path(os.environ['APOLLO_RESNET34_CAPTURE'])
    SW1_TEMPLATE = os.environ.get('APOLLO_RESNET34_SW1_TEMPLATE', SW1_TEMPLATE)
    SW1_RECIPE = os.environ.get('APOLLO_RESNET34_SW1_RECIPE', SW1_RECIPE)
    SW2_TEMPLATE = os.environ.get('APOLLO_RESNET34_SW2_TEMPLATE', SW2_TEMPLATE)
    SW2_RECIPE = os.environ.get('APOLLO_RESNET34_SW2_RECIPE', SW2_RECIPE)
    for _side in ('tread', 'innerwall', 'bead'):
        _key = 'APOLLO_RESNET34_CAL_' + _side.upper()
        if os.environ.get(_key):
            CALIBRATION[_side] = os.environ[_key]

# =============================================================================
# PATH HELPERS (don't edit)
# =============================================================================
def train_good_dir(sku: str, side: str) -> Path:
    return DATA_ROOT / sku / side / "train_good"


def threshold_good_dir(sku: str, side: str) -> Path:
    candidate = DATA_ROOT / sku / side / "test_good"
    if candidate.is_dir():
        return candidate
    fallback = DATA_ROOT / sku / side
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(
        f"No threshold good-patch folder for {sku}/{side}: tried {candidate} and {fallback}")


def model_dir(sku: str, side: str) -> Path:
    return MODELS_ROOT / sku / side


def bank_path(sku: str, side: str) -> Path:
    return model_dir(sku, side) / "model_resnet34_384.pth"


def threshold_json_path(sku: str, side: str) -> Path:
    return model_dir(sku, side) / "thresholds.json"


def good_scores_csv_path(sku: str, side: str) -> Path:
    return model_dir(sku, side) / "good_scores.csv"


def run_dir(tyre_id: str, side: str) -> Path:
    return RUNS_ROOT / tyre_id / side
