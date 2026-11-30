"""
Apollo five-side DINOv2 anomaly-detection main cycle.

The five side jobs are isolated in separate Python processes:

1. sidewall1:
       raw -> R detect/crop -> patchify -> DINOv2 GOOD-memory scoring

2. sidewall2:
       raw -> R detect/crop -> patchify -> DINOv2 GOOD-memory scoring

3. tread:
       reference sidewall R -> offset crop -> patchify -> DINOv2 GOOD-memory scoring

4. inner:
       reference sidewall R -> offset crop -> patchify -> DINOv2 GOOD-memory scoring

5. bead:
       reference sidewall R -> offset crop -> patchify -> DINOv2 GOOD-memory scoring

Why processes instead of threads?
---------------------------------
The uploaded scripts hold paths and model configuration in module-level
variables. Separate worker processes prevent sidewall/model/threshold settings
from overwriting each other while the five sides run concurrently.

Run:
    python maincycle.py --config maincycle_config.json

Resize dimensions:
    Set resize_profile_json in maincycle_config.json. The SKU/model-created
    JSON supplies resize_width/resize_height for each side.

Preflight only:
    python maincycle.py --config maincycle_config.json --preflight-only
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import json
import multiprocessing
import os
import re
import sys
import time
import traceback
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from datetime import datetime
from pathlib import Path
from typing import Any


SUPPORTED_JOB_KINDS = {
    "sidewall",
    "offset",
}


def now_text() -> str:
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def safe_name(value: str) -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value.strip(),
    ).strip("_")

    return cleaned or "job"


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise TypeError(
            "The main-cycle configuration "
            "must be a JSON object."
        )

    return payload


def resolve_path(
    value: str,
    base_dir: Path,
) -> Path:
    path = Path(
        os.path.expandvars(
            os.path.expanduser(
                value
            )
        )
    )

    if not path.is_absolute():
        path = (
            base_dir
            / path
        )

    return path.resolve()


def required_path(
    job: dict,
    key: str,
    base_dir: Path,
) -> Path:
    value = job.get(key)

    if not isinstance(value, str) or not value.strip():
        raise KeyError(
            f"Job {job.get('name', '?')} "
            f"is missing '{key}'."
        )

    return resolve_path(
        value,
        base_dir,
    )


# ============================================================================
# SKU resize profile support
# ============================================================================

RESIZE_PROFILE_PATH_KEYS = (
    "resize_profile_json",
    "resize_settings_json",
    "sku_resize_json",
    "sku_resize_settings_json",
    "sku_model_settings_json",
)

RESIZE_PROFILE_SKU_KEYS = (
    "active_sku",
    "sku",
    "sku_name",
    "sku_code",
)


def _clean_lookup_key(value: object) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).strip().lower(),
    )


def _resize_side_aliases(side_name: object) -> list[str]:
    cleaned = _clean_lookup_key(side_name)
    aliases = [cleaned]

    alias_map = {
        "sidewall1": [
            "sidewall1",
            "sidewall01",
            "sw1",
            "sw01",
            "sidewall",
            "sw",
        ],
        "sidewall2": [
            "sidewall2",
            "sidewall02",
            "sw2",
            "sw02",
        ],
        "tread": [
            "tread",
            "tr",
        ],
        "inner": [
            "inner",
            "innerwall",
            "iw",
            "in",
        ],
        "bead": [
            "bead",
            "bd",
        ],
    }

    for canonical, values in alias_map.items():
        if cleaned == canonical or cleaned in values:
            aliases.extend(values)
            aliases.append(canonical)
            break

    unique: list[str] = []
    for alias in aliases:
        alias_cleaned = _clean_lookup_key(alias)
        if alias_cleaned and alias_cleaned not in unique:
            unique.append(alias_cleaned)

    return unique


def _pick_first_key(payload: dict, keys: tuple[str, ...]) -> object | None:
    for key in keys:
        if key in payload:
            return payload[key]

    return None


def _resolve_resize_profile_path(
    configuration: dict,
    config_dir: Path,
) -> Path | None:
    for key in RESIZE_PROFILE_PATH_KEYS:
        value = configuration.get(key)
        if isinstance(value, str) and value.strip():
            return resolve_path(
                value,
                config_dir,
            )

    return None


def _select_sku_payload(
    payload: dict,
    requested_sku: object | None,
) -> tuple[str, dict]:
    sku_name = (
        str(requested_sku).strip()
        if requested_sku is not None
        and str(requested_sku).strip()
        else ""
    )

    if not sku_name:
        detected_sku = _pick_first_key(
            payload,
            RESIZE_PROFILE_SKU_KEYS,
        )

        if detected_sku is not None:
            sku_name = str(detected_sku).strip()

    skus_payload = payload.get("skus")

    if isinstance(skus_payload, dict):
        if sku_name and sku_name in skus_payload:
            selected = skus_payload[sku_name]

            if not isinstance(selected, dict):
                raise TypeError(
                    f"Resize profile for SKU '{sku_name}' must be a JSON object."
                )

            return sku_name, selected

        normalized_sku_map = {
            _clean_lookup_key(key): key
            for key in skus_payload.keys()
        }

        cleaned_sku = _clean_lookup_key(sku_name)
        if cleaned_sku and cleaned_sku in normalized_sku_map:
            original_key = normalized_sku_map[cleaned_sku]
            selected = skus_payload[original_key]

            if not isinstance(selected, dict):
                raise TypeError(
                    f"Resize profile for SKU '{original_key}' must be a JSON object."
                )

            return str(original_key), selected

        if not sku_name and len(skus_payload) == 1:
            original_key = next(iter(skus_payload.keys()))
            selected = skus_payload[original_key]

            if not isinstance(selected, dict):
                raise TypeError(
                    f"Resize profile for SKU '{original_key}' must be a JSON object."
                )

            return str(original_key), selected

        available = ", ".join(str(key) for key in skus_payload.keys())
        raise KeyError(
            "Unable to select SKU resize profile. "
            f"Requested SKU='{sku_name or '<not set>'}'. "
            f"Available SKUs: {available}"
        )

    return sku_name, payload


def _extract_resize_side_payload(sku_payload: dict) -> dict:
    for key in (
        "resize_dimensions",
        "resize_settings",
        "side_resize",
        "side_resize_dimensions",
        "sides",
        "models",
    ):
        value = sku_payload.get(key)
        if isinstance(value, dict):
            return value

    return sku_payload


def _dimension_from_entry(
    entry: dict,
    side_name: str,
) -> tuple[int, int]:
    if "resize" in entry and isinstance(entry["resize"], dict):
        entry = entry["resize"]

    width_keys = (
        "resize_width",
        "resized_width",
        "width",
        "w",
        "RESIZE_WIDTH",
        "RESIZED_R_WIDTH",
    )

    height_keys = (
        "resize_height",
        "resized_height",
        "height",
        "h",
        "RESIZE_HEIGHT",
        "RESIZED_R_HEIGHT",
    )

    width = None
    height = None

    for key in width_keys:
        if key in entry:
            width = entry[key]
            break

    for key in height_keys:
        if key in entry:
            height = entry[key]
            break

    if width is None or height is None:
        raise KeyError(
            f"Resize profile side '{side_name}' must contain width and height. "
            "Accepted keys include resize_width/resize_height or width/height."
        )

    width = int(width)
    height = int(height)

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Resize dimensions for side '{side_name}' must be positive. "
            f"Got width={width}, height={height}."
        )

    return width, height


def _normalize_resize_side_map(
    sides_payload: dict,
) -> dict[str, dict]:
    normalized: dict[str, dict] = {}

    for side_name, entry in sides_payload.items():
        if not isinstance(entry, dict):
            continue

        width, height = _dimension_from_entry(
            entry,
            str(side_name),
        )

        normalized_key = _clean_lookup_key(side_name)
        normalized[normalized_key] = {
            "resize_width": width,
            "resize_height": height,
            "original_side_name": str(side_name),
        }

    if not normalized:
        raise RuntimeError(
            "Resize profile JSON did not contain any valid side resize entries."
        )

    return normalized


def _lookup_resize_dimensions_for_job(
    job: dict,
    normalized_sides: dict[str, dict],
) -> dict:
    lookup_name = (
        job.get("resize_profile_side")
        or job.get("resize_side")
        or job.get("side")
        or job.get("name")
    )

    for alias in _resize_side_aliases(lookup_name):
        if alias in normalized_sides:
            return normalized_sides[alias]

    available = ", ".join(
        sorted(
            item["original_side_name"]
            for item in normalized_sides.values()
        )
    )

    raise KeyError(
        f"Job {job.get('name', '?')} could not find resize dimensions "
        f"for side '{lookup_name}' in resize profile. "
        f"Available sides: {available}"
    )


def apply_sku_resize_profile_to_jobs(
    configuration: dict,
    config_dir: Path,
) -> dict | None:
    """
    Load SKU/model-created resize dimensions and inject resize_width/resize_height
    into each job before preflight and before multiprocessing starts.

    When resize_profile_json is configured, this JSON is the source of truth.
    Existing per-job resize_width/resize_height values are overwritten.
    """
    profile_path = _resolve_resize_profile_path(
        configuration,
        config_dir,
    )

    if profile_path is None:
        return None

    profile_payload = load_json(
        profile_path,
    )

    requested_sku = _pick_first_key(
        configuration,
        RESIZE_PROFILE_SKU_KEYS,
    )

    sku_name, sku_payload = _select_sku_payload(
        profile_payload,
        requested_sku,
    )

    sides_payload = _extract_resize_side_payload(
        sku_payload,
    )

    normalized_sides = _normalize_resize_side_map(
        sides_payload,
    )

    applied_jobs: dict[str, dict] = {}

    jobs = configuration.get(
        "jobs",
    )

    if not isinstance(jobs, list):
        raise TypeError(
            "Configuration must contain a jobs list before applying resize profile."
        )

    for job in jobs:
        if not isinstance(job, dict):
            continue

        if not bool(job.get("enabled", True)):
            continue

        resize_dimensions = _lookup_resize_dimensions_for_job(
            job,
            normalized_sides,
        )

        job["resize_width"] = int(
            resize_dimensions["resize_width"]
        )

        job["resize_height"] = int(
            resize_dimensions["resize_height"]
        )

        job["_resize_profile_json"] = str(
            profile_path,
        )

        job["_resize_profile_sku"] = sku_name

        job["_resize_profile_side"] = str(
            resize_dimensions["original_side_name"]
        )

        applied_jobs[str(job.get("name", "?"))] = {
            "side": str(
                resize_dimensions["original_side_name"]
            ),
            "resize_width": int(
                resize_dimensions["resize_width"]
            ),
            "resize_height": int(
                resize_dimensions["resize_height"]
            ),
        }

    return {
        "path": str(profile_path),
        "sku": sku_name,
        "jobs": applied_jobs,
    }


def validate_job(
    job: dict,
    config_dir: Path,
) -> list[str]:
    errors: list[str] = []

    name = str(
        job.get(
            "name",
            "",
        )
    ).strip()

    kind = str(
        job.get(
            "kind",
            "",
        )
    ).strip().lower()

    if not name:
        errors.append(
            "Job name is empty."
        )

    if kind not in SUPPORTED_JOB_KINDS:
        errors.append(
            f"{name or '?'}: unsupported "
            f"job kind '{kind}'."
        )

        return errors

    try:
        script_path = required_path(
            job,
            "script",
            config_dir,
        )

        if not script_path.is_file():
            errors.append(
                f"{name}: script not found: "
                f"{script_path}"
            )

    except Exception as error:
        errors.append(
            f"{name}: {error}"
        )

    common_file_keys = (
        "memory_bank",
        "threshold",
    )

    for key in common_file_keys:
        try:
            path = required_path(
                job,
                key,
                config_dir,
            )

            if not path.is_file():
                errors.append(
                    f"{name}: {key} file "
                    f"not found: {path}"
                )

        except Exception as error:
            errors.append(
                f"{name}: {error}"
            )

    if kind == "sidewall":
        checks = (
            (
                "raw_input",
                None,
            ),
            (
                "r_template",
                "file",
            ),
        )

    else:
        checks = (
            (
                "reference_sidewall_input",
                None,
            ),
            (
                "target_input",
                None,
            ),
            (
                "calibration",
                "file",
            ),
        )

    for key, expected_type in checks:
        try:
            path = required_path(
                job,
                key,
                config_dir,
            )

            if expected_type == "file":
                valid = path.is_file()
            else:
                valid = path.exists()

            if not valid:
                errors.append(
                    f"{name}: {key} "
                    f"not found: {path}"
                )

        except Exception as error:
            errors.append(
                f"{name}: {error}"
            )

    good_csv = job.get("good_components_csv")
    if good_csv is not None and str(good_csv).strip():
        try:
            path = resolve_path(str(good_csv), config_dir)
            if not path.is_file():
                errors.append(
                    f"{name}: good_components_csv file not found: {path}"
                )
        except Exception as error:
            errors.append(f"{name}: {error}")

    # DINOv2 spatial-token geometry requirement.
    resize_width = job.get("resize_width")
    resize_height = job.get("resize_height")
    dino_patch_size = int(job.get("dino_patch_size", 14))
    tile_size = int(job.get("patch_width", 672))
    if resize_width is not None and int(resize_width) % dino_patch_size != 0:
        errors.append(
            f"{name}: resize_width={resize_width} must be divisible by DINO patch size {dino_patch_size}."
        )
    if resize_height is not None and int(resize_height) % dino_patch_size != 0:
        errors.append(
            f"{name}: resize_height={resize_height} must be divisible by DINO patch size {dino_patch_size}."
        )
    if tile_size % dino_patch_size != 0:
        errors.append(
            f"{name}: patch_width/tile_size={tile_size} must be divisible by DINO patch size {dino_patch_size}."
        )

    return errors


def resolve_r_source_job(
    offset_job: dict,
    enabled_jobs: list[dict],
    config_dir: Path,
) -> str:
    sidewall_jobs = [
        job
        for job in enabled_jobs
        if str(
            job.get(
                "kind",
                "",
            )
        ).strip().lower()
        == "sidewall"
    ]

    sidewall_names = {
        str(
            job.get(
                "name",
                "",
            )
        ).strip()
        for job in sidewall_jobs
    }

    explicit = str(
        offset_job.get(
            "r_source_job",
            "",
        )
    ).strip()

    if explicit:
        if explicit not in sidewall_names:
            raise ValueError(
                f"{offset_job.get('name', '?')}: "
                f"r_source_job '{explicit}' is not an enabled "
                "sidewall job."
            )

        return explicit

    reference_path = required_path(
        offset_job,
        "reference_sidewall_input",
        config_dir,
    )

    matches: list[str] = []

    for sidewall_job in sidewall_jobs:
        sidewall_input = required_path(
            sidewall_job,
            "raw_input",
            config_dir,
        )

        if (
            reference_path
            == sidewall_input
        ):
            matches.append(
                str(
                    sidewall_job[
                        "name"
                    ]
                )
            )

    if len(matches) == 1:
        return matches[0]

    if (
        not matches
        and len(sidewall_jobs) == 1
    ):
        return str(
            sidewall_jobs[0][
                "name"
            ]
        )

    raise ValueError(
        f"{offset_job.get('name', '?')}: unable to determine which "
        "sidewall job supplies the R coordinates. Add, for example, "
        '"r_source_job": "sidewall2" to this job in '
        "maincycle_config.json."
    )

def preflight(
    configuration: dict,
    config_path: Path,
) -> list[dict]:
    jobs = configuration.get(
        "jobs"
    )

    if not isinstance(jobs, list):
        raise TypeError(
            "Configuration must contain "
            "a 'jobs' list."
        )

    enabled_jobs = [
        job
        for job in jobs
        if bool(
            job.get(
                "enabled",
                True,
            )
        )
    ]

    if not enabled_jobs:
        raise RuntimeError(
            "No jobs are enabled."
        )

    names = [
        str(
            job.get(
                "name",
                "",
            )
        ).strip()
        for job in enabled_jobs
    ]

    duplicate_names = sorted(
        {
            name
            for name in names
            if names.count(name) > 1
        }
    )

    if duplicate_names:
        raise ValueError(
            "Duplicate enabled job names: "
            + ", ".join(
                duplicate_names
            )
        )

    all_errors: list[str] = []

    for job in enabled_jobs:
        all_errors.extend(
            validate_job(
                job,
                config_path.parent,
            )
        )

    for job in enabled_jobs:
        if str(
            job.get(
                "kind",
                "",
            )
        ).strip().lower() != "offset":
            continue

        try:
            job[
                "_resolved_r_source_job"
            ] = resolve_r_source_job(
                job,
                enabled_jobs,
                config_path.parent,
            )

        except Exception as error:
            all_errors.append(
                str(
                    error
                )
            )

    if all_errors:
        raise RuntimeError(
            "Main-cycle preflight failed:\n- "
            + "\n- ".join(
                all_errors
            )
        )

    return enabled_jobs


def load_module_from_path(
    module_name: str,
    script_path: Path,
):
    script_dir = str(
        script_path.parent
    )

    if script_dir not in sys.path:
        sys.path.insert(
            0,
            script_dir,
        )

    specification = (
        importlib.util.spec_from_file_location(
            module_name,
            script_path,
        )
    )

    if (
        specification is None
        or specification.loader is None
    ):
        raise ImportError(
            f"Cannot import script: "
            f"{script_path}"
        )

    module = (
        importlib.util.module_from_spec(
            specification
        )
    )

    sys.modules[
        module_name
    ] = module

    specification.loader.exec_module(
        module
    )

    return module


def set_if_present(
    module,
    name: str,
    value: Any,
) -> None:
    if hasattr(
        module,
        name,
    ):
        setattr(
            module,
            name,
            value,
        )


def apply_patch_runtime_settings(
    module,
    job: dict,
    defaults: dict | None = None,
) -> None:
    """
    Safe runtime-only optimization settings.

    These do not change crop coordinates, patch grid, threshold, model, or the
    disk patch scoring path. They only tune batch/chunk sizes and Vit_patch
    write behavior.
    """
    defaults = defaults or {}

    def pick(key: str, fallback=None):
        if key in job:
            return job[key]
        return defaults.get(key, fallback)

    image_batch_size = pick("image_batch_size")
    if image_batch_size is not None and hasattr(module, "pc"):
        value = max(1, int(image_batch_size))
        module.pc.IMAGE_BATCH_SIZE = value
        print(f"[RUNTIME] pc.IMAGE_BATCH_SIZE={value}")

    # Per-side memory_chunk takes precedence over the legacy global fallback.
    legacy_chunk = pick("memory_bank_chunk_size")
    if legacy_chunk is not None and "memory_chunk" not in job:
        value = max(1, int(legacy_chunk))
        if hasattr(module, "DINO_MEMORY_CHUNK"):
            module.DINO_MEMORY_CHUNK = value
            print(f"[RUNTIME] DINO_MEMORY_CHUNK (legacy fallback)={value}")
        if hasattr(module, "pc") and hasattr(module.pc, "MEMORY_BANK_CHUNK_SIZE"):
            module.pc.MEMORY_BANK_CHUNK_SIZE = value
    print(
        "[EFFECTIVE DINO CONFIG] "
        f"query_chunk={getattr(module, 'DINO_QUERY_CHUNK', 'N/A')} "
        f"memory_chunk={getattr(module, 'DINO_MEMORY_CHUNK', 'N/A')} "
        f"image_batch={getattr(module, 'DINO_IMAGE_BATCH_SIZE', 'N/A')} "
        f"score_batch_tiles={getattr(module, 'DINO_SCORE_BATCH_TILES', 'N/A')} "
        f"in_memory_tiles={getattr(module, 'DINO_IN_MEMORY_TILES', 'N/A')} "
        f"search_backend={getattr(module, 'DINO_SEARCH_BACKEND', 'N/A')} "
        f"witness_overlap_mode={getattr(module, 'DINO_WITNESS_OVERLAP_MODE', 'N/A')} "
        f"witness_refine_mode={getattr(module, 'DINO_WITNESS_REFINE_MODE', 'N/A')} "
        f"reuse_dino_model={getattr(module, 'DINO_REUSE_MODEL', 'N/A')} "
        f"attention_implementation={getattr(module, 'DINO_ATTENTION_IMPLEMENTATION', 'N/A')} "
        f"reuse_gemm={getattr(module, 'DINO_REUSE_SIMILARITY_BUFFER', 'N/A')}"
    )

    vit_patch_write_workers = pick("vit_patch_write_workers")
    if vit_patch_write_workers is not None and hasattr(module, "patcher"):
        value = max(1, int(vit_patch_write_workers))
        if hasattr(module.patcher, "WRITE_WORKERS"):
            module.patcher.WRITE_WORKERS = value
            print(f"[RUNTIME] Vit_patch.WRITE_WORKERS={value}")

    vit_patch_verbose = pick("vit_patch_verbose")
    if vit_patch_verbose is not None and hasattr(module, "patcher"):
        if hasattr(module.patcher, "VERBOSE"):
            value = bool(vit_patch_verbose)
            module.patcher.VERBOSE = value
            print(f"[RUNTIME] Vit_patch.VERBOSE={value}")

    progress_every = pick("patch_inference_progress_every")
    if progress_every is not None and hasattr(module, "PATCH_INFERENCE_PROGRESS_EVERY"):
        value = max(0, int(progress_every))
        module.PATCH_INFERENCE_PROGRESS_EVERY = value
        print(f"[RUNTIME] PATCH_INFERENCE_PROGRESS_EVERY={value}")


def apply_runtime_limits(
    job: dict,
    defaults: dict,
) -> None:
    cuda_devices = job.get(
        "cuda_visible_devices",
        defaults.get(
            "cuda_visible_devices",
        ),
    )

    if (
        cuda_devices is not None
        and str(cuda_devices).strip()
    ):
        os.environ[
            "CUDA_VISIBLE_DEVICES"
        ] = str(
            cuda_devices
        )

    cpu_threads = int(
        job.get(
            "cpu_threads",
            defaults.get(
                "cpu_threads_per_worker",
                1,
            ),
        )
    )

    cpu_threads = max(
        1,
        cpu_threads,
    )

    os.environ[
        "OMP_NUM_THREADS"
    ] = str(
        cpu_threads
    )

    os.environ[
        "MKL_NUM_THREADS"
    ] = str(
        cpu_threads
    )

    os.environ[
        "OPENBLAS_NUM_THREADS"
    ] = str(
        cpu_threads
    )

    # Import only after CUDA/CPU environment values are set.
    try:
        import cv2

        opencv_threads = int(
            job.get(
                "opencv_threads",
                defaults.get(
                    "opencv_threads_per_worker",
                    1,
                ),
            )
        )

        cv2.setNumThreads(
            max(
                0,
                opencv_threads,
            )
        )

    except Exception:
        pass

    try:
        import torch

        torch_threads = int(
            job.get(
                "torch_cpu_threads",
                defaults.get(
                    "torch_cpu_threads_per_worker",
                    1,
                ),
            )
        )

        torch.set_num_threads(
            max(
                1,
                torch_threads,
            )
        )

    except Exception:
        pass


def configure_sidewall_module(
    module,
    job: dict,
    config_dir: Path,
    output_root: Path,
    runtime_defaults: dict | None = None,
) -> None:
    module.RAW_INPUT = required_path(
        job,
        "raw_input",
        config_dir,
    )

    module.R_TEMPLATE_PATH = required_path(
        job,
        "r_template",
        config_dir,
    )

    module.MODEL_PATH = required_path(
        job,
        "memory_bank",
        config_dir,
    )

    module.THRESHOLD_JSON_PATH = (
        required_path(
            job,
            "threshold",
            config_dir,
        )
    )

    module.OUTPUT_ROOT = (
        output_root
    )

    optional_values = {
        "RESIZED_R_WIDTH": (
            "resize_width"
        ),
        "RESIZED_R_HEIGHT": (
            "resize_height"
        ),
        "PATCH_WIDTH": (
            "patch_width"
        ),
        "PATCH_HEIGHT": (
            "patch_height"
        ),
        "PATCH_STRIDE_X": (
            "patch_stride_x"
        ),
        "PATCH_STRIDE_Y": (
            "patch_stride_y"
        ),
        "COVER_COMPLETE_R_CROP": (
            "cover_complete"
        ),
        "R_SEARCH_X_START_RATIO": (
            "r_search_x_start_ratio"
        ),
        "R_SEARCH_X_END_RATIO": (
            "r_search_x_end_ratio"
        ),
        "R_DETECTION_METHOD": (
            "r_detection_method"
        ),
        "DEVICE": (
            "device"
        ),
        "SAVE_R_DETECTION_PREVIEW": (
            "save_r_detection_preview"
        ),
        "SAVE_RAW_R_CROP": (
            "save_raw_r_crop"
        ),
        "SAVE_RESIZED_R_CROP": (
            "save_resized_r_crop"
        ),
        "SAVE_CROPPED_DETECTION": (
            "save_cropped_detection"
        ),
        "SAVE_RESIZED_DETECTION": (
            "save_resized_detection"
        ),
        "SAVE_FULL_DETECTION": (
            "save_full_detection"
        ),
        "SAVE_PATCH_CSV": (
            "save_patch_csv"
        ),
        "SAVE_PATCH_EXCEL": (
            "save_patch_excel"
        ),
        "SAVE_DEFECTIVE_PATCH_COPIES": (
            "save_defective_patch_copies"
        ),
        "SAVE_ALL_GENERATED_PATCHES": (
            "save_all_generated_patches"
        ),
        "RESULT_JPEG_QUALITY": (
            "result_jpeg_quality"
        ),
        "RESULT_PREVIEW_SCALE": (
            "result_preview_scale"
        ),
        "PATCH_SCORING_MODE": (
            "patch_scoring_mode"
        ),
        "DINO_MODEL_NAME": (
            "dino_model_name"
        ),
        "DINO_PATCH_SIZE": (
            "dino_patch_size"
        ),
        "DINO_EMBEDDING_DIM": (
            "embedding_dim"
        ),
        "DINO_QUERY_CHUNK": (
            "query_chunk"
        ),
        "DINO_MEMORY_CHUNK": (
            "memory_chunk"
        ),
        "DINO_IN_MEMORY_TILES": (
            "in_memory_tiles"
        ),
        "DINO_IMAGE_BATCH_SIZE": (
            "image_batch_size"
        ),
        "DINO_SCORE_BATCH_TILES": (
            "score_batch_tiles"
        ),
        "DINO_PROGRESS_EVERY": (
            "progress_every"
        ),
        "DINO_SEARCH_BACKEND": (
            "search_backend"
        ),
        "DINO_REUSE_SIMILARITY_BUFFER": (
            "reuse_similarity_buffer"
        ),
        "DINO_THRESHOLD_GATE_MARGIN": ("threshold_gate_margin"),
        "DINO_WITNESS_SIZE": ("witness_size"),
        "DINO_WITNESS_MARGIN": ("witness_margin"),
        "DINO_WITNESS_AUTO_FALLBACK_MIN_FRACTION": ("witness_auto_fallback_min_fraction"),
        "DINO_WITNESS_AUTO_FALLBACK_AFTER_TILES": ("witness_auto_fallback_after_tiles"),
        "DINO_WITNESS_OVERLAP_MODE": ("witness_overlap_mode"),
        "DINO_V10_OVERLAP_SAFETY_MARGIN": ("v10_overlap_safety_margin"),
        "DINO_V10_OVERLAP_EXACT_BATCH": ("v10_overlap_exact_batch"),
        "DINO_WITNESS_REFINE_MODE": ("witness_refine_mode"),
        "DINO_WITNESS_REFINE_CHECK_CHUNKS": ("witness_refine_check_chunks"),
        "DINO_REUSE_MODEL": ("reuse_dino_model"),
        "DINO_ATTENTION_IMPLEMENTATION": ("attention_implementation"),
        "DINO_FAISS_GPU_DEVICE": ("faiss_gpu_device"),
        "DINO_FAISS_TEMP_MEMORY_MB": ("faiss_temp_memory_mb"),
        "DINO_GROUPING_RADIUS": (
            "grouping_radius"
        ),
        "DINO_BOX_MARGIN_TOKENS": (
            "box_margin_tokens"
        ),
        "DINO_TOP_K": (
            "top_k"
        ),
        "DINO_STRENGTH_RESCUE_K": (
            "strength_rescue_k"
        ),
        "SAVE_DINO_VISUALS": (
            "save_dino_visuals"
        ),
        "DRAW_SCORE_LABELS": (
            "draw_score_labels"
        ),
    }

    for module_name, job_key in (
        optional_values.items()
    ):
        if job_key in job:
            set_if_present(
                module,
                module_name,
                job[job_key],
            )

    if "good_components_csv" in job and hasattr(module, "GOOD_COMPONENTS_CSV"):
        value = job.get("good_components_csv")
        module.GOOD_COMPONENTS_CSV = (
            resolve_path(str(value), config_dir)
            if value is not None and str(value).strip()
            else None
        )

    if "r_recipe_path" in job and hasattr(module, "R_RECIPE_PATH"):
        module.R_RECIPE_PATH = resolve_path(
            str(job["r_recipe_path"]),
            config_dir,
        )

    apply_patch_runtime_settings(
        module,
        job,
        runtime_defaults,
    )


def configure_offset_module(
    module,
    job: dict,
    config_dir: Path,
    output_root: Path,
    external_r_anchors: dict,
    runtime_defaults: dict | None = None,
) -> None:
    module.INFERENCE_SIDEWALL_DIR = (
        required_path(
            job,
            "reference_sidewall_input",
            config_dir,
        )
    )

    # Generic variable name retained by tread/inner/bead scripts.
    module.INFERENCE_TREAD_DIR = (
        required_path(
            job,
            "target_input",
            config_dir,
        )
    )

    module.MODEL_PATH = required_path(
        job,
        "memory_bank",
        config_dir,
    )

    module.THRESHOLD_JSON_PATH = (
        required_path(
            job,
            "threshold",
            config_dir,
        )
    )

    module.CALIBRATION_JSON_PATH = (
        required_path(
            job,
            "calibration",
            config_dir,
        )
    )

    module.OUTPUT_ROOT = (
        output_root
    )

    module.EXTERNAL_R_ANCHORS = {
        str(
            key
        ): {
            "R1_top_y": int(
                value[
                    "R1_top_y"
                ]
            ),
            "R2_top_y": int(
                value[
                    "R2_top_y"
                ]
            ),
            "one_rev_height": int(
                value.get(
                    "one_rev_height",
                    int(
                        value[
                            "R2_top_y"
                        ]
                    )
                    - int(
                        value[
                            "R1_top_y"
                        ]
                    ),
                )
            ),
        }
        for key, value
        in external_r_anchors.items()
    }

    module.R_SOURCE_JOB_NAME = str(
        job[
            "_resolved_r_source_job"
        ]
    )

    optional_values = {
        "RESIZE_WIDTH": (
            "resize_width"
        ),
        "RESIZE_HEIGHT": (
            "resize_height"
        ),
        "PATCH_WIDTH": (
            "patch_width"
        ),
        "PATCH_HEIGHT": (
            "patch_height"
        ),
        "PATCH_STRIDE_X": (
            "patch_stride_x"
        ),
        "PATCH_STRIDE_Y": (
            "patch_stride_y"
        ),
        "COVER_COMPLETE": (
            "cover_complete"
        ),
        "SAVE_RESIZED_CROP": (
            "save_resized_crop"
        ),
        "SAVE_CROPPED_DETECTION": (
            "save_cropped_detection"
        ),
        "SAVE_RESIZED_DETECTION": (
            "save_resized_detection"
        ),
        "SAVE_FULL_DETECTION": (
            "save_full_detection"
        ),
        "SAVE_PATCH_CSV": (
            "save_patch_csv"
        ),
        "SAVE_PATCH_EXCEL": (
            "save_patch_excel"
        ),
        "SAVE_DEFECTIVE_PATCH_COPIES": (
            "save_defective_patch_copies"
        ),
        "SAVE_ALL_GENERATED_PATCHES": (
            "save_all_generated_patches"
        ),
        "RESULT_JPEG_QUALITY": (
            "result_jpeg_quality"
        ),
        "RESULT_PREVIEW_SCALE": (
            "result_preview_scale"
        ),
        "PATCH_SCORING_MODE": (
            "patch_scoring_mode"
        ),
        "DINO_MODEL_NAME": (
            "dino_model_name"
        ),
        "DINO_PATCH_SIZE": (
            "dino_patch_size"
        ),
        "DINO_EMBEDDING_DIM": (
            "embedding_dim"
        ),
        "DINO_QUERY_CHUNK": (
            "query_chunk"
        ),
        "DINO_MEMORY_CHUNK": (
            "memory_chunk"
        ),
        "DINO_IN_MEMORY_TILES": (
            "in_memory_tiles"
        ),
        "DINO_IMAGE_BATCH_SIZE": (
            "image_batch_size"
        ),
        "DINO_SCORE_BATCH_TILES": (
            "score_batch_tiles"
        ),
        "DINO_PROGRESS_EVERY": (
            "progress_every"
        ),
        "DINO_SEARCH_BACKEND": (
            "search_backend"
        ),
        "DINO_REUSE_SIMILARITY_BUFFER": (
            "reuse_similarity_buffer"
        ),
        "DINO_THRESHOLD_GATE_MARGIN": ("threshold_gate_margin"),
        "DINO_WITNESS_SIZE": ("witness_size"),
        "DINO_WITNESS_MARGIN": ("witness_margin"),
        "DINO_WITNESS_AUTO_FALLBACK_MIN_FRACTION": ("witness_auto_fallback_min_fraction"),
        "DINO_WITNESS_AUTO_FALLBACK_AFTER_TILES": ("witness_auto_fallback_after_tiles"),
        "DINO_WITNESS_OVERLAP_MODE": ("witness_overlap_mode"),
        "DINO_V10_OVERLAP_SAFETY_MARGIN": ("v10_overlap_safety_margin"),
        "DINO_V10_OVERLAP_EXACT_BATCH": ("v10_overlap_exact_batch"),
        "DINO_WITNESS_REFINE_MODE": ("witness_refine_mode"),
        "DINO_WITNESS_REFINE_CHECK_CHUNKS": ("witness_refine_check_chunks"),
        "DINO_REUSE_MODEL": ("reuse_dino_model"),
        "DINO_ATTENTION_IMPLEMENTATION": ("attention_implementation"),
        "DINO_FAISS_GPU_DEVICE": ("faiss_gpu_device"),
        "DINO_FAISS_TEMP_MEMORY_MB": ("faiss_temp_memory_mb"),
        "DINO_GROUPING_RADIUS": (
            "grouping_radius"
        ),
        "DINO_BOX_MARGIN_TOKENS": (
            "box_margin_tokens"
        ),
        "DINO_TOP_K": (
            "top_k"
        ),
        "DINO_STRENGTH_RESCUE_K": (
            "strength_rescue_k"
        ),
        "SAVE_DINO_VISUALS": (
            "save_dino_visuals"
        ),
        "DRAW_SCORE_LABELS": (
            "draw_score_labels"
        ),
    }

    for module_name, job_key in (
        optional_values.items()
    ):
        if job_key in job:
            set_if_present(
                module,
                module_name,
                job[job_key],
            )

    if "good_components_csv" in job and hasattr(module, "GOOD_COMPONENTS_CSV"):
        value = job.get("good_components_csv")
        module.GOOD_COMPONENTS_CSV = (
            resolve_path(str(value), config_dir)
            if value is not None and str(value).strip()
            else None
        )

    apply_patch_runtime_settings(
        module,
        job,
        runtime_defaults,
    )

def _load_timing_payload(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except Exception as error:
        return {
            "path": str(path),
            "error": str(error),
            "seconds": {},
            "percentage_of_total": {},
        }

    if isinstance(payload, dict) and isinstance(payload.get("seconds"), dict):
        seconds = payload.get("seconds", {})
        percentages = payload.get("percentage_of_total", {})
    elif isinstance(payload, dict):
        seconds = {
            key: float(value)
            for key, value in payload.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        percentages = {}
    else:
        seconds = {}
        percentages = {}

    return {
        "path": str(path),
        "seconds": seconds,
        "percentage_of_total": percentages,
    }


def read_job_summaries(
    output_root: Path,
) -> dict:
    summary_files = sorted(
        output_root.rglob("inference_summary.json")
    )

    successful_items = 0
    failed_items = 0
    defective_items = 0
    total_defective_patches = 0
    summaries: list[dict] = []

    for summary_path in summary_files:
        try:
            with summary_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except Exception as error:
            failed_items += 1
            summaries.append(
                {
                    "summary_file": str(summary_path),
                    "status": "unreadable",
                    "error": str(error),
                }
            )
            continue

        status = str(payload.get("status", "unknown")).lower()
        defective_patch_count = int(
            payload.get("defective_patch_count", 0) or 0
        )

        if status == "success":
            successful_items += 1
        else:
            failed_items += 1

        if defective_patch_count > 0:
            defective_items += 1

        total_defective_patches += defective_patch_count

        r_anchor = payload.get(
            "R_anchor"
        )

        if not isinstance(
            r_anchor,
            dict,
        ):
            r1 = payload.get(
                "R_crop_y_start",
                payload.get(
                    "R1_top_y"
                ),
            )

            r2 = payload.get(
                "R_crop_y_end_exclusive",
                payload.get(
                    "R2_top_y"
                ),
            )

            if (
                r1 is not None
                and r2 is not None
            ):
                r_anchor = {
                    "R1_top_y": int(
                        r1
                    ),
                    "R2_top_y": int(
                        r2
                    ),
                    "one_rev_height": int(
                        int(
                            r2
                        )
                        - int(
                            r1
                        )
                    ),
                }

        raw_image = payload.get(
            "raw_image"
        )

        cycle_key = payload.get(
            "cycle_key"
        )

        if (
            not cycle_key
            and raw_image
        ):
            cycle_key = Path(
                str(
                    raw_image
                )
            ).stem

        summaries.append(
            {
                "summary_file": str(summary_path),
                "status": status,
                "defective_patch_count": defective_patch_count,
                "threshold": payload.get("threshold"),
                "raw_image": raw_image,
                "sidewall_image": payload.get("sidewall_image"),
                "target_image": payload.get(
                    "target_image", payload.get("tread_image")
                ),
                "cycle_key": cycle_key,
                "R_anchor": r_anchor,
            }
        )

    pipeline_timing_files = sorted(
        output_root.rglob("pipeline_timing.json")
    )
    item_timing_files = sorted(
        list(output_root.rglob("timing_breakdown.json"))
        + list(output_root.rglob("cycle_time.json"))
    )

    pipeline_timings = [
        _load_timing_payload(path) for path in pipeline_timing_files
    ]
    item_timings = [
        _load_timing_payload(path) for path in item_timing_files
    ]

    return {
        "summary_file_count": len(summary_files),
        "successful_item_count": successful_items,
        "failed_item_count": failed_items,
        "defective_item_count": defective_items,
        "total_defective_patch_count": total_defective_patches,
        "has_defect": total_defective_patches > 0,
        "summaries": summaries,
        "pipeline_timings": pipeline_timings,
        "item_timings": item_timings,
    }

def extract_r_anchors_from_result(
    result: dict,
) -> dict[str, dict]:
    anchors: dict[str, dict] = {}

    for summary in result.get(
        "summaries",
        [],
    ):
        if str(
            summary.get(
                "status",
                "",
            )
        ).lower() != "success":
            continue

        anchor = summary.get(
            "R_anchor"
        )

        if not isinstance(
            anchor,
            dict,
        ):
            continue

        if (
            "R1_top_y" not in anchor
            or "R2_top_y" not in anchor
        ):
            continue

        r1 = int(
            anchor[
                "R1_top_y"
            ]
        )

        r2 = int(
            anchor[
                "R2_top_y"
            ]
        )

        if r2 <= r1:
            continue

        cycle_key = str(
            summary.get(
                "cycle_key",
                "",
            )
        ).strip()

        if not cycle_key:
            raw_image = summary.get(
                "raw_image"
            )

            if raw_image:
                cycle_key = Path(
                    str(
                        raw_image
                    )
                ).stem

        if not cycle_key:
            continue

        anchors[
            cycle_key
        ] = {
            "R1_top_y": r1,
            "R2_top_y": r2,
            "one_rev_height": int(
                anchor.get(
                    "one_rev_height",
                    r2 - r1,
                )
            ),
        }

    if not anchors:
        raise RuntimeError(
            "No valid R coordinates were produced by "
            f"{result.get('name', 'sidewall')}."
        )

    if len(anchors) == 1:
        anchors[
            "__default__"
        ] = next(
            iter(
                anchors.values()
            )
        )

    return anchors

def run_one_job(
    job: dict,
    config_dir_text: str,
    cycle_output_text: str,
    runtime_defaults: dict,
    submitted_epoch: float,
    external_r_anchors: dict | None = None,
) -> dict:
    """Top-level worker function required by Windows multiprocessing spawn."""
    worker_enter_epoch = time.time()
    wall_start = time.perf_counter()
    worker_times: dict[str, float] = {
        "queue_and_process_startup": max(
            0.0, worker_enter_epoch - submitted_epoch
        )
    }

    config_dir = Path(config_dir_text)
    cycle_output = Path(cycle_output_text)
    job_name = safe_name(str(job["name"]))

    stage_start = time.perf_counter()
    job_output = cycle_output / job_name
    job_output.mkdir(parents=True, exist_ok=True)
    log_path = job_output / "worker.log"
    worker_times["worker_output_setup"] = time.perf_counter() - stage_start

    started_at = now_text()
    result = {
    "name": job_name,
    "kind": str(job["kind"]),
    "status": "failed",
    "started_at": started_at,
    "output_root": str(job_output),
    "log_file": str(log_path),

    # Real production image/pair cycle time.
    # This excludes imports, model load and startup.
    "cycle_seconds": 0.0,

    # Debug-only total worker time.
    # This includes imports, runtime setup and model load.
    "worker_elapsed_seconds": 0.0,
    }

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        with (
            contextlib.redirect_stdout(log_file),
            contextlib.redirect_stderr(log_file),
        ):
            try:
                print("=" * 80)
                print(f"MAIN CYCLE JOB: {job_name}")
                print(f"Started: {started_at}")
                print("=" * 80)

                stage_start = time.perf_counter()
                apply_runtime_limits(job, runtime_defaults)
                worker_times["runtime_setup"] = (
                    time.perf_counter() - stage_start
                )

                stage_start = time.perf_counter()
                script_path = required_path(job, "script", config_dir)
                worker_times["script_path_resolution"] = (
                    time.perf_counter() - stage_start
                )

                module_name = (
                    "apollo_maincycle_"
                    + job_name
                    + "_"
                    + str(os.getpid())
                )

                stage_start = time.perf_counter()
                module = load_module_from_path(module_name, script_path)
                worker_times["module_import"] = (
                    time.perf_counter() - stage_start
                )

                kind = str(job["kind"]).lower()
                stage_start = time.perf_counter()
                if kind == "sidewall":
                    configure_sidewall_module(
                        module,
                        job,
                        config_dir,
                        job_output,
                        runtime_defaults,
                    )
                elif kind == "offset":
                    if not isinstance(
                        external_r_anchors,
                        dict,
                    ):
                        raise RuntimeError(
                            f"{job_name}: no shared R coordinates "
                            "were supplied."
                        )

                    configure_offset_module(
                        module,
                        job,
                        config_dir,
                        job_output,
                        external_r_anchors,
                        runtime_defaults,
                    )
                else:
                    raise ValueError(f"Unsupported job kind: {kind}")
                worker_times["module_configuration"] = (
                    time.perf_counter() - stage_start
                )

                print(f"Script: {script_path}")
                print(f"Output: {job_output}")
                print(f"PID: {os.getpid()}")

                stage_start = time.perf_counter()
                module.main()
                worker_times["module_main"] = (
                    time.perf_counter() - stage_start
                )

                stage_start = time.perf_counter()
                aggregate = read_job_summaries(job_output)
                worker_times["summary_and_timing_scan"] = (
                    time.perf_counter() - stage_start
                )
                result.update(aggregate)

                result["cycle_seconds"] = (
                    get_job_cycle_seconds(
                        result
                    )
                )

                if aggregate["summary_file_count"] == 0:
                    result["status"] = "completed_no_summaries"
                elif aggregate["failed_item_count"] > 0:
                    result["status"] = "completed_with_failures"
                else:
                    result["status"] = "success"

            except Exception as error:
                print("\nWORKER FAILED")
                traceback.print_exc()
                result.update(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )

    worker_times["worker_total"] = (
    time.perf_counter()
    - wall_start
    )

    result["finished_at"] = now_text()

    # Keep this only for debug/profiling.
    result["worker_elapsed_seconds"] = float(
        worker_times["worker_total"]
    )

    # Keep old key for backward compatibility, but do not use it as cycle time.
    result["elapsed_seconds"] = float(
        worker_times["worker_total"]
    )

    # The actual production cycle time must come from item timing JSON.
    # If the job failed before item timing was written, it remains 0.
    result["cycle_seconds"] = float(
        result.get(
            "cycle_seconds",
            0.0,
        )
    )

    result["worker_times"] = worker_times

    result_path = job_output / "maincycle_job_result.json"
    result["job_result_file"] = str(result_path)

    with result_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return result

def tail_text_file(
    path_value: str | None,
    line_count: int = 25,
) -> list[str]:
    if not path_value:
        return []

    path = Path(path_value)

    if not path.is_file():
        return []

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file:
            lines = file.readlines()

        return [
            line.rstrip("\n")
            for line in lines[-line_count:]
        ]

    except Exception as error:
        return [
            f"Unable to read worker log: {error}"
        ]


def print_failed_job_details(
    result: dict,
) -> None:
    print(
        f"  Error type : "
        f"{result.get('error_type', 'unknown')}"
    )

    print(
        f"  Error      : "
        f"{result.get('error', 'See worker log')}"
    )

    print(
        f"  Worker log : "
        f"{result.get('log_file', 'unknown')}"
    )

    log_tail = tail_text_file(
        result.get("log_file"),
        line_count=25,
    )

    if log_tail:
        print("  Log tail:")

        for line in log_tail:
            print(
                f"    {line}"
            )


def validate_windows_output_root(
    output_root: Path,
) -> None:
    """
    OpenCV and several downstream file writers are unreliable near the
    traditional Windows MAX_PATH boundary. Keep the main-cycle output root
    short because image/pair folders and patch filenames are added below it.
    """
    if os.name != "nt":
        return

    output_text = str(
        output_root
    )

    if len(output_text) > 90:
        raise RuntimeError(
            "The configured output_root is too long for a reliable "
            "Windows/OpenCV pipeline.\n"
            f"Length: {len(output_text)} characters\n"
            f"Path: {output_text}\n\n"
            "Use a short path in maincycle_config.json, for example:\n"
            '  "output_root": "C:/ApolloCycles"'
        )


def make_dependency_skipped_result(
    job: dict,
    cycle_output: Path,
    source_job_name: str,
    source_result: dict | None,
) -> dict:
    job_name = safe_name(
        str(
            job[
                "name"
            ]
        )
    )

    job_output = (
        cycle_output
        / job_name
    )

    job_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        job_output
        / "worker.log"
    )

    reason = (
        f"Skipped because R-coordinate source job "
        f"'{source_job_name}' did not complete successfully."
    )

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            reason
            + "\n"
        )

        if source_result:
            file.write(
                "Source status: "
                f"{source_result.get('status')}\n"
            )

            if source_result.get(
                "error"
            ):
                file.write(
                    "Source error: "
                    f"{source_result.get('error')}\n"
                )

    result = {
        "name": job_name,
        "kind": str(
            job.get(
                "kind",
                "offset",
            )
        ),
        "status": (
            "skipped_dependency_failed"
        ),
        "started_at": now_text(),
        "finished_at": now_text(),
        "elapsed_seconds": 0.0,
        "output_root": str(
            job_output
        ),
        "log_file": str(
            log_path
        ),
        "error_type": (
            "DependencyError"
        ),
        "error": reason,
        "summary_file_count": 0,
        "successful_item_count": 0,
        "failed_item_count": 1,
        "defective_item_count": 0,
        "total_defective_patch_count": 0,
        "has_defect": False,
        "summaries": [],
        "pipeline_timings": [],
        "item_timings": [],
        "worker_times": {
            "worker_total": 0.0,
        "cycle_seconds": 0.0,
        "worker_elapsed_seconds": 0.0,
        },
    }

    result_path = (
        job_output
        / "maincycle_job_result.json"
    )

    result[
        "job_result_file"
    ] = str(
        result_path
    )

    with result_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
        )

    return result

def get_item_cycle_seconds(
    timing_payload: dict,
) -> float:
    """
    Return only real image/pair processing time.

    This excludes:
      - process startup
      - module import
      - model loading
      - threshold/calibration/template loading
      - pair discovery
    """
    seconds = timing_payload.get(
        "seconds",
        {},
    )

    if not isinstance(
        seconds,
        dict,
    ):
        return 0.0

    preferred_keys = (
        "wall_clock_cycle_time",   # sidewall image timing
        "pair_total",              # tread/inner/bead pair timing
        "cycle_time",              # fallback sidewall timing
    )

    for key in preferred_keys:
        if key in seconds:
            return float(
                seconds[key]
            )

    return 0.0


def get_job_cycle_seconds(
    result: dict,
) -> float:
    """
    Sum image/pair cycle times for one side.
    Usually each side has one image/pair, but this also works
    if multiple images/pairs are processed.
    """
    item_timings = result.get(
        "item_timings",
        [],
    )

    if not isinstance(
        item_timings,
        list,
    ):
        return 0.0

    return sum(
        get_item_cycle_seconds(
            timing
        )
        for timing in item_timings
    )


def estimate_phase_cycle_seconds(
    jobs: list[dict],
    result_by_name: dict[str, dict],
    worker_count: int,
) -> float:
    """
    Estimate production cycle duration for one phase using only
    image/pair processing times and the current worker count.
    """
    durations = []

    for job in jobs:
        name = str(
            job["name"]
        )

        result = result_by_name.get(
            name,
            {},
        )

        durations.append(
            float(
                result.get(
                    "cycle_seconds",
                    0.0,
                )
            )
        )

    if not durations:
        return 0.0

    active_worker_count = max(
        1,
        min(
            int(worker_count),
            len(durations),
        ),
    )

    worker_slots = [
        0.0
        for _ in range(
            active_worker_count
        )
    ]

    for duration in durations:
        slot_index = min(
            range(
                active_worker_count
            ),
            key=lambda index: worker_slots[index],
        )

        worker_slots[
            slot_index
        ] += duration

    return max(
        worker_slots
    )


def estimate_cycle_seconds_excluding_startup(
    enabled_jobs: list[dict],
    results: list[dict],
    worker_count: int,
) -> float:
    """
    Five-side production cycle time:

      Phase 1: sidewall1 + sidewall2 image processing
      Phase 2: tread + inner + bead image/pair processing

    Excludes imports, model loading, threshold loading, etc.
    """
    result_by_name = {
        str(
            result.get(
                "name"
            )
        ): result
        for result in results
    }

    sidewall_jobs = [
        job
        for job in enabled_jobs
        if str(
            job.get(
                "kind",
                "",
            )
        ).lower()
        == "sidewall"
    ]

    offset_jobs = [
        job
        for job in enabled_jobs
        if str(
            job.get(
                "kind",
                "",
            )
        ).lower()
        == "offset"
    ]

    sidewall_phase_seconds = (
        estimate_phase_cycle_seconds(
            sidewall_jobs,
            result_by_name,
            worker_count,
        )
    )

    offset_phase_seconds = (
        estimate_phase_cycle_seconds(
            offset_jobs,
            result_by_name,
            worker_count,
        )
    )

    return (
        sidewall_phase_seconds
        + offset_phase_seconds
    )

def write_cycle_reports(
    cycle_output: Path,
    configuration: dict,
    enabled_jobs: list[dict],
    results: list[dict],
    cycle_start_text: str,
    cycle_elapsed: float,
    maximum_workers: int,
) -> dict:
    successful_jobs = [
        item for item in results if item.get("status") == "success"
    ]
    problem_jobs = [
        item for item in results if item.get("status") != "success"
    ]

    all_jobs_successful = len(problem_jobs) == 0
    tyre_has_defect = all_jobs_successful and any(
        bool(item.get("has_defect", False)) for item in results
    )

    if not all_jobs_successful:
        tyre_result = "UNKNOWN_INCOMPLETE"
    elif tyre_has_defect:
        tyre_result = "DEFECT"
    else:
        tyre_result = "GOOD"
    
    cycle_seconds_excluding_startup = (
        estimate_cycle_seconds_excluding_startup(
            enabled_jobs=enabled_jobs,
            results=results,
            worker_count=maximum_workers,
        )
    )

    summary = {
        "cycle_name": configuration.get(
            "cycle_name", "apollo_five_side_cycle"
        ),
        "cycle_start": cycle_start_text,
        "cycle_end": now_text(),
        # Actual Python run time. Includes imports, process startup and model loading.
        "actual_run_wall_seconds_including_startup": float(
            cycle_elapsed
        ),

        # Production inspection cycle time. Excludes imports, model loading and setup.
        "cycle_seconds_excluding_startup": float(
            cycle_seconds_excluding_startup
        ),
        "enabled_job_count": len(results),
        "successful_job_count": len(successful_jobs),
        "problem_job_count": len(problem_jobs),
        "all_sides_completed_successfully": all_jobs_successful,
        "tyre_result": tyre_result,
        "tyre_has_defect": tyre_has_defect,
        "side_results": results,
    }

    summary_path = cycle_output / "maincycle_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    csv_path = cycle_output / "maincycle_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "side",
                "kind",
                "status",
                # Use this as actual production cycle time.
                "cycle_seconds_excluding_startup",

                # Debug only.
                "worker_elapsed_seconds_including_startup",

                # Backward compatibility.
                "elapsed_seconds_old_worker_total",

                "queue_and_process_startup",
                "runtime_setup",
                "module_import",
                "module_configuration",
                "module_main",
                "summary_and_timing_scan",
                "summary_file_count",
                "successful_item_count",
                "failed_item_count",
                "defective_item_count",
                "defective_patch_count",
                "has_defect",
                "output_root",
                "log_file",
                "error",
            ]
        )

        for result in results:
            worker = result.get("worker_times", {})
            writer.writerow(
                [
                    result.get("name"),
                    result.get("kind"),
                    result.get("status"),
                    f"{float(result.get('cycle_seconds', 0.0)):.4f}",
                    f"{float(result.get('worker_elapsed_seconds', result.get('elapsed_seconds', 0.0))):.4f}",
                    f"{float(result.get('elapsed_seconds', 0.0)):.4f}",
                    f"{float(worker.get('queue_and_process_startup', 0.0)):.4f}",
                    f"{float(worker.get('runtime_setup', 0.0)):.4f}",
                    f"{float(worker.get('module_import', 0.0)):.4f}",
                    f"{float(worker.get('module_configuration', 0.0)):.4f}",
                    f"{float(worker.get('module_main', 0.0)):.4f}",
                    f"{float(worker.get('summary_and_timing_scan', 0.0)):.4f}",
                    result.get("summary_file_count", 0),
                    result.get("successful_item_count", 0),
                    result.get("failed_item_count", 0),
                    result.get("defective_item_count", 0),
                    result.get("total_defective_patch_count", 0),
                    result.get("has_defect", False),
                    result.get("output_root"),
                    result.get("log_file"),
                    result.get("error", ""),
                ]
            )

    timing_csv_path = cycle_output / "maincycle_timing_breakdown.csv"
    with timing_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "side",
                "scope",
                "source_file",
                "stage",
                "seconds",
                "percentage_of_scope",
            ]
        )

        for result in results:
            side = result.get("name")
            cycle_seconds = float(
                result.get(
                    "cycle_seconds",
                    0.0,
                )
            )

            writer.writerow(
                [
                    side,
                    "cycle",
                    result.get(
                        "job_result_file",
                        "",
                    ),
                    "cycle_total_excluding_startup",
                    f"{cycle_seconds:.6f}",
                    "100.0000" if cycle_seconds > 0.0 else "0.0000",
                ]
            )
            worker_times = result.get("worker_times", {})
            worker_total = float(worker_times.get("worker_total", 0.0))
            for stage, seconds in worker_times.items():
                seconds = float(seconds)
                percentage = (
                    seconds / worker_total * 100.0
                    if worker_total > 0.0
                    else 0.0
                )
                writer.writerow(
                    [side, "worker", result.get("job_result_file", ""), stage,
                     f"{seconds:.6f}", f"{percentage:.4f}"]
                )

            for timing in result.get("pipeline_timings", []):
                percentages = timing.get("percentage_of_total", {})
                for stage, seconds in timing.get("seconds", {}).items():
                    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
                        continue
                    writer.writerow(
                        [
                            side,
                            "pipeline",
                            timing.get("path", ""),
                            stage,
                            f"{float(seconds):.6f}",
                            f"{float(percentages.get(stage, 0.0)):.4f}",
                        ]
                    )

            for timing in result.get("item_timings", []):
                percentages = timing.get("percentage_of_total", {})
                for stage, seconds in timing.get("seconds", {}).items():
                    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
                        continue
                    writer.writerow(
                        [
                            side,
                            "image_or_pair",
                            timing.get("path", ""),
                            stage,
                            f"{float(seconds):.6f}",
                            f"{float(percentages.get(stage, 0.0)):.4f}",
                        ]
                    )

    summary["summary_json"] = str(summary_path)
    summary["summary_csv"] = str(csv_path)
    summary["timing_breakdown_csv"] = str(timing_csv_path)
    return summary

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run five DINOv2 side "
            "pipelines in parallel."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "maincycle_config.json"
        ),
        help=(
            "Path to main-cycle JSON "
            "configuration."
        ),
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Validate paths and settings "
            "without running inference."
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Override max_parallel_workers "
            "from the JSON."
        ),
    )

    arguments = parser.parse_args()

    config_path = arguments.config.resolve()
    configuration = load_json(
        config_path
    )

    resize_profile_summary = apply_sku_resize_profile_to_jobs(
        configuration,
        config_path.parent,
    )

    enabled_jobs = preflight(
        configuration,
        config_path,
    )

    print("=" * 80)
    print("APOLLO FIVE-SIDE DINOV2 MAIN CYCLE")
    print("=" * 80)
    print(
        f"Configuration : {config_path}"
    )
    print(
        f"Enabled jobs  : "
        f"{len(enabled_jobs)}"
    )

    if resize_profile_summary is not None:
        print(
            f"Resize JSON   : "
            f"{resize_profile_summary['path']}"
        )
        print(
            f"Active SKU    : "
            f"{resize_profile_summary.get('sku') or '<not set>'}"
        )
        for resize_job_name, resize_payload in resize_profile_summary["jobs"].items():
            print(
                "  resize "
                f"{resize_job_name}: "
                f"{resize_payload['side']} -> "
                f"{resize_payload['resize_width']}x"
                f"{resize_payload['resize_height']}"
            )

    for job in enabled_jobs:
        print(
            f"  - {job['name']} "
            f"({job['kind']})"
        )

    if arguments.preflight_only:
        print(
            "\nPreflight completed successfully."
        )

        return 0

    configured_output = str(
        configuration.get(
            "output_root",
            "maincycle_output",
        )
    )

    base_output = resolve_path(
        configured_output,
        config_path.parent,
    )

    validate_windows_output_root(
        base_output
    )

    cycle_id = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    cycle_output = (
        base_output
        / f"c_{cycle_id}"
    )

    cycle_output.mkdir(
        parents=True,
        exist_ok=False,
    )

    maximum_workers = (
        arguments.workers
        if arguments.workers
        is not None
        else int(
            configuration.get(
                "max_parallel_workers",
                len(enabled_jobs),
            )
        )
    )

    maximum_workers = max(
        1,
        min(
            maximum_workers,
            len(enabled_jobs),
        ),
    )

    runtime_defaults = {
        "cuda_visible_devices": (
            configuration.get(
                "cuda_visible_devices"
            )
        ),
        "cpu_threads_per_worker": int(
            configuration.get(
                "cpu_threads_per_worker",
                1,
            )
        ),
        "opencv_threads_per_worker": int(
            configuration.get(
                "opencv_threads_per_worker",
                1,
            )
        ),
        "torch_cpu_threads_per_worker": int(
            configuration.get(
                "torch_cpu_threads_per_worker",
                1,
            )
        ),
        "image_batch_size": configuration.get(
            "image_batch_size"
        ),
        "memory_bank_chunk_size": configuration.get(
            "memory_bank_chunk_size"
        ),
        "vit_patch_write_workers": configuration.get(
            "vit_patch_write_workers"
        ),
        "vit_patch_verbose": configuration.get(
            "vit_patch_verbose",
            False,
        ),
        "patch_inference_progress_every": configuration.get(
            "patch_inference_progress_every"
        ),
    }

    print(
        f"Parallel workers: "
        f"{maximum_workers}"
    )
    print(
        f"Cycle output    : "
        f"{cycle_output}"
    )
    print(
        "\nEach side writes live details "
        "to its own worker.log."
    )

    cycle_start_text = now_text()
    cycle_start = time.perf_counter()

    multiprocessing_context = (
        multiprocessing.get_context(
            "spawn"
        )
    )

    results: list[dict] = []
    result_by_name: dict[str, dict] = {}

    sidewall_jobs = [
        job
        for job in enabled_jobs
        if str(
            job.get(
                "kind",
                "",
            )
        ).strip().lower()
        == "sidewall"
    ]

    offset_jobs = [
        job
        for job in enabled_jobs
        if str(
            job.get(
                "kind",
                "",
            )
        ).strip().lower()
        == "offset"
    ]

    r_anchors_by_sidewall: dict[
        str,
        dict,
    ] = {}

    with ProcessPoolExecutor(
        max_workers=maximum_workers,
        mp_context=multiprocessing_context,
    ) as executor:
        print(
            "\nPHASE 1: Sidewall R detection "
            "and sidewall DINOv2"
        )

        future_to_job = {}

        for job in sidewall_jobs:
            submitted_epoch = (
                time.time()
            )

            future = executor.submit(
                run_one_job,
                job,
                str(
                    config_path.parent
                ),
                str(
                    cycle_output
                ),
                runtime_defaults,
                submitted_epoch,
                None,
            )

            future_to_job[
                future
            ] = job

        for future in as_completed(
            future_to_job
        ):
            job = future_to_job[
                future
            ]

            job_name = str(
                job[
                    "name"
                ]
            )

            try:
                result = future.result()

            except Exception as error:
                result = {
                    "name": job_name,
                    "kind": job.get(
                        "kind"
                    ),
                    "status": (
                        "worker_crashed"
                    ),
                    "error_type": (
                        type(
                            error
                        ).__name__
                    ),
                    "error": str(
                        error
                    ),
                    "elapsed_seconds": 0.0,
                    "has_defect": False,
                    "cycle_seconds": 0.0,
                    "worker_elapsed_seconds": 0.0,
                }

            results.append(
                result
            )

            result_by_name[
                job_name
            ] = result

            print(
                f"[{now_text()}] "
                f"{job_name}: "
                f"{result.get('status')} "
                f"(cycle={float(result.get('cycle_seconds', 0.0)):.2f}s, "
                f"worker={float(result.get('worker_elapsed_seconds', result.get('elapsed_seconds', 0.0))):.2f}s)"
            )

            if result.get(
                "status"
            ) != "success":
                print_failed_job_details(
                    result
                )

        for job in sidewall_jobs:
            job_name = str(
                job[
                    "name"
                ]
            )

            source_result = (
                result_by_name.get(
                    job_name
                )
            )

            if (
                source_result
                and source_result.get(
                    "status"
                )
                == "success"
            ):
                try:
                    r_anchors_by_sidewall[
                        job_name
                    ] = (
                        extract_r_anchors_from_result(
                            source_result
                        )
                    )

                    print(
                        f"{job_name}: shared "
                        f"{len(r_anchors_by_sidewall[job_name])} "
                        "R-anchor key(s)."
                    )

                except Exception as error:
                    source_result[
                        "status"
                    ] = (
                        "completed_without_r_anchor"
                    )

                    source_result[
                        "error_type"
                    ] = (
                        type(
                            error
                        ).__name__
                    )

                    source_result[
                        "error"
                    ] = str(
                        error
                    )

        print(
            "\nPHASE 2: Tread, Inner and Bead "
            "reuse sidewall R coordinates"
        )

        future_to_job = {}

        for job in offset_jobs:
            source_job_name = str(
                job[
                    "_resolved_r_source_job"
                ]
            )

            source_result = (
                result_by_name.get(
                    source_job_name
                )
            )

            source_anchors = (
                r_anchors_by_sidewall.get(
                    source_job_name
                )
            )

            if (
                not source_result
                or source_result.get(
                    "status"
                )
                != "success"
                or not source_anchors
            ):
                skipped_result = (
                    make_dependency_skipped_result(
                        job,
                        cycle_output,
                        source_job_name,
                        source_result,
                    )
                )

                results.append(
                    skipped_result
                )

                result_by_name[
                    str(
                        job[
                            "name"
                        ]
                    )
                ] = skipped_result

                print(
                    f"[{now_text()}] "
                    f"{job['name']}: "
                    "skipped_dependency_failed"
                )

                continue

            submitted_epoch = (
                time.time()
            )

            future = executor.submit(
                run_one_job,
                job,
                str(
                    config_path.parent
                ),
                str(
                    cycle_output
                ),
                runtime_defaults,
                submitted_epoch,
                source_anchors,
            )

            future_to_job[
                future
            ] = job

        for future in as_completed(
            future_to_job
        ):
            job = future_to_job[
                future
            ]

            job_name = str(
                job[
                    "name"
                ]
            )

            try:
                result = future.result()

            except Exception as error:
                result = {
                    "name": job_name,
                    "kind": job.get(
                        "kind"
                    ),
                    "status": (
                        "worker_crashed"
                    ),
                    "error_type": (
                        type(
                            error
                        ).__name__
                    ),
                    "error": str(
                        error
                    ),
                    "elapsed_seconds": 0.0,
                    "has_defect": False,
                    "cycle_seconds": 0.0,
                    "worker_elapsed_seconds": 0.0,

                }

            results.append(
                result
            )

            result_by_name[
                job_name
            ] = result

            print(
                f"[{now_text()}] "
                f"{job_name}: "
                f"{result.get('status')} "
                f"(cycle={float(result.get('cycle_seconds', 0.0)):.2f}s, "
                f"worker={float(result.get('worker_elapsed_seconds', result.get('elapsed_seconds', 0.0))):.2f}s)"
            )

            if result.get(
                "status"
            ) != "success":
                print_failed_job_details(
                    result
                )

    job_order = {
        str(job["name"]): index
        for index, job in enumerate(
            enabled_jobs
        )
    }

    results.sort(
        key=lambda item: job_order.get(
            str(
                item.get(
                    "name"
                )
            ),
            999,
        )
    )

    cycle_elapsed = (
        time.perf_counter()
        - cycle_start
    )

    summary = write_cycle_reports(
    cycle_output=cycle_output,
    configuration=configuration,
    enabled_jobs=enabled_jobs,
    results=results,
    cycle_start_text=cycle_start_text,
    cycle_elapsed=cycle_elapsed,
    maximum_workers=maximum_workers,
    )
    print("\n" + "=" * 80)
    print("MAIN CYCLE COMPLETED")
    print("=" * 80)

    for result in results:
        print(
            f"{str(result.get('name')):10s} : "
            f"{str(result.get('status')):24s} "
            f"| cycle={float(result.get('cycle_seconds', 0.0)):8.2f}s "
            f"| worker={float(result.get('worker_elapsed_seconds', result.get('elapsed_seconds', 0.0))):8.2f}s "
            f"| defect={bool(result.get('has_defect', False))}"
        )

    print("-" * 80)
    print(
        f"Tyre result       : "
        f"{summary['tyre_result']}"
    )

    print(
    f"Inspection cycle  : "
    f"{summary['cycle_seconds_excluding_startup']:.2f}s"
    )

    print(
        f"Actual run wall   : "
        f"{summary['actual_run_wall_seconds_including_startup']:.2f}s "
        "(includes imports/model load/setup)"
    )
    print(
        f"Summary JSON      : "
        f"{summary['summary_json']}"
    )
    print(
        f"Summary CSV       : "
        f"{summary['summary_csv']}"
    )
    print(
        f"Timing CSV        : "
        f"{summary['timing_breakdown_csv']}"
    )
    print(
        f"Cycle output      : "
        f"{cycle_output}"
    )

    return (
        0
        if summary[
            "all_sides_completed_successfully"
        ]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
