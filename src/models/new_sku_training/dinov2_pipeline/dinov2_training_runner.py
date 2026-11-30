"""Config-driven DINOv2 memory-bank training runner used by Apollo New SKU UI.

This module is intentionally a thin orchestration layer around the supplied
``memory_bank_core.py`` algorithm.  It removes the hard-coded paths from the
five standalone scripts and lets the GUI provide the patch folder, output
artifact and Version-2 tile size for each inspection side.

Run directly:
    python dinov2_training_runner.py --config <json>
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable

try:
    from .memory_bank_core import IMAGE_PATTERNS, MemoryBankConfig, build_memory_bank
except ImportError:  # direct-script execution
    from memory_bank_core import IMAGE_PATTERNS, MemoryBankConfig, build_memory_bank


VALID_JOB_NAMES = {"sidewall1", "sidewall2", "tread", "inner", "bead"}


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _list_images(folder: Path, recursive: bool) -> list[Path]:
    found: list[Path] = []
    iterator: Iterable[Path]
    for pattern in IMAGE_PATTERNS:
        iterator = folder.rglob(pattern) if recursive else folder.glob(pattern)
        found.extend(path.resolve() for path in iterator if path.is_file())
    return sorted(set(found), key=lambda p: str(p).lower())


def _load_config(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"DINOv2 training config not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("DINOv2 training config must contain a JSON object.")
    return payload


def _preflight(payload: Dict[str, Any], config_dir: Path) -> list[Dict[str, Any]]:
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise TypeError("Config must contain a 'jobs' list.")

    enabled = [dict(job) for job in jobs if bool(job.get("enabled", True))]
    if not enabled:
        raise RuntimeError("No Version-2 training jobs are enabled.")

    errors: list[str] = []
    seen: set[str] = set()
    for job in enabled:
        name = str(job.get("name") or "").strip()
        if name not in VALID_JOB_NAMES:
            errors.append(f"Invalid side name: {name!r}")
        elif name in seen:
            errors.append(f"Duplicate side name: {name}")
        seen.add(name)

        folder_value = str(job.get("patch_folder") or "").strip()
        output_value = str(job.get("out_model") or "").strip()
        if not folder_value:
            errors.append(f"{name or '?'}: missing patch_folder")
        elif not _resolve_path(folder_value, config_dir).is_dir():
            errors.append(
                f"{name or '?'}: patch_folder not found: "
                f"{_resolve_path(folder_value, config_dir)}"
            )
        if not output_value:
            errors.append(f"{name or '?'}: missing out_model")

        tile_size = int(job.get("tile_size", payload.get("tile_size", 672)))
        dino_patch_size = int(payload.get("dino_patch_size", 14))
        if tile_size <= 0:
            errors.append(f"{name or '?'}: tile_size must be positive")
        elif tile_size % dino_patch_size != 0:
            errors.append(
                f"{name or '?'}: tile_size={tile_size} must be divisible by "
                f"dino_patch_size={dino_patch_size}"
            )

    if errors:
        raise RuntimeError("Version-2 training preflight failed:\n- " + "\n- ".join(errors))
    return enabled


def _run_one_job(
    job: Dict[str, Any], defaults: Dict[str, Any], config_dir: Path
) -> Dict[str, Any]:
    name = str(job["name"])
    patch_folder = _resolve_path(str(job["patch_folder"]), config_dir)
    out_model = _resolve_path(str(job["out_model"]), config_dir)

    tile_size = int(job.get("tile_size", defaults["tile_size"]))
    recursive = bool(job.get("recursive", defaults["recursive"]))
    dino_patch_size = int(job.get("dino_patch_size", defaults["dino_patch_size"]))
    embedding_dim = int(job.get("embedding_dim", defaults["embedding_dim"]))

    image_paths = _list_images(patch_folder, recursive=recursive)
    if not image_paths:
        raise RuntimeError(f"No GOOD patch images found in: {patch_folder}")

    grid_size = tile_size // dino_patch_size
    expected_tokens = grid_size * grid_size

    print("\n" + "=" * 92, flush=True)
    print(f"VERSION 2 TRAINING START: {name}", flush=True)
    print("=" * 92, flush=True)
    print(f"Patch folder : {patch_folder}", flush=True)
    print(f"Patch count  : {len(image_paths)}", flush=True)
    print(f"Tile size    : {tile_size}", flush=True)
    print(f"Output       : {out_model}", flush=True)
    print("=" * 92, flush=True)

    cfg = MemoryBankConfig(
        side_name=name,
        good_folder=str(patch_folder),
        output_path=str(out_model),
        model_name=str(job.get("model_name", defaults["model_name"])),
        tile_size=tile_size,
        dino_patch_size=dino_patch_size,
        embedding_dim=embedding_dim,
        device=str(job.get("device", defaults["device"])),
        save_as_fp16=bool(job.get("save_as_fp16", defaults["save_as_fp16"])),
        recursive=recursive,
        progress_every=int(job.get("progress_every", defaults["progress_every"])),
        overwrite=bool(job.get("overwrite", defaults["overwrite"])),
    )

    started = time.perf_counter()
    build_memory_bank(cfg)
    elapsed = time.perf_counter() - started

    return {
        "name": name,
        "status": "success",
        "patch_folder": str(patch_folder),
        "out_model_path": str(out_model),
        "patch_image_count": len(image_paths),
        "successful_patch_image_count": len(image_paths),
        "failed_patch_image_count": 0,
        "memory_bank_patch_count": int(len(image_paths) * expected_tokens),
        "memory_bank_feature_dimension": embedding_dim,
        "model_name": cfg.model_name,
        "tile_size": tile_size,
        "dino_patch_size": dino_patch_size,
        "grid_size": grid_size,
        "features_per_image": expected_tokens,
        "save_as_fp16": bool(cfg.save_as_fp16),
        "recursive": bool(cfg.recursive),
        "elapsed_seconds": float(elapsed),
    }


def _write_summary(output_root: Path, results: list[Dict[str, Any]]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "dinov2_training_summary.json"
    csv_path = output_root / "dinov2_training_summary.csv"

    payload = {
        "created_at": now_text(),
        "training_version": "v2",
        "pipeline": "dinov2_memory_bank",
        "results": results,
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fields = [
        "name",
        "status",
        "patch_image_count",
        "successful_patch_image_count",
        "failed_patch_image_count",
        "memory_bank_patch_count",
        "memory_bank_feature_dimension",
        "model_name",
        "tile_size",
        "dino_patch_size",
        "grid_size",
        "features_per_image",
        "out_model_path",
        "elapsed_seconds",
        "error_type",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field, "") for field in fields})

    return summary_path


def main(config_path_value: str | None = None) -> int:
    if config_path_value is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", required=True)
        args = parser.parse_args()
        config_path_value = args.config

    config_path = Path(config_path_value).expanduser().resolve()
    config_dir = config_path.parent
    payload = _load_config(config_path)
    jobs = _preflight(payload, config_dir)

    output_root = _resolve_path(
        str(payload.get("output_root") or config_dir), config_dir
    )
    defaults = {
        "model_name": str(payload.get("model_name", "facebook/dinov2-small")),
        "tile_size": int(payload.get("tile_size", 672)),
        "dino_patch_size": int(payload.get("dino_patch_size", 14)),
        "embedding_dim": int(payload.get("embedding_dim", 384)),
        "device": str(payload.get("device", "auto")),
        "save_as_fp16": bool(payload.get("save_as_fp16", False)),
        # Recursive discovery is an integration detail, not a V2 GUI parameter.
        "recursive": bool(payload.get("recursive", True)),
        "progress_every": int(payload.get("progress_every", 20)),
        # GUI retraining intentionally replaces the selected Version-2 artifact.
        "overwrite": bool(payload.get("overwrite", True)),
    }

    print("=" * 92, flush=True)
    print("APOLLO VERSION 2 - DINOv2 MEMORY-BANK TRAINING", flush=True)
    print("=" * 92, flush=True)
    print("Enabled sides :", ", ".join(str(job["name"]) for job in jobs), flush=True)
    print("Execution     : sequential (GPU-safe)", flush=True)
    print(f"Summary root  : {output_root}", flush=True)
    print("=" * 92, flush=True)

    results: list[Dict[str, Any]] = []
    failed = 0
    for job in jobs:
        name = str(job.get("name") or "job")
        try:
            result = _run_one_job(job, defaults, config_dir)
            results.append(result)
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            results.append(
                {
                    "name": name,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "out_model_path": str(job.get("out_model") or ""),
                    "patch_folder": str(job.get("patch_folder") or ""),
                }
            )
            # For a one-side run fail immediately. For Train All, continue so
            # the UI receives a complete per-side summary.
            if len(jobs) == 1:
                break

    summary_path = _write_summary(output_root, results)
    print(f"\nVersion-2 summary saved: {summary_path}", flush=True)

    if failed:
        # Keep a non-zero exit code so the worker reports the failure, while the
        # JSON summary still records any sides that completed before the error.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
