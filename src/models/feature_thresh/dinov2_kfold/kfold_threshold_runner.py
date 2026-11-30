"""Apollo adapter for the AI-team DINOv2 grouped K-fold calibration.

The AI-team K-fold engine intentionally creates temporary fold memory banks from
two independent GOOD tyre patch sets.  Apollo keeps the Threshold page simple:
the user selects the same Good Patch Folder used by the threshold workflow and
the Version-2 DINOv2 memory-bank artifact.  This adapter:

1. validates the selected DINOv2 Version-2 artifact and uses its feature metadata;
2. resolves two independent GOOD patch sets from the selected patch input;
3. resolves the full resized image geometry from patch_creation_summary.json
   (falling back to the AI-team side geometry only when necessary);
4. executes the supplied kfold_core.py algorithm unchanged;
5. binds the resulting K-fold artifacts to the selected Version-2 model path.

The saved memory bank is therefore an explicit, validated input/provenance
artifact, while the held-out K-fold calculation still follows the AI team's
GOOD1/GOOD2 leakage-safe calibration design.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

import torch

from .kfold_core import KFoldConfig, run_kfold_calibration


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PATCH_POSITION_RE = re.compile(r"^(?P<source>.+)__r(?P<row>\d+)_c(?P<col>\d+)$")

# Exact geometry from the supplied AI-team Kfold_Baseline side wrappers.
AI_TEAM_GEOMETRY = {
    "sidewall1": (4032, 24640),
    "sidewall2": (4032, 24640),
    "tread": (4032, 28224),
    "inner": (4032, 26432),
    "bead": (4032, 19264),
}


def _load_torch_file(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _direct_patch_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )


def _has_patch_images(folder: Path) -> bool:
    return bool(_direct_patch_files(folder))


def _source_key(path: Path) -> str | None:
    match = PATCH_POSITION_RE.match(path.stem)
    if not match:
        return None
    return match.group("source")


def _clear_dir(folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except Exception:
        shutil.copy2(source, destination)


def _materialize_group(
    files: Iterable[Path],
    destination: Path,
) -> Path:
    _clear_dir(destination)
    for src in files:
        _link_or_copy(src, destination / src.name)
    return destination


def _named_pair(parent: Path) -> tuple[Path, Path] | None:
    """Recognize common AI-team GOOD1/GOOD2 folder conventions."""
    candidate_pairs = (
        ("patches_rtor1_1", "patches_rtor1_2"),
        ("patches_rtor_1", "patches_rtor_2"),
        ("good1", "good2"),
        ("GOOD1", "GOOD2"),
        ("good_tire_1_patches", "good_tire_2_patches"),
    )
    for left_name, right_name in candidate_pairs:
        left = parent / left_name
        right = parent / right_name
        if _has_patch_images(left) and _has_patch_images(right):
            return left.resolve(), right.resolve()
    return None


def _resolve_two_good_sets(
    patch_input: Path,
    output_folder: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Resolve GOOD1/GOOD2 while keeping one patch-folder field in Apollo UI."""
    patch_input = patch_input.resolve()

    # 1) The selected path may itself be a parent containing two explicit sets.
    explicit = _named_pair(patch_input)
    if explicit:
        return explicit[0], explicit[1], {
            "mode": "two_subfolders",
            "good1_source": str(explicit[0]),
            "good2_source": str(explicit[1]),
        }

    # 2) It may be one of a pair of sibling folders.
    explicit = _named_pair(patch_input.parent)
    if explicit and patch_input in explicit:
        return explicit[0], explicit[1], {
            "mode": "two_sibling_folders",
            "good1_source": str(explicit[0]),
            "good2_source": str(explicit[1]),
        }

    direct_files = _direct_patch_files(patch_input)
    if not direct_files:
        raise RuntimeError(
            "No patch images were found in the selected Good Patch Folder:\n"
            f"{patch_input}"
        )

    # 3) Apollo patch creation puts all source images in one patches_rtor1
    # folder and preserves the source stem before __rNNN_cNNN.  Split the
    # first two independent source images into GOOD1 and GOOD2.
    groups: dict[str, list[Path]] = {}
    unparsable: list[str] = []
    for path in direct_files:
        key = _source_key(path)
        if key is None:
            unparsable.append(path.name)
            continue
        groups.setdefault(key, []).append(path)

    ordered_keys = sorted(groups, key=str.lower)
    if len(ordered_keys) < 2:
        detail = ""
        if unparsable:
            detail = (
                "\nSome files also do not follow the required "
                "<source>__rNNN_cNNN naming convention."
            )
        raise RuntimeError(
            "Version 2 K-fold calibration requires two independent GOOD tyre "
            "patch sets for the same side. The selected folder contains fewer "
            "than two source-image groups.\n\n"
            f"Selected folder:\n{patch_input}\n\n"
            "Keep patches from at least two GOOD source tyres/images in this "
            "folder, with Apollo names such as tyre1__r000_c000.png and "
            "tyre2__r000_c000.png."
            + detail
        )

    selected_keys = ordered_keys[:2]
    temp_root = output_folder / "_kfold_inputs"
    good1 = _materialize_group(groups[selected_keys[0]], temp_root / "good1")
    good2 = _materialize_group(groups[selected_keys[1]], temp_root / "good2")

    manifest = {
        "mode": "split_selected_patch_folder_by_source_prefix",
        "selected_patch_folder": str(patch_input),
        "available_source_groups": ordered_keys,
        "selected_good1_source_key": selected_keys[0],
        "selected_good2_source_key": selected_keys[1],
        "good1_patch_count": len(groups[selected_keys[0]]),
        "good2_patch_count": len(groups[selected_keys[1]]),
        "ignored_additional_source_groups": ordered_keys[2:],
    }
    (output_folder / "kfold_input_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return good1.resolve(), good2.resolve(), manifest


def _read_patch_creation_summary(patch_input: Path) -> dict[str, Any]:
    candidates = (
        patch_input.parent / "patch_creation_summary.json",
        patch_input / "patch_creation_summary.json",
        patch_input.parent.parent / "patch_creation_summary.json",
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            payload["_summary_path"] = str(candidate.resolve())
            return payload
    return {}


def _infer_geometry_from_patch_names(
    good_folder: Path,
    tile_size: int,
) -> tuple[int, int] | None:
    rows: list[int] = []
    cols: list[int] = []
    for path in _direct_patch_files(good_folder):
        match = PATCH_POSITION_RE.match(path.stem)
        if not match:
            continue
        rows.append(int(match.group("row")))
        cols.append(int(match.group("col")))
    if not rows or not cols:
        return None
    return (max(cols) + 1) * tile_size, (max(rows) + 1) * tile_size


def _resolve_geometry(
    *,
    role: str,
    v2_side: str,
    patch_input: Path,
    good1_folder: Path,
    tile_size: int,
    dino_patch_size: int,
) -> tuple[int, int, dict[str, Any]]:
    summary = _read_patch_creation_summary(patch_input)
    cfg = dict(summary.get("configuration") or {})
    width = int(cfg.get("resize_width") or 0)
    height = int(cfg.get("resize_height") or 0)

    source = "patch_creation_summary"
    if width <= 0 or height <= 0:
        width, height = AI_TEAM_GEOMETRY.get(v2_side, (0, 0))
        source = "ai_team_side_default"

    if width <= 0 or height <= 0:
        inferred = _infer_geometry_from_patch_names(good1_folder, tile_size)
        if inferred:
            width, height = inferred
            source = "patch_grid_inference"

    if width <= 0 or height <= 0:
        raise RuntimeError(
            f"Could not resolve Version-2 patch geometry for {role}. "
            "The patch_creation_summary.json must contain resize_width and "
            "resize_height."
        )

    if width % dino_patch_size or height % dino_patch_size:
        raise ValueError(
            "Version-2 DINOv2 geometry must be divisible by the DINO patch size.\n"
            f"Resolved geometry: {width} x {height}\n"
            f"DINO patch size: {dino_patch_size}"
        )

    return width, height, {
        "geometry_source": source,
        "image_width": width,
        "image_height": height,
        "patch_creation_summary": summary.get("_summary_path", ""),
    }


def _validate_model_artifact(
    model_path: Path,
    *,
    v2_side: str,
    requested_tile_size: int,
) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(f"DINOv2 Version-2 model not found:\n{model_path}")

    checkpoint = _load_torch_file(model_path)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            "The selected Version-2 DINOv2 model must be a dictionary checkpoint."
        )

    features = checkpoint.get("features")
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError(
            "The selected Version-2 model is not an Apollo DINOv2 full-memory "
            "bank. Expected a 2-D tensor under checkpoint['features']."
        )

    artifact_side = str(checkpoint.get("side") or "").strip().lower()
    if artifact_side and artifact_side != v2_side:
        raise ValueError(
            "DINOv2 model side mismatch.\n"
            f"Selected threshold side : {v2_side}\n"
            f"Model artifact side     : {artifact_side}"
        )

    artifact_tile = int(
        checkpoint.get("tile_size")
        or checkpoint.get("image_size")
        or requested_tile_size
    )
    if artifact_tile != int(requested_tile_size):
        raise ValueError(
            "Tile Size does not match the selected DINOv2 model.\n"
            f"UI Tile Size     : {requested_tile_size}\n"
            f"Model Tile Size  : {artifact_tile}"
        )

    dino_patch_size = int(
        checkpoint.get("dino_patch_size")
        or checkpoint.get("patch_size")
        or 14
    )
    embedding_dim = int(
        checkpoint.get("embedding_dimension")
        or features.shape[1]
    )
    if int(features.shape[1]) != embedding_dim:
        raise ValueError(
            "DINOv2 model embedding metadata does not match its feature tensor."
        )

    return {
        "model_name": str(
            checkpoint.get("model_name")
            or "facebook/dinov2-small"
        ),
        "tile_size": artifact_tile,
        "dino_patch_size": dino_patch_size,
        "embedding_dim": embedding_dim,
        "feature_count": int(features.shape[0]),
        "feature_dimension": int(features.shape[1]),
        "storage_dtype": str(checkpoint.get("storage_dtype") or str(features.dtype)),
        "feature_mode": str(checkpoint.get("feature_mode") or "baseline"),
    }


def calculate_dinov2_kfold_threshold(
    *,
    side: str,
    patch_input: str | Path,
    good1_folder: str | Path | None = None,
    good2_folder: str | Path | None = None,
    model_path: str | Path,
    output_folder: str | Path,
    tile_size: int = 672,
    folds: int = 5,
    percentile: float = 99.9,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Apollo Version-2 DINOv2 K-fold threshold calibration for one side."""
    role = str(side).strip().lower()
    v2_side = "inner" if role == "innerwall" else role

    patch_input = Path(patch_input).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    output_folder = Path(output_folder).expanduser().resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    if not patch_input.is_dir():
        raise FileNotFoundError(f"Good Patch Folder not found:\n{patch_input}")

    tile_size = int(tile_size)
    folds = int(folds)
    percentile = float(percentile)

    model_meta = _validate_model_artifact(
        model_path,
        v2_side=v2_side,
        requested_tile_size=tile_size,
    )
    if (good1_folder is None) != (good2_folder is None):
        raise ValueError("Both GOOD 1 and GOOD 2 folders must be provided together.")
    if good1_folder is not None:
        good1 = Path(good1_folder).expanduser().resolve()
        good2 = Path(good2_folder).expanduser().resolve()
        if good1 == good2:
            raise ValueError("GOOD 1 and GOOD 2 must be different folders.")
        for label, folder in (("GOOD 1", good1), ("GOOD 2", good2)):
            if not _has_patch_images(folder):
                raise FileNotFoundError(f"{label} has no directly contained patch images: {folder}")
        good_sets_meta = {"mode": "explicit_two_good_folders", "good1_source": str(good1), "good2_source": str(good2)}
    else:
        good1, good2, good_sets_meta = _resolve_two_good_sets(patch_input, output_folder)
    image_width, image_height, geometry_meta = _resolve_geometry(
        role=role,
        v2_side=v2_side,
        patch_input=patch_input,
        good1_folder=good1,
        tile_size=tile_size,
        dino_patch_size=int(model_meta["dino_patch_size"]),
    )

    print("=" * 92)
    print(f"APOLLO VERSION 2 THRESHOLD — {v2_side}")
    print("=" * 92)
    print("Patch input       :", patch_input)
    print("DINOv2 model      :", model_path)
    print("Output folder     :", output_folder)
    print("Tile size         :", tile_size)
    print("Folds             :", folds)
    print("Percentile        :", percentile)
    print("GOOD1             :", good1)
    print("GOOD2             :", good2)
    print("Geometry          :", f"{image_width} x {image_height}")
    print("=" * 92)

    cfg = KFoldConfig(
        side_name=v2_side,
        good1_folder=str(good1),
        good2_folder=str(good2),
        output_folder=str(output_folder),
        image_width=int(image_width),
        image_height=int(image_height),
        model_name=str(model_meta["model_name"]),
        tile_size=tile_size,
        dino_patch_size=int(model_meta["dino_patch_size"]),
        embedding_dim=int(model_meta["embedding_dim"]),
        folds=folds,
        percentile=percentile,
        grouping_radius=1,
        query_chunk=32,
        memory_chunk=50000,
        device="auto",
    )

    threshold_path = run_kfold_calibration(cfg)

    threshold_payload = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold_payload.update(
        {
            "threshold_version": "v2",
            "training_version": "v2",
            "pipeline": "dinov2_kfold",
            "model_path": str(model_path),
            "model_file": model_path.name,
            "patch_input": str(patch_input),
            "output_folder": str(output_folder),
            "apollo_role": role,
            "tile_size": tile_size,
            "folds": folds,
            "percentile": percentile,
            "model_artifact": model_meta,
            "patch_set_resolution": good_sets_meta,
            "geometry_resolution": geometry_meta,
        }
    )
    if extra_metadata:
        threshold_payload["metadata"] = dict(extra_metadata)

    threshold_path.write_text(
        json.dumps(threshold_payload, indent=2),
        encoding="utf-8",
    )

    good1_count = len(_direct_patch_files(good1))
    good2_count = len(_direct_patch_files(good2))

    return {
        "sku_name": str((extra_metadata or {}).get("sku_name") or ""),
        "role": role,
        "display_name": str((extra_metadata or {}).get("display_name") or role),
        "threshold_version": "v2",
        "training_version": "v2",
        "pipeline": "dinov2_kfold",
        "threshold": float(threshold_payload["score_threshold"]),
        "threshold_value": float(threshold_payload["score_threshold"]),
        "percentile": percentile,
        "folds": folds,
        "tile_size": tile_size,
        "patch_input": str(patch_input),
        "model_path": str(model_path),
        "output_folder": str(output_folder),
        "threshold_json_path": str(threshold_path.resolve()),
        "scores_csv_path": "",
        "good_components_csv_path": str(
            (output_folder / "good_kfold_components.csv").resolve()
        ),
        "spatial_diagnostics_json_path": str(
            (output_folder / "spatial_diagnostics_kfold.json").resolve()
        ),
        "good1_scores_npy_path": str(
            (output_folder / "good1_kfold_scores.npy").resolve()
        ),
        "good2_scores_npy_path": str(
            (output_folder / "good2_kfold_scores.npy").resolve()
        ),
        "patch_count": int(good1_count + good2_count),
        "good1_patch_count": int(good1_count),
        "good2_patch_count": int(good2_count),
        "controlling_tire": str(threshold_payload.get("controlling_tire") or ""),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "model_name": str(model_meta["model_name"]),
        "dino_patch_size": int(model_meta["dino_patch_size"]),
        "embedding_dim": int(model_meta["embedding_dim"]),
    }
