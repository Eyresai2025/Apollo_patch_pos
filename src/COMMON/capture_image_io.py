"""Lossless camera-image persistence for Apollo capture and Live inspection.

The production capture contract is TIFF with DEFLATE compression.  DEFLATE is
lossless, so uint8/uint16 camera samples are preserved exactly on disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

TIFF_DEFLATE_FORMAT = "tiff_deflate"
TIFF_DEFLATE_EXTENSION = ".tiff"
TIFF_DEFLATE_COMPRESSION = int(
    getattr(cv2, "IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE", 8)
)


def normalise_image_format(value: Any) -> str:
    """Normalize UI/environment spellings to a small internal format name."""
    text = str(value or "").strip().lower()
    compact = (
        text.replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace(" ", "_")
    )
    while "__" in compact:
        compact = compact.replace("__", "_")

    if compact in {
        "tif",
        "tiff",
        "tiff_deflate",
        "tif_deflate",
        "deflate_tiff",
        "deflate_tif",
        "tiff_adobe_deflate",
    }:
        return TIFF_DEFLATE_FORMAT
    if compact == "bmp":
        return "bmp"
    if compact == "png":
        return "png"
    raise ValueError(f"Unsupported image format: {value!r}")


def image_extension(format_name: Any) -> str:
    fmt = normalise_image_format(format_name)
    if fmt == TIFF_DEFLATE_FORMAT:
        return TIFF_DEFLATE_EXTENSION
    if fmt == "bmp":
        return ".bmp"
    return ".png"


def imwrite_params_for_path(path: str | Path, *, png_compression: int = 0) -> list[int]:
    """Return OpenCV parameters for the destination suffix."""
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff"):
        params = [
            int(cv2.IMWRITE_TIFF_COMPRESSION),
            TIFF_DEFLATE_COMPRESSION,
        ]
        # Horizontal differencing is lossless and normally improves compression
        # for line-scan imagery.  Use it only when the installed OpenCV exposes it.
        predictor_key = getattr(cv2, "IMWRITE_TIFF_PREDICTOR", None)
        predictor_horizontal = getattr(cv2, "IMWRITE_TIFF_PREDICTOR_HORIZONTAL", None)
        if predictor_key is not None and predictor_horizontal is not None:
            params.extend([int(predictor_key), int(predictor_horizontal)])
        return params
    if suffix == ".png":
        return [
            int(cv2.IMWRITE_PNG_COMPRESSION),
            int(max(0, min(9, int(png_compression)))),
        ]
    return []


def prepare_camera_image(image: np.ndarray) -> np.ndarray:
    """Prepare a camera frame for lossless persistence without changing samples."""
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3):
        raise ValueError(f"Unsupported camera image shape: {array.shape}")
    if array.dtype not in (np.uint8, np.uint16):
        raise ValueError(
            "Lossless Apollo capture supports uint8/uint16 camera data only; "
            f"received dtype={array.dtype}"
        )
    return np.ascontiguousarray(array)


def write_capture_image(
    path: str | Path,
    image: np.ndarray,
    *,
    png_compression: int = 0,
) -> Path:
    """Write one image, preserving uint8/uint16 pixel values exactly."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared = prepare_camera_image(image)
    params = imwrite_params_for_path(destination, png_compression=png_compression)
    ok = cv2.imwrite(str(destination), prepared, params)
    if not ok or not destination.is_file():
        raise IOError(f"Failed to save image: {destination}")
    return destination


def write_tiff_deflate(path: str | Path, image: np.ndarray) -> Path:
    """Write TIFF+DEFLATE regardless of the suffix supplied by the caller."""
    destination = Path(path)
    if destination.suffix.lower() not in (".tif", ".tiff"):
        destination = destination.with_suffix(TIFF_DEFLATE_EXTENSION)
    return write_capture_image(destination, image)
