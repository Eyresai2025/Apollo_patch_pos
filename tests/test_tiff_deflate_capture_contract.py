from pathlib import Path

import cv2
import numpy as np

from src.COMMON.capture_image_io import (
    TIFF_DEFLATE_COMPRESSION,
    image_extension,
    imwrite_params_for_path,
    normalise_image_format,
    write_tiff_deflate,
)


def _pattern(dtype):
    modulus = 256 if dtype == np.uint8 else 65536
    yy, xx = np.indices((96, 192), dtype=np.uint32)
    return ((xx * 37 + yy * 101) % modulus).astype(dtype)


def test_tiff_deflate_format_aliases():
    assert normalise_image_format("TIFF (DEFLATE)") == "tiff_deflate"
    assert normalise_image_format("tiff") == "tiff_deflate"
    assert image_extension("TIFF (DEFLATE)") == ".tiff"


def test_tiff_params_use_deflate():
    params = imwrite_params_for_path("capture.tiff")
    pairs = dict(zip(params[0::2], params[1::2]))
    assert pairs[int(cv2.IMWRITE_TIFF_COMPRESSION)] == TIFF_DEFLATE_COMPRESSION


def test_uint8_round_trip_is_pixel_exact(tmp_path: Path):
    original = _pattern(np.uint8)
    saved = write_tiff_deflate(tmp_path / "mono8.tiff", original)
    loaded = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, original)


def test_uint16_round_trip_is_pixel_exact(tmp_path: Path):
    original = _pattern(np.uint16)
    saved = write_tiff_deflate(tmp_path / "mono16.tiff", original)
    loaded = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)
    assert loaded.dtype == np.uint16
    assert np.array_equal(loaded, original)
