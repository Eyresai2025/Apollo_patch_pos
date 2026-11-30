from __future__ import annotations
"""Apollo adapter for the updated AI-team V2 modules.

Calls the original detection/process_image functions, captures the original
create_crop arguments as anchor metadata, and does not rely on suppressed print.
"""
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Callable

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _runtime_source(side: str) -> Path:
    root = Path(__file__).resolve().parent / "ai_team_v2_runtime"
    names = {"sidewall1": "sidewall1_R_detection_fast.py", "sidewall2": "sidewall2_R_detection_fast.py"}
    if side not in names:
        raise ValueError(f"Unsupported V2 side: {side}")
    return root / names[side]


def _load_module(side: str):
    path = _runtime_source(side)
    name = f"apollo_ai_team_v2_{side}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load AI team V2 crop module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _anchor(source: Path, side: str, top: dict, bottom: dict) -> dict:
    if int(top["y"]) > int(bottom["y"]):
        top, bottom = bottom, top
    return {
        "R1_top_y": int(top["y"]), "R2_top_y": int(bottom["y"]),
        "one_rev_height": int(bottom["y"] - top["y"]),
        "R1_x": int(top["x"]), "R2_x": int(bottom["x"]),
        "R1_score": float(top.get("score", 0.0)),
        "R2_score": float(bottom.get("score", 0.0)),
        "R1_template_scale": float(top.get("template_scale", 1.0)),
        "R2_template_scale": float(bottom.get("template_scale", 1.0)),
        "side": side, "source_image": str(source),
        "source_filename": source.name, "source_stem": source.stem,
    }


def run_ai_sidewall_v2_batch(
    *, side: str, input_dir: str | Path, output_dir: str | Path,
    template_path: str | Path, recipe_path: str | Path,
    status_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    side = str(side).strip().lower()
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    template_path, recipe_path = Path(template_path).resolve(), Path(recipe_path).resolve()
    for label, path, directory in (
        ("Input", input_dir, True), ("ROI template", template_path, False),
        ("Recipe", recipe_path, False), (_runtime_source(side).name, _runtime_source(side), False),
    ):
        if not (path.is_dir() if directory else path.is_file()):
            raise FileNotFoundError(f"{label} missing: {path}")
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise RuntimeError(f"No image files found in {input_dir}")

    m = _load_module(side)
    m.TEMPLATE_IMAGE = str(template_path)
    m.INPUT_DIR = str(input_dir)
    m.OUTPUT_DIR = str(output_dir)
    m.RECIPE_JSON = str(recipe_path)
    recipe = m.load_recipe(recipe_path)
    # Respect the template selected by Apollo rather than a stale recipe path.
    template = m.read_gray(template_path)
    m._prepare_sidewall1_style_output(output_dir)
    cache = m.build_template_cache(template, m.TEMPLATE_SCALES)
    if m._fast_png_active():
        m._fast_png_warmup()
    if m.PARTIAL_DECODE:
        m._MAX_DECODE_ROWS = int(2 * recipe["_one_rev_height"] + template.shape[0] + m.PARTIAL_DECODE_MARGIN_ROWS)
    else:
        m._MAX_DECODE_ROWS = None

    captured = {}
    original_create_crop = m.create_crop
    def capture_crop(raw, top, bottom):
        captured["top"] = dict(top)
        captured["bottom"] = dict(bottom)
        return original_create_crop(raw, top, bottom)
    m.create_crop = capture_crop
    records = []
    try:
        for i, source in enumerate(images, 1):
            captured.clear()
            if status_callback:
                status_callback(f"[{side} V2] Processing {i}/{len(images)}: {source.name}")
            t0 = time.perf_counter()
            error = None
            try:
                success = bool(m.process_image(source, cache, recipe, output_dir, image_index=i, total_images=len(images)))
                m.flush_async_png_saves()
            except Exception as exc:
                success = False
                error = f"{type(exc).__name__}: {exc}"
            suffix = "_ROI_CROPPED" if side == "sidewall1" else m.CROP_NAME_SUFFIX
            crop = output_dir / f"{source.stem}{suffix}{m.CROP_OUTPUT_EXTENSION}"
            anchor = (_anchor(source, side, captured["top"], captured["bottom"])
                      if "top" in captured and "bottom" in captured else None)
            success = success and crop.is_file() and anchor is not None
            if not success and error is None:
                error = "No valid ROI pair or crop file was produced."
            records.append({
                "side": side, "kind": "sidewall", "source_image": str(source),
                "status": "success" if success else "failed",
                "raw_crop_path": str(crop) if success else None,
                "r_anchor": anchor,
                "metadata": {"cropping_version": "v2", "engine": "ai_team_fast_roi_v2_updated",
                             "elapsed_sec": time.perf_counter() - t0, "error": error},
            })
            if status_callback:
                status_callback(f"[{side} V2] {source.name}: {'SUCCESS' if success else 'FAILED'}")
    finally:
        m.create_crop = original_create_crop
        m.flush_async_png_saves()
    return {"cropping_version": "v2", "side": side, "engine": "ai_team_fast_roi_v2_updated",
            "worker_source": str(_runtime_source(side)), "input_dir": str(input_dir),
            "output_dir": str(output_dir), "stdout": "", "records": records}
