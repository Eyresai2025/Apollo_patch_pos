from __future__ import annotations

import json
import re
import traceback
import threading
import uuid
import shutil
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread, pyqtSignal

from .sidewall1_fast_recipe_v2 import teach_fast_recipe as teach

_TEACH_LOCK = threading.Lock()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.stem)]


def _safe_name(value: str) -> str:
    value = re.sub(r'[<>:"/\\|?*]+', "_", str(value or "").strip())
    return re.sub(r"\s+", "_", value).strip("._") or "unknown_sku"


def create_sidewall1_fast_recipe_v2(*, sku: str, raw_folder: Path, template_path: Path,
                                     output_dir: Path, patch_height: int = 7500,
                                     patch_width: int = 4096, match_threshold: float = 0.40,
                                     fast_score_threshold: float = 0.40,
                                     max_golden_candidates: int = 3,
                                     progress_callback=None, diagnostics_callback=None) -> dict[str, Any]:
    """Try up to max_golden_candidates GOOD images; publish only a verified recipe."""
    raw_folder, template_path, output_dir = Path(raw_folder), Path(template_path), Path(output_dir)
    if not raw_folder.is_dir():
        raise FileNotFoundError(f"GOOD raw folder does not exist: {raw_folder}")
    if not template_path.is_file():
        raise FileNotFoundError(f"R template does not exist: {template_path}")
    images = sorted((p for p in raw_folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=_natural_key)
    if not images:
        raise FileNotFoundError(f"No supported GOOD images found in: {raw_folder}")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sku = _safe_name(sku)
    model = f"{sku}_SIDEWALL1_FAST_R_V2"
    run_id = uuid.uuid4().hex[:12]
    run_dir = output_dir / "_v2_diagnostics" / run_id
    run_dir.mkdir(parents=True)
    if diagnostics_callback:
        diagnostics_callback(str(run_dir))
    summary_path = run_dir / "V2_attempt_summary.json"
    attempts = []
    accepted = None
    def save_summary():
        summary_path.write_text(json.dumps(teach._json_safe(attempts), indent=2), encoding="utf-8")

    # The teaching module uses global settings; serialize concurrent V2 teaches.
    with _TEACH_LOCK:
        teach.R_DETECTION_PATCH_HEIGHT = int(patch_height)
        teach.R_DETECTION_PATCH_WIDTH = int(patch_width)
        teach.R_MATCH_THRESHOLD = float(match_threshold)
        teach.RECIPE_SCORE_THRESHOLD = float(fast_score_threshold)
        teach.MODEL_NAME = model
        for i, golden in enumerate(images[:max(1, int(max_golden_candidates))], 1):
            attempt_dir = run_dir / f"candidate_{i:02d}"
            attempt_dir.mkdir()
            entry = {"golden": str(golden.resolve()), "folder": str(attempt_dir), "ok": False}
            if progress_callback:
                progress_callback(f"V2 candidate {i}: {golden.name}")
            try:
                recipe_tmp, payload, report = teach.teach(
                    golden_image_path=golden.resolve(), r_template_path=template_path.resolve(),
                    out_dir=attempt_dir, model=model,
                )
                entry.update(ok=bool(report.get("ok")), verification=report)
                if entry["ok"]:
                    accepted = (golden, recipe_tmp, report, attempt_dir)
            except Exception as exc:
                entry.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            attempts.append(entry)
            save_summary()
            if accepted is not None:
                break
            if progress_callback:
                failed = [c for c in entry.get("verification", {}).get("cases", []) if not c.get("ok")]
                progress_callback(f"V2 candidate {i} rejected: {entry.get('error') or json.dumps(failed, default=str)}")

    if accepted is None:
        details = [{"golden": a["golden"], "error": a.get("error"),
                    "failed_cases": [c for c in a.get("verification", {}).get("cases", []) if not c.get("ok")]}
                   for a in attempts]
        raise RuntimeError(f"V2 recipe verification failed for {len(attempts)} candidate(s). "
                           f"Existing recipe unchanged.\n{json.dumps(teach._json_safe(details), indent=2)}"
                           f"\nDiagnostics: {run_dir}")

    golden, recipe_tmp, report, attempt_dir = accepted
    final_recipe = output_dir / f"{sku}_sidewall1_fast_recipe_v2.json"
    # Unique template keeps the previously published recipe valid until the
    # new JSON is atomically replaced (including if publication fails).
    final_template = output_dir / f"{model}_{run_id}_R_template.png"
    generated_template = attempt_dir / f"{model}_R_template.png"
    if not generated_template.is_file():
        raise FileNotFoundError(f"V2 generated template is missing: {generated_template}")
    data = json.loads(recipe_tmp.read_text(encoding="utf-8"))
    data["recipe_version"] = "V2"
    data["verification_passed"] = True
    data["recipe_engine"] = "sidewall1_phase_independent_roi_pair"
    data["sku"] = sku
    data["role"] = "sidewall1"
    data["template_path"] = str(final_template.resolve())
    data["template_file"] = final_template.name
    data["source_good_folder"] = str(raw_folder.resolve())
    data["source_r_template"] = str(template_path.resolve())
    data["golden_image"] = str(golden.resolve())
    data["apollo_bootstrap_settings"] = {
        "patch_height": int(patch_height), "patch_width": int(patch_width),
        "r_match_threshold": float(match_threshold),
        "recipe_score_threshold": float(fast_score_threshold),
        "max_golden_candidates": int(max_golden_candidates),
    }
    pending_recipe = run_dir / "publish.pending"
    pending_recipe.write_text(json.dumps(data, indent=2), encoding="utf-8")
    shutil.copyfile(generated_template, final_template)
    try:
        pending_recipe.replace(final_recipe)
    except Exception:
        final_template.unlink(missing_ok=True)
        raise

    artifacts = sorted(str(p.resolve()) for p in output_dir.rglob("*") if p.is_file())
    return {
        "status": "success", "sku": sku, "role": "sidewall1", "recipe_version": "V2",
        "recipe_path": str(final_recipe.resolve()), "r_template_path": str(final_template.resolve()),
        "golden_image": str(golden.resolve()), "raw_folder": str(raw_folder.resolve()),
        "verify_ok": bool(report.get("ok")), "verification_report": report,
        "diagnostics_folder": str(run_dir),
        "r_anchor": data.get("r_anchor", {}), "saved_artifacts": artifacts,
        "dedicated_recipe_folder": str(output_dir.resolve()),
        "detection_settings": data["apollo_bootstrap_settings"],
    }


class FastRecipeV2Worker(QThread):
    progress = pyqtSignal(str)
    diagnosticsReady = pyqtSignal(str)
    succeeded = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    def run(self):
        try:
            self.progress.emit("V2: finding GOOD golden image and teaching phase-independent R pair...")
            result = create_sidewall1_fast_recipe_v2(**self.kwargs, progress_callback=self.progress.emit, diagnostics_callback=self.diagnosticsReady.emit)
            self.progress.emit("V2 recipe verified and all artifacts saved.")
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
