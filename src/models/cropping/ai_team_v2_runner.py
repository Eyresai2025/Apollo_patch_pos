from __future__ import annotations

"""Adapter for the AI-team Version 2 Sidewall1/Sidewall2 croppers.

The three AI-team source files are stored unchanged under ``ai_team_v2_runtime``.
For a run, this adapter creates a temporary worker copy of the requested
Sidewall script and changes only these four standalone path assignments:

    TEMPLATE_IMAGE
    INPUT_DIR
    OUTPUT_DIR
    RECIPE_JSON

The worker is then launched as a normal Python process, matching the runtime
style used by the AI-team master ``main.py``. Detection/crop thresholds,
search logic and validation are not modified here.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

_ASSIGNMENT_RE = r"(?m)^(?P<name>{name})\s*=\s*.*$"
_PROCESS_RE = re.compile(r"^PROCESSING:\s*(.+?)\s*$", re.MULTILINE)
_POINT1_RE = re.compile(
    r"^(?:ROI1|R1)\s*:\s*X=(?P<x>-?\d+)\s+Y=(?P<y>-?\d+)\s+"
    r"score=(?P<score>-?[0-9.]+)\s+scale=(?P<scale>-?[0-9.]+)",
    re.MULTILINE,
)
_POINT2_RE = re.compile(
    r"^(?:ROI2|R2)\s*:\s*X=(?P<x>-?\d+)\s+Y=(?P<y>-?\d+)\s+"
    r"score=(?P<score>-?[0-9.]+)\s+scale=(?P<scale>-?[0-9.]+)",
    re.MULTILINE,
)
_GAP_RE = re.compile(r"^Gap\s*:\s*(?P<gap>-?\d+)px", re.MULTILINE)
_CROP_RE = re.compile(r"^CROP\s*:\s*(?P<path>.+?)\s*$", re.MULTILINE)
_FINAL_RE = re.compile(r"^FINAL\s*:\s*(?P<status>SUCCESS|FAILED)\s*$", re.MULTILINE)
_GEOMETRY_RE = re.compile(
    r"^Geometry\s*:\s*(?P<status>PASS|FAIL)\s*-\s*(?P<reason>.+)$",
    re.MULTILINE,
)
_CYCLE_RE = re.compile(
    r"^(?:CYCLE TOTAL|TOTAL)\s*:\s*(?P<sec>[0-9.]+)\s*sec",
    re.MULTILINE,
)


def _runtime_source(side: str) -> Path:
    side = str(side).strip().lower()
    root = Path(__file__).resolve().parent / "ai_team_v2_runtime"
    if side == "sidewall1":
        return root / "sidewall1_R_detection_fast.py"
    if side == "sidewall2":
        return root / "sidewall2_R_detection_fast.py"
    raise ValueError(f"Unsupported Version 2 sidewall role: {side}")


def _replace_assignment(source: str, name: str, value: str) -> str:
    pattern = re.compile(_ASSIGNMENT_RE.format(name=re.escape(name)))
    updated, count = pattern.subn(f"{name} = {value!r}", source, count=1)
    if count != 1:
        raise RuntimeError(f"Could not patch AI worker variable {name!r}.")
    return updated


def _prepare_worker_source(
    source_path: Path,
    *,
    template_path: Path,
    input_dir: Path,
    output_dir: Path,
    recipe_path: Path,
) -> str:
    source = source_path.read_text(encoding="utf-8")
    source = _replace_assignment(source, "TEMPLATE_IMAGE", str(template_path))
    source = _replace_assignment(source, "INPUT_DIR", str(input_dir))
    source = _replace_assignment(source, "OUTPUT_DIR", str(output_dir))
    source = _replace_assignment(source, "RECIPE_JSON", str(recipe_path))
    return source


def _source_images(input_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _split_processing_blocks(stdout: str) -> dict[str, str]:
    matches = list(_PROCESS_RE.finditer(stdout))
    blocks: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(stdout)
        blocks[match.group(1).strip()] = stdout[start:end]
    return blocks


def _point(match: re.Match[str] | None) -> dict[str, Any] | None:
    if match is None:
        return None
    return {
        "x": int(match.group("x")),
        "y": int(match.group("y")),
        "score": float(match.group("score")),
        "template_scale": float(match.group("scale")),
    }


def _parse_block(source: Path, block: str, side: str) -> dict[str, Any]:
    p1 = _point(_POINT1_RE.search(block))
    p2 = _point(_POINT2_RE.search(block))
    gap_match = _GAP_RE.search(block)
    crop_match = _CROP_RE.search(block)
    final_match = _FINAL_RE.search(block)
    geometry_match = _GEOMETRY_RE.search(block)
    cycle_match = _CYCLE_RE.search(block)

    crop_text = crop_match.group("path").strip() if crop_match else "NOT SAVED"
    crop_path = None if crop_text.upper() == "NOT SAVED" else crop_text
    success = bool(
        final_match
        and final_match.group("status") == "SUCCESS"
        and crop_path
    )

    anchor = None
    if p1 is not None and p2 is not None:
        top, bottom = (p1, p2) if p1["y"] <= p2["y"] else (p2, p1)
        one_rev = int(bottom["y"] - top["y"])
        if gap_match:
            one_rev = int(gap_match.group("gap"))
        anchor = {
            "R1_top_y": int(top["y"]),
            "R2_top_y": int(bottom["y"]),
            "one_rev_height": int(one_rev),
            "R1_x": int(top["x"]),
            "R2_x": int(bottom["x"]),
            "R1_score": float(top["score"]),
            "R2_score": float(bottom["score"]),
            "R1_template_scale": float(top["template_scale"]),
            "R2_template_scale": float(bottom["template_scale"]),
            "side": side,
            "source_image": str(source),
            "source_filename": source.name,
            "source_stem": source.stem,
        }

    return {
        "side": side,
        "kind": "sidewall",
        "source_image": str(source),
        "status": "success" if success else "failed",
        "raw_crop_path": crop_path,
        "r_anchor": anchor,
        "metadata": {
            "cropping_version": "v2",
            "engine": "ai_team_fast_roi_v2",
            "geometry_status": geometry_match.group("status") if geometry_match else "",
            "geometry_reason": geometry_match.group("reason").strip() if geometry_match else "",
            "elapsed_sec": float(cycle_match.group("sec")) if cycle_match else None,
            "console_block": block,
        },
    }


def run_ai_sidewall_v2_batch(
    *,
    side: str,
    input_dir: str | Path,
    output_dir: str | Path,
    template_path: str | Path,
    recipe_path: str | Path,
    status_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one unchanged AI-team V2 sidewall script for an input folder."""
    side = str(side).strip().lower()
    source_path = _runtime_source(side)
    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    template_path = Path(template_path).expanduser().resolve()
    recipe_path = Path(recipe_path).expanduser().resolve()

    checks = (
        ("AI-team V2 worker", source_path, "file"),
        ("Input folder", input_dir, "dir"),
        ("ROI template", template_path, "file"),
        ("Fast recipe", recipe_path, "file"),
    )
    for label, path, kind in checks:
        ok = path.is_file() if kind == "file" else path.is_dir()
        if not ok:
            raise FileNotFoundError(f"{label} not found: {path}")

    images = _source_images(input_dir)
    if not images:
        raise RuntimeError(f"No supported images found in: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    worker_source = _prepare_worker_source(
        source_path,
        template_path=template_path,
        input_dir=input_dir,
        output_dir=output_dir,
        recipe_path=recipe_path,
    )

    if status_callback:
        status_callback(
            f"[{side}] V2 AI Team Fast ROI started for {len(images)} image(s)."
        )

    with tempfile.TemporaryDirectory(prefix=f"apollo_{side}_v2_crop_") as tmp:
        worker_path = Path(tmp) / f"{side}_v2_worker.py"
        worker_path.write_text(worker_source, encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, "-u", str(worker_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        lines: list[str] = []
        assert process.stdout is not None
        for line in iter(process.stdout.readline, ""):
            lines.append(line)
            clean = line.rstrip()
            if clean and status_callback:
                status_callback(f"[{side} V2] {clean}")
        process.stdout.close()
        return_code = process.wait()

    stdout = "".join(lines)
    if return_code != 0:
        tail = "\n".join(stdout.splitlines()[-50:])
        raise RuntimeError(
            f"AI-team V2 {side} worker failed with exit code {return_code}.\n{tail}"
        )

    blocks = _split_processing_blocks(stdout)
    records: list[dict[str, Any]] = []
    for image in images:
        block = blocks.get(image.name, "")
        if block:
            record = _parse_block(image, block, side)
        else:
            record = {
                "side": side,
                "kind": "sidewall",
                "source_image": str(image),
                "status": "failed",
                "raw_crop_path": None,
                "r_anchor": None,
                "metadata": {
                    "cropping_version": "v2",
                    "engine": "ai_team_fast_roi_v2",
                    "error": "No PROCESSING block was returned by the AI worker.",
                },
            }

        if record.get("raw_crop_path"):
            crop_path = Path(str(record["raw_crop_path"]))
            if not crop_path.is_file():
                record["status"] = "failed"
                record.setdefault("metadata", {})["error"] = (
                    f"AI worker reported a crop but the file is missing: {crop_path}"
                )
                record["raw_crop_path"] = None

        records.append(record)

    return {
        "cropping_version": "v2",
        "side": side,
        "engine": "ai_team_fast_roi_v2",
        "worker_source": str(source_path),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "stdout": stdout,
        "records": records,
    }
