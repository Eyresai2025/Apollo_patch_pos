"""Lab camera software-trigger cycle for Apollo PatchCore.

This module is intentionally separate from production live inspection.
It uses Lucid cameras with SOFTWARE trigger only, does not wait for PLC,
does not send a result to PLC, and writes into LabCapture/LabOutput folders.

Typical .env setup:
    LAB_CAMERA_MODE_ENABLED=True
    LAB_SKU_NAME=SKU_001
    LAB_TYRE_NAME=LAB_TYRE
    LAB_ACTIVE_SIDES=sidewall1,tread
    LAB_CAPTURE_ROOT=media/LabCapture
    LAB_OUTPUT_ROOT=media/LabOutput

For offset sides like tread/innerwall/bead, keep sidewall1 or sidewall2 in
LAB_ACTIVE_SIDES because the offset view needs the sidewall R anchor.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import cv2
import numpy as np


ALL_SIDES = ("sidewall1", "sidewall2", "innerwall", "tread", "bead")
SIDE_ENV_NAMES = {
    "sidewall1": "SIDEWALL1",
    "sidewall2": "SIDEWALL2",
    "innerwall": "INNERWALL",
    "tread": "TREAD",
    "bead": "BEAD",
}
OFFSET_SIDES = {"innerwall", "tread", "bead"}


def _project_root() -> Path:
    try:
        return Path(__file__).resolve().parents[2]
    except Exception:
        return Path.cwd()


def load_env_file(env_path: Optional[Path] = None) -> Dict[str, str]:
    env_path = env_path or (_project_root() / ".env")
    data: Dict[str, str] = {}
    try:
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as file:
                for raw_line in file:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    data[key.strip()] = value.strip().strip('"').strip("'")
    except Exception:
        pass
    return data


def _env_bool(env: Dict[str, str], key: str, default: bool = False) -> bool:
    value = str(env.get(key, "")).strip()
    if value == "":
        return bool(default)
    return value.lower() in {"1", "true", "yes", "on", "y"}


def _env_str(env: Dict[str, str], key: str, default: str = "") -> str:
    value = str(env.get(key, "")).strip()
    return value if value else default


def _split_sides(raw: str, default: Iterable[str] = ("sidewall1", "tread")) -> List[str]:
    items = [x.strip().lower() for x in str(raw or "").split(",") if x.strip()]
    if not items:
        items = list(default)
    normalized: List[str] = []
    aliases = {
        "sidewall_1": "sidewall1",
        "side_wall_1": "sidewall1",
        "sidewall_2": "sidewall2",
        "side_wall_2": "sidewall2",
        "inner": "innerwall",
        "inner_wall": "innerwall",
    }
    for item in items:
        side = aliases.get(item, item)
        if side not in ALL_SIDES:
            raise ValueError(f"Unsupported LAB_ACTIVE_SIDES value: {item}")
        if side not in normalized:
            normalized.append(side)
    return normalized


def _default_media_root() -> Path:
    return _project_root() / "media"


# Lab-only operator settings (never written to the production .env).
LAB_PROFILE_FILENAME = "lab_camera_settings.json"
LAB_CAMERA_FIELDS = ("SERIAL", "WIDTH", "CAMERA_HEIGHT", "FINAL_HEIGHT", "PIXEL_FORMAT", "EXPOSURE_TIME", "GAIN", "ACQUISITION_LINE_RATE_ENABLE", "ACQUISITION_LINE_RATE", "SOFTWARE_FFC_ENABLED")


def lab_camera_settings_path(media_root: Optional[str | Path] = None) -> Path:
    env = load_env_file()
    runtime = _env_str(env, "APOLLO_RUNTIME_ROOT", "")
    if runtime:
        root = Path(runtime).expanduser() / "media"
    else:
        root = Path(media_root) if media_root else _default_media_root()
    return root.resolve() / LAB_PROFILE_FILENAME


def read_saved_lab_camera_settings(media_root: Optional[str | Path] = None) -> Dict[str, str]:
    path = lab_camera_settings_path(media_root)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid lab camera settings: {path}")
    permitted = {"LAB_ACTIVE_SIDES", "LAB_2K_AUTO_LINE_RATE"}
    for side in ALL_SIDES:
        permitted.update(f"LAB_CAM_{SIDE_ENV_NAMES[side]}_{field}" for field in LAB_CAMERA_FIELDS)
    return {str(k): str(v) for k, v in data.items() if k in permitted}


def save_lab_camera_settings(settings: Dict[str, str], media_root: Optional[str | Path] = None) -> Path:
    path = lab_camera_settings_path(media_root)
    sides = _split_sides(settings.get("LAB_ACTIVE_SIDES", ""), default=())
    if not sides:
        raise ValueError("Select at least one Lab Camera role")
    for side in sides:
        prefix = f"LAB_CAM_{SIDE_ENV_NAMES[side]}_"
        if not settings.get(prefix + "SERIAL", "").strip():
            raise ValueError(f"Missing serial number for {side}")
        width = int(settings[prefix + "WIDTH"])
        camera_height = int(settings[prefix + "CAMERA_HEIGHT"])
        final_height = int(settings[prefix + "FINAL_HEIGHT"])
        if width <= 0 or camera_height <= 0 or final_height < camera_height or final_height % camera_height:
            raise ValueError(f"Invalid width/height or non-multiple final height for {side}")
        if settings[prefix + "PIXEL_FORMAT"] not in ("Mono8", "Mono16"):
            raise ValueError(f"Invalid pixel format for {side}")
        if float(settings[prefix + "EXPOSURE_TIME"]) <= 0 or float(settings[prefix + "GAIN"]) < 0:
            raise ValueError(f"Invalid exposure/gain for {side}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    temp.replace(path)
    return path


def _resolve_media_relative(path_value: str, media_root: Path) -> Path:
    """Resolve lab-relative paths within the configured media root.

    LAB_CAPTURE_ROOT=media/LabCapture resolves to <runtime>/media/LabCapture,
    never <project>/media/LabCapture when APOLLO_RUNTIME_ROOT is configured.
    Absolute operator-specified paths are still respected.
    """
    path = Path(path_value)
    if path.is_absolute():
        return path
    parts = path.parts
    if parts and parts[0].lower() == "media":
        parts = parts[1:]
    return media_root.joinpath(*parts)


def _make_cycle_id() -> str:
    return "Cycle_" + datetime.now().strftime("%Y%m%d_%H%M%S")


def _today() -> str:
    return datetime.now().strftime("%d-%m-%Y")


def _save_uint16_ffc_png_like_auto(path: Path, image: np.ndarray) -> None:
    """Save Lab AI input using the same 16-bit PNG save behavior as Auto capture.

    Auto capture writes the software-FFC-corrected image with cv2.imwrite as a
    single-channel uint16 PNG when 16-bit output is selected.  Lab inference must
    receive the same image type, so this helper is intentionally strict: it does
    not silently accept 8-bit images.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if image is None:
        raise RuntimeError(f"Cannot save Lab AI input because image is None: {path}")
    if image.ndim != 2:
        raise RuntimeError(
            f"Lab AI input must be single-channel Mono image. "
            f"Got shape={getattr(image, 'shape', None)} dtype={getattr(image, 'dtype', None)}"
        )
    if image.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(
            f"Lab AI input must be Mono8 or Mono16 software-FFC-corrected image. "
            f"Got dtype={image.dtype}. Check LAB_CAM_<SIDE>_PIXEL_FORMAT=Mono16 "
            f"and LAB_CAM_<SIDE>_SOFTWARE_FFC_ENABLED=True."
        )

    ok = cv2.imwrite(
        str(path),
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 0],
    )
    if not ok:
        raise IOError(f"Failed to save 16-bit FFC corrected Lab AI input image: {path}")


def _require_lab_ffc_applied(
    side: str,
    manager: Any,
    image: np.ndarray,
) -> Dict[str, Any]:
    """Validate that Lab capture returned the same type required by Auto capture.

    HARDWARE_TRIGGER.capture_all() applies software FFC before returning images.
    This check prevents raw / 8-bit / preview images from accidentally entering AI.
    """
    stats_by_side = getattr(manager, "last_ffc_stats", {}) or {}
    stats = dict(stats_by_side.get(side, {}) or {})

    if image is None:
        raise RuntimeError(f"Camera capture did not return side={side}")

    if image.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(
            f"Lab capture side={side} must be Mono8 or Mono16. "
            f"dtype={image.dtype}, shape={getattr(image, 'shape', None)}. "
            f"Set LAB_CAM_{SIDE_ENV_NAMES.get(side, side).upper()}_PIXEL_FORMAT=Mono16."
        )

    if stats.get("enabled") is not True:
        raise RuntimeError(
            f"Lab capture side={side} did not apply software FFC before inference. "
            f"Set LAB_CAM_{SIDE_ENV_NAMES.get(side, side).upper()}_SOFTWARE_FFC_ENABLED=True."
        )

    return stats


def _log_lab_capture_settings(
    callback: Optional[Callable[[str], None]],
    manager: Any,
    active_sides: List[str],
) -> None:
    """Print the exact Lab capture settings used for the AI-input images."""
    _log(callback, "LAB AI input requirement: Mono8/Mono16 + software FFC + native-depth PNG")
    _log(callback, "LAB settings source: .env LAB_CAM_<SIDE>_* values only")

    for cam in getattr(manager, "cameras", []) or []:
        role_names = [str(role.get("name", "")).lower() for role in getattr(cam, "roles", []) or []]
        active_roles = [name for name in role_names if name in set(active_sides)]
        if not active_roles:
            continue
        _log(
            callback,
            "LAB camera configured "
            f"serial={getattr(cam, 'serial_number', None)} roles={active_roles} "
            f"width={getattr(cam, 'width', None)} "
            f"camera_height={getattr(cam, 'camera_height', None)} "
            f"final_height={getattr(cam, 'final_height', None)} "
            f"pixel_format={getattr(cam, 'pixel_format', None)} "
            f"exposure={getattr(cam, 'exposure_time', None)} "
            f"gain={getattr(cam, 'gain', None)} "
            f"line_rate_enabled={getattr(cam, 'acquisition_line_rate_enable', None)} "
            f"line_rate={getattr(cam, 'acquisition_line_rate', None)}"
        )

    for side in active_sides:
        ffc_cfg = getattr(manager, "ffc_config_by_side", {}).get(side)
        if ffc_cfg is None:
            _log(callback, f"LAB FFC config side={side}: MISSING")
            continue
        _log(
            callback,
            f"LAB FFC config side={side}: enabled={ffc_cfg.enabled} "
            f"target={ffc_cfg.target_mode} gain={ffc_cfg.gain_min}-{ffc_cfg.gain_max} "
            f"row_block={ffc_cfg.row_block}"
        )


def _log(callback: Optional[Callable[[str], None]], message: str) -> None:
    text = f"{datetime.now().strftime('%H:%M:%S')} | {message}"
    if callback:
        callback(text)
    else:
        print(text, flush=True)


@dataclass(frozen=True)
class LabCameraConfig:
    enabled: bool
    sku_name: str
    tyre_name: str
    active_sides: List[str]
    media_root: Path
    capture_root: Path
    output_root: Path
    device: str
    keep_streams_open: bool = False

    @property
    def requires_sidewall_anchor(self) -> bool:
        return any(side in OFFSET_SIDES for side in self.active_sides)


def read_lab_camera_config(
    media_root: Optional[str | Path] = None,
    *,
    selected_sides: Optional[Iterable[str]] = None,
) -> LabCameraConfig:
    env = load_env_file()
    env.update(read_saved_lab_camera_settings(media_root))
    # APOLLO_RUNTIME_ROOT is authoritative for LabCapture, LabOutput, and SKU
    # inference assets. The UI may still pass <project>/media from older code.
    runtime_root = _env_str(env, "APOLLO_RUNTIME_ROOT", "")
    if runtime_root:
        root = (Path(runtime_root).expanduser() / "media").resolve()
    else:
        root = Path(media_root).resolve() if media_root else _default_media_root().resolve()

    if selected_sides is None:
        active_sides = _split_sides(
            _env_str(env, "LAB_ACTIVE_SIDES", "sidewall1,tread")
        )
    else:
        raw = (
            selected_sides
            if isinstance(selected_sides, str)
            else ",".join(selected_sides)
        )

        active_sides = _split_sides(raw, default=())

        if not active_sides:
            raise ValueError("Select at least one inspection side")
    r_source = _env_str(env, "PATCHCORE_R_SOURCE_SIDE", "sidewall1").strip().lower() or "sidewall1"

    if selected_sides is not None:
        if any(side in OFFSET_SIDES for side in active_sides):
            if r_source not in ("sidewall1", "sidewall2"):
                raise ValueError(
                    f"Invalid R-anchor side: {r_source}"
                )

            if r_source not in active_sides:
                raise ValueError(
                    f"Selected offset sides require the configured "
                    f"R-anchor: {r_source}. "
                    f"Please select {r_source} as well."
                )

    if any(side in OFFSET_SIDES for side in active_sides) and r_source not in active_sides and not any(s in active_sides for s in ("sidewall1", "sidewall2")):
        raise ValueError(
            f"LAB_ACTIVE_SIDES contains offset side(s) {sorted(set(active_sides) & OFFSET_SIDES)}, "
            f"so it must also include PATCHCORE_R_SOURCE_SIDE={r_source}. "
            f"Example: LAB_ACTIVE_SIDES={r_source},tread"
        )

    capture_root = _resolve_media_relative(
        _env_str(env, "LAB_CAPTURE_ROOT", "LabCapture"),
        root,
    )
    output_root = _resolve_media_relative(
        _env_str(env, "LAB_OUTPUT_ROOT", "LabOutput"),
        root,
    )

    return LabCameraConfig(
        enabled=_env_bool(env, "LAB_CAMERA_MODE_ENABLED", True),
        sku_name=_env_str(env, "LAB_SKU_NAME", _env_str(env, "DEFAULT_SKU", "SKU_001")),
        tyre_name=_env_str(env, "LAB_TYRE_NAME", "LAB_TYRE"),
        active_sides=active_sides,
        media_root=root,
        capture_root=capture_root,
        output_root=output_root,
        device=_env_str(env, "LAB_PATCHCORE_DEVICE", _env_str(env, "INFERENCE_DEVICE", "cuda")),
        keep_streams_open=_env_bool(env, "LAB_KEEP_STREAMS_OPEN", False),
    )


def _copy_lab_camera_overrides_to_hardware_env(ht_module: Any, env: Dict[str, str], active_sides: List[str]) -> Dict[str, str]:
    """Temporarily configure HARDWARE_TRIGGER for two/few lab cameras.

    The production .env can keep all five camera serials. This function filters
    roles for this lab run using LAB_ACTIVE_SIDES, and optionally lets lab serials
    override production serials using LAB_CAM_<SIDE>_SERIAL.
    """
    old_env = dict(getattr(ht_module, "_ENV", {}) or {})
    hw_env = getattr(ht_module, "_ENV", {})

    # Force software trigger for lab. No PLC read or PLC result send happens here.
    hw_env["CAM_TRIGGER_MODE"] = "software"
    # Lab-only flag: the manager validates active roles instead of requiring all five.
    hw_env["CAM_LAB_ACTIVE_ONLY"] = "True"
    hw_env["LAB_2K_AUTO_LINE_RATE"] = str(env.get("LAB_2K_AUTO_LINE_RATE", "True"))

    active_set = set(active_sides)
    for side in ALL_SIDES:
        side_env = SIDE_ENV_NAMES[side]
        hw_env[f"CAM_{side_env}_ENABLED"] = "True" if side in active_set else "False"

        # Optional lab-only serial override.
        lab_serial = env.get(f"LAB_CAM_{side_env}_SERIAL") or env.get(f"LAB_{side_env}_SERIAL")
        if lab_serial:
            hw_env[f"CAM_{side_env}_SERIAL"] = str(lab_serial).strip()

        # Optional lab-only camera node/settings override.
        for field in (
            "WIDTH",
            "CAMERA_HEIGHT",
            "FINAL_HEIGHT",
            "PIXEL_FORMAT",
            "STREAM_BUFFERS",
            "EXPOSURE_TIME",
            "GAIN",
            "ACQUISITION_LINE_RATE_ENABLE",
            "ACQUISITION_LINE_RATE",
            "ACQUISITION_MODE",
            "SOFTWARE_FFC_ENABLED",
            "FFC_TARGET_MODE",
            "FFC_GAIN_MIN",
            "FFC_GAIN_MAX",
            "FFC_ROW_BLOCK",
            "GROUP",
        ):
            lab_key = f"LAB_CAM_{side_env}_{field}"
            if lab_key in env and str(env[lab_key]).strip() != "":
                hw_env[f"CAM_{side_env}_{field}"] = str(env[lab_key]).strip()

    # Catch missing active camera serials before starting Arena discovery.
    missing_active = [
        side for side in active_sides
        if not str(hw_env.get(f"CAM_{SIDE_ENV_NAMES[side]}_SERIAL", "")).strip()
    ]
    if missing_active:
        hw_env.clear()
        hw_env.update(old_env)
        raise RuntimeError(
            "Lab camera serial missing for enabled side(s): " + ", ".join(missing_active)
        )

    return old_env


def _restore_hardware_env(ht_module: Any, old_env: Dict[str, str], old_trigger_mode: str) -> None:
    try:
        ht_module._ENV.clear()
        ht_module._ENV.update(old_env)
        ht_module.TRIGGER_MODE = old_trigger_mode
    except Exception:
        pass



def _resolve_existing_lab_images(capture_dir: Path, cfg: LabCameraConfig) -> tuple[Dict[str, str], str, str, Dict[str, Any], bool]:
    """Load an Apollo cycle or accept a manually assembled image-only folder.

    Manual folders are read-only; synthetic metadata is saved to LabOutput.
    """
    if not capture_dir.is_dir():
        raise NotADirectoryError(f"Selected LabCapture folder does not exist: {capture_dir}")

    meta_path = capture_dir / "lab_capture_metadata.json"
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(metadata.get("sku_name", "")).strip() != cfg.sku_name:
            raise ValueError(
                f"Capture SKU {metadata.get('sku_name')!r} != configured SKU {cfg.sku_name!r}"
            )
        raw_map = metadata.get("image_map")
        if not isinstance(raw_map, dict):
            raise ValueError(f"Capture metadata has no valid image_map: {meta_path}")
        image_map = {}
        for side in cfg.active_sides:
            raw_path = raw_map.get(side)
            if not raw_path:
                raise FileNotFoundError(f"Capture metadata is missing required side '{side}': {meta_path}")
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = capture_dir / candidate
            candidate = candidate.resolve()
            if not candidate.is_file():
                raise FileNotFoundError(f"Existing capture image missing for {side}: {candidate}")
            image_map[side] = str(candidate)
        cycle_id = str(metadata.get("cycle_id") or capture_dir.name)
        return image_map, cycle_id, capture_dir.parent.name, metadata, False

    # Manual capture folder: match exact side names, case-insensitively, and
    # avoid guessing from names such as sidewall1_preview.png or patches.
    allowed_extensions = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}
    files = [p for p in capture_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_extensions]
    by_stem: Dict[str, List[Path]] = {}
    for path in files:
        by_stem.setdefault(path.stem.casefold(), []).append(path)
    aliases = {"innerwall": ("innerwall", "inner"), "sidewall1": ("sidewall1",),
               "sidewall2": ("sidewall2",), "tread": ("tread",), "bead": ("bead",)}
    image_map: Dict[str, str] = {}
    for side in cfg.active_sides:
        matches = []
        for alias in aliases[side]:
            matches.extend(by_stem.get(alias, []))
        if not matches:
            raise FileNotFoundError(
                f"Manual capture missing '{side}' image in {capture_dir}. "
                f"Expected {side}.png (or .tif/.tiff/.bmp/.jpg/.jpeg). "
                f"Found: {', '.join(sorted(p.name for p in files)) or '(no images)'}"
            )
        if len(matches) != 1:
            raise ValueError(f"Ambiguous manual capture images for {side}: {[p.name for p in matches]}")
        image_map[side] = str(matches[0].resolve())

    # This uniquely identifies each manual inference run and avoids overwriting
    # a previous run against the same source folder.
    cycle_id = _make_cycle_id()
    date_folder = _today()
    metadata = {
        "cycle_id": cycle_id,
        "sku_name": cfg.sku_name,
        "tyre_name": cfg.tyre_name,
        "active_sides": list(cfg.active_sides),
        "capture_dir": str(capture_dir),
        "image_map": image_map,
        "ai_input_mode": "manual_existing_images_unverified",
        "trigger_mode": "none_manual_reuse",
        "plc_enabled": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_type": "manual_image_folder",
    }
    return image_map, cycle_id, date_folder, metadata, True



def scan_existing_lab_sides(
    capture_dir,
    media_root=None,
):
    """Inspect filenames and metadata without starting cameras or AI."""

    folder = Path(capture_dir).resolve()

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Capture folder does not exist: {folder}"
        )

    base = read_lab_camera_config(
        media_root,
        selected_sides=("sidewall1",),
    )

    available = {}
    errors = {}

    for side in ALL_SIDES:
        try:
            side_config = replace(
                base,
                active_sides=[side],
            )

            image_map, *_ = _resolve_existing_lab_images(
                folder,
                side_config,
            )

            available[side] = image_map[side]

        except (FileNotFoundError, ValueError) as exc:
            errors[side] = str(exc)

    return available, errors


def run_lab_camera_cycle(
    media_root: Optional[str | Path] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    inference_method: str = "patchcore",
    existing_capture_dir: Optional[str | Path] = None,
    selected_sides: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Run one lab camera software-trigger AI cycle.

    This is designed for the Test Mode page button:
        click button -> camera streams start -> software-trigger capture -> AI.

    It does not wait for PLC, does not send result to PLC, and does not write
    into production cycle folders.
    """
    cfg = read_lab_camera_config(
        media_root,
        selected_sides=selected_sides,
    )
    if not cfg.enabled:
        raise RuntimeError('LAB_CAMERA_MODE_ENABLED is False')
    method = str(inference_method).strip().lower()
    if method not in {'patchcore', 'dinov2', 'subpatch', 'compare', 'compare_all', 'resnet34', 'compare_four'}:
        raise ValueError(f'Unknown lab inference method: {inference_method}')

    env = load_env_file()
    env.update(read_saved_lab_camera_settings(media_root))
    if not existing_capture_dir and selected_sides is not None:
        camera_sides = _split_sides(
            _env_str(env, "LAB_ACTIVE_SIDES", "sidewall1,tread")
        )

        unavailable = set(cfg.active_sides) - set(camera_sides)

        if unavailable:
            raise ValueError(
                "Selected camera roles are not enabled: "
                + ", ".join(sorted(unavailable))
            )

    _log(
        progress_callback,
        "Inspection sides: " + ", ".join(cfg.active_sides),
    )

    manual_capture = False
    if existing_capture_dir:
        capture_dir = Path(existing_capture_dir).resolve()
        image_map, cycle_id, date_folder, metadata, manual_capture = _resolve_existing_lab_images(capture_dir, cfg)
        _log(progress_callback, f'Reusing {"manual image folder" if manual_capture else "saved lab capture"}: {capture_dir}')
        _log(progress_callback, f'Validated input sides: {", ".join(image_map)}')
    else:
        cycle_id = _make_cycle_id()
        date_folder = _today()
        capture_dir = cfg.capture_root / cfg.sku_name / date_folder / cycle_id
        capture_dir.mkdir(parents=True, exist_ok=True)
        image_map = {}

    if existing_capture_dir and selected_sides is not None:
        source_cycle_id = cycle_id

        cycle_id = "Cycle_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        date_folder = _today()

        metadata = dict(
            metadata,
            source_cycle_id=source_cycle_id,
            cycle_id=cycle_id,
            active_sides=list(image_map),
            image_map=dict(image_map),
        )

    output_dir = cfg.output_root / cfg.sku_name / date_folder / cycle_id
    output_dir.mkdir(parents=True,exist_ok=True)
    if manual_capture or (
        existing_capture_dir and selected_sides is not None
    ):
        # Do not create metadata next to or change the operator's source images.
        (output_dir / 'lab_capture_metadata.json').write_text(
            json.dumps(metadata, indent=2), encoding='utf-8'
        )
        _log(progress_callback, f'Manual capture metadata saved: {output_dir / "lab_capture_metadata.json"}')
    _log(progress_callback, f'Lab method={method} SKU={cfg.sku_name} cycle={cycle_id}')
    _log(progress_callback, 'PLC DISABLED. Software trigger only when capturing.')

    if not existing_capture_dir:
        import src.camera.HARDWARE_TRIGGER as HT
        old_env = dict(getattr(HT, "_ENV", {}) or {})
        old_trigger_mode = getattr(HT,'TRIGGER_MODE','plc_software')
        manager = None
        try:
            old_env = _copy_lab_camera_overrides_to_hardware_env(HT, env, cfg.active_sides)
            HT.TRIGGER_MODE = 'software'
            _log(progress_callback,'Connecting selected lab cameras...')
            manager = HT.MultiCameraManager(plc_interface=None)
            if not manager.cameras:
                raise RuntimeError('No lab cameras configured')
            _log_lab_capture_settings(progress_callback,manager,cfg.active_sides)
            manager.start_all_streams()
            _log(progress_callback,'Software-triggering camera capture...')
            captured=manager.capture_all(sides_to_capture=cfg.active_sides)
            ffc_stats={}
            for side in cfg.active_sides:
                img = captured.get(side)
                stats = _require_lab_ffc_applied(side, manager, img)
                ffc_stats[side] = stats
                path = capture_dir / f'{side}.png'
                _save_uint16_ffc_png_like_auto(path,img)
                image_map[side] = str(path)
                _log(progress_callback,f'SAVED {side}: {path}')
            metadata = {
                'cycle_id':cycle_id,'sku_name':cfg.sku_name,'tyre_name':cfg.tyre_name,
                'active_sides':list(image_map),'capture_dir':str(capture_dir),
                'image_map':image_map,'lab_ffc_stats':ffc_stats,
                'ai_input_mode':'native_depth_software_ffc_corrected_png','trigger_mode':'software',
                'plc_enabled':False,'created_at':datetime.now().isoformat(timespec='seconds')}
            (capture_dir/'lab_capture_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        finally:
            try:
                if manager is not None:
                    manager.close_all()
            finally:
                _restore_hardware_env(HT,old_env,old_trigger_mode)

    outputs={}
    if method in ('patchcore','compare','compare_all','compare_four'):
        from src.COMMON.cycle_engine import preload_live_runtimes,run_cycle
        _log(progress_callback,'Loading PatchCore runtimes...')
        runtimes=preload_live_runtimes(sku_name=cfg.sku_name,media_root=str(cfg.media_root),
                                      device=cfg.device,tyre_name=cfg.tyre_name,
                                      sides_to_run=list(image_map))
        _log(progress_callback,'Running PatchCore on shared capture...')
        outputs['patchcore']=run_cycle(image_map=image_map,runtimes=runtimes,
            output_root=str(output_dir/'PatchCore'),cycle_id=cycle_id,
            sides_to_run=list(image_map),sku_name=cfg.sku_name,tyre_name=cfg.tyre_name)
    if method in ('dinov2','compare','compare_all','compare_four'):
        from src.COMMON.lab_dinov2_adapter import run_dinov2_v10
        _log(progress_callback,'Validating DINOv2 assets and running V10...')
        outputs['dinov2']=run_dinov2_v10(cfg.media_root,cfg.sku_name,image_map,
                                        output_dir/'DINOv2',progress_callback)
    if method in ('subpatch', 'compare_all', 'compare_four'):
        from src.COMMON.lab_subpatch_adapter import run_subpatch_v3
        _log(progress_callback, 'Validating SubPatch V3 assets and running...')
        outputs['subpatch'] = run_subpatch_v3(cfg.media_root, cfg.sku_name, image_map,
                                             output_dir/'SubPatch', progress_callback)
    if method in ('resnet34', 'compare_four'):
        from src.COMMON.lab_resnet34_adapter import run_resnet34_v4
        _log(progress_callback, 'Validating ResNet34 V4 assets and running...')
        outputs['resnet34'] = run_resnet34_v4(cfg.media_root, cfg.sku_name, image_map,
                                               output_dir/'ResNet34', progress_callback)
    result={
        'lab_mode':True,'method':method,'algorithms':outputs,
        'cycle_id':cycle_id,'capture_dir':str(capture_dir),'output_dir':str(output_dir),
        'image_map':image_map,'plc_enabled':False,'send_result_to_plc':False,
        'ai_input_mode':metadata.get('ai_input_mode', 'unverified_existing_capture') if existing_capture_dir else 'native_depth_software_ffc_corrected_png',
        'final_label':str(outputs.get('patchcore',{}).get('final_label','COMPLETED')),
    }
    if method in ('compare','compare_all','compare_four'):
        compare_dir=output_dir/'Comparison'
        compare_dir.mkdir(exist_ok=True)
        (compare_dir/'comparison.json').write_text(json.dumps({
            'sku':cfg.sku_name,'cycle_id':cycle_id,'capture':image_map,
            'patchcore':outputs.get('patchcore'),'dinov2':outputs.get('dinov2'),'subpatch':outputs.get('subpatch'),'resnet34':outputs.get('resnet34'),
            'note':'Compare native outputs. DINOv2 summary is runner status only; do not infer agreement without parsed per-side verdicts.'
        },indent=2,default=str),encoding='utf-8')
        _log(progress_callback,'Selected comparison methods completed. Native results saved separately.')
    _log(progress_callback, 'LAB CYCLE COMPLETED: '+str(output_dir))
    return result
