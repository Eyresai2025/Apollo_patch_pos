"""AP-108 production storage admission and conservative retention/archive helpers.

The Live gate reuses the existing STORAGE_MIN_FREE_GB configuration. No new
production threshold is introduced by this module.

Retention is intentionally NOT automatic. Only FINALIZED cycle journals are
eligible for an explicit archive plan. Active, interrupted, failed, missing-
journal, current-day and unverified archive data are protected.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.COMMON.config import get_config_manager
from src.COMMON.cycle_journal import (
    STATE_FINALIZED,
    active_index_path,
    load_cycle_journal,
)

GB = float(1024 ** 3)
DEFAULT_STORAGE_MIN_FREE_GB = 20.0  # preserves existing ComponentHealthService fallback
PRODUCTION_CATEGORIES = (
    "Capture_Input",
    "Output",
    "Laser_Capture",
    "cycle_time_breakdown",
)


class StorageAdmissionError(RuntimeError):
    """Raised when a production cycle must not start because storage is unsafe."""

    def __init__(self, report: Mapping[str, Any]):
        self.report = dict(report or {})
        super().__init__(format_storage_admission(self.report))


def resolve_storage_min_free_gb() -> float:
    """Return the existing STORAGE_MIN_FREE_GB value without adding new config keys."""
    try:
        manager = get_config_manager()
        value = float(manager.get_float("STORAGE_MIN_FREE_GB", DEFAULT_STORAGE_MIN_FREE_GB))
    except Exception:
        value = DEFAULT_STORAGE_MIN_FREE_GB
    if value < 0:
        # A negative safety threshold is invalid; fail closed to the existing
        # conservative default rather than silently disabling admission.
        return DEFAULT_STORAGE_MIN_FREE_GB
    return value


def _nearest_existing_path(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def _probe_writable(directory: Path) -> Tuple[bool, Optional[str]]:
    """Perform a tiny write/fsync/delete probe in the target directory."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, probe_path = tempfile.mkstemp(prefix=".apollo_storage_probe_", dir=str(directory))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(b"APOLLO_STORAGE_PROBE")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            try:
                os.unlink(probe_path)
            except OSError:
                pass
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def check_storage_admission(
    media_root: str | os.PathLike[str],
    *,
    min_free_gb: Optional[float] = None,
    probe_writable: bool = True,
) -> Dict[str, Any]:
    """Check whether Apollo may safely start another production tyre cycle.

    This gate is intentionally small and deterministic:
      * media root must resolve to an accessible filesystem;
      * configured free-space threshold must be met;
      * media root must be writable when ``probe_writable`` is enabled.

    Capture_Input, Output, Laser_Capture and timing outputs all live under the
    same Apollo media root, so checking that filesystem protects the large
    per-cycle production artifacts without duplicating per-folder policies.
    """
    root = Path(media_root).expanduser().resolve()
    threshold = resolve_storage_min_free_gb() if min_free_gb is None else float(min_free_gb)
    report: Dict[str, Any] = {
        "ok": False,
        "status": "HOLD",
        "path": str(root),
        "min_required_gb": round(max(0.0, threshold), 3),
        "free_gb": None,
        "total_gb": None,
        "used_gb": None,
        "writable": False,
        "writability_error": None,
        "reason": "Storage admission check failed",
    }

    if threshold < 0:
        report["reason"] = "STORAGE_MIN_FREE_GB cannot be negative"
        return report

    try:
        usage_target = _nearest_existing_path(root)
        usage = shutil.disk_usage(str(usage_target))
        report["free_gb"] = round(usage.free / GB, 3)
        report["total_gb"] = round(usage.total / GB, 3)
        report["used_gb"] = round(usage.used / GB, 3)
    except Exception as exc:
        report["reason"] = f"Unable to read storage capacity: {type(exc).__name__}: {exc}"
        return report

    if probe_writable:
        writable, error = _probe_writable(root)
    else:
        writable, error = True, None
    report["writable"] = bool(writable)
    report["writability_error"] = error

    if not writable:
        report["reason"] = f"Storage path is not writable: {error or 'write probe failed'}"
        return report

    if float(report["free_gb"]) < threshold:
        report["reason"] = (
            f"Free storage {float(report['free_gb']):.1f} GB is below required "
            f"{threshold:.1f} GB"
        )
        return report

    report["ok"] = True
    report["status"] = "PASS"
    report["reason"] = "Storage admission PASS"
    return report


def assert_storage_admission_ready(
    media_root: str | os.PathLike[str],
    *,
    min_free_gb: Optional[float] = None,
    probe_writable: bool = True,
) -> Dict[str, Any]:
    report = check_storage_admission(
        media_root,
        min_free_gb=min_free_gb,
        probe_writable=probe_writable,
    )
    if not report.get("ok"):
        raise StorageAdmissionError(report)
    return report


def format_storage_admission(report: Mapping[str, Any]) -> str:
    report = dict(report or {})
    status = str(report.get("status") or ("PASS" if report.get("ok") else "HOLD"))
    free = report.get("free_gb")
    minimum = report.get("min_required_gb")
    path = report.get("path") or "-"
    reason = report.get("reason") or "Storage admission check failed"
    free_text = "unknown" if free is None else f"{float(free):.1f} GB"
    min_text = "-" if minimum is None else f"{float(minimum):.1f} GB"
    return f"{status} | free={free_text} | required={min_text} | path={path} | {reason}"


def _read_active_journal_paths(media_root: Path) -> set[str]:
    index_path = active_index_path(media_root)
    if not index_path.is_file():
        return set()
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        # Corrupt/unreadable active index is a reason to protect everything,
        # not a reason to guess that no cycles are active.
        return {"__ACTIVE_INDEX_UNREADABLE__"}

    paths: set[str] = set()
    for item in payload.get("journals", []) if isinstance(payload, dict) else []:
        if isinstance(item, str):
            paths.add(str(Path(item).expanduser().resolve()))
        elif isinstance(item, dict):
            raw = item.get("path") or item.get("journal_path")
            if raw:
                paths.add(str(Path(str(raw)).expanduser().resolve()))
    return paths


def _parse_date_folder(value: str) -> Optional[date]:
    try:
        return datetime.strptime(str(value), "%d-%m-%Y").date()
    except Exception:
        return None


def _artifact_paths_for_cycle(media_root: Path, relative_cycle: Path) -> Dict[str, str]:
    return {
        category: str((media_root / category / relative_cycle).resolve())
        for category in PRODUCTION_CATEGORIES
    }


def build_retention_plan(
    media_root: str | os.PathLike[str],
    *,
    older_than_days: int,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Return a conservative plan of FINALIZED cycles eligible for archiving.

    No file is copied or deleted by this function. ``older_than_days`` is always
    explicit: AP-108 does not invent a production retention duration.
    """
    root = Path(media_root).expanduser().resolve()
    days = int(older_than_days)
    if days < 1:
        raise ValueError("older_than_days must be at least 1")

    today_value = today or date.today()
    cutoff = today_value - timedelta(days=days)
    capture_root = root / "Capture_Input"
    active_paths = _read_active_journal_paths(root)
    protect_all_for_index_error = "__ACTIVE_INDEX_UNREADABLE__" in active_paths

    candidates: List[Dict[str, Any]] = []
    protected: List[Dict[str, Any]] = []

    if not capture_root.is_dir():
        return {
            "media_root": str(root),
            "older_than_days": days,
            "cutoff_date": cutoff.isoformat(),
            "candidates": [],
            "protected": [],
        }

    for journal_path in sorted(capture_root.glob("*/*/*/Cycle_*/cycle_journal.json")):
        cycle_dir = journal_path.parent
        try:
            relative_cycle = cycle_dir.relative_to(capture_root)
        except ValueError:
            continue

        parts = relative_cycle.parts
        if len(parts) != 4:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "unexpected_cycle_layout"})
            continue
        sku_name, date_folder, barcode_folder, cycle_id = parts
        cycle_date = _parse_date_folder(date_folder)

        journal_resolved = str(journal_path.resolve())
        if protect_all_for_index_error:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "active_index_unreadable"})
            continue
        if journal_resolved in active_paths:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "active_cycle"})
            continue
        if cycle_date is None:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "invalid_date_folder"})
            continue
        if cycle_date >= today_value:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "current_or_future_date"})
            continue
        if cycle_date > cutoff:
            protected.append({"cycle_dir": str(cycle_dir), "reason": "retention_age_not_reached"})
            continue

        try:
            journal = load_cycle_journal(journal_path)
        except Exception as exc:
            protected.append({
                "cycle_dir": str(cycle_dir),
                "reason": "journal_unreadable",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue
        state = str(journal.get("state") or "").upper()
        if state != STATE_FINALIZED:
            protected.append({
                "cycle_dir": str(cycle_dir),
                "reason": "journal_not_finalized",
                "state": state or "UNKNOWN",
            })
            continue

        artifact_paths = _artifact_paths_for_cycle(root, relative_cycle)
        existing_artifacts = {
            category: path
            for category, path in artifact_paths.items()
            if Path(path).exists()
        }
        candidates.append({
            "sku_name": sku_name,
            "date_folder": date_folder,
            "barcode_folder": barcode_folder,
            "cycle_id": cycle_id,
            "journal_path": journal_resolved,
            "cycle_dir": str(cycle_dir.resolve()),
            "relative_cycle": relative_cycle.as_posix(),
            "state": state,
            "artifact_paths": existing_artifacts,
        })

    return {
        "media_root": str(root),
        "older_than_days": days,
        "cutoff_date": cutoff.isoformat(),
        "candidates": candidates,
        "protected": protected,
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _files_with_hashes(root: Path) -> Dict[str, str]:
    if not root.exists():
        return {}
    return {
        file.relative_to(root).as_posix(): _sha256_file(file)
        for file in sorted(root.rglob("*"))
        if file.is_file()
    }


def archive_retention_candidate(
    candidate: Mapping[str, Any],
    *,
    archive_root: str | os.PathLike[str],
    delete_source_after_verify: bool = False,
) -> Dict[str, Any]:
    """Archive one previously planned FINALIZED cycle and verify byte hashes.

    Source deletion is opt-in and occurs only after every copied file hash
    matches and an archive manifest has been atomically persisted.
    """
    item = dict(candidate or {})
    if str(item.get("state") or "").upper() != STATE_FINALIZED:
        raise ValueError("Only FINALIZED retention candidates may be archived")

    relative_cycle = Path(str(item.get("relative_cycle") or ""))
    if len(relative_cycle.parts) != 4:
        raise ValueError("Retention candidate has invalid relative_cycle")

    destination_root = Path(archive_root).expanduser().resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    source_artifacts = dict(item.get("artifact_paths") or {})
    copied: Dict[str, Dict[str, Any]] = {}

    for category in PRODUCTION_CATEGORIES:
        source_raw = source_artifacts.get(category)
        if not source_raw:
            continue
        source = Path(source_raw).expanduser().resolve()
        if not source.exists():
            continue
        destination = destination_root / category / relative_cycle
        source_hashes = _files_with_hashes(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        reused_existing_archive = False
        if destination.exists():
            # Never destroy/overwrite an existing archive silently. Reuse it
            # only when it already matches the current finalized source bytes.
            destination_hashes = _files_with_hashes(destination)
            if source_hashes != destination_hashes:
                raise FileExistsError(
                    f"Archive destination already exists with different content: {destination}"
                )
            reused_existing_archive = True
        else:
            shutil.copytree(source, destination, copy_function=shutil.copy2)
            destination_hashes = _files_with_hashes(destination)
            if source_hashes != destination_hashes:
                raise IOError(f"Archive verification failed for {category}: checksum mismatch")
        copied[category] = {
            "source": str(source),
            "archive": str(destination),
            "file_count": len(source_hashes),
            "sha256": source_hashes,
            "reused_existing_archive": reused_existing_archive,
        }

    if not copied:
        raise FileNotFoundError("Retention candidate has no existing artifact directories to archive")

    manifest = {
        "schema_version": 1,
        "archived_at": datetime.now().isoformat(timespec="seconds"),
        "relative_cycle": relative_cycle.as_posix(),
        "state": STATE_FINALIZED,
        "verified": True,
        "delete_source_after_verify": bool(delete_source_after_verify),
        "artifacts": copied,
    }
    manifest_path = destination_root / "manifests" / relative_cycle / "archive_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, manifest_path)

    deleted: List[str] = []
    if delete_source_after_verify:
        # Re-verify from manifest immediately before deletion.
        for category, data in copied.items():
            archive_path = Path(data["archive"])
            if _files_with_hashes(archive_path) != data["sha256"]:
                raise IOError(f"Archive changed before deletion for {category}; source preserved")
        for category in PRODUCTION_CATEGORIES:
            data = copied.get(category)
            if not data:
                continue
            source = Path(data["source"])
            if source.exists():
                shutil.rmtree(source)
                deleted.append(str(source))

    return {
        "ok": True,
        "verified": True,
        "manifest_path": str(manifest_path),
        "archived_categories": list(copied),
        "deleted_sources": deleted,
    }
