from __future__ import annotations

"""Cropping engine router.

Version 1 is the existing Apollo cropping service and is intentionally left
unchanged. Version 2 changes only Sidewall1 and Sidewall2; Tread, Inner Side and
Bead continue to use the existing Version 1 offset-cropping implementation.
"""

from typing import Any, Dict

from .cropping_service import run_crop_job as run_crop_job_v1
from .cropping_service_v2 import run_crop_job_v2


def normalize_version(value: object) -> str:
    text = str(value or "v1").strip().lower().replace(" ", "")
    if text in {"2", "v2", "version2", "version_2"}:
        return "v2"
    return "v1"


def run_crop_job_versioned(
    job: Dict[str, Any],
    status_callback=None,
) -> Dict[str, Any]:
    version = normalize_version(job.get("cropping_version", "v1"))
    role = str(job.get("role") or "").strip().lower()

    if version == "v2" and role in {"sidewall1", "sidewall2"}:
        return run_crop_job_v2(job, status_callback)

    # Version 1 path is exactly the current production service. V2 also routes
    # Tread/Inner/Bead here because their existing offset logic is unchanged.
    return run_crop_job_v1(job, status_callback)
