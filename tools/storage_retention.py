"""Manual AP-108 retention/archive utility.

Dry-run is the default. No source files are deleted unless BOTH --execute and
--delete-source are provided and archive checksum verification succeeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.COMMON.storage_safety import build_retention_plan, archive_retention_candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Apollo finalized-cycle storage retention utility")
    parser.add_argument("--media-root", required=True)
    parser.add_argument("--older-than-days", required=True, type=int)
    parser.add_argument("--archive-root", default="")
    parser.add_argument("--execute", action="store_true", help="Copy and verify eligible cycles")
    parser.add_argument("--delete-source", action="store_true", help="Delete local source only after verified archive")
    args = parser.parse_args()

    plan = build_retention_plan(args.media_root, older_than_days=args.older_than_days)
    print(json.dumps({
        "media_root": plan["media_root"],
        "cutoff_date": plan["cutoff_date"],
        "candidate_count": len(plan["candidates"]),
        "protected_count": len(plan["protected"]),
        "candidates": plan["candidates"],
    }, indent=2))

    if not args.execute:
        print("\nDRY RUN ONLY - no files copied or deleted.")
        return 0
    if not args.archive_root:
        parser.error("--archive-root is required with --execute")

    results = []
    for candidate in plan["candidates"]:
        results.append(
            archive_retention_candidate(
                candidate,
                archive_root=args.archive_root,
                delete_source_after_verify=args.delete_source,
            )
        )
    print(json.dumps({"executed": len(results), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
