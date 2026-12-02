
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.COMMON.postgres.migration_checksums import (
    APPROVED_CHECKSUMS,
    validate_migration_checksum,
)
from src.COMMON.postgres.migrations import MigrationRunner


ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "database" / "migrations"


@pytest.mark.parametrize("name", sorted(APPROVED_CHECKSUMS))
def test_all_approved_versions_are_compatible(name):
    approved = APPROVED_CHECKSUMS[name]

    assert len(approved) == 4

    for current in approved:
        assert len(current) == 64

        validate_migration_checksum(name, current)

        for applied in approved:
            validate_migration_checksum(
                name, current, applied
            )


@pytest.mark.parametrize("name", sorted(APPROVED_CHECKSUMS))
def test_unknown_checksums_rejected(name):
    approved = next(iter(APPROVED_CHECKSUMS[name]))
    unknown = "0" * 64

    with pytest.raises(RuntimeError):
        validate_migration_checksum(
            name, unknown, approved
        )

    with pytest.raises(RuntimeError):
        validate_migration_checksum(
            name, approved, unknown
        )

    with pytest.raises(RuntimeError):
        validate_migration_checksum(
            name, unknown, unknown
        )

    with pytest.raises(RuntimeError):
        validate_migration_checksum(name, unknown)


@pytest.mark.parametrize("name", sorted(APPROVED_CHECKSUMS))
def test_repository_migrations_are_approved(name):
    path = MIGRATIONS / name

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert checksum in APPROVED_CHECKSUMS[name]


def test_future_migrations_remain_strict():
    name = "007_ai_model_type_default.sql"

    original = "a" * 64
    modified = "b" * 64

    validate_migration_checksum(name, original)

    validate_migration_checksum(
        name, original, original
    )

    with pytest.raises(RuntimeError):
        validate_migration_checksum(
            name, modified, original
        )


def test_runner_skips_approved_historical_migration(
    tmp_path, monkeypatch
):
    name = "001_phase1_foundation.sql"

    source = MIGRATIONS / name
    target = tmp_path / name
    target.write_bytes(source.read_bytes())

    current = hashlib.sha256(
        target.read_bytes()
    ).hexdigest()

    historical = next(
        checksum
        for checksum in APPROVED_CHECKSUMS[name]
        if checksum != current
    )

    manager = Mock()
    manager.settings.schema = "apollo"

    manager.fetch_one.return_value = {
        "checksum_sha256": historical
    }

    runner = MigrationRunner(
        manager=manager,
        migrations_dir=tmp_path,
    )

    monkeypatch.setattr(
        runner,
        "_ensure_tracking_table",
        lambda: None,
    )

    results = runner.apply_all()

    assert len(results) == 1
    assert results[0].status == "SKIPPED"
    assert results[0].checksum == historical

    manager.connection.assert_not_called()
