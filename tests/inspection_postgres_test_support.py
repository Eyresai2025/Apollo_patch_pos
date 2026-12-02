"""Isolated test support for PostgreSQL inspection repositories."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from src.COMMON.inspection_repository import InspectionRepository


def make_repository(outbox=None, manager=None):
    if manager is None:
        manager = MagicMock()
        manager.settings.schema = "apollo"
        manager.fetch_one.return_value = {"count": 0}
        manager.fetch_all.return_value = []

    config = SimpleNamespace(
        gridfs_enabled=False,
        offline_outbox_enabled=True,
    )

    with patch(
        "src.COMMON.inspection_repository.get_config",
        return_value=SimpleNamespace(inspection=config),
    ):
        repository = InspectionRepository(
            manager=manager,
            outbox=outbox,
        )

    return repository, manager


def assert_upsert_contract(case, sample):
    repository, manager = make_repository()

    cursor = (
        manager.connection.return_value
        .__enter__.return_value
        .cursor.return_value
        .__enter__.return_value
    )

    row_id = uuid4()

    cursor.fetchone.side_effect = [
        {
            "id": row_id,
            "document_revision": 1,
        },
        {
            "id": row_id,
            "document_revision": 2,
        },
    ]

    first = repository.save_cycle(
        sample,
        lifecycle_status="AI_COMPLETED",
        store_images=False,
    )

    second = repository.save_cycle(
        sample,
        operator={"username": "operator01"},
        plc_status={
            "sent": True,
            "display": "REJECT Sent",
        },
        final_result="REJECT",
        lifecycle_status="COMPLETED",
        store_images=False,
    )

    case.assertTrue(first["success"])
    case.assertTrue(second["success"])

    case.assertEqual(first["status"], "INSERTED")
    case.assertEqual(second["status"], "UPDATED")

    case.assertEqual(
        first["cycle_uid"],
        second["cycle_uid"],
    )

    case.assertEqual(
        first["postgres_id"],
        second["postgres_id"],
    )

    case.assertEqual(first["document_revision"], 1)
    case.assertEqual(second["document_revision"], 2)

    calls = cursor.execute.call_args_list

    upserts = [
        call for call in calls
        if "ON CONFLICT (cycle_uid)" in
        call.args[0].as_string()
    ]

    case.assertEqual(len(upserts), 2)

    first_params = upserts[0].args[1]
    second_params = upserts[1].args[1]

    case.assertEqual(
        first_params["cycle_uid"],
        second_params["cycle_uid"],
    )

    case.assertIn(
        "document_revision = existing.document_revision + 1",
        upserts[1].args[0].as_string(),
    )

    document = second_params["inspection_document"].obj

    case.assertEqual(
        document["operator"]["username"],
        "operator01",
    )

    case.assertEqual(
        document["plc"]["display"],
        "REJECT Sent",
    )

    case.assertEqual(
        document["lifecycle_status"],
        "COMPLETED",
    )

    case.assertEqual(
        document["storage_status"]["metadata_backend"],
        "POSTGRESQL",
    )

    case.assertTrue(
        document["storage_status"]["postgres_saved"]
    )

    case.assertFalse(
        document["storage_status"]["mongo_saved"]
    )

    events = [
        call for call in calls
        if "inspection_cycle_events" in
        call.args[0].as_string()
    ]

    case.assertEqual(len(events), 2)

    case.assertEqual(
        events[0].args[1][2],
        "AI_COMPLETED",
    )

    case.assertEqual(
        events[1].args[1][2],
        "COMPLETED",
    )

    case.assertEqual(
        events[1].args[1][5].obj["document_revision"],
        2,
    )
