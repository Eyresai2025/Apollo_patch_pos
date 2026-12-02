
"""Approved historical PostgreSQL migration checksums."""

APPROVED_CHECKSUMS = {
    "001_phase1_foundation.sql": frozenset({
        "310d4878619cb2306cd8654b6079fc0935fc13d8e99fba1fe85d0d76b624697f",
        "bedeae381cffcd08469372fc8b1328bf646e49f570db0ae29806270fa670d48d",
        "7d69d1f3f0a1e60dfccd0ec385c45956ec08811a3f5a86b9e3865ad622ef43d3",
        "0763b425323d4ea8b6db83e2507ae7a938730ca606659fb66352097dcf5f7c11",
    }),

    "002_sku_recipe_device_tables.sql": frozenset({
        "42decb91a0777210fda11d2e2c096efd60d5d4da3f42fcf382f063e060cd3deb",
        "fa54bb4764e221a4484f0c094390e8a5d08a5cdfe57b509bd34d1343ecf08354",
        "99accfd6612f3f75c4862250d6f45db3f0a9b3ec304ebf2615aa69a488201bd4",
        "d40256385d779ef6236d9883b49651c25845ebb6e5f2133b04bc5c9fd83347a3",
    }),

    "003_inspection_cycle_tables.sql": frozenset({
        "c5a2ed6da42edde67f16c8afa0a41d6684945b053eb7b1876e6ac249f87099e8",
        "91850965811ca67e1515453fc5fd8c9960e25e94c16d9b563a86adb49ae11744",
        "e95987e6ac0b94fd8867669d345044e2f904c34e2f58d8421dacc6624fcac98f",
        "753d987a131574c6d11ae8674255a905bbe35ceab310d070903783aa29be7044",
    }),

    "004_binary_asset_tables.sql": frozenset({
        "b68fb4d9028af00875f65e02ce57f64b0afdc31169961fce521b84fa10cc0690",
        "f7c8682bf542e76601f272c74fcf7c1023e5b0028e7436e299938fa440526697",
        "ae8b686ee901a6c77096700c607ed8b8647aebe18dd46c2c5a1909d6d04369e7",
        "d1f0eee94381db95a0beed452e0b28571f32207b0a8a0526df147efa50d9e60f",
    }),

    "005_action_catalog_ai_model_tables.sql": frozenset({
        "1619bce5310ee49249b896c3c0c368aeac53cd02543ab31ecd557aaf134d994f",
        "41bc2d777cad7111f27eb99d447b65d820c25526d8624feb85530e15c31a6151",
        "eb67c8e54de74ef832de7303c4aa61b42aad2ddab7e7c60a30841513dc42c4c8",
        "78204717498b340573079aaf43772cb32434cc86e37810005384f7e346d54f19",
    }),

    "006_final_runtime_cutover.sql": frozenset({
        "8fe813f2075b0e1b51b573e74263395ace5977ba6a0b58467cc7e792c890bd40",
        "1a7db2fc4f8cc43f0e42c97a571dc3adf1742534a66915fd7fa7555af1896442",
        "6f8987208ce4330e8c0198a8a0aba33862c6a677b63a9ca9ddfbd43767338b4a",
        "b2f5abd64e0ae1bd730dc2e63174f3f11a127b16d2a07ef52b60f611831b3e14",
    }),
}


def validate_migration_checksum(
    name: str,
    current_checksum: str,
    applied_checksum: str | None = None,
) -> None:
    """Accept only exact approved historical migration versions."""

    approved = APPROVED_CHECKSUMS.get(name)

    if approved is not None:
        if current_checksum not in approved:
            raise RuntimeError(
                f"Migration {name} has an unapproved file checksum."
            )

        if (
            applied_checksum is not None
            and applied_checksum not in approved
        ):
            raise RuntimeError(
                f"Migration {name} has an unapproved applied checksum."
            )

        return

    # All future migrations retain strict checksum validation.
    if (
        applied_checksum is not None
        and current_checksum != applied_checksum
    ):
        raise RuntimeError(
            f"Migration {name} was already applied but its "
            "checksum changed. Create a new migration instead."
        )
