import os
import tempfile
import unittest
from pathlib import Path

from src.COMMON.hardware_resource_manager import (
    ALL_HARDWARE_RESOURCES,
    RESOURCE_CAMERAS,
    RESOURCE_LASERS,
    RESOURCE_PLC,
    OWNER_SYSTEM_CHECK,
    OWNER_SYSTEM_READY,
    OWNER_LIVE,
    OWNER_DEVICE,
    OWNER_CAPTURE,
    OWNER_NEW_SKU,
    HardwareResourceBusyError,
    HardwareResourceManager,
    SingleInstanceGuard,
    format_hardware_conflicts,
    format_hardware_ownership,
)


ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "GUI.py"
FULL_CHECK = ROOT / "src" / "COMMON" / "full_hardware_check.py"
DEVICE = ROOT / "src" / "Pages" / "device_page.py"
CAPTURE = ROOT / "src" / "Pages" / "capture_settings_tab.py"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class HardwareResourceManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = HardwareResourceManager()

    def test_01_all_resources_are_explicit(self):
        self.assertEqual(
            ALL_HARDWARE_RESOURCES,
            (RESOURCE_PLC, RESOURCE_CAMERAS, RESOURCE_LASERS),
        )

    def test_02_acquire_all_is_atomic(self):
        state = self.manager.acquire(OWNER_LIVE, ALL_HARDWARE_RESOURCES)
        self.assertTrue(all(value == OWNER_LIVE for value in state.values()))

    def test_03_same_owner_reacquire_is_idempotent(self):
        self.manager.acquire(OWNER_DEVICE, (RESOURCE_CAMERAS, RESOURCE_LASERS))
        self.manager.acquire(OWNER_DEVICE, (RESOURCE_CAMERAS, RESOURCE_LASERS))
        self.assertTrue(
            self.manager.owned_by(OWNER_DEVICE, (RESOURCE_CAMERAS, RESOURCE_LASERS))
        )

    def test_04_conflict_does_not_partially_acquire(self):
        self.manager.acquire(OWNER_DEVICE, (RESOURCE_CAMERAS,))
        with self.assertRaises(HardwareResourceBusyError):
            self.manager.acquire(OWNER_CAPTURE, ALL_HARDWARE_RESOURCES)
        self.assertIsNone(self.manager.owner_for(RESOURCE_PLC))
        self.assertEqual(self.manager.owner_for(RESOURCE_CAMERAS), OWNER_DEVICE)
        self.assertIsNone(self.manager.owner_for(RESOURCE_LASERS))

    def test_05_conflicts_report_exact_owner(self):
        self.manager.acquire(OWNER_CAPTURE, (RESOURCE_PLC, RESOURCE_CAMERAS))
        conflicts = self.manager.conflicts(OWNER_LIVE, ALL_HARDWARE_RESOURCES)
        self.assertEqual(conflicts[RESOURCE_PLC], OWNER_CAPTURE)
        self.assertEqual(conflicts[RESOURCE_CAMERAS], OWNER_CAPTURE)
        self.assertNotIn(RESOURCE_LASERS, conflicts)

    def test_06_release_clears_only_matching_owner(self):
        self.manager.acquire(OWNER_DEVICE, (RESOURCE_CAMERAS,))
        self.manager.acquire(OWNER_SYSTEM_READY, (RESOURCE_PLC, RESOURCE_LASERS))
        self.manager.release(OWNER_DEVICE)
        self.assertIsNone(self.manager.owner_for(RESOURCE_CAMERAS))
        self.assertEqual(self.manager.owner_for(RESOURCE_PLC), OWNER_SYSTEM_READY)

    def test_07_transfer_system_ready_to_live(self):
        self.manager.acquire(OWNER_SYSTEM_READY, ALL_HARDWARE_RESOURCES)
        self.manager.transfer(OWNER_SYSTEM_READY, OWNER_LIVE, ALL_HARDWARE_RESOURCES)
        self.assertTrue(self.manager.owned_by(OWNER_LIVE, ALL_HARDWARE_RESOURCES))

    def test_08_transfer_requires_source_owner(self):
        self.manager.acquire(OWNER_DEVICE, (RESOURCE_CAMERAS,))
        with self.assertRaises(HardwareResourceBusyError):
            self.manager.transfer(OWNER_SYSTEM_READY, OWNER_LIVE, ALL_HARDWARE_RESOURCES)

    def test_09_new_sku_can_hold_shared_stack(self):
        self.manager.acquire(OWNER_SYSTEM_READY, ALL_HARDWARE_RESOURCES)
        self.manager.transfer(OWNER_SYSTEM_READY, OWNER_NEW_SKU, ALL_HARDWARE_RESOURCES)
        self.assertTrue(self.manager.owned_by(OWNER_NEW_SKU, ALL_HARDWARE_RESOURCES))

    def test_10_lease_releases_after_context(self):
        with self.manager.lease(OWNER_CAPTURE, (RESOURCE_CAMERAS, RESOURCE_LASERS)):
            self.assertTrue(
                self.manager.owned_by(OWNER_CAPTURE, (RESOURCE_CAMERAS, RESOURCE_LASERS))
            )
        self.assertTrue(self.manager.all_free())

    def test_11_unknown_resource_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.acquire(OWNER_LIVE, ("unknown",))

    def test_12_formatters_are_operator_readable(self):
        self.manager.acquire(OWNER_LIVE, ALL_HARDWARE_RESOURCES)
        text = format_hardware_ownership(self.manager.snapshot())
        self.assertIn("PLC=LIVE", text)
        self.assertIn("CAMERAS=LIVE", text)
        busy = format_hardware_conflicts({RESOURCE_CAMERAS: OWNER_LIVE})
        self.assertIn("CAMERAS is owned by LIVE", busy)

    @unittest.skipIf(os.name == "nt", "POSIX fallback contract test")
    def test_13_single_instance_second_guard_is_denied(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "apollo.lock"
            first = SingleInstanceGuard(lock_path=lock)
            second = SingleInstanceGuard(lock_path=lock)
            try:
                self.assertTrue(first.acquire())
                self.assertFalse(second.acquire())
            finally:
                second.release()
                first.release()

    @unittest.skipIf(os.name == "nt", "POSIX fallback contract test")
    def test_14_single_instance_reacquires_after_release(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "apollo.lock"
            first = SingleInstanceGuard(lock_path=lock)
            second = SingleInstanceGuard(lock_path=lock)
            self.assertTrue(first.acquire())
            first.release()
            try:
                self.assertTrue(second.acquire())
            finally:
                second.release()


class AP105IntegrationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gui = read(GUI)
        cls.full = read(FULL_CHECK)
        cls.device = read(DEVICE)
        cls.capture = read(CAPTURE)

    def test_15_gui_installs_single_instance_guard(self):
        self.assertIn("SingleInstanceGuard", self.gui)
        self.assertIn("Apollo Already Running", self.gui)
        self.assertIn("instance_guard.acquire()", self.gui)

    def test_16_single_instance_guard_precedes_controller_start(self):
        self.assertLess(
            self.gui.index("instance_guard.acquire()"),
            self.gui.index("controller = ApolloApplicationController(app)"),
        )

    def test_17_mutex_is_held_through_hardware_cleanup(self):
        cleanup_index = self.gui.index("cleanup_camera_resources()", self.gui.index("def main():"))
        release_index = self.gui.index("instance_guard.release()", self.gui.index("def main():"))
        self.assertLess(cleanup_index, release_index)

    def test_18_full_hardware_check_reserves_and_transfers_ownership(self):
        self.assertIn("ownership.acquire(OWNER_SYSTEM_CHECK", self.full)
        self.assertIn("OWNER_SYSTEM_READY", self.full)
        self.assertIn("ownership.transfer(", self.full)

    def test_19_hardware_state_release_releases_ready_owner(self):
        block = self.full[self.full.index("def release_hardware_state_resources"):]
        self.assertIn("ownership.release(OWNER_SYSTEM_READY)", block)

    def test_20_device_and_capture_pages_have_exclusive_page_leases(self):
        self.assertIn("OWNER_DEVICE", self.gui)
        self.assertIn("_prepare_direct_hardware_page", self.gui)
        self.assertIn("OWNER_CAPTURE", self.gui)
        self.assertIn("ALL_HARDWARE_RESOURCES", self.gui)

    def test_21_live_and_new_sku_use_shared_ready_transfer(self):
        self.assertIn('_acquire_shared_ready_owner(OWNER_LIVE, "Live Inspection")', self.gui)
        self.assertIn('_acquire_shared_ready_owner(OWNER_NEW_SKU, "New SKU")', self.gui)
        self.assertIn("_restore_shared_ready_owner(OWNER_LIVE)", self.gui)

    def test_22_existing_page_cleanup_remains_source_of_truth(self):
        self.assertIn("def cleanup_device_page", self.device)
        self.assertIn("self.camera_manager.close_all()", self.device)
        self.assertIn("def shutdown(self)", self.capture)
        self.assertIn("self.laser_page.shutdown()", self.capture)


if __name__ == "__main__":
    unittest.main()
