import os
import gc
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.COMMON.structured_logging import get_logger
logger = get_logger(__name__, component="INSPECTION")
from src.COMMON.cycle_timing_reporter import save_cycle_timing_report
from src.COMMON.cycle_timing_sla import (
    evaluate_cycle_timing_sla_from_env,
    format_timing_sla_summary,
)
from src.COMMON.barcode_context import BarcodeContext, build_barcode_context
from src.COMMON.camera_failure_recovery import (
    LIVE_CAMERA_ALARM_CODE,
    LIVE_CAMERA_ALARM_SOURCE,
    build_live_camera_failure_alarm,
    build_live_camera_recovery_targets,
    format_live_camera_failure,
)
from src.COMMON.ai_bundle_preflight import format_ai_bundle_preflight
from src.COMMON.inspection_failure_policy import (
    evaluate_inspection_result,
    format_inspection_hold,
)
from src.COMMON.capture_image_io import (
    TIFF_DEFLATE_EXTENSION,
    write_capture_image,
)
from src.COMMON.storage_safety import (
    assert_storage_admission_ready,
    format_storage_admission,
)
from src.COMMON.cycle_journal import (
    STATE_AI_COMPLETED,
    STATE_AI_STARTED,
    STATE_CAPTURED,
    STATE_IMAGES_SAVED,
    STATE_TRIGGERED,
    create_cycle_journal,
    discard_cycle_journal,
    mark_cycle_failed,
    update_cycle_journal,
)
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable
import traceback
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot
 
from src.COMMON.db import save_cycle_metadata, get_alarm_service
from src.COMMON.inspection_activity_gate import begin_production, end_production
from src.COMMON.cycle_engine import (
    DEVICE,
    CAMERA_CAPTURE_ENABLED,
    R_ALIGN_GPU_CONCURRENCY,
    YOLO_GPU_CONCURRENCY,
    _normalize_device,
    _resolve_sides,
    _required_file,
    _get_sku_calibration_dir,
    _get_sku_artifacts_dir,
    _get_today_capture_root,
    build_cycle_capture_dir,
    capture_and_save_images,
    build_image_map_from_capture_dir,
    build_local_image_map,
    build_all_runtimes,
    _apply_tyre_name_to_runtimes,
    _maybe_warmup_runtimes,
    run_cycle,
    preload_live_runtimes,
    clear_runtime_cache,
)
 
from src.camera.HARDWARE_TRIGGER import (
    TRIGGER_MODE,
    BEAD_TRIGGER_DB,
    BEAD_TRIGGER_BYTE,
    BEAD_TRIGGER_BIT,
    get_camera_to_side_map,
    get_side_to_camera_map,
)
from src.device.sku_profile_runtime import load_sku_camera_profile
from src.Laser.live_laser_cycle_service import LiveLaserCycleService
try:
    from src.COMMON.live_inspection_state import set_live_progress
except Exception:
    def set_live_progress(*args, **kwargs):
        pass


# =========================================================
# CONTINUOUS CYCLE WORKER (Runs in background thread)
# =========================================================
 
class ContinuousCycleWorker(QObject):
    """
    Worker that runs in a QThread.
    Monitors PLC tag (software mode) or waits for hardware trigger.
    Orchestrates camera capture and the configured inspection pipeline.
    """
   
    # Signals for GUI communication
    capture_started = pyqtSignal(str)
    capture_completed = pyqtSignal(dict)
    images_saved = pyqtSignal(dict)
    processing_started = pyqtSignal(str)
    processing_progress = pyqtSignal(str, str)
    processing_completed = pyqtSignal(dict)
    processing_error = pyqtSignal(str)
    status_update = pyqtSignal(str)
    finished = pyqtSignal()
    error = pyqtSignal(str)
    ready_for_inspection = pyqtSignal(str)
    barcode_required = pyqtSignal(dict)
   
    def __init__(
        self,
        media_root: str,
        sku_name: str,
        tyre_name: str,
        device: str,
        seg_model_a_path: str,
        seg_model_b_path: str,
        r_detector_path: str,
        multi_camera_manager,
        min_capture_interval: float = 2.0,
        sides_to_run: Optional[List[str]] = None,
        capture_sides: Optional[List[str]] = None,
        side_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        auto_preload: bool = True,
        barcode: str = "",
    ):
        super().__init__()
        self.media_root = os.path.abspath(media_root)
        self.sku_name = sku_name
        self.tyre_name = tyre_name
        self._barcode_lock = threading.RLock()
        self._barcode_ready_event = threading.Event()
        self._current_barcode: Optional[BarcodeContext] = None
        if str(barcode or "").strip():
            self.set_next_barcode(barcode)
        self.device = _normalize_device(device)
        self.seg_model_a_path = seg_model_a_path
        self.seg_model_b_path = seg_model_b_path
        self.r_detector_path = r_detector_path
        self.multi_camera_manager = multi_camera_manager
        self.min_capture_interval = min_capture_interval
        self.sides_to_run = _resolve_sides(sides_to_run)
        self.capture_sides = capture_sides or [
            "sidewall1",
            "sidewall2",
            "innerwall",
            "tread",
            "bead",
        ]
        self.side_configs = side_configs
        self.auto_preload = auto_preload
        self.require_ready_confirmation = True
        self._ready_confirm_event = threading.Event()
        self._stop_event = threading.Event()
        self._stopping = False
        self._is_running = False
        self._cleanup_lock = threading.Lock()
        self._cleanup_done = False
        self._cycle_state_lock = threading.Lock()
        self._cycle_active = False
        self._graceful_stop_requested = False
        self._streams_started = False
        self.live_laser_service = None
        self._runtimes_preloaded = False
        self._runtimes = None
        self._ai_bundle_preflight_report: Optional[Dict[str, Any]] = None
        self.is_hardware = (TRIGGER_MODE == "hardware")
       
        self.camera_to_side = get_camera_to_side_map()
        self.side_to_camera = get_side_to_camera_map()
        self._camera_alarm_service = None
        os.makedirs(self.media_root, exist_ok=True)
   
    @pyqtSlot()
    def run(self):
        """Main loop - monitors trigger and orchestrates everything"""
        self._is_running = True
        capture_count = 0
        last_capture_time = 0
       
        self.status_update.emit("=" * 50)
        self.status_update.emit(" Starting Continuous Inspection System")
        self.status_update.emit(f"   Trigger Mode: {TRIGGER_MODE.upper()}")
        self.status_update.emit(f"   SKU: {self.sku_name}")
        self.status_update.emit(f"   Tyre profile: {self.tyre_name}")
        initial_barcode = self.get_current_barcode()
        self.status_update.emit(
            f"   Barcode: {initial_barcode.raw if initial_barcode else '-'}"
        )
        self.status_update.emit(f"   Device: {self.device}")
        self.status_update.emit(f"   Min Interval: {self.min_capture_interval}s")
        self.status_update.emit(f"   Sides: {', '.join(self.sides_to_run)}")
        self.status_update.emit("=" * 50)

        # AP-108: fail closed before model preload/hardware arm if the runtime
        # media filesystem is unsafe. The same gate runs again before every
        # barcode/trigger cycle because disk state can change while Live stays open.
        if not self._require_storage_admission("LIVE_START"):
            self._is_running = False
            self.finished.emit()
            return
       
        # AP-042 mandatory AI preflight: Live must have a completely valid and
        # loaded selected-SKU AI bundle before any camera stream, laser arming or
        # PLC trigger wait can begin.  auto_preload is retained for API
        # compatibility, but Live safety always requires this pre-arm load/gate.
        if not self._runtimes_preloaded:
            try:
                if not self.auto_preload:
                    self.status_update.emit(
                        " AI preflight requires runtime preload before hardware arm; loading now..."
                    )
                self._preload_runtimes()
            except Exception as error:
                message = f"AI bundle preflight failed; Live start blocked: {error}"
                self.status_update.emit(message)
                self.error.emit(message)
                logger.exception(
                    "AI bundle preflight blocked Live startup",
                    extra={
                        "event_code": "AI_BUNDLE_PREFLIGHT_FAILED",
                        "sku_name": self.sku_name,
                        "details": {"error": str(error), "sides": list(self.sides_to_run)},
                        "status": "FAILED",
                    },
                )
                self._is_running = False
                self.finished.emit()
                return
       
        if self._stop_event.is_set() or self._stopping:
            self._cleanup()
            self._is_running = False
            self.finished.emit()
            return

        # Configure + start camera streams in Live
        if not hasattr(self.multi_camera_manager, "start_all_streams"):
            raise RuntimeError(
                "multi_camera_manager does not have start_all_streams(). "
                "Update src/camera/HARDWARE_TRIGGER.py."
            )
 
        self.status_update.emit(f" Loading camera profile for SKU: {self.sku_name}")

        camera_profile = load_sku_camera_profile(
            media_root=self.media_root,
            sku_name=self.sku_name,
        )

        if not hasattr(self.multi_camera_manager, "apply_camera_profile"):
            raise RuntimeError(
                "multi_camera_manager does not support apply_camera_profile(). "
                "Update src/camera/HARDWARE_TRIGGER.py."
            )

        self.multi_camera_manager.apply_camera_profile(camera_profile)

        # Validate the cycle-owned Sapera laser integration. The actual Sapera
        # device is opened, UserSet-verified and armed at the beginning of each
        # cycle before the camera manager starts waiting for the BEAD trigger.
        self.live_laser_service = LiveLaserCycleService(
            media_root=self.media_root,
            sku_name=self.sku_name,
            status_callback=self.status_update.emit,
        )
        try:
            self.live_laser_service.validate_configuration()
        except Exception:
            if self.live_laser_service.required:
                raise
            self.status_update.emit(
                " Optional live laser configuration is unavailable; "
                "camera inspection will continue without laser capture."
            )
            logger.exception(
                "Optional live laser configuration validation failed",
                extra={
                    "event_code": "LIVE_LASER_CONFIGURATION_OPTIONAL_FAILED",
                    "sku_name": self.sku_name,
                },
            )
            self.live_laser_service.enabled = False

        self.status_update.emit(" Configuring cameras for Live...")
        try:
            streams_ok = self.multi_camera_manager.start_all_streams()
            if streams_ok is False:
                raise RuntimeError(
                    "Not all configured camera streams reached READY state. "
                    "Live start is blocked until every required camera is ready."
                )
            self._streams_started = True
            # Recover prior Live-camera alarms only after ALL configured streams
            # have passed their normal configure/readback/trigger-ready startup.
            self._recover_live_camera_alarms_after_clean_start()
        except Exception as camera_start_error:
            self._raise_live_camera_alarm(
                side_name="array",
                reason=str(camera_start_error),
                stage="LIVE_START",
                cycle_id="-",
                barcode=(self.get_current_barcode().raw if self.get_current_barcode() else ""),
            )
            message = f"Camera Live startup failed: {camera_start_error}"
            self.status_update.emit(f" {message}")
            self.error.emit(message)
            self._cleanup()
            self._is_running = False
            self.finished.emit()
            return

        if self._stop_event.is_set() or self._stopping:
            self._cleanup()
            self._is_running = False
            self.finished.emit()
            return
 
        if self.is_hardware:
            self.status_update.emit(" Camera streams started - waiting for HARDWARE triggers")
        else:
            self.status_update.emit(" Camera streams started - waiting for PLC triggers")
       
        ready_msg = (
            f"Camera configuration completed and PatchCore runtime loaded.\n\n"
            f"SKU: {self.sku_name}\n"
            f"Tyre profile: {self.tyre_name}\n"
            f"Barcode: {(self.get_current_barcode().raw if self.get_current_barcode() else '-')}\n"
            f"Active views: {', '.join(self.sides_to_run)}\n"
            f"Laser capture: {'Enabled' if (self.live_laser_service and self.live_laser_service.enabled) else 'Disabled'}\n\n"
            f"Click OK to start waiting for trigger."
        )
 
        self.ready_for_inspection.emit(ready_msg)
 
        while not self._stop_event.is_set() and not self._ready_confirm_event.wait(0.1):
            pass
 
        if self._stop_event.is_set():
            self._cleanup()
            self._is_running = False
            self.finished.emit()
            return
       
        if self.is_hardware:
            self.status_update.emit(" Waiting for HARDWARE trigger signal...")
        else:
            self.status_update.emit(" Waiting for PLC software trigger signal...")
 
        # MAIN LOOP - every tyre requires a confirmed barcode before the worker
        # reserves folders, arms the laser or enters the PLC trigger wait.
        previous_result: Optional[Dict[str, Any]] = None
        while not self._stop_event.is_set() and not self._stopping:
            try:
                # AP-108: storage is checked before requesting/accepting the next
                # barcode, so an unsafe disk can never progress to Cycle_N reserve
                # or PLC/camera trigger wait.
                if not self._require_storage_admission("PRE_CYCLE"):
                    self._stop_event.set()
                    break

                barcode_context = self._wait_for_barcode(previous_result)
                if barcode_context is None:
                    break

                should_capture = False

                # PLC mode should re-enter the fresh LOW->HIGH wait immediately
                # after the previous cycle and camera preparation are complete.
                # The interval guard remains only for non-PLC test modes.
                current_time = time.time()
                if TRIGGER_MODE == "plc_software":
                    should_capture = True
                elif current_time - last_capture_time >= self.min_capture_interval:
                    should_capture = True

                if should_capture:
                    capture_count += 1
                    wait_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                    self.status_update.emit("")
                    self.status_update.emit(
                        f" Barcode {barcode_context.raw} confirmed for cycle #{capture_count}"
                    )
                    self.status_update.emit(
                        f" Waiting for BEAD trigger for cycle #{capture_count}..."
                    )

                    capture_success, cycle_result = self._execute_capture(
                        capture_count,
                        wait_timestamp,
                        barcode_context,
                    )

                    if self._stop_event.is_set() or self._stopping:
                        break

                    if capture_success:
                        last_capture_time = time.time()
                        previous_result = dict(cycle_result or {})
                        # One manually-entered barcode belongs to exactly one
                        # completed tyre cycle. The next loop cannot accept a PLC
                        # trigger until GUI supplies a fresh barcode.
                        self._clear_current_barcode()
                    else:
                        # Do not automatically enter another trigger cycle with
                        # cameras in ERROR/not-ready state. Require operator restart.
                        message = (
                            "Capture failed. Continuous inspection stopped to prevent "
                            "repeated invalid cycles. Re-open Live after camera recovery."
                        )
                        self.status_update.emit(f"  {message}")
                        self.processing_error.emit(message)
                        self._stop_event.set()
                        break
 
            except Exception as e:
                error_msg = f"Continuous cycle error: {e}"
                self.status_update.emit(f" {error_msg}")
                self.processing_error.emit(error_msg)
                traceback.print_exc()
                time.sleep(1)
       
        self._cleanup()
        self._is_running = False
        try:
            self.status_update.emit(" Continuous cycle stopped")
            self.finished.emit()
        except RuntimeError:
            # GUI object may already be closing; never crash during shutdown.
            pass
   
    def set_next_barcode(self, raw_barcode: str) -> Dict[str, str]:
        """Supply the barcode for the next tyre without reloading runtimes."""
        context = build_barcode_context(raw_barcode)
        with self._barcode_lock:
            self._current_barcode = context
            self._barcode_ready_event.set()
        try:
            self.status_update.emit(
                f" Barcode confirmed: {context.raw} | folder={context.folder_name}"
            )
        except RuntimeError:
            pass
        return context.as_dict()

    def get_current_barcode(self) -> Optional[BarcodeContext]:
        with self._barcode_lock:
            return self._current_barcode

    def _clear_current_barcode(self) -> None:
        with self._barcode_lock:
            self._current_barcode = None
            self._barcode_ready_event.clear()

    def _wait_for_barcode(self, previous_result: Optional[Dict[str, Any]] = None) -> Optional[BarcodeContext]:
        """Block before PLC trigger wait until the operator confirms a barcode."""
        if not self._barcode_ready_event.is_set():
            request = {
                "sku_name": self.sku_name,
                "previous_cycle_id": (previous_result or {}).get("cycle_id"),
                "previous_barcode": (previous_result or {}).get("barcode"),
                "previous_result": (previous_result or {}).get("final_label"),
            }
            self.status_update.emit(
                " Waiting for next tyre barcode. PLC trigger is not being accepted."
            )
            set_live_progress(
                phase="WAITING_BARCODE",
                active_zone="-",
                images_captured=0,
                total_images=len(self.capture_sides),
                message="Enter and confirm the next tyre barcode",
            )
            self.barcode_required.emit(request)

        while not self._stop_event.is_set() and not self._stopping:
            if self._barcode_ready_event.wait(0.1):
                return self.get_current_barcode()
        return None

    def confirm_ready_to_start(self):
        self._ready_confirm_event.set()

    def _set_cycle_active(self, active: bool) -> None:
        with self._cycle_state_lock:
            self._cycle_active = bool(active)

    def is_cycle_active(self) -> bool:
        with self._cycle_state_lock:
            return bool(self._cycle_active)

    def request_graceful_stop(self) -> None:
        """Stop safely from the Live-page operator button.

        If the worker is only waiting for READY/PLC trigger, release the wait and
        stop immediately. If a tyre cycle has already received its trigger, let
        that cycle finish and publish its result, then stop before entering the
        next trigger wait.
        """
        if self._stopping:
            return

        self._graceful_stop_requested = True
        self._stopping = True

        if self.is_cycle_active():
            try:
                self.status_update.emit(
                    "Stop requested. Current inspection cycle will complete; "
                    "the next trigger will not be accepted."
                )
            except RuntimeError:
                pass
            return

        try:
            self.status_update.emit(
                "Stop requested. Releasing PLC/camera trigger wait..."
            )
        except RuntimeError:
            pass

        self._stop_event.set()
        self._ready_confirm_event.set()

        try:
            if self.multi_camera_manager is not None and hasattr(
                self.multi_camera_manager, "_stop_event"
            ):
                self.multi_camera_manager._stop_event.set()
        except Exception:
            pass

        # Stop streams now only when they have actually started. If model/profile
        # loading is still in progress, run() will observe _stop_event before or
        # immediately after start_all_streams() and perform cleanup there.
        if self._streams_started:
            self._cleanup()
 
   
    def _preload_runtimes(self):
        """Prepare inspection runtime state"""
        try:
            self.status_update.emit(" Preparing inspection runtime state...")
           
            self._runtimes = build_all_runtimes(
                sku_name=self.sku_name,
                media_root=self.media_root,
                seg_model_a_path=self.seg_model_a_path,
                seg_model_b_path=self.seg_model_b_path,
                r_detector_path=self.r_detector_path,
                device=self.device,
                capture_root=self.media_root,
                tyre_name=self.tyre_name,
                side_configs=self.side_configs,
                sides_to_run=self.sides_to_run,
            )
           
            _apply_tyre_name_to_runtimes(self._runtimes, self.tyre_name)
           
            _maybe_warmup_runtimes(
                runtimes=self._runtimes,
                sku_name=self.sku_name,
                device=self.device,
                capture_root=self.media_root,
                seg_model_a_path=self.seg_model_a_path,
                seg_model_b_path=self.seg_model_b_path,
                r_detector_path=self.r_detector_path,
                tyre_name=self.tyre_name,
                media_root=self.media_root,
                sides_to_run=self.sides_to_run,
            )

            preflight = dict(self._runtimes.get("ai_bundle_preflight") or {})
            if not preflight.get("valid"):
                # build_all_runtimes normally raises before this point. Keep a
                # second explicit guard so future runtime builders cannot bypass
                # the Live hardware-arm invariant.
                raise RuntimeError(
                    "Loaded AI runtime did not provide a valid mandatory preflight report"
                )
            self._ai_bundle_preflight_report = preflight
            self.status_update.emit(
                " AI bundle preflight PASS: " + format_ai_bundle_preflight(preflight)
            )
            logger.info(
                "AI bundle preflight passed before hardware arm",
                extra={
                    "event_code": "AI_BUNDLE_PREFLIGHT_PASSED",
                    "sku_name": self.sku_name,
                    "details": {
                        "sides": list(self.sides_to_run),
                        "device": preflight.get("device", self.device),
                    },
                    "status": "PASS",
                },
            )

            self._runtimes_preloaded = True
            self.status_update.emit(" Inspection runtime state prepared")
           
        except Exception as e:
            self._runtimes_preloaded = False
            self._runtimes = None
            self.status_update.emit(f"  Runtime preload failed: {e}")
            raise
   
    def _get_or_load_runtimes(self):
        """Get cached runtimes or load them"""
        if self._runtimes_preloaded and self._runtimes is not None:
            return self._runtimes
        self._preload_runtimes()
        return self._runtimes

    def _get_live_camera_alarm_service(self):
        """Lazily resolve the existing AlarmService; never block normal cycles."""
        if self._camera_alarm_service is None:
            self._camera_alarm_service = get_alarm_service()
        return self._camera_alarm_service

    def _raise_live_camera_alarm(
        self,
        *,
        side_name: str,
        reason: str,
        stage: str,
        cycle_id: str = "-",
        barcode: str = "",
    ) -> None:
        """Best-effort persistent alarm. The original camera error always wins."""
        try:
            serial = (
                self.side_to_camera.get(str(side_name).strip().lower(), "")
                if str(side_name).strip().lower() != "array"
                else ""
            )
            payload = build_live_camera_failure_alarm(
                side_name=side_name,
                serial=serial,
                reason=reason,
                stage=stage,
                cycle_id=cycle_id,
                tyre_id=self.tyre_name,
                sku_name=self.sku_name,
                barcode=barcode,
            )
            service = self._get_live_camera_alarm_service()
            service.raise_alarm(**payload)
            self.status_update.emit(
                " Camera fail-safe alarm recorded: "
                + format_live_camera_failure(payload)
            )
        except Exception as alarm_error:
            # Alarm persistence must never mask or replace the actual camera
            # failure that is already forcing the tyre cycle to stop.
            logger.exception(
                "Unable to persist Live camera failure alarm",
                extra={
                    "event_code": "LIVE_CAMERA_ALARM_PERSIST_FAILED",
                    "error_code": LIVE_CAMERA_ALARM_CODE,
                    "sku_name": self.sku_name,
                    "tyre_id": self.tyre_name,
                    "details": {
                        "side": side_name,
                        "stage": stage,
                        "camera_error": reason,
                        "alarm_error": str(alarm_error),
                    },
                },
            )

    def _recover_live_camera_alarms_after_clean_start(self) -> None:
        """Recover prior disconnect alarms only after all streams are READY."""
        try:
            service = self._get_live_camera_alarm_service()
            recovered = 0
            for target in build_live_camera_recovery_targets(self.side_to_camera):
                document = service.recover_alarm(**target)
                if document:
                    recovered += 1
            if recovered:
                self.status_update.emit(
                    f" Camera recovery confirmed; recovered {recovered} Live camera alarm(s)."
                )
        except Exception as alarm_error:
            # A database/alarm issue must not make healthy cameras unavailable.
            logger.exception(
                "Unable to recover prior Live camera alarms",
                extra={
                    "event_code": "LIVE_CAMERA_ALARM_RECOVERY_FAILED",
                    "error_code": LIVE_CAMERA_ALARM_CODE,
                    "sku_name": self.sku_name,
                    "tyre_id": self.tyre_name,
                    "details": {"error": str(alarm_error)},
                },
            )

    def _timing_log(self, msg: str):
        """
        Timing log goes to:
        1. GUI status_update signal
        2. app.log / console through logger
        """
        full_msg = f"[TIMING] {msg}"
        self.status_update.emit(full_msg)
        logger.info(
            full_msg,
            extra={"event_code": "PERFORMANCE_TIMING", "operation": "inspection_cycle"},
        )

    def _log_camera_timing_summary(self, capture_count: int) -> None:
        camera_timing = getattr(self.multi_camera_manager, "last_capture_timing", None)
        if not isinstance(camera_timing, dict):
            return

        for key, value in camera_timing.items():
            if key == "sides":
                continue
            self._timing_log(
                f"CAMERA_CYCLE | capture_count={capture_count} | {key}={value}"
            )

        sides = camera_timing.get("sides", {})
        if not isinstance(sides, dict):
            return

        for side_name, side_timing in sides.items():
            if not isinstance(side_timing, dict):
                continue
            chunks = side_timing.get("chunks", [])
            get_wait_values = [
                float(item.get("get_wait_ms", 0.0) or 0.0)
                for item in chunks
                if isinstance(item, dict)
            ]
            convert_values = [
                float(item.get("convert_copy_ms", 0.0) or 0.0)
                for item in chunks
                if isinstance(item, dict)
            ]
            self._timing_log(
                f"CAMERA_SIDE | capture_count={capture_count} | side={side_name} | "
                f"status={side_timing.get('status', '-')} | "
                f"plc_to_trigger={float(side_timing.get('plc_to_trigger_sec', 0.0) or 0.0):.3f}s | "
                f"capture={float(side_timing.get('camera_capture_sec', 0.0) or 0.0):.3f}s | "
                f"ffc={float(side_timing.get('ffc_sec', 0.0) or 0.0):.3f}s | "
                f"chunks={len(chunks)} | "
                f"avg_get_wait_ms={(sum(get_wait_values) / len(get_wait_values)) if get_wait_values else 0.0:.1f} | "
                f"max_get_wait_ms={max(get_wait_values) if get_wait_values else 0.0:.1f} | "
                f"avg_convert_copy_ms={(sum(convert_values) / len(convert_values)) if convert_values else 0.0:.1f}"
            )

    def _require_storage_admission(self, stage: str) -> bool:
        """Fail closed when Apollo runtime storage cannot safely accept a tyre."""
        try:
            report = assert_storage_admission_ready(self.media_root)
            self.status_update.emit(
                " Storage admission PASS: " + format_storage_admission(report)
            )
            logger.info(
                "Storage admission passed",
                extra={
                    "event_code": "STORAGE_ADMISSION_PASSED",
                    "operation": "inspection_cycle",
                    "sku_name": self.sku_name,
                    "status": "PASS",
                    "details": {"stage": stage, **dict(report)},
                },
            )
            return True
        except Exception as error:
            report = dict(getattr(error, "report", {}) or {})
            message = (
                "Storage admission HOLD: "
                + (format_storage_admission(report) if report else str(error))
            )
            try:
                self.status_update.emit(f" {message}")
                self.processing_error.emit(message)
                set_live_progress(
                    phase="FAILED",
                    active_zone="-",
                    images_captured=0,
                    total_images=len(self.capture_sides),
                    message="Storage unsafe - Live stopped before next tyre",
                )
            except RuntimeError:
                pass
            logger.error(
                "Storage admission blocked Live",
                extra={
                    "event_code": "STORAGE_ADMISSION_FAILED",
                    "error_code": "STORAGE-108",
                    "operation": "inspection_cycle",
                    "sku_name": self.sku_name,
                    "status": "HOLD",
                    "details": {"stage": stage, **report, "error": str(error)},
                },
            )
            return False

    def _log_process_memory(self, stage: str) -> None:
        """Best-effort RAM telemetry; psutil is optional."""
        try:
            import psutil

            process = psutil.Process(os.getpid())
            info = process.memory_info()
            vm = psutil.virtual_memory()
            self._timing_log(
                f"MEMORY | stage={stage} | "
                f"rss_gib={info.rss / (1024 ** 3):.3f} | "
                f"vms_gib={info.vms / (1024 ** 3):.3f} | "
                f"system_available_gib={vm.available / (1024 ** 3):.3f} | "
                f"system_percent={vm.percent:.1f}"
            )
        except Exception:
            return

    def _build_capture_signal_payload(
        self,
        images: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Build bounded GUI previews without changing saved/AI image resolution."""
        mode = str(os.getenv("APOLLO_CAPTURE_SIGNAL_MODE", "preview")).strip().lower()
        if mode == "off":
            return {}
        if mode == "full":
            return images

        try:
            max_pixels = max(100_000, int(os.getenv(
                "APOLLO_CAPTURE_PREVIEW_MAX_PIXELS",
                "2000000",
            )))
        except (TypeError, ValueError):
            max_pixels = 2_000_000

        previews: Dict[str, np.ndarray] = {}
        for side_name, image in images.items():
            if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
                continue

            height, width = image.shape[:2]
            pixel_count = max(1, int(height) * int(width))
            if pixel_count <= max_pixels:
                previews[side_name] = image.copy()
                continue

            scale = (pixel_count / float(max_pixels)) ** 0.5
            row_step = max(1, int(scale))
            col_step = max(1, int(scale))
            preview = image[::row_step, ::col_step]
            while preview.shape[0] * preview.shape[1] > max_pixels:
                if preview.shape[0] >= preview.shape[1]:
                    row_step += 1
                else:
                    col_step += 1
                preview = image[::row_step, ::col_step]
            previews[side_name] = np.ascontiguousarray(preview)

        return previews

    def _release_cycle_images(
        self,
        images: Optional[Dict[str, np.ndarray]],
    ) -> None:
        if isinstance(images, dict):
            images.clear()
        gc.collect()

    def _execute_capture(
        self,
        capture_count: int,
        wait_timestamp: str,
        barcode_context: BarcodeContext,
    ) -> tuple[bool, Optional[Dict[str, Any]]]:
        """Execute one barcode-owned capture, save and AI cycle."""
        if self._stop_event.is_set():
            self.status_update.emit(" Capture cancelled because stop was requested.")
            return False, None

        begin_production(f"capture_ai_cycle_{capture_count}")

        execute_started_ts = time.perf_counter()
        execute_start_wall = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        cycle_t0: Optional[float] = None
        cycle_start_wall: Optional[str] = None
        journal_trigger_recorded = False
        trigger_timestamp = wait_timestamp
        capture_call_wait_inclusive_sec = 0.0
        capture_after_trigger_sec = 0.0
        save_sec = 0.0
        pipeline_sec = 0.0
        prep_wait_sec = 0.0
        result = None
        # A camera may fail after other cameras have already completed. Keep the
        # successful arrays long enough to save them, but never allow AI to run
        # for an incomplete inspection cycle.
        capture_failure_message: Optional[str] = None
        pending_camera_alarm_sides: List[str] = []
        pending_camera_alarm_reason: Optional[str] = None
        camera_failure_stage = "CYCLE_SETUP"
        laser_cycle_handle = None
        laser_cycle_result: Optional[Dict[str, Any]] = None
        cycle_capture_dir: Optional[str] = None
        cycle_id: Optional[str] = None
        cycle_date_folder: Optional[str] = None
        cycle_journal_path: Optional[str] = None

        try:
            # Reserve one shared cycle identifier before either hardware path
            # begins waiting. Camera files and laser files therefore use the same
            # SKU/date/Cycle_N identity even though they are saved under separate
            # roots.
            cycle_capture_dir, cycle_id = build_cycle_capture_dir(
                self.media_root,
                sku_name=self.sku_name,
                barcode=barcode_context.raw,
            )
            cycle_date_folder = os.path.basename(
                os.path.dirname(os.path.dirname(cycle_capture_dir))
            )
            self.status_update.emit(
                f" Reserved cycle directory: {barcode_context.folder_name}/{cycle_id}"
            )
            # AP-107: register a crash-safe journal before the worker starts
            # waiting for the trigger. A normal no-trigger operator stop removes
            # this journal/folder so Cycle_N numbering behavior stays unchanged.
            cycle_journal_path = create_cycle_journal(
                media_root=self.media_root,
                cycle_capture_dir=cycle_capture_dir,
                cycle_id=cycle_id,
                sku_name=self.sku_name,
                tyre_name=self.tyre_name,
                barcode=barcode_context.raw,
                barcode_folder=barcode_context.folder_name,
                date_folder=cycle_date_folder or "",
                capture_count=capture_count,
            )

            if self.live_laser_service is not None and self.live_laser_service.enabled:
                self.status_update.emit(
                    f" Preparing and arming laser for {cycle_id} before BEAD wait..."
                )
                laser_cycle_handle = self.live_laser_service.start_cycle(
                    cycle_id,
                    barcode_folder=barcode_context.folder_name,
                    date_folder=cycle_date_folder or "",
                )

            set_live_progress(
                phase="CAPTURING",
                active_zone="All Zones",
                images_captured=0,
                total_images=len(self.capture_sides),
                message="Waiting for BEAD trigger",
            )

            self._timing_log(
                f"TRIGGER_WAIT_START | capture_count={capture_count} | "
                f"wall_time={execute_start_wall} | "
                f"tag=DB{BEAD_TRIGGER_DB}.DBX{BEAD_TRIGGER_BYTE}.{BEAD_TRIGGER_BIT}"
            )

            def on_cycle_trigger(info: Dict[str, Any]) -> None:
                nonlocal cycle_t0, cycle_start_wall, trigger_timestamp, journal_trigger_recorded
                self._set_cycle_active(True)
                cycle_t0 = float(info.get("perf_ts", time.perf_counter()))
                cycle_start_wall = str(
                    info.get("wall_time")
                    or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                )
                trigger_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                self.status_update.emit("")
                self.status_update.emit(
                    f" ═══ INSPECTION TRIGGER #{capture_count} RECEIVED ═══"
                )
                self.status_update.emit(f"   Time: {cycle_start_wall}")
                self.capture_started.emit(trigger_timestamp)
                set_live_progress(
                    phase="CAPTURING",
                    active_zone="All Zones",
                    images_captured=0,
                    total_images=len(self.capture_sides),
                    message="BEAD trigger received; capturing images",
                )
                self._timing_log(
                    f"CYCLE_START | capture_count={capture_count} | "
                    f"wall_time={cycle_start_wall} | source={info.get('source', '-')} | "
                    f"pre_trigger_wait={float(info.get('wait_before_trigger_sec', 0.0) or 0.0):.3f}s | "
                    "note=all cycle totals exclude PLC trigger waiting"
                )
                self._log_process_memory("cycle_trigger")
                if cycle_journal_path:
                    update_cycle_journal(
                        cycle_journal_path,
                        STATE_TRIGGERED,
                        details={
                            "source": info.get("source", "-"),
                            "wall_time": cycle_start_wall,
                        },
                        fields={
                            "trigger_received": True,
                            "trigger_wall_time": cycle_start_wall,
                            "trigger_source": info.get("source", "-"),
                        },
                    )
                    journal_trigger_recorded = True

            self.status_update.emit(
                f" Cameras ready. Waiting to capture {len(self.capture_sides)} views..."
            )

            capture_call_t0 = time.perf_counter()
            camera_failure_stage = "CAMERA_CAPTURE"
            images = self.multi_camera_manager.capture_all(
                sides_to_capture=self.capture_sides,
                on_cycle_trigger=on_cycle_trigger,
            )
            capture_return_ts = time.perf_counter()
            camera_failure_stage = "POST_CAPTURE"
            capture_call_wait_inclusive_sec = capture_return_ts - capture_call_t0

            if cycle_t0 is None:
                # When the operator clicks Stop Inspection while the worker is
                # waiting for the next PLC trigger, the camera manager is
                # intentionally unblocked. capture_all() then returns without a
                # trigger timestamp. This is a normal stop, not a failed cycle.
                if (
                    self._stop_event.is_set()
                    or self._stopping
                    or self._graceful_stop_requested
                ):
                    self.status_update.emit(
                        " Trigger wait released by operator stop; "
                        "no new inspection cycle was started."
                    )
                    return False, result

                camera_timing = getattr(
                    self.multi_camera_manager,
                    "last_capture_timing",
                    {},
                )
                trigger_value = (
                    camera_timing.get("trigger_started_ts")
                    if isinstance(camera_timing, dict)
                    else None
                )
                if trigger_value is None:
                    raise RuntimeError(
                        "Capture returned without an actual trigger timestamp"
                    )
                cycle_t0 = float(trigger_value)
                cycle_start_wall = str(
                    camera_timing.get("trigger_wall_time")
                    or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                )

            if cycle_journal_path and cycle_t0 is not None and not journal_trigger_recorded:
                update_cycle_journal(
                    cycle_journal_path,
                    STATE_TRIGGERED,
                    details={
                        "source": "camera_timing_fallback",
                        "wall_time": cycle_start_wall,
                    },
                    fields={
                        "trigger_received": True,
                        "trigger_wall_time": cycle_start_wall,
                        "trigger_source": "camera_timing_fallback",
                    },
                )
                journal_trigger_recorded = True

            capture_after_trigger_sec = max(0.0, capture_return_ts - cycle_t0)
            trigger_wait_sec = max(0.0, cycle_t0 - capture_call_t0)
            self._timing_log(
                f"CAPTURE_DONE | capture_count={capture_count} | "
                f"after_trigger={capture_after_trigger_sec:.3f}s | "
                f"pre_trigger_wait={trigger_wait_sec:.3f}s | "
                f"wait_inclusive_call={capture_call_wait_inclusive_sec:.3f}s"
            )
            self._log_camera_timing_summary(capture_count)

            missing_capture_sides = [
                side for side in self.capture_sides
                if side not in images or images.get(side) is None
            ]
            if cycle_journal_path:
                update_cycle_journal(
                    cycle_journal_path,
                    STATE_CAPTURED,
                    details={
                        "captured_sides": [
                            side for side in self.capture_sides
                            if side in images and images.get(side) is not None
                        ],
                        "missing_sides": list(missing_capture_sides),
                    },
                    fields={
                        "captured_sides": [
                            side for side in self.capture_sides
                            if side in images and images.get(side) is not None
                        ],
                        "missing_capture_sides": list(missing_capture_sides),
                    },
                )

            if self._stop_event.is_set():
                self.status_update.emit(" Capture stopped during camera acquisition.")
                if cycle_journal_path and cycle_t0 is not None:
                    mark_cycle_failed(
                        cycle_journal_path,
                        "Application/operator stop during active camera acquisition",
                        failure_stage="CAMERA_CAPTURE_STOPPED",
                    )
                return False, result

            if missing_capture_sides:
                capture_failure_message = (
                    "Camera capture failed / missing images for: "
                    + ", ".join(missing_capture_sides)
                )
                pending_camera_alarm_sides = list(missing_capture_sides)
                pending_camera_alarm_reason = capture_failure_message
                self.status_update.emit(
                    " Partial capture detected. Successfully captured images "
                    "will be saved; AI inspection will be skipped."
                )

            if not images or not any(img is not None for img in images.values()):
                self.status_update.emit(" Capture failed - no images received")
                self.processing_error.emit("No images captured")
                if cycle_journal_path:
                    mark_cycle_failed(
                        cycle_journal_path,
                        "No images captured",
                        failure_stage="CAMERA_CAPTURE",
                    )
                return False, result

            success_count = sum(1 for img in images.values() if img is not None)
            set_live_progress(
                phase="CAPTURING",
                active_zone="All Zones",
                images_captured=success_count,
                total_images=len(self.capture_sides),
                message=f"Captured {success_count}/{len(self.capture_sides)} images",
            )
            self.status_update.emit(
                f"   Captured: {success_count}/{len(images)} cameras"
            )
            self._log_process_memory("after_capture_ffc")
            capture_signal_payload = self._build_capture_signal_payload(images)
            self.capture_completed.emit(capture_signal_payload)
            del capture_signal_payload

            if not cycle_capture_dir or not cycle_id:
                raise RuntimeError("Cycle directory was not reserved before capture")
            self.status_update.emit(f" Cycle directory: {cycle_id}")
            logger.info(
                "Inspection cycle created",
                extra={
                    "event_code": "INSPECTION_CYCLE_CREATED",
                    "cycle_id": cycle_id,
                    "tyre_id": self.tyre_name,
                    "sku_name": self.sku_name,
                    "status": "CAPTURED",
                    "details": {
                        "barcode": barcode_context.raw,
                        "capture_count": capture_count,
                    },
                },
            )

            self.status_update.emit(" Saving images...")
            save_t0 = time.perf_counter()
            image_map = self._save_images_to_cycle(images, cycle_capture_dir)
            save_sec = time.perf_counter() - save_t0
            self._timing_log(
                f"IMAGE_SAVE_DONE | cycle_id={cycle_id} | "
                f"time={save_sec:.3f}s | saved_sides={len(image_map)}"
            )
            if cycle_journal_path:
                update_cycle_journal(
                    cycle_journal_path,
                    STATE_IMAGES_SAVED,
                    details={"saved_sides": list(image_map.keys())},
                    fields={
                        "images_saved": bool(image_map),
                        "saved_sides": list(image_map.keys()),
                        "image_map": dict(image_map),
                    },
                )

            if not image_map:
                self.status_update.emit(" No images saved to cycle directory")
                self.processing_error.emit("Failed to save images")
                if cycle_journal_path:
                    mark_cycle_failed(
                        cycle_journal_path,
                        "Failed to save inspection images",
                        failure_stage="IMAGE_SAVE",
                    )
                return False, result

            self.images_saved.emit(image_map)

            # AI consumes the saved file paths, not these NumPy arrays. Release
            # the full-resolution capture payload before inference allocates its
            # own images. This prevents RAM/pagefile growth across cycles.
            self._release_cycle_images(images)
            images = {}
            self._log_process_memory("after_image_release_before_ai")

            set_live_progress(
                phase="CAPTURING",
                active_zone="All Zones",
                images_captured=len(image_map),
                total_images=len(self.sides_to_run),
                message=f"Saved {len(image_map)}/{len(self.sides_to_run)} inspection images",
            )
            self.status_update.emit(
                f"   Saved {len(image_map)} sides: {', '.join(image_map.keys())}"
            )

            # Preserve all successfully captured files, then fail the cycle at
            # this boundary so no incomplete set can enter PatchCore/AI.
            if capture_failure_message:
                self.status_update.emit(
                    f" Partial capture saved in {cycle_id}. AI inspection skipped."
                )
                self._timing_log(
                    f"PARTIAL_CAPTURE_SAVED | cycle_id={cycle_id} | "
                    f"saved_sides={','.join(image_map.keys())} | "
                    f"error={capture_failure_message}"
                )
                raise RuntimeError(capture_failure_message)

            self.processing_started.emit(cycle_id)
            if cycle_journal_path:
                update_cycle_journal(
                    cycle_journal_path,
                    STATE_AI_STARTED,
                    details={"sides": list(self.sides_to_run)},
                    fields={"ai_started": True},
                )
            self.status_update.emit(f" Starting inspection stage for {cycle_id}...")
            set_live_progress(
                phase="INFERENCE",
                active_zone="All Zones",
                images_captured=len(image_map),
                total_images=len(self.sides_to_run),
                message=f"Inspection stage started for {cycle_id}",
            )
            if self._stop_event.is_set():
                self.status_update.emit(
                    " Inspection stage skipped because stop was requested."
                )
                if cycle_journal_path:
                    mark_cycle_failed(
                        cycle_journal_path,
                        "Application/operator stop before AI inference",
                        failure_stage="AI_START_STOPPED",
                    )
                return False, result

            camera_failure_stage = "AI_PIPELINE"
            pipeline_t0 = time.perf_counter()
            result = self._run_ai_pipeline(
                image_map,
                cycle_id,
                cycle_capture_dir,
                barcode_context,
            )
            pipeline_sec = time.perf_counter() - pipeline_t0
            self._timing_log(
                f"INSPECTION_PIPELINE_DONE | cycle_id={cycle_id} | "
                f"time={pipeline_sec:.3f}s"
            )

            gc.collect()
            self._log_process_memory("after_ai_pipeline")

            if not result:
                self.processing_error.emit("Inspection stage returned no result")
                if cycle_journal_path:
                    mark_cycle_failed(
                        cycle_journal_path,
                        "Inspection stage returned no result",
                        failure_stage="AI_PIPELINE",
                    )
                return False, result

            if cycle_journal_path:
                update_cycle_journal(
                    cycle_journal_path,
                    STATE_AI_COMPLETED,
                    details={
                        "pipeline_status": result.get("pipeline_status"),
                        "final_label": result.get("final_label"),
                    },
                    fields={
                        "ai_completed": True,
                        "pipeline_status": result.get("pipeline_status"),
                        "ai_final_label": result.get("final_label"),
                        "failed_sides": [
                            side for side, side_result in (result.get("side_results") or {}).items()
                            if str((side_result or {}).get("pipeline_status") or "").upper() != "COMPLETED"
                        ],
                    },
                )

            result.update(barcode_context.as_dict())
            result["capture_dir"] = cycle_capture_dir
            result["cycle_journal_path"] = cycle_journal_path

            # Camera preparation has already overlapped FFC, saving and AI. Only
            # now, at the cycle boundary, verify that all cameras are ready before
            # displaying/entering the next PLC trigger wait.
            camera_failure_stage = "CAMERA_REARM_BOUNDARY"
            prep_wait_t0 = time.perf_counter()
            if hasattr(self.multi_camera_manager, "wait_for_next_cycle_ready"):
                self.status_update.emit(" Confirming cameras ready for next tyre...")
                self.multi_camera_manager.wait_for_next_cycle_ready(
                    raise_on_error=True,
                    log_wait=True,
                )
            prep_wait_sec = time.perf_counter() - prep_wait_t0
            camera_failure_stage = "POST_CAMERA_REARM"
            prep_state = (
                self.multi_camera_manager.get_next_cycle_preparation_status()
                if hasattr(
                    self.multi_camera_manager,
                    "get_next_cycle_preparation_status",
                )
                else {}
            )
            self._timing_log(
                f"NEXT_CYCLE_READY | cycle_id={cycle_id} | "
                f"boundary_wait={prep_wait_sec:.3f}s | "
                f"background_prep={float(prep_state.get('elapsed_sec', 0.0) or 0.0):.3f}s | "
                f"status={'OK' if prep_state.get('ok', True) else 'ERROR'}"
            )

            laser_wait_t0 = time.perf_counter()
            if self.live_laser_service is not None:
                laser_cycle_result = self.live_laser_service.wait_cycle(
                    laser_cycle_handle
                )
                laser_cycle_handle = None
                result["laser_capture"] = laser_cycle_result
                if (
                    self.live_laser_service.required
                    and not bool(laser_cycle_result.get("success"))
                ):
                    raise RuntimeError(
                        "Required laser capture failed: "
                        + str(laser_cycle_result.get("error") or "unknown error")
                    )
            laser_wait_sec = time.perf_counter() - laser_wait_t0
            self._timing_log(
                f"LASER_CYCLE_READY | cycle_id={cycle_id} | "
                f"boundary_wait={laser_wait_sec:.3f}s | "
                f"status={'OK' if (not laser_cycle_result or laser_cycle_result.get('success')) else 'ERROR'}"
            )

            total_cycle_sec = time.perf_counter() - cycle_t0
            result["timing_capture_call_sec"] = round(capture_after_trigger_sec, 3)
            result["timing_capture_after_trigger_sec"] = round(
                capture_after_trigger_sec,
                3,
            )
            result["timing_capture_wait_inclusive_sec"] = round(
                capture_call_wait_inclusive_sec,
                3,
            )
            result["timing_image_save_sec"] = round(save_sec, 3)
            result["timing_inspection_pipeline_sec"] = round(pipeline_sec, 3)
            result["timing_next_cycle_ready_wait_sec"] = round(prep_wait_sec, 3)
            result["timing_laser_boundary_wait_sec"] = round(laser_wait_sec, 3)
            result["timing_total_from_trigger_sec"] = round(total_cycle_sec, 3)
            # Preserve legacy key used by the GUI, but its value is now correctly
            # measured from the actual BEAD trigger rather than before capture_all.
            result["timing_total_from_capture_call_sec"] = round(total_cycle_sec, 3)

            overall_timing = {
                "pre_trigger_wait_sec": max(0.0, cycle_t0 - execute_started_ts),
                "capture_after_trigger_sec": capture_after_trigger_sec,
                "capture_call_wait_inclusive_sec": capture_call_wait_inclusive_sec,
                "image_save_sec": save_sec,
                "inspection_pipeline_sec": pipeline_sec,
                "next_cycle_ready_boundary_wait_sec": prep_wait_sec,
                "laser_boundary_wait_sec": laser_wait_sec,
                "next_cycle_background_prep_sec": float(
                    prep_state.get("elapsed_sec", 0.0) or 0.0
                ),
                "total_cycle_from_trigger_sec": total_cycle_sec,
            }
            camera_timing_for_report = getattr(
                self.multi_camera_manager,
                "last_capture_timing",
                {},
            )
            image_save_timing_for_report = getattr(
                self,
                "_last_image_save_timing",
                {},
            )

            # AP-023 is monitoring-only. Thresholds are deliberately not
            # hard-coded; no SLA is active until engineering explicitly enables
            # and configures APOLLO_TIMING_SLA_* values.
            timing_sla = evaluate_cycle_timing_sla_from_env(
                overall=overall_timing,
                camera_timing=camera_timing_for_report,
                image_save_timing=image_save_timing_for_report,
                ai_result=result,
            )
            result["timing_sla"] = timing_sla
            result["timing_sla_status"] = timing_sla.get("status", "DISABLED")
            self._timing_log(
                f"TIMING_SLA | cycle_id={cycle_id} | "
                f"{format_timing_sla_summary(timing_sla)}"
            )

            sla_status = str(timing_sla.get("status") or "DISABLED").upper()
            if sla_status in ("WARN", "BREACH", "CONFIG_ERROR"):
                message = (
                    f"Performance SLA {sla_status}: "
                    f"warn={int(timing_sla.get('warn_count', 0) or 0)}, "
                    f"breach={int(timing_sla.get('breach_count', 0) or 0)}"
                )
                self.status_update.emit(f" {message}")
                logger.warning(
                    message,
                    extra={
                        "event_code": "PERFORMANCE_SLA_" + sla_status,
                        "operation": "inspection_cycle",
                        "cycle_id": cycle_id,
                        "sku_name": self.sku_name,
                        "details": {
                            "barcode": barcode_context.raw,
                            "timing_sla": timing_sla,
                        },
                    },
                )

            timing_files = save_cycle_timing_report(
                media_root=self.media_root,
                sku_name=self.sku_name,
                cycle_id=cycle_id,
                cycle_wall_start=cycle_start_wall or execute_start_wall,
                overall=overall_timing,
                camera_timing=camera_timing_for_report,
                image_save_timing=image_save_timing_for_report,
                ai_result=result,
                barcode=barcode_context.raw,
                barcode_folder=barcode_context.folder_name,
                date_folder=cycle_date_folder or "",
                sla_result=timing_sla,
                status=str(result.get("pipeline_status") or "COMPLETED"),
            )
            result["cycle_timing_files"] = timing_files
            self._timing_log(
                f"TIMING_REPORT_SAVED | cycle_id={cycle_id} | "
                f"folder={timing_files.get('cycle_dir', '')}"
            )
            self._timing_log(
                f"CYCLE_TOTAL_FROM_TRIGGER | cycle_id={cycle_id} | "
                f"capture={capture_after_trigger_sec:.3f}s | "
                f"save={save_sec:.3f}s | pipeline={pipeline_sec:.3f}s | "
                f"camera_ready_wait={prep_wait_sec:.3f}s | "
                f"laser_wait={laser_wait_sec:.3f}s | "
                f"total={total_cycle_sec:.3f}s"
            )

            # AP-048 fail-safe boundary.  Finish camera/laser readiness and
            # timing persistence first, then stop Live if any required AI side
            # failed.  The result is still emitted so GUI/DB can record the
            # failed-side evidence, but a new tyre is not accepted.
            inspection_policy = evaluate_inspection_result(
                result,
                required_sides=self.sides_to_run,
            )
            if inspection_policy.get("hold"):
                hold_message = format_inspection_hold(inspection_policy)
                set_live_progress(
                    phase="FAILED",
                    active_zone="-",
                    images_captured=len(self.sides_to_run),
                    total_images=len(self.sides_to_run),
                    message=hold_message,
                )
                self.status_update.emit(f" {hold_message}")
                self.status_update.emit(
                    " Normal PLC ACCEPT/REJECT result is blocked for this tyre. "
                    "Live inspection will stop for operator review."
                )
                self.processing_completed.emit(result)
                logger.error(
                    "Inspection cycle placed on HOLD because required AI side failed",
                    extra={
                        "event_code": "AI_INSPECTION_HOLD",
                        "error_code": "AI-048",
                        "cycle_id": cycle_id,
                        "tyre_id": self.tyre_name,
                        "sku_name": self.sku_name,
                        "status": "HOLD",
                        "details": {
                            "barcode": barcode_context.raw,
                            "failed_sides": inspection_policy.get("failed_sides", []),
                            "reason": inspection_policy.get("reason", ""),
                        },
                    },
                )
                self._stop_event.set()
                return False, result

            set_live_progress(
                phase="COMPLETED",
                active_zone="All Zones",
                images_captured=len(self.sides_to_run),
                total_images=len(self.sides_to_run),
                message=f"Cycle completed: {result.get('final_label', 'Unknown')}",
            )
            self.processing_completed.emit(result)
            final_label = result.get("final_label", "Unknown")
            logger.info(
                "Inspection cycle completed",
                extra={
                    "event_code": "INSPECTION_CYCLE_COMPLETED",
                    "cycle_id": cycle_id,
                    "tyre_id": self.tyre_name,
                    "sku_name": self.sku_name,
                    "details": {"barcode": barcode_context.raw},
                    "status": final_label,
                    "duration_ms": round(total_cycle_sec * 1000.0, 3),
                },
            )

            self.status_update.emit("")
            self.status_update.emit(f" ═══ CYCLE #{capture_count} COMPLETE ═══")
            self.status_update.emit(f"   Cycle ID: {cycle_id}")
            self.status_update.emit(f"   Result: {final_label}")
            self.status_update.emit(
                f"   Time from trigger: {total_cycle_sec:.2f}s"
            )
            self.status_update.emit("─" * 40)
            self.status_update.emit(" Cycle complete - waiting for next tyre barcode...")
            return True, result

        except Exception as error:
            if (
                not pending_camera_alarm_sides
                and camera_failure_stage in {"CAMERA_CAPTURE", "CAMERA_REARM_BOUNDARY"}
                and not (self._stop_event.is_set() or self._graceful_stop_requested or self._stopping)
            ):
                pending_camera_alarm_sides = ["array"]
                pending_camera_alarm_reason = str(error)

            # An operator stop can interrupt a blocking PLC/camera wait. Do not
            # convert that expected cancellation into INSPECTION_CYCLE_FAILED.
            if (
                self._stop_event.is_set()
                or self._graceful_stop_requested
                or self._stopping
            ):
                try:
                    self.status_update.emit(
                        " Inspection stop completed; cancelled trigger wait "
                        "was not recorded as a failed cycle."
                    )
                except RuntimeError:
                    pass
                if cycle_journal_path and cycle_t0 is not None:
                    try:
                        mark_cycle_failed(
                            cycle_journal_path,
                            "Application/operator stop during active inspection cycle",
                            failure_stage=camera_failure_stage,
                        )
                    except Exception:
                        logger.exception("Unable to mark stopped active cycle journal")
                return False, result

            if cycle_journal_path:
                try:
                    mark_cycle_failed(
                        cycle_journal_path,
                        str(error),
                        failure_stage=camera_failure_stage,
                        details={
                            "trigger_received": cycle_t0 is not None,
                            "barcode": barcode_context.raw,
                        },
                    )
                except Exception:
                    logger.exception("Unable to mark failed cycle journal")

            try:
                failure_cycle_id = locals().get("cycle_id") or f"Capture_{capture_count}"
                failure_wall = cycle_start_wall or execute_start_wall
                failure_total = (
                    max(0.0, time.perf_counter() - cycle_t0)
                    if cycle_t0 is not None
                    else 0.0
                )
                save_cycle_timing_report(
                    media_root=self.media_root,
                    sku_name=self.sku_name,
                    cycle_id=failure_cycle_id,
                    cycle_wall_start=failure_wall,
                    overall={
                        "total_cycle_from_trigger_sec": failure_total,
                        "trigger_received": cycle_t0 is not None,
                    },
                    camera_timing=getattr(
                        self.multi_camera_manager,
                        "last_capture_timing",
                        {},
                    ),
                    image_save_timing=getattr(
                        self,
                        "_last_image_save_timing",
                        {},
                    ),
                    ai_result=result if isinstance(result, dict) else {},
                    barcode=barcode_context.raw,
                    barcode_folder=barcode_context.folder_name,
                    date_folder=cycle_date_folder or "",
                    status="FAILED",
                    error=str(error),
                )
            except Exception:
                logger.exception("Unable to save failed-cycle timing report")

            set_live_progress(
                phase="FAILED",
                active_zone="-",
                message=f"Capture cycle error: {error}",
            )
            error_msg = f"Capture cycle error: {error}"
            self.status_update.emit(f" {error_msg}")
            self.processing_error.emit(error_msg)
            logger.exception(
                "Inspection capture cycle failed",
                extra={
                    "event_code": "INSPECTION_CYCLE_FAILED",
                    "error_code": "INSPECTION-001",
                    "tyre_id": self.tyre_name,
                    "sku_name": self.sku_name,
                    "details": {"barcode": barcode_context.raw},
                    "status": "FAILED",
                },
            )
            return False, result
        finally:
            self._set_cycle_active(False)
            try:
                if laser_cycle_handle is not None and self.live_laser_service is not None:
                    self.live_laser_service.stop_cycle(laser_cycle_handle, force=True)
            except Exception as laser_stop_error:
                self.status_update.emit(
                    f" Laser cycle cleanup warning: {laser_stop_error}"
                )
            try:
                # Operator stop before an actual BEAD trigger leaves only the
                # reserved empty camera folder. Remove it; never remove folders
                # that already contain successfully saved camera images.
                if cycle_t0 is None and cycle_journal_path:
                    # Preserve the pre-AP107 behavior: an operator stop before
                    # the actual trigger does not consume a Cycle_N.
                    discard_cycle_journal(cycle_journal_path)
                    cycle_journal_path = None
                if (
                    cycle_t0 is None
                    and cycle_capture_dir
                    and os.path.isdir(cycle_capture_dir)
                    and not os.listdir(cycle_capture_dir)
                ):
                    os.rmdir(cycle_capture_dir)
            except Exception:
                pass
            try:
                self._release_cycle_images(locals().get("images"))
            except Exception:
                pass
            self._log_process_memory("cycle_finally")

            # PostgreSQL/outbox work is released only after local saving, AI and
            # the next-cycle camera readiness boundary have completed.
            end_production()

            # Persist camera alarms only after the production activity gate is
            # released. This keeps failure-path database I/O out of the camera/AI
            # critical section and never delays preservation of successful images.
            if pending_camera_alarm_sides and not (
                self._graceful_stop_requested or self._stopping
            ):
                for failed_side in pending_camera_alarm_sides:
                    self._raise_live_camera_alarm(
                        side_name=failed_side,
                        reason=pending_camera_alarm_reason or "Camera failure",
                        stage=camera_failure_stage,
                        cycle_id=cycle_id or f"Capture_{capture_count}",
                        barcode=barcode_context.raw,
                    )

    def _save_images_to_cycle(self, images: Dict[str, np.ndarray], cycle_dir: str) -> Dict[str, str]:
        """
        Save captured numpy arrays to the cycle directory.

        Full-resolution camera captures are stored as lossless TIFF+DEFLATE.
        Pixel values are preserved exactly for uint8/uint16 input. Independent
        image writes remain parallelized with a hard maximum of two workers to
        avoid excessive RAM, CPU and disk pressure.

        Supports both old serial-keyed results::

            {"254901432": image}

        and new role/side-keyed results from HARDWARE_TRIGGER.py::

            {"sidewall1": image, "innerwall": image, "bead": image}
        """
        import cv2

        # AP- TIFF capture contract: actual inspection images always use
        # TIFF with DEFLATE compression in both local-compatible and deployed
        # code paths.  The UI Capture page uses the same writer.
        live_image_extension = TIFF_DEFLATE_EXTENSION

        # Production-safe limit requested for the large 4096 x 90000 images.
        # Set APOLLO_IMAGE_SAVE_WORKERS=1 to immediately restore sequential save.
        try:
            configured_workers = int(os.getenv("APOLLO_IMAGE_SAVE_WORKERS", "2"))
        except (TypeError, ValueError):
            configured_workers = 2
        save_workers = max(1, min(2, configured_workers))

        self._last_image_save_timing = {}
        known_sides = set(self.side_to_camera.keys()) | set(self.sides_to_run)
        save_jobs = []

        # Resolve all side names and paths first. This keeps mapping behavior
        # identical to the previous sequential implementation.
        for image_key, img_array in images.items():
            image_key = str(image_key)

            if img_array is None:
                self.status_update.emit(f"     No image from {image_key}")
                continue

            if image_key in known_sides:
                side_name = image_key
            else:
                side_name = self.camera_to_side.get(image_key)
                if side_name is None:
                    for cam_serial, side in self.camera_to_side.items():
                        if image_key in str(cam_serial) or str(cam_serial) in image_key:
                            side_name = side
                            break

            if side_name is None:
                self.status_update.emit(f"     Unknown camera/side key: {image_key}")
                side_name = f"camera_{image_key}"

            side_dir = os.path.join(cycle_dir, side_name)
            os.makedirs(side_dir, exist_ok=True)
            img_path = os.path.join(side_dir, f"{side_name}{live_image_extension}")
            save_jobs.append((side_name, img_array, img_path))

        if not save_jobs:
            return {}

        actual_workers = min(save_workers, len(save_jobs))
        self.status_update.emit(
            f"   Parallel image save: {actual_workers} worker(s), TIFF+DEFLATE (lossless)"
        )
        self._timing_log(
            f"IMAGE_SAVE_START | images={len(save_jobs)} | workers={actual_workers} | "
            "format=tiff_deflate"
        )

        def save_one(job):
            side_name, img_array, img_path = job
            side_save_t0 = time.perf_counter()

            if img_array.dtype not in (np.uint8, np.uint16):
                raise ValueError(
                    f"Unsupported capture dtype for lossless save: {img_array.dtype}"
                )

            if len(img_array.shape) == 3 and img_array.shape[2] == 1:
                image_to_save = img_array[:, :, 0]
            elif len(img_array.shape) == 3 and img_array.shape[2] in (3, 4):
                # Camera capture is expected to be Mono8/Mono16.  Keep legacy
                # preview compatibility for an unexpected uint8 RGB/RGBA frame.
                if img_array.dtype != np.uint8:
                    raise ValueError(
                        "Unexpected multi-channel uint16 capture; refusing a lossy conversion"
                    )
                code = cv2.COLOR_RGBA2GRAY if img_array.shape[2] == 4 else cv2.COLOR_RGB2GRAY
                image_to_save = cv2.cvtColor(img_array, code)
            else:
                image_to_save = img_array

            write_capture_image(img_path, image_to_save)

            file_size_bytes = os.path.getsize(img_path)
            return {
                "side_name": side_name,
                "path": img_path,
                "shape": tuple(img_array.shape),
                "dtype": str(img_array.dtype),
                "duration_sec": time.perf_counter() - side_save_t0,
                "file_size_bytes": file_size_bytes,
                "selected_for_ai": side_name in self.sides_to_run,
            }

        completed = {}
        errors = {}
        with ThreadPoolExecutor(
            max_workers=actual_workers,
            thread_name_prefix="apollo-image-save",
        ) as executor:
            future_to_side = {
                executor.submit(save_one, job): job[0]
                for job in save_jobs
            }
            for future in as_completed(future_to_side):
                side_name = future_to_side[future]
                try:
                    result = future.result()
                    completed[side_name] = result
                    file_size_kb = result["file_size_bytes"] / 1024
                    if result["selected_for_ai"]:
                        self.status_update.emit(
                            f"    {side_name} saved "
                            f"(shape={result['shape']}, dtype={result['dtype']}, "
                            f"format=TIFF+DEFLATE, "
                            f"size={file_size_kb:.1f}KB, "
                            f"time={result['duration_sec']:.2f}s)"
                        )
                    else:
                        self.status_update.emit(
                            f"    {side_name} saved but not selected for AI "
                            f"({result['shape']}, {file_size_kb:.1f}KB, "
                            f"time={result['duration_sec']:.2f}s)"
                        )
                except Exception as exc:
                    errors[side_name] = str(exc)
                    self.status_update.emit(f"    Error saving {side_name}: {exc}")

        # Rebuild dictionaries in original capture order for deterministic
        # downstream behavior, even though writes complete out of order.
        image_map = {}
        for side_name, _img_array, _img_path in save_jobs:
            result = completed.get(side_name)
            if result is None:
                continue
            self._last_image_save_timing[side_name] = {
                "duration_sec": result["duration_sec"],
                "file_size_bytes": result["file_size_bytes"],
                "path": result["path"],
                "worker_count": actual_workers,
            }
            if result["selected_for_ai"]:
                image_map[side_name] = result["path"]

        if errors:
            self._timing_log(
                "IMAGE_SAVE_ERRORS | "
                + "; ".join(f"{side}={message}" for side, message in errors.items())
            )

        return image_map

    def _run_ai_pipeline(
        self,
        image_map: Dict[str, str],
        cycle_id: str,
        cycle_capture_dir: str,
        barcode_context: BarcodeContext,
    ) -> Optional[Dict[str, Any]]:
        """Run the configured inspection stage on captured images."""
        try:
            self.status_update.emit("─" * 40)
            self.status_update.emit(f"[INSPECTION PIPELINE] Starting for {cycle_id}")
           
            missing_sides = [s for s in self.sides_to_run if s not in image_map]
            if missing_sides:
                error_msg = f"Missing images for sides: {', '.join(missing_sides)}"
                self.processing_error.emit(error_msg)
                return None
           
            runtime_t0 = time.perf_counter()
            runtimes = self._get_or_load_runtimes()
            runtime_sec = time.perf_counter() - runtime_t0

            self._timing_log(
                f"INSPECTION_RUNTIME_READY | cycle_id={cycle_id} | "
                f"time={runtime_sec:.3f}s | preloaded={self._runtimes_preloaded}"
            )
            if runtimes is None:
                self.processing_error.emit("Failed to load AI runtimes")
                return None
           
            r_gpu_sem = threading.Semaphore(R_ALIGN_GPU_CONCURRENCY)
            yolo_gpu_sem = threading.Semaphore(YOLO_GPU_CONCURRENCY)
           
            date_str = os.path.basename(
                os.path.dirname(os.path.dirname(cycle_capture_dir))
            ) or datetime.now().strftime("%d-%m-%Y")
 
            output_root = os.path.join(
                self.media_root,
                "Output",
                self.sku_name,
                date_str,
                barcode_context.folder_name,
            )
 
            os.makedirs(output_root, exist_ok=True)
           
            self.status_update.emit(" Running configured inspection stage...")
            run_cycle_t0 = time.perf_counter()
            result = run_cycle(
                image_map=image_map,
                runtimes=runtimes,
                output_root=output_root,
                cycle_id=cycle_id,
                sides_to_run=self.sides_to_run,
                r_gpu_sem=r_gpu_sem,
                yolo_gpu_sem=yolo_gpu_sem,
                sku_name=self.sku_name,
                tyre_name=self.tyre_name,
                barcode=barcode_context.raw,
                barcode_folder=barcode_context.folder_name,
            )
            if not isinstance(result, dict):
                self.processing_error.emit("run_cycle returned invalid result")
                return None
            run_cycle_sec = time.perf_counter() - run_cycle_t0

            self._timing_log(
                f"RUN_CYCLE_DONE | cycle_id={cycle_id} | "
                f"time={run_cycle_sec:.3f}s | sides={','.join(self.sides_to_run)}"
            )

            if isinstance(result, dict):
                result.setdefault("timing", {})
                result["timing"]["runtime_ready_sec"] = round(runtime_sec, 3)
                result["timing"]["run_cycle_sec"] = round(run_cycle_sec, 3)
            # PostgreSQL persistence is intentionally deferred to GUI.py.
            # The GUI sends the PLC result first, then performs one metadata-only
            # save after production activity has ended.

            side_results = result.get('side_results', {})
            for side_name in self.sides_to_run:
                side_result = side_results.get(side_name, {})
                label = side_result.get('final_label', 'UNKNOWN')
                self.status_update.emit(f"   {side_name}: {label}")
           
            return result
           
        except Exception as e:
            error_msg = f"Inspection pipeline error: {e}"
            self.processing_error.emit(error_msg)
            logger.exception(
                "Inspection pipeline failed",
                extra={
                    "event_code": "AI_PIPELINE_FAILED",
                    "error_code": "AI-002",
                    "cycle_id": cycle_id,
                    "tyre_id": self.tyre_name,
                    "sku_name": self.sku_name,
                    "status": "FAILED",
                },
            )
            return None
   
    def _cleanup(self):
        """Clean shutdown"""
        with self._cleanup_lock:
            if self._cleanup_done:
                return
            self._cleanup_done = True

        self.status_update.emit(" Cleaning up live inspection resources...")

        try:
            if self.multi_camera_manager is not None:
                # This is important: it unblocks PLC wait / camera wait.
                if hasattr(self.multi_camera_manager, "_stop_event"):
                    self.multi_camera_manager._stop_event.set()

                if hasattr(self.multi_camera_manager, "stop_all_streams"):
                    self.multi_camera_manager.stop_all_streams()
                self._streams_started = False

        except Exception as e:
            self.status_update.emit(f" Camera cleanup warning: {e}")

        try:
            if self.live_laser_service is not None:
                self.live_laser_service.stop_all()
        except Exception as e:
            self.status_update.emit(f" Laser cleanup warning: {e}")

        # Release the stopped SKU runtime so the next Live start loads the
        # newly selected SKU recipe/models instead of retaining old GPU state.
        try:
            self._runtimes = None
            self._runtimes_preloaded = False
            self._ai_bundle_preflight_report = None
            clear_runtime_cache()
            gc.collect()
        except Exception as error:
            self.status_update.emit(f" Runtime cache cleanup warning: {error}")

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        self.status_update.emit(" Live inspection cleanup completed")
   
    def stop(self):
        """Signal the worker to stop and synchronously unblock all waits."""
        if self._stopping:
            return
        self._stopping = True
        try:
            self.status_update.emit(" Stop signal received...")
        except RuntimeError:
            pass

        # Stop main worker loop
        self._stop_event.set()

        # If worker is waiting for user OK popup confirmation, release that wait also
        try:
            self._ready_confirm_event.set()
        except Exception:
            pass

        # Immediately tell camera manager to stop waiting/capturing
        try:
            if self.multi_camera_manager is not None:
                if hasattr(self.multi_camera_manager, "_stop_event"):
                    self.multi_camera_manager._stop_event.set()
        except Exception:
            pass

        # Cleanup must finish before the QThread/QObject is destroyed. Camera
        # stream stop interrupts Arena GetBuffer and PLC waits.
        self._cleanup()
   
    def is_running(self) -> bool:
        """Check if worker is running"""
        return self._is_running
 
 
# =========================================================
# CONVENIENCE FUNCTION (called from GUI)
# =========================================================
 
def start_continuous_cycle(
    media_root: str,
    sku_name: str,
    tyre_name: str,
    multi_camera_manager,
    barcode: str = "",
    min_capture_interval: float = 2.0,
    seg_model_a_path: Optional[str] = None,
    seg_model_b_path: Optional[str] = None,
    r_detector_path: Optional[str] = None,
    device: str = DEVICE,
    sides_to_run: Optional[List[str]] = None,
    capture_sides: Optional[List[str]] = None,
    side_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    auto_preload: bool = True,
    on_capture_started: Optional[Callable] = None,
    on_capture_completed: Optional[Callable] = None,
    on_images_saved: Optional[Callable] = None,
    on_processing_started: Optional[Callable] = None,
    on_processing_completed: Optional[Callable] = None,
    on_processing_error: Optional[Callable] = None,
    on_status_update: Optional[Callable] = None,
) -> ContinuousCycleWorker:
    """Create a ContinuousCycleWorker"""
   
    sides_to_run = _resolve_sides(sides_to_run)
    media_root = os.path.abspath(media_root)
    device = _normalize_device(device)
    os.makedirs(media_root, exist_ok=True)
   
    worker = ContinuousCycleWorker(
        media_root=media_root,
        sku_name=sku_name,
        tyre_name=tyre_name,
        device=device,
        seg_model_a_path=seg_model_a_path,
        seg_model_b_path=seg_model_b_path,
        r_detector_path=r_detector_path,
        multi_camera_manager=multi_camera_manager,
        min_capture_interval=min_capture_interval,
        sides_to_run=sides_to_run,
        capture_sides=capture_sides,
        side_configs=side_configs,
        auto_preload=auto_preload,
        barcode=barcode,
    )
   
    if on_capture_started:
        worker.capture_started.connect(on_capture_started)
    if on_capture_completed:
        worker.capture_completed.connect(on_capture_completed)
    if on_images_saved:
        worker.images_saved.connect(on_images_saved)
    if on_processing_started:
        worker.processing_started.connect(on_processing_started)
    if on_processing_completed:
        worker.processing_completed.connect(on_processing_completed)
    if on_processing_error:
        worker.processing_error.connect(on_processing_error)
    if on_status_update:
        worker.status_update.connect(on_status_update)
   
    return worker
 
 
# =========================================================
# ORIGINAL FUNCTIONS (backward compatibility)
# =========================================================
 
def resolve_cycle_capture_dir(
    media_root: str,
    cycle_id: Optional[str],
    demo_capture_root: Optional[str],
    sku_name: str = "UNKNOWN_SKU",
    barcode: str = "",
) -> tuple[str, str]:
    if CAMERA_CAPTURE_ENABLED:
        cycle_capture_dir, cycle_id = build_cycle_capture_dir(
            media_root,
            sku_name=sku_name,
            barcode=barcode or None,
        )
        return cycle_capture_dir, cycle_id
 
    if demo_capture_root:
        # Local mode accepts either one direct image file or a folder of
        # side-named images. Do not copy or alter the source image.
        cycle_capture_dir = os.path.abspath(demo_capture_root)
        if not os.path.exists(cycle_capture_dir):
            raise FileNotFoundError(f"Local inspection input not found: {cycle_capture_dir}")
        if cycle_id is None:
            cycle_id = f"Cycle_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return cycle_capture_dir, cycle_id
 
    today_root = _get_today_capture_root(
        media_root,
        sku_name=sku_name,
        barcode=barcode or None,
    )
    existing = [
        d for d in os.listdir(today_root)
        if os.path.isdir(os.path.join(today_root, d)) and d.startswith("Cycle_")
    ]
    if not existing:
        raise FileNotFoundError(f"No Cycle_N folders found under {today_root}.")
    existing.sort(key=lambda d: int(d.split("_", 1)[1]))
    latest_cycle = existing[-1]
    cycle_capture_dir = os.path.join(today_root, latest_cycle)
    cycle_id = cycle_id or latest_cycle
    return cycle_capture_dir, cycle_id
 
 
def build_cycle_image_map(
    cycle_capture_dir: str,
    sides_to_run: List[str],
    multi_camera_manager=None,
) -> Dict[str, str]:
    if CAMERA_CAPTURE_ENABLED:
        if multi_camera_manager is None:
            raise ValueError("CAMERA_CAPTURE_ENABLED=True but multi_camera_manager was not passed.")
        return capture_and_save_images(
            multi_camera_manager=multi_camera_manager,
            cycle_capture_dir=cycle_capture_dir,
            sides_to_run=sides_to_run,
        )
    return build_local_image_map(
        local_input=cycle_capture_dir,
        sides_to_run=sides_to_run,
    )
 
 
def prepare_runtimes_for_cycle(
    sku_name: str, media_root: str, cycle_capture_dir: str,
    device: str, seg_model_a_path: str, seg_model_b_path: str,
    r_detector_path: str, tyre_name: str,
    side_configs: Optional[Dict[str, Dict[str, Any]]], sides_to_run: List[str],
):
    runtimes = build_all_runtimes(
        sku_name=sku_name, media_root=media_root,
        seg_model_a_path=seg_model_a_path, seg_model_b_path=seg_model_b_path,
        r_detector_path=r_detector_path,
        device=device, capture_root=cycle_capture_dir,
        tyre_name=tyre_name, side_configs=side_configs, sides_to_run=sides_to_run,
    )
    _apply_tyre_name_to_runtimes(runtimes, tyre_name)
    _maybe_warmup_runtimes(
        runtimes=runtimes, sku_name=sku_name, device=device,
        capture_root=cycle_capture_dir, seg_model_a_path=seg_model_a_path,
        seg_model_b_path=seg_model_b_path,
        r_detector_path=r_detector_path, tyre_name=tyre_name,
        media_root=media_root, sides_to_run=sides_to_run,
    )
    return runtimes
 
 
def build_gpu_semaphores():
    r_gpu_sem = threading.Semaphore(R_ALIGN_GPU_CONCURRENCY)
    yolo_gpu_sem = threading.Semaphore(YOLO_GPU_CONCURRENCY)
    return r_gpu_sem, yolo_gpu_sem
 
 
def print_cycle_inputs(sku_name, tyre_name, sku_calibration_dir, shared_artifacts_dir,
                       cycle_capture_dir, cycle_id, image_map, sides_to_run):
    print(f"[MAIN] selected sku_name     : {sku_name}")
    print(f"[MAIN] selected tyre_name    : {tyre_name}")
    print(f"[MAIN] sku_calibration_dir   : {sku_calibration_dir}")
    print(f"[MAIN] sku_artifacts_dir     : {shared_artifacts_dir}")
    print(f"[MAIN] cycle_capture_dir     : {cycle_capture_dir}")
    print(f"[MAIN] cycle_id              : {cycle_id}")
    print("[MAIN] image_map:")
    for side_name in sides_to_run:
        print(f"    {side_name}: {image_map.get(side_name, 'MISSING')}")
 
 
def run_capture_folder_cycle(
    media_root: str, sku_name: str = "SKU_001",
    cycle_id: Optional[str] = None, device: str = DEVICE,
    seg_model_a_path: Optional[str] = None, seg_model_b_path: Optional[str] = None,
    r_detector_path: Optional[str] = None,
    tyre_name: str = "195_65_R15",
    barcode: str = "",
    side_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    sides_to_run: Optional[List[str]] = None,
    multi_camera_manager=None, demo_capture_root: Optional[str] = None,
) -> Dict[str, Any]:
    sides_to_run = _resolve_sides(sides_to_run)
    media_root = os.path.abspath(media_root)
    device = _normalize_device(device)
    os.makedirs(media_root, exist_ok=True)
 
    # Legacy model arguments are intentionally accepted but no longer
    # validated. PatchCore artifacts are resolved dynamically per SKU/view.
    sku_calibration_dir = os.path.join(media_root, "feature_threshold", sku_name)
    shared_artifacts_dir = sku_calibration_dir
 
    cycle_capture_dir, cycle_id = resolve_cycle_capture_dir(
        media_root=media_root,
        cycle_id=cycle_id,
        demo_capture_root=demo_capture_root,
        sku_name=sku_name,
        barcode=barcode,
    )
 
    image_map = build_cycle_image_map(
        cycle_capture_dir=cycle_capture_dir, sides_to_run=sides_to_run,
        multi_camera_manager=multi_camera_manager,
    )
   
    set_live_progress(
        phase="CAPTURING",
        active_zone="All Zones",
        images_captured=len(image_map),
        total_images=len(sides_to_run),
        message=f"Images ready: {len(image_map)}/{len(sides_to_run)}",
    )
    print_cycle_inputs(sku_name, tyre_name, sku_calibration_dir, shared_artifacts_dir,
                       cycle_capture_dir, cycle_id, image_map, sides_to_run)
 
    runtimes = prepare_runtimes_for_cycle(
        sku_name=sku_name, media_root=media_root, cycle_capture_dir=cycle_capture_dir,
        device=device, seg_model_a_path=seg_model_a_path, seg_model_b_path=seg_model_b_path,
        r_detector_path=r_detector_path,
        tyre_name=tyre_name, side_configs=side_configs, sides_to_run=sides_to_run,
    )
 
    r_gpu_sem, yolo_gpu_sem = build_gpu_semaphores()
 
    if str(barcode or "").strip() and CAMERA_CAPTURE_ENABLED:
        date_str = os.path.basename(
            os.path.dirname(os.path.dirname(cycle_capture_dir))
        ) or datetime.now().strftime("%d-%m-%Y")
    else:
        date_str = datetime.now().strftime("%d-%m-%Y")
 
    output_parts = [media_root, "Output", sku_name, date_str]
    barcode_context = build_barcode_context(barcode) if str(barcode or "").strip() else None
    if barcode_context is not None:
        output_parts.append(barcode_context.folder_name)
    output_root = os.path.join(*output_parts)
 
    os.makedirs(output_root, exist_ok=True)
    set_live_progress(
        phase="INFERENCE",
        active_zone="All Zones",
        images_captured=len(image_map),
        total_images=len(sides_to_run),
        message="AI inference started",
    )
    result = run_cycle(
        image_map=image_map, runtimes=runtimes, output_root=output_root,
        cycle_id=cycle_id, sides_to_run=sides_to_run,
        r_gpu_sem=r_gpu_sem, yolo_gpu_sem=yolo_gpu_sem,
        sku_name=sku_name, tyre_name=tyre_name,
        barcode=(barcode_context.raw if barcode_context else None),
        barcode_folder=(barcode_context.folder_name if barcode_context else None),
    )
 
    if isinstance(result, dict):
        result["capture_dir"] = cycle_capture_dir
        if barcode_context is not None:
            result.update(barcode_context.as_dict())

    try:
        set_live_progress(
            phase="COMPLETED",
            active_zone="All Zones",
            images_captured=len(sides_to_run),
            total_images=len(sides_to_run),
            message="Inspection completed",
        )
        save_cycle_metadata(
            result,
            lifecycle_status="CAPTURE_COMPLETED",
        )
    except Exception as e:
        logger.exception(
            "Capture-folder Inspection metadata save failed",
            extra={
                "event_code": "INSPECTION_STAGE_SAVE_FAILED",
                "error_code": "DB-INSPECTION-003",
                "cycle_id": result.get("cycle_id") if isinstance(result, dict) else cycle_id,
                "tyre_id": tyre_name,
                "sku_name": sku_name,
                "details": {"error": str(e)},
            },
        )
 
    return result
 
 
run_cycle_for_gui = run_capture_folder_cycle
 