"""Apollo hardware ownership and single-instance protection.

AP-105 centralizes *logical* ownership of shared industrial resources so two
application features cannot intentionally use the same PLC/camera/laser stack
at the same time.  It does not open, configure, trigger or close hardware by
itself; existing feature-specific cleanup remains the source of truth for those
operations.

The second part of this module is a process guard.  On Windows it uses a named
kernel mutex, which is released automatically if the process crashes.  A POSIX
file-lock fallback keeps the contract testable on non-Windows development
machines.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple


RESOURCE_PLC = "plc"
RESOURCE_CAMERAS = "cameras"
RESOURCE_LASERS = "lasers"
ALL_HARDWARE_RESOURCES: Tuple[str, ...] = (
    RESOURCE_PLC,
    RESOURCE_CAMERAS,
    RESOURCE_LASERS,
)

OWNER_SYSTEM_CHECK = "SYSTEM_CHECK"
OWNER_SYSTEM_READY = "SYSTEM_READY"
OWNER_LIVE = "LIVE"
OWNER_DEVICE = "DEVICE"
OWNER_CAPTURE = "CAPTURE"
OWNER_NEW_SKU = "NEW_SKU"

VALID_OWNERS = {
    OWNER_SYSTEM_CHECK,
    OWNER_SYSTEM_READY,
    OWNER_LIVE,
    OWNER_DEVICE,
    OWNER_CAPTURE,
    OWNER_NEW_SKU,
}


class HardwareResourceBusyError(RuntimeError):
    """Raised when one or more requested resources belong to another owner."""

    def __init__(self, requested_owner: str, conflicts: Dict[str, str]):
        self.requested_owner = str(requested_owner)
        self.conflicts = dict(conflicts)
        detail = ", ".join(
            f"{resource}={owner}" for resource, owner in sorted(self.conflicts.items())
        )
        super().__init__(
            f"Hardware resources are busy for {self.requested_owner}: {detail}"
        )


class HardwareResourceManager:
    """Thread-safe in-process ownership registry for Apollo hardware resources."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owners: Dict[str, Optional[str]] = {
            resource: None for resource in ALL_HARDWARE_RESOURCES
        }

    @staticmethod
    def _normalise_owner(owner: str) -> str:
        value = str(owner or "").strip().upper()
        if not value:
            raise ValueError("Hardware owner is required")
        return value

    @staticmethod
    def _normalise_resources(resources: Optional[Iterable[str]]) -> Tuple[str, ...]:
        raw = ALL_HARDWARE_RESOURCES if resources is None else tuple(resources)
        result = []
        for resource in raw:
            value = str(resource or "").strip().lower()
            if value not in ALL_HARDWARE_RESOURCES:
                raise ValueError(f"Unknown hardware resource: {resource}")
            if value not in result:
                result.append(value)
        if not result:
            raise ValueError("At least one hardware resource is required")
        return tuple(result)

    def snapshot(self) -> Dict[str, Optional[str]]:
        with self._lock:
            return dict(self._owners)

    def owner_for(self, resource: str) -> Optional[str]:
        resource_key = self._normalise_resources((resource,))[0]
        with self._lock:
            return self._owners[resource_key]

    def conflicts(
        self,
        owner: str,
        resources: Optional[Iterable[str]] = None,
    ) -> Dict[str, str]:
        owner_key = self._normalise_owner(owner)
        resource_keys = self._normalise_resources(resources)
        with self._lock:
            return {
                resource: existing
                for resource in resource_keys
                for existing in (self._owners[resource],)
                if existing is not None and existing != owner_key
            }

    def acquire(
        self,
        owner: str,
        resources: Optional[Iterable[str]] = None,
    ) -> Dict[str, Optional[str]]:
        """Atomically acquire all requested resources or acquire none of them."""
        owner_key = self._normalise_owner(owner)
        resource_keys = self._normalise_resources(resources)
        with self._lock:
            conflicts = {
                resource: existing
                for resource in resource_keys
                for existing in (self._owners[resource],)
                if existing is not None and existing != owner_key
            }
            if conflicts:
                raise HardwareResourceBusyError(owner_key, conflicts)
            for resource in resource_keys:
                self._owners[resource] = owner_key
            return dict(self._owners)

    def release(
        self,
        owner: str,
        resources: Optional[Iterable[str]] = None,
    ) -> Dict[str, Optional[str]]:
        owner_key = self._normalise_owner(owner)
        with self._lock:
            resource_keys = (
                tuple(
                    resource
                    for resource, existing in self._owners.items()
                    if existing == owner_key
                )
                if resources is None
                else self._normalise_resources(resources)
            )
            for resource in resource_keys:
                if self._owners.get(resource) == owner_key:
                    self._owners[resource] = None
            return dict(self._owners)

    def transfer(
        self,
        from_owner: str,
        to_owner: str,
        resources: Optional[Iterable[str]] = None,
    ) -> Dict[str, Optional[str]]:
        """Atomically hand requested resources from one Apollo owner to another."""
        from_key = self._normalise_owner(from_owner)
        to_key = self._normalise_owner(to_owner)
        resource_keys = self._normalise_resources(resources)
        with self._lock:
            invalid = {
                resource: existing or "FREE"
                for resource in resource_keys
                for existing in (self._owners[resource],)
                if existing != from_key
            }
            if invalid:
                raise HardwareResourceBusyError(to_key, invalid)
            for resource in resource_keys:
                self._owners[resource] = to_key
            return dict(self._owners)

    def owned_by(
        self,
        owner: str,
        resources: Optional[Iterable[str]] = None,
    ) -> bool:
        owner_key = self._normalise_owner(owner)
        resource_keys = self._normalise_resources(resources)
        with self._lock:
            return all(self._owners[resource] == owner_key for resource in resource_keys)

    def all_free(self, resources: Optional[Iterable[str]] = None) -> bool:
        resource_keys = self._normalise_resources(resources)
        with self._lock:
            return all(self._owners[resource] is None for resource in resource_keys)

    def reset_for_tests(self) -> None:
        """Clear the process-local registry. Intended only for unit tests."""
        with self._lock:
            for resource in self._owners:
                self._owners[resource] = None

    @contextmanager
    def lease(self, owner: str, resources: Optional[Iterable[str]] = None):
        self.acquire(owner, resources)
        try:
            yield self
        finally:
            self.release(owner, resources)


_RESOURCE_MANAGER = HardwareResourceManager()


def get_hardware_resource_manager() -> HardwareResourceManager:
    return _RESOURCE_MANAGER


def format_hardware_ownership(snapshot: Optional[Dict[str, Optional[str]]] = None) -> str:
    state = snapshot if snapshot is not None else _RESOURCE_MANAGER.snapshot()
    return " | ".join(
        f"{resource.upper()}={state.get(resource) or 'FREE'}"
        for resource in ALL_HARDWARE_RESOURCES
    )


def format_hardware_conflicts(conflicts: Dict[str, str]) -> str:
    if not conflicts:
        return "No hardware conflicts"
    return ", ".join(
        f"{resource.upper()} is owned by {owner}"
        for resource, owner in sorted(conflicts.items())
    )


class SingleInstanceGuard:
    """Keep only one Apollo GUI process active in the current Windows session."""

    ERROR_ALREADY_EXISTS = 183

    def __init__(
        self,
        *,
        name: str = "Local\\EyresAI_Apollo_QC_SingleInstance",
        lock_path: Optional[str | os.PathLike[str]] = None,
    ):
        self.name = str(name)
        self.lock_path = Path(lock_path) if lock_path is not None else None
        self._handle = None
        self._fd: Optional[int] = None
        self._acquired = False

    @property
    def acquired(self) -> bool:
        return bool(self._acquired)

    def acquire(self) -> bool:
        if self._acquired:
            return True
        if os.name == "nt":
            return self._acquire_windows_mutex()
        return self._acquire_posix_lock()

    def _acquire_windows_mutex(self) -> bool:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [
            wintypes.LPVOID,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.GetLastError.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateMutexW(None, False, self.name)
        if not handle:
            raise OSError("Unable to create Apollo single-instance mutex")
        error_code = int(kernel32.GetLastError())
        if error_code == self.ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = handle
        self._acquired = True
        return True

    def _resolve_posix_lock_path(self) -> Path:
        if self.lock_path is not None:
            path = self.lock_path
        else:
            safe_name = self.name.replace("\\", "_").replace("/", "_")
            path = Path(os.getenv("TMPDIR", "/tmp")) / f"{safe_name}.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _acquire_posix_lock(self) -> bool:
        import fcntl

        path = self._resolve_posix_lock_path()
        fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False

        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        self._fd = fd
        self._acquired = True
        return True

    def release(self) -> None:
        if not self._acquired:
            return
        if os.name == "nt":
            if self._handle is not None:
                import ctypes
                try:
                    ctypes.windll.kernel32.CloseHandle(self._handle)
                finally:
                    self._handle = None
        else:
            if self._fd is not None:
                import fcntl
                try:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._fd)
                    self._fd = None
        self._acquired = False

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError("Another Apollo application instance is already running")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False
