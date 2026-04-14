"""Abstract scanner backend interface."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from wifi_tracker.storage.models import ScanResult

logger = logging.getLogger(__name__)


class ScannerBackend(ABC):
    """All scanner backends implement this interface.

    The only requirement is scan_once() → ScanResult.  The rest of the
    pipeline never touches OS-level WiFi commands directly.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the underlying tool exists and the interface is usable."""

    @abstractmethod
    def scan_once(self) -> ScanResult:
        """Execute one scan sweep and return parsed results."""

    @abstractmethod
    def name(self) -> str:
        """Machine-readable backend identifier (e.g. 'iw', 'mock')."""


def auto_detect_backend(
    interface: str,
    sudo: bool,
    timeout_s: float,
    session_id: str,
    ap_configs: list | None = None,
    room_config=None,
) -> ScannerBackend:
    """Try iw → iwlist → nmcli → mock in order; return first available."""
    # Import here to avoid circular imports at module level
    from wifi_tracker.scanners.iw_scanner import IwScanner
    from wifi_tracker.scanners.iwlist_scanner import IwlistScanner
    from wifi_tracker.scanners.nmcli_scanner import NmcliScanner
    from wifi_tracker.scanners.mock_scanner import MockScanner

    candidates: list[ScannerBackend] = [
        IwScanner(interface=interface, sudo=sudo, timeout_s=timeout_s,
                  session_id=session_id),
        IwlistScanner(interface=interface, sudo=sudo, timeout_s=timeout_s,
                      session_id=session_id),
        NmcliScanner(interface=interface, timeout_s=timeout_s,
                     session_id=session_id),
    ]

    for backend in candidates:
        if backend.is_available():
            logger.info("Auto-detected scanner backend: %s", backend.name())
            return backend

    logger.warning(
        "No real WiFi scanner available — falling back to mock backend"
    )
    return MockScanner(
        ap_configs=ap_configs or [],
        room_config=room_config,
        session_id=session_id,
    )
