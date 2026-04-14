"""Scanner backend using `iwlist <iface> scanning` (legacy fallback)."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
import uuid
from typing import Optional

from wifi_tracker.scanners.base import ScannerBackend
from wifi_tracker.storage.models import APReading, ScanResult

logger = logging.getLogger(__name__)

_CELL_RE = re.compile(r"Cell \d+ - Address: ([0-9A-F:]{17})", re.IGNORECASE)
_SSID_RE = re.compile(r'ESSID:"([^"]*)"')
_QUAL_RE = re.compile(r"Signal level=([-\d]+) dBm")
_FREQ_RE = re.compile(r"Frequency:([\d.]+) GHz")
_CHAN_RE = re.compile(r"Channel:?[\s=](\d+)")


class IwlistScanner(ScannerBackend):
    """Parse output from `(sudo) iwlist <interface> scanning`."""

    def __init__(
        self,
        interface: str = "wlan0",
        sudo: bool = True,
        timeout_s: float = 10.0,
        session_id: Optional[str] = None,
    ) -> None:
        self._iface = interface
        self._sudo = sudo
        self._timeout = timeout_s
        self._session_id = session_id or str(uuid.uuid4())[:8]
        self._scan_index = 0

    def name(self) -> str:
        return "iwlist"

    def is_available(self) -> bool:
        return shutil.which("iwlist") is not None

    def scan_once(self) -> ScanResult:
        cmd = []
        if self._sudo:
            cmd.append("sudo")
        cmd += ["iwlist", self._iface, "scanning"]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired:
            logger.warning("iwlist scan timed out after %ss", self._timeout)
            raw = ""
        else:
            raw = result.stdout

        readings = self._parse_iwlist_output(raw)
        t = time.time()
        sr = ScanResult(
            session_id=self._session_id,
            scan_index=self._scan_index,
            readings=readings,
            timestamp=t,
            scanner_backend="iwlist",
        )
        self._scan_index += 1
        return sr

    def _parse_iwlist_output(self, raw: str) -> list[APReading]:
        if not raw.strip():
            return []

        # Split on Cell blocks
        blocks = re.split(r"(?=Cell \d+ - Address:)", raw)
        readings: list[APReading] = []
        t = time.time()

        for block in blocks:
            cell_m = _CELL_RE.search(block)
            if not cell_m:
                continue
            bssid = cell_m.group(1).lower()

            ssid_m = _SSID_RE.search(block)
            ssid = ssid_m.group(1) if ssid_m else ""

            qual_m = _QUAL_RE.search(block)
            if qual_m is None:
                continue
            rssi = float(qual_m.group(1))

            freq_m = _FREQ_RE.search(block)
            freq = int(float(freq_m.group(1)) * 1000) if freq_m else 0

            chan_m = _CHAN_RE.search(block)
            channel = int(chan_m.group(1)) if chan_m else 0

            readings.append(
                APReading(
                    bssid=bssid,
                    ssid=ssid,
                    rssi_dbm=rssi,
                    frequency_mhz=freq,
                    channel=channel,
                    timestamp=t,
                )
            )

        return readings
