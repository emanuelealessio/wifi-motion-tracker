"""Scanner backend using `nmcli` (NetworkManager — desktop-friendly fallback)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import uuid
from typing import Optional

from wifi_tracker.scanners.base import ScannerBackend
from wifi_tracker.storage.models import APReading, ScanResult

logger = logging.getLogger(__name__)


class NmcliScanner(ScannerBackend):
    """Use `nmcli -t -f BSSID,SSID,SIGNAL,FREQ,CHAN device wifi list` output."""

    def __init__(
        self,
        interface: str = "wlan0",
        timeout_s: float = 10.0,
        session_id: Optional[str] = None,
    ) -> None:
        self._iface = interface
        self._timeout = timeout_s
        self._session_id = session_id or str(uuid.uuid4())[:8]
        self._scan_index = 0

    def name(self) -> str:
        return "nmcli"

    def is_available(self) -> bool:
        return shutil.which("nmcli") is not None

    def scan_once(self) -> ScanResult:
        # --rescan yes forces a fresh scan; may need a moment to populate
        cmd = [
            "nmcli", "--terse",
            "--fields", "BSSID,SSID,SIGNAL,FREQ,CHAN",
            "device", "wifi", "list",
            "--rescan", "yes",
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired:
            logger.warning("nmcli scan timed out after %ss", self._timeout)
            raw = ""
        else:
            raw = result.stdout

        readings = self._parse_nmcli_output(raw)
        t = time.time()
        sr = ScanResult(
            session_id=self._session_id,
            scan_index=self._scan_index,
            readings=readings,
            timestamp=t,
            scanner_backend="nmcli",
        )
        self._scan_index += 1
        return sr

    def _parse_nmcli_output(self, raw: str) -> list[APReading]:
        """nmcli -t output: BSSID:SSID:SIGNAL:FREQ:CHAN (colon-separated).

        SIGNAL is 0–100 (%), converted to dBm via: dBm = (signal/2) - 100
        FREQ is in MHz.
        """
        readings: list[APReading] = []
        t = time.time()

        for line in raw.splitlines():
            # nmcli escapes colons inside fields with backslash
            # Split on unescaped colons
            parts = re.split(r"(?<!\\):", line)
            if len(parts) < 5:
                continue
            bssid = parts[0].replace("\\:", ":").lower().strip()
            ssid = parts[1].replace("\\:", ":").strip()
            try:
                signal_pct = int(parts[2].strip())
                freq = int(parts[3].strip())
                channel = int(parts[4].strip()) if parts[4].strip().isdigit() else 0
            except ValueError:
                continue

            rssi = (signal_pct / 2) - 100   # approximate dBm conversion
            readings.append(
                APReading(
                    bssid=bssid,
                    ssid=ssid,
                    rssi_dbm=float(rssi),
                    frequency_mhz=freq,
                    channel=channel,
                    timestamp=t,
                )
            )

        return readings


import re  # noqa: E402  (needed inside method)
