"""Scanner backend using `iw dev <iface> scan` (Linux primary backend)."""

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

# Regex patterns for parsing `iw` output
_BSS_RE = re.compile(r"^BSS ([0-9a-f:]{17})", re.MULTILINE)
_SSID_RE = re.compile(r"^\s+SSID: (.+)$", re.MULTILINE)
_SIG_RE = re.compile(r"^\s+signal: ([-\d.]+) dBm", re.MULTILINE)
_FREQ_RE = re.compile(r"^\s+freq: (\d+)", re.MULTILINE)
_CHAN_RE = re.compile(r"^\s+DS Parameter set: channel (\d+)", re.MULTILINE)
_CHAN2_RE = re.compile(r"^\s+\* primary channel: (\d+)", re.MULTILINE)


class IwScanner(ScannerBackend):
    """Parse output from `(sudo) iw dev <interface> scan`."""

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
        return "iw"

    def is_available(self) -> bool:
        if shutil.which("iw") is None:
            return False
        # Check the interface exists in sysfs
        import os
        return os.path.exists(f"/sys/class/net/{self._iface}")

    def scan_once(self) -> ScanResult:
        cmd = []
        if self._sudo:
            cmd.append("sudo")
        cmd += ["iw", "dev", self._iface, "scan"]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired:
            logger.warning("iw scan timed out after %ss", self._timeout)
            raw = ""
        except PermissionError as e:
            raise PermissionError(
                f"Permission denied running iw scan. "
                f"Try: sudo wifi-tracker scan  or add your user to the 'netdev' group.\n"
                f"Original error: {e}"
            ) from e
        else:
            if result.returncode != 0 and result.stderr:
                logger.debug("iw stderr: %s", result.stderr.strip())
            raw = result.stdout

        readings = self._parse_iw_output(raw)
        t = time.time()
        sr = ScanResult(
            session_id=self._session_id,
            scan_index=self._scan_index,
            readings=readings,
            timestamp=t,
            scanner_backend="iw",
        )
        self._scan_index += 1
        return sr

    # ------------------------------------------------------------------
    def _parse_iw_output(self, raw: str) -> list[APReading]:
        """Split raw `iw scan` output into per-BSS blocks and extract fields."""
        if not raw.strip():
            return []

        # Split on BSS lines; each block starts with the MAC address line
        blocks = re.split(r"(?=^BSS [0-9a-f:]{17})", raw, flags=re.MULTILINE)
        readings: list[APReading] = []
        t = time.time()

        for block in blocks:
            bss_match = _BSS_RE.search(block)
            if not bss_match:
                continue
            bssid = bss_match.group(1)

            ssid_m = _SSID_RE.search(block)
            ssid = ssid_m.group(1).strip() if ssid_m else ""

            sig_m = _SIG_RE.search(block)
            if sig_m is None:
                continue
            rssi = float(sig_m.group(1))

            freq_m = _FREQ_RE.search(block)
            freq = int(freq_m.group(1)) if freq_m else 0

            chan_m = _CHAN_RE.search(block) or _CHAN2_RE.search(block)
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
