"""Deterministic mock scanner — generates synthetic RSSI data without hardware.

The simulated body follows a configurable parametric path through the room.
RSSI for each AP is computed from the free-space path-loss model plus Gaussian
noise, so the data is physically plausible and deterministic given a seed.
"""

from __future__ import annotations

import math
import random
import time
import uuid
from typing import Optional

from wifi_tracker.scanners.base import ScannerBackend
from wifi_tracker.storage.models import APReading, ScanResult

# Reference path loss at 1 m distance for 2.4 GHz (FSPL ≈ 40 dB).
# Model: RSSI = TxPower - PL_REF - 10·n·log10(d)
_PL_REF_1M = 40.0


def _path_loss_rssi(
    tx_power_dbm: float,
    distance_m: float,
    path_loss_exp: float = 2.5,
) -> float:
    """Return RSSI (dBm) for a given TX power and distance.

    Uses the log-distance path-loss model:
        RSSI = TxPower - PL_REF - 10·n·log10(d)
    where PL_REF = 40 dB is the free-space loss at 1 m for 2.4 GHz.
    """
    d = max(distance_m, 0.1)
    return tx_power_dbm - _PL_REF_1M - 10 * path_loss_exp * math.log10(d)


class MockScanner(ScannerBackend):
    """Generate synthetic RSSI data for a configured room layout.

    Parameters
    ----------
    ap_configs : list of APConfig
        Known access points (from AppConfig.access_points).
    room_config : RoomConfig or None
        Room dimensions; used to bound the body path.
    motion_pattern : "circle" | "line" | "random"
        Path followed by the simulated body.
    noise_sigma : float
        Gaussian noise added to RSSI readings (dBm).
    seed : int
        Random seed for reproducibility.
    path_loss_exp : float
        Path-loss exponent passed to the RSSI model.
    """

    def __init__(
        self,
        ap_configs: list,
        room_config=None,
        session_id: Optional[str] = None,
        motion_pattern: str = "circle",
        noise_sigma: float = 2.0,
        seed: int = 42,
        path_loss_exp: float = 2.5,
    ) -> None:
        self._aps = ap_configs
        self._room = room_config
        self._session_id = session_id or str(uuid.uuid4())[:8]
        self._pattern = motion_pattern
        self._noise_sigma = noise_sigma
        self._rng = random.Random(seed)
        self._path_loss_exp = path_loss_exp
        self._scan_index = 0
        self._start_time = time.time()

        # Fallback room bounds when no config is provided
        self._w = getattr(room_config, "width_m", 10.0) if room_config else 10.0
        self._h = getattr(room_config, "height_m", 8.0) if room_config else 8.0

        # Random-walk state
        self._rw_x = self._w / 2
        self._rw_y = self._h / 2

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        return True

    def name(self) -> str:
        return "mock"

    # ------------------------------------------------------------------
    def scan_once(self) -> ScanResult:
        t = time.time()
        elapsed = t - self._start_time
        bx, by = self._body_position_at(elapsed)

        readings: list[APReading] = []
        for ap in self._aps:
            dist = math.hypot(bx - ap.x, by - ap.y)
            rssi = _path_loss_rssi(ap.tx_power_dbm, dist, self._path_loss_exp)
            rssi += self._rng.gauss(0, self._noise_sigma)
            rssi = max(-100.0, min(-20.0, rssi))   # clamp to realistic range
            readings.append(
                APReading(
                    bssid=ap.bssid,
                    ssid=ap.ssid,
                    rssi_dbm=round(rssi, 1),
                    frequency_mhz=2437,
                    channel=6,
                    timestamp=t,
                )
            )

        # If no APs configured, generate 3 synthetic ones
        if not readings:
            readings = self._synthetic_aps(bx, by, t)

        result = ScanResult(
            session_id=self._session_id,
            scan_index=self._scan_index,
            readings=readings,
            timestamp=t,
            scanner_backend="mock",
        )
        self._scan_index += 1
        return result

    # ------------------------------------------------------------------
    def _body_position_at(self, elapsed: float) -> tuple[float, float]:
        if self._pattern == "circle":
            cx, cy = self._w / 2, self._h / 2
            r = min(self._w, self._h) * 0.35
            period = 20.0   # seconds per revolution
            angle = 2 * math.pi * (elapsed / period)
            return cx + r * math.cos(angle), cy + r * math.sin(angle)

        if self._pattern == "line":
            period = 10.0
            t_norm = (elapsed % period) / period
            # Bounce left→right
            frac = t_norm if t_norm < 0.5 else 1.0 - t_norm
            x = self._w * 0.1 + self._w * 0.8 * (frac * 2)
            return x, self._h / 2

        # "random" — random walk clamped to room
        step = 0.3
        self._rw_x = max(0.5, min(self._w - 0.5,
                                   self._rw_x + self._rng.uniform(-step, step)))
        self._rw_y = max(0.5, min(self._h - 0.5,
                                   self._rw_y + self._rng.uniform(-step, step)))
        return self._rw_x, self._rw_y

    def _synthetic_aps(
        self, bx: float, by: float, t: float
    ) -> list[APReading]:
        """Generate 3 placeholder APs when no real AP config exists."""
        positions = [
            ("aa:bb:cc:dd:ee:01", "SyntheticAP_1", 0.5, 0.5),
            ("aa:bb:cc:dd:ee:02", "SyntheticAP_2", self._w - 0.5, 0.5),
            ("aa:bb:cc:dd:ee:03", "SyntheticAP_3", self._w / 2, self._h - 0.5),
        ]
        readings = []
        for bssid, ssid, ax, ay in positions:
            dist = math.hypot(bx - ax, by - ay)
            rssi = _path_loss_rssi(20.0, dist, self._path_loss_exp)
            rssi += self._rng.gauss(0, self._noise_sigma)
            rssi = max(-100.0, min(-20.0, rssi))
            readings.append(
                APReading(
                    bssid=bssid,
                    ssid=ssid,
                    rssi_dbm=round(rssi, 1),
                    frequency_mhz=2437,
                    channel=6,
                    timestamp=t,
                )
            )
        return readings
