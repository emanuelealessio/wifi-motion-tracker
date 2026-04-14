"""Core data models shared across the entire pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class APReading:
    """A single access-point measurement from one scan sweep."""

    bssid: str
    ssid: str
    rssi_dbm: float           # e.g. -65.0
    frequency_mhz: int
    channel: int
    timestamp: float = field(default_factory=time.time)
    # Optional raw CSI payload for future extensibility
    csi_payload: Optional[dict] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "bssid": self.bssid,
            "ssid": self.ssid,
            "rssi_dbm": self.rssi_dbm,
            "frequency_mhz": self.frequency_mhz,
            "channel": self.channel,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "APReading":
        return cls(
            bssid=d["bssid"],
            ssid=d.get("ssid", ""),
            rssi_dbm=float(d["rssi_dbm"]),
            frequency_mhz=int(d.get("frequency_mhz", 0)),
            channel=int(d.get("channel", 0)),
            timestamp=float(d.get("timestamp", time.time())),
        )


@dataclass
class ScanResult:
    """The collection of AP readings from a single scan sweep."""

    session_id: str
    scan_index: int
    readings: list[APReading]
    timestamp: float = field(default_factory=time.time)
    scanner_backend: str = "unknown"

    def rssi_map(self) -> dict[str, float]:
        """Return {bssid: rssi_dbm} for convenient lookups."""
        return {r.bssid: r.rssi_dbm for r in self.readings}


@dataclass
class MotionEvent:
    """A detected motion occurrence associated with one or more APs."""

    timestamp: float
    ap_bssid: str
    variance: float
    confidence: float          # 0.0 – 1.0
    x: Optional[float] = None  # estimated room position in metres
    y: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "ap_bssid": self.ap_bssid,
            "variance": self.variance,
            "confidence": self.confidence,
            "x": self.x,
            "y": self.y,
        }
