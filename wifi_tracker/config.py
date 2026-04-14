"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class APConfig:
    """Known access point with physical position in the room."""

    bssid: str
    ssid: str
    x: float              # metres from room bottom-left corner
    y: float
    tx_power_dbm: float = 20.0


@dataclass
class RoomConfig:
    width_m: float = 10.0
    height_m: float = 8.0
    grid_resolution_m: float = 0.25   # one grid cell side in metres


@dataclass
class ScanConfig:
    interface: str = "wlan0"
    backend: str = "auto"        # "iw" | "iwlist" | "nmcli" | "mock"
    interval_s: float = 2.0
    scans_per_session: int = 0   # 0 = infinite
    sudo: bool = True
    timeout_s: float = 10.0


@dataclass
class ProcessingConfig:
    variance_window: int = 10        # rolling window size (number of scans)
    motion_threshold: float = 3.0   # dBm² variance threshold for motion event
    ema_alpha: float = 0.3
    kalman_enabled: bool = False
    path_loss_exponent: float = 2.5  # 2.0 free-space → 4.0 dense indoor


@dataclass
class AppConfig:
    room: RoomConfig = field(default_factory=RoomConfig)
    scan: ScanConfig = field(default_factory=ScanConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    access_points: list[APConfig] = field(default_factory=list)
    data_dir: str = "./data"


class ConfigLoader:
    """Load AppConfig from YAML/dict or return built-in defaults."""

    @staticmethod
    def from_yaml(path: str | Path) -> AppConfig:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        with open(p) as fh:
            data = yaml.safe_load(fh) or {}
        return ConfigLoader.from_dict(data)

    @staticmethod
    def from_dict(d: dict) -> AppConfig:
        room_raw = d.get("room", {})
        scan_raw = d.get("scan", {})
        proc_raw = d.get("processing", {})
        ap_raw = d.get("access_points", [])

        room = RoomConfig(
            width_m=float(room_raw.get("width_m", 10.0)),
            height_m=float(room_raw.get("height_m", 8.0)),
            grid_resolution_m=float(room_raw.get("grid_resolution_m", 0.25)),
        )
        scan = ScanConfig(
            interface=str(scan_raw.get("interface", "wlan0")),
            backend=str(scan_raw.get("backend", "auto")),
            interval_s=float(scan_raw.get("interval_s", 2.0)),
            scans_per_session=int(scan_raw.get("scans_per_session", 0)),
            sudo=bool(scan_raw.get("sudo", True)),
            timeout_s=float(scan_raw.get("timeout_s", 10.0)),
        )
        proc = ProcessingConfig(
            variance_window=int(proc_raw.get("variance_window", 10)),
            motion_threshold=float(proc_raw.get("motion_threshold", 3.0)),
            ema_alpha=float(proc_raw.get("ema_alpha", 0.3)),
            kalman_enabled=bool(proc_raw.get("kalman_enabled", False)),
            path_loss_exponent=float(proc_raw.get("path_loss_exponent", 2.5)),
        )
        aps = [
            APConfig(
                bssid=str(ap["bssid"]),
                ssid=str(ap.get("ssid", "")),
                x=float(ap.get("x", 0.0)),
                y=float(ap.get("y", 0.0)),
                tx_power_dbm=float(ap.get("tx_power_dbm", 20.0)),
            )
            for ap in ap_raw
        ]
        return AppConfig(
            room=room,
            scan=scan,
            processing=proc,
            access_points=aps,
            data_dir=str(d.get("data_dir", "./data")),
        )

    @staticmethod
    def defaults() -> AppConfig:
        return AppConfig()
