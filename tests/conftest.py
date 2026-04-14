"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from wifi_tracker.config import APConfig, AppConfig, ProcessingConfig, RoomConfig, ScanConfig
from wifi_tracker.scanners.mock_scanner import MockScanner
from wifi_tracker.storage.models import APReading


@pytest.fixture
def room_config():
    return RoomConfig(width_m=10.0, height_m=8.0, grid_resolution_m=0.5)


@pytest.fixture
def ap_configs():
    return [
        APConfig(bssid="aa:bb:cc:dd:ee:01", ssid="AP1", x=0.5,  y=0.5,  tx_power_dbm=20.0),
        APConfig(bssid="aa:bb:cc:dd:ee:02", ssid="AP2", x=9.5,  y=0.5,  tx_power_dbm=20.0),
        APConfig(bssid="aa:bb:cc:dd:ee:03", ssid="AP3", x=5.0,  y=7.5,  tx_power_dbm=20.0),
    ]


@pytest.fixture
def app_config(room_config, ap_configs):
    return AppConfig(
        room=room_config,
        scan=ScanConfig(backend="mock", sudo=False),
        processing=ProcessingConfig(variance_window=5, motion_threshold=2.0),
        access_points=ap_configs,
        data_dir="/tmp/wifi_tracker_test",
    )


@pytest.fixture
def mock_scanner(ap_configs, room_config):
    return MockScanner(
        ap_configs=ap_configs,
        room_config=room_config,
        session_id="test_session",
        seed=42,
    )


@pytest.fixture
def sample_readings():
    """Three AP readings at fixed RSSI values."""
    return [
        APReading(bssid="aa:bb:cc:dd:ee:01", ssid="AP1",
                  rssi_dbm=-55.0, frequency_mhz=2437, channel=6),
        APReading(bssid="aa:bb:cc:dd:ee:02", ssid="AP2",
                  rssi_dbm=-70.0, frequency_mhz=2437, channel=6),
        APReading(bssid="aa:bb:cc:dd:ee:03", ssid="AP3",
                  rssi_dbm=-80.0, frequency_mhz=5180, channel=36),
    ]
