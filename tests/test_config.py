"""Tests for config loading."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from wifi_tracker.config import AppConfig, ConfigLoader


class TestConfigLoader:
    def test_defaults_returns_app_config(self):
        cfg = ConfigLoader.defaults()
        assert isinstance(cfg, AppConfig)
        assert cfg.room.width_m == 10.0
        assert cfg.room.height_m == 8.0

    def test_from_dict_overrides_defaults(self):
        cfg = ConfigLoader.from_dict({"room": {"width_m": 5.0, "height_m": 4.0}})
        assert cfg.room.width_m == 5.0
        assert cfg.room.height_m == 4.0

    def test_from_dict_empty_uses_defaults(self):
        cfg = ConfigLoader.from_dict({})
        assert cfg.room.width_m == 10.0
        assert cfg.scan.backend == "auto"

    def test_from_dict_access_points(self):
        data = {
            "access_points": [
                {"bssid": "aa:bb:cc:dd:ee:ff", "ssid": "TestAP",
                 "x": 1.0, "y": 2.0, "tx_power_dbm": 18.0}
            ]
        }
        cfg = ConfigLoader.from_dict(data)
        assert len(cfg.access_points) == 1
        ap = cfg.access_points[0]
        assert ap.bssid == "aa:bb:cc:dd:ee:ff"
        assert ap.x == 1.0
        assert ap.y == 2.0

    def test_from_yaml_file(self, tmp_path):
        yaml_content = textwrap.dedent("""
            room:
              width_m: 6.0
              height_m: 5.0
            scan:
              interface: "eth0"
              backend: "mock"
        """)
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text(yaml_content)
        cfg = ConfigLoader.from_yaml(cfg_file)
        assert cfg.room.width_m == 6.0
        assert cfg.scan.interface == "eth0"
        assert cfg.scan.backend == "mock"

    def test_from_yaml_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ConfigLoader.from_yaml("/nonexistent/path/config.yaml")

    def test_processing_defaults(self):
        cfg = ConfigLoader.defaults()
        assert cfg.processing.variance_window == 10
        assert cfg.processing.motion_threshold == 3.0
        assert cfg.processing.ema_alpha == 0.3


class TestStorageSession:
    def test_session_create_and_save(self, app_config, sample_readings, tmp_path):
        from wifi_tracker.storage.session import ScanSession
        from wifi_tracker.storage.models import ScanResult

        cfg = app_config
        cfg.data_dir = str(tmp_path)

        result = ScanResult(
            session_id="test",
            scan_index=0,
            readings=sample_readings,
            scanner_backend="mock",
        )

        with ScanSession(cfg.data_dir, session_id="test_sess") as session:
            session.save_scan(result)
            scans = session.load_scans()

        assert len(scans) == 1
        assert len(scans[0].readings) == 3

    def test_list_sessions(self, tmp_path):
        from wifi_tracker.storage.session import ScanSession
        from wifi_tracker.storage.models import ScanResult, APReading

        readings = [APReading("x", "y", -65.0, 2437, 6)]
        r = ScanResult("s1", 0, readings)

        for sid in ("sess_a", "sess_b", "sess_c"):
            with ScanSession(str(tmp_path), session_id=sid) as s:
                s.save_scan(r)

        sessions = ScanSession.list_sessions(str(tmp_path))
        assert "sess_a" in sessions
        assert "sess_b" in sessions
        assert len(sessions) == 3
