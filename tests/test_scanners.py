"""Tests for scanner backends."""

from __future__ import annotations

import pytest

from wifi_tracker.scanners.mock_scanner import MockScanner
from wifi_tracker.storage.models import ScanResult


class TestMockScanner:
    def test_scan_returns_scan_result(self, mock_scanner):
        result = mock_scanner.scan_once()
        assert isinstance(result, ScanResult)

    def test_scan_has_readings(self, mock_scanner):
        result = mock_scanner.scan_once()
        assert len(result.readings) == 3   # one per ap_configs fixture

    def test_scan_index_increments(self, mock_scanner):
        r0 = mock_scanner.scan_once()
        r1 = mock_scanner.scan_once()
        assert r1.scan_index == r0.scan_index + 1

    def test_rssi_in_realistic_range(self, mock_scanner):
        for _ in range(5):
            result = mock_scanner.scan_once()
            for reading in result.readings:
                assert -100 <= reading.rssi_dbm <= -20, (
                    f"RSSI {reading.rssi_dbm} out of range for {reading.bssid}"
                )

    def test_is_always_available(self, mock_scanner):
        assert mock_scanner.is_available() is True

    def test_name(self, mock_scanner):
        assert mock_scanner.name() == "mock"

    def test_scanner_backend_field(self, mock_scanner):
        result = mock_scanner.scan_once()
        assert result.scanner_backend == "mock"

    def test_deterministic_with_same_seed(self, ap_configs, room_config):
        s1 = MockScanner(ap_configs=ap_configs, room_config=room_config, seed=99)
        s2 = MockScanner(ap_configs=ap_configs, room_config=room_config, seed=99)
        r1 = s1.scan_once()
        r2 = s2.scan_once()
        rssi1 = sorted(r.rssi_dbm for r in r1.readings)
        rssi2 = sorted(r.rssi_dbm for r in r2.readings)
        assert rssi1 == rssi2

    def test_different_seeds_differ(self, ap_configs, room_config):
        """Different seeds should produce different noise, hence different RSSI values."""
        s1 = MockScanner(ap_configs=ap_configs, room_config=room_config,
                         seed=1, noise_sigma=5.0)
        s2 = MockScanner(ap_configs=ap_configs, room_config=room_config,
                         seed=999, noise_sigma=5.0)
        # Collect several scans to make it very unlikely both seeds produce
        # identical rounded values across all readings
        all_rssi1 = [r.rssi_dbm for _ in range(5) for r in s1.scan_once().readings]
        all_rssi2 = [r.rssi_dbm for _ in range(5) for r in s2.scan_once().readings]
        assert all_rssi1 != all_rssi2

    def test_no_ap_config_generates_synthetic(self, room_config):
        scanner = MockScanner(ap_configs=[], room_config=room_config, seed=0)
        result = scanner.scan_once()
        assert len(result.readings) == 3   # synthetic APs

    def test_motion_patterns(self, ap_configs, room_config):
        for pattern in ("circle", "line", "random"):
            scanner = MockScanner(ap_configs=ap_configs, room_config=room_config,
                                  motion_pattern=pattern, seed=0)
            result = scanner.scan_once()
            assert len(result.readings) > 0


class TestIwScannerParser:
    """Unit-test the iw output parser without running actual commands."""

    def _make_scanner(self):
        from wifi_tracker.scanners.iw_scanner import IwScanner
        return IwScanner(interface="wlan0", sudo=False)

    def test_parse_single_bss(self):
        raw = """BSS aa:bb:cc:dd:ee:ff(on wlan0)
\tfreq: 2437
\tsignal: -65.00 dBm
\tSSID: TestNetwork
\tDS Parameter set: channel 6
"""
        scanner = self._make_scanner()
        readings = scanner._parse_iw_output(raw)
        assert len(readings) == 1
        r = readings[0]
        assert r.bssid == "aa:bb:cc:dd:ee:ff"
        assert r.ssid == "TestNetwork"
        assert r.rssi_dbm == -65.0
        assert r.frequency_mhz == 2437
        assert r.channel == 6

    def test_parse_multiple_bss(self):
        raw = """BSS 11:22:33:44:55:66(on wlan0)
\tfreq: 5180
\tsignal: -72.00 dBm
\tSSID: AnotherNet
\tDS Parameter set: channel 36
BSS aa:bb:cc:dd:ee:ff(on wlan0)
\tfreq: 2437
\tsignal: -55.00 dBm
\tSSID: HomeRouter
\tDS Parameter set: channel 6
"""
        scanner = self._make_scanner()
        readings = scanner._parse_iw_output(raw)
        assert len(readings) == 2

    def test_empty_output_returns_empty(self):
        scanner = self._make_scanner()
        assert scanner._parse_iw_output("") == []

    def test_block_without_signal_skipped(self):
        raw = """BSS aa:bb:cc:dd:ee:ff(on wlan0)
\tfreq: 2437
\tSSID: NoSignal
"""
        scanner = self._make_scanner()
        assert scanner._parse_iw_output(raw) == []


class TestIwlistScannerParser:
    def _make_scanner(self):
        from wifi_tracker.scanners.iwlist_scanner import IwlistScanner
        return IwlistScanner(interface="wlan0", sudo=False)

    def test_parse_single_cell(self):
        raw = """
          Cell 01 - Address: AA:BB:CC:DD:EE:FF
                    ESSID:"TestSSID"
                    Frequency:2.437 GHz (Channel 6)
                    Quality=70/100  Signal level=-60 dBm  Noise level=-95 dBm
"""
        scanner = self._make_scanner()
        readings = scanner._parse_iwlist_output(raw)
        assert len(readings) == 1
        r = readings[0]
        assert r.bssid == "aa:bb:cc:dd:ee:ff"
        assert r.ssid == "TestSSID"
        assert r.rssi_dbm == -60.0
