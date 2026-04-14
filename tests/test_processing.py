"""Tests for signal processing modules."""

from __future__ import annotations

import pytest

from wifi_tracker.processing.filters import (
    KalmanFilter1D,
    exponential_moving_average,
    median_filter,
    rolling_variance,
)
from wifi_tracker.processing.motion_detector import MotionDetector
from wifi_tracker.processing.positioner import FingerprintPositioner, TrilaterationPositioner
from wifi_tracker.processing.rssi_processor import RSSIProcessor, RSSITimeSeries
from wifi_tracker.storage.models import APReading


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

class TestFilters:
    def test_ema_first_sample_returns_value(self):
        assert exponential_moving_average(None, -65.0, 0.3) == -65.0

    def test_ema_blends(self):
        result = exponential_moving_average(-70.0, -60.0, 0.5)
        assert result == pytest.approx(-65.0)

    def test_rolling_variance_empty(self):
        assert rolling_variance([]) == 0.0

    def test_rolling_variance_single(self):
        assert rolling_variance([-65.0]) == 0.0

    def test_rolling_variance_uniform(self):
        assert rolling_variance([-65.0, -65.0, -65.0]) == pytest.approx(0.0)

    def test_rolling_variance_known(self):
        # variance of [0, 2, 4] = 8/3 ≈ 2.667
        v = rolling_variance([0.0, 2.0, 4.0])
        assert v == pytest.approx(8 / 3, rel=1e-5)

    def test_median_filter_identity_for_kernel_1(self):
        data = [1.0, 5.0, 2.0, 8.0]
        assert median_filter(data, kernel_size=1) == data

    def test_median_filter_removes_spike(self):
        # spike at index 2
        data = [1.0, 1.0, 100.0, 1.0, 1.0]
        result = median_filter(data, kernel_size=3)
        assert result[2] == pytest.approx(1.0)

    def test_kalman_converges_to_true_value(self):
        kf = KalmanFilter1D(process_variance=1e-4, measurement_variance=1.0)
        true_val = -65.0
        estimate = None
        for _ in range(50):
            noisy = true_val + 1.0  # constant offset for simplicity
            estimate = kf.update(noisy)
        # Should converge close to the true+offset value
        assert abs(estimate - noisy) < 0.1

    def test_kalman_reset(self):
        kf = KalmanFilter1D()
        kf.update(-65.0)
        kf.reset()
        result = kf.update(-70.0)
        assert result == -70.0   # first sample after reset


# ---------------------------------------------------------------------------
# RSSITimeSeries / RSSIProcessor
# ---------------------------------------------------------------------------

class TestRSSITimeSeries:
    def test_variance_increases_with_fluctuation(self):
        ts = RSSITimeSeries("aa:bb:cc", window_size=10)
        for v in [-65, -75, -60, -80, -55]:
            ts.push(float(v))
        assert ts.variance > 0

    def test_variance_zero_for_constant(self):
        ts = RSSITimeSeries("aa:bb:cc", window_size=10)
        for _ in range(10):
            ts.push(-65.0)
        assert ts.variance == pytest.approx(0.0, abs=1e-9)

    def test_ema_tracks_mean(self):
        ts = RSSITimeSeries("aa:bb:cc", window_size=5, ema_alpha=0.3)
        for _ in range(20):
            ts.push(-65.0)
        assert abs(ts.ema - (-65.0)) < 1.0

    def test_normalized_variance_in_range(self):
        ts = RSSITimeSeries("aa:bb:cc", window_size=5)
        for v in [-65, -70, -60, -75, -55, -80]:
            ts.push(float(v))
        nv = ts.normalized_variance
        assert 0.0 <= nv <= 1.0


class TestRSSIProcessor:
    def test_ingest_creates_series(self, sample_readings):
        proc = RSSIProcessor()
        proc.ingest(sample_readings)
        assert len(proc.tracked_bssids()) == 3

    def test_all_variances_keys(self, sample_readings):
        proc = RSSIProcessor()
        proc.ingest(sample_readings)
        variances = proc.all_variances()
        bssids = {r.bssid for r in sample_readings}
        assert set(variances.keys()) == bssids

    def test_variance_non_negative(self, sample_readings):
        proc = RSSIProcessor(window_size=5)
        for _ in range(5):
            proc.ingest(sample_readings)
        for v in proc.all_variances().values():
            assert v >= 0.0

    def test_snapshot_has_correct_structure(self, sample_readings):
        proc = RSSIProcessor()
        proc.ingest(sample_readings)
        snap = proc.snapshot()
        for bssid, stats in snap.items():
            assert "mean" in stats
            assert "variance" in stats
            assert "ema" in stats


# ---------------------------------------------------------------------------
# MotionDetector
# ---------------------------------------------------------------------------

class TestMotionDetector:
    def _make_high_variance_processor(self):
        proc = RSSIProcessor(window_size=5, ema_alpha=0.3)
        rssi_values = [-55, -80, -55, -80, -55, -80, -55]
        for v in rssi_values:
            readings = [
                APReading(bssid="aa:bb:cc:dd:ee:01", ssid="AP1",
                          rssi_dbm=float(v), frequency_mhz=2437, channel=6)
            ]
            proc.ingest(readings)
        return proc

    def test_motion_detected_with_high_variance(self):
        proc = self._make_high_variance_processor()
        detector = MotionDetector(motion_threshold=1.0, spike_threshold=0.1,
                                  hysteresis_count=1)
        # Run several updates to trigger hysteresis
        for _ in range(3):
            detector.update(proc)
        assert detector.composite_score() > 0.0

    def test_composite_score_in_range(self):
        proc = RSSIProcessor(window_size=5)
        proc.ingest([APReading("x", "y", -65.0, 2437, 6)])
        detector = MotionDetector()
        detector.update(proc)
        assert 0.0 <= detector.composite_score() <= 1.0

    def test_no_events_for_static_signal(self):
        proc = RSSIProcessor(window_size=10)
        readings = [APReading("aa:bb:cc:dd:ee:01", "AP1", -65.0, 2437, 6)]
        for _ in range(10):
            proc.ingest(readings)
        detector = MotionDetector(motion_threshold=3.0, spike_threshold=1.5)
        events = detector.update(proc)
        # Static signal should produce no events (variance near zero)
        assert len(events) == 0


# ---------------------------------------------------------------------------
# Positioners
# ---------------------------------------------------------------------------

class TestTrilaterationPositioner:
    def test_estimate_requires_3_aps(self, ap_configs):
        pos = TrilaterationPositioner(ap_configs)
        # Only provide 2 readings
        readings = [
            APReading("aa:bb:cc:dd:ee:01", "AP1", -60.0, 2437, 6),
            APReading("aa:bb:cc:dd:ee:02", "AP2", -70.0, 2437, 6),
        ]
        result = pos.estimate(readings)
        assert result is None

    def test_estimate_returns_tuple(self, ap_configs):
        pos = TrilaterationPositioner(ap_configs, path_loss_exponent=2.5)
        readings = [
            APReading("aa:bb:cc:dd:ee:01", "AP1", -55.0, 2437, 6),
            APReading("aa:bb:cc:dd:ee:02", "AP2", -65.0, 2437, 6),
            APReading("aa:bb:cc:dd:ee:03", "AP3", -70.0, 2437, 6),
        ]
        result = pos.estimate(readings)
        assert result is not None
        assert len(result) == 2   # (x, y)

    def test_position_within_room(self, ap_configs):
        """Use RSSI values consistent with a body at approx (5, 4) in a 10x8m room.

        AP positions: (0.5,0.5), (9.5,0.5), (5.0,7.5) — distances ≈ 5.7, 5.7, 3.5 m.
        RSSI = TxPower(20) - PL_REF(40) - 10·n·log10(d):
          AP1/AP2: ≈ -39 dBm,  AP3: ≈ -34 dBm
        """
        pos = TrilaterationPositioner(ap_configs, path_loss_exponent=2.5)
        readings = [
            APReading("aa:bb:cc:dd:ee:01", "AP1", -39.0, 2437, 6),
            APReading("aa:bb:cc:dd:ee:02", "AP2", -39.0, 2437, 6),
            APReading("aa:bb:cc:dd:ee:03", "AP3", -34.0, 2437, 6),
        ]
        x, y = pos.estimate(readings)
        # Should land somewhere inside (or very close to) the 10×8 m room
        assert -2 <= x <= 12
        assert -2 <= y <= 10


class TestFingerprintPositioner:
    def test_calibrate_and_estimate(self):
        pos = FingerprintPositioner(k=2)
        fingerprints = [
            {"aa:bb:01": -55.0, "aa:bb:02": -70.0, "x": 1.0, "y": 1.0},
            {"aa:bb:01": -70.0, "aa:bb:02": -55.0, "x": 8.0, "y": 1.0},
            {"aa:bb:01": -65.0, "aa:bb:02": -65.0, "x": 4.5, "y": 4.0},
        ]
        pos.calibrate(fingerprints)

        readings = [
            APReading("aa:bb:01", "AP1", -54.0, 2437, 6),
            APReading("aa:bb:02", "AP2", -71.0, 2437, 6),
        ]
        result = pos.estimate(readings)
        assert result is not None
        # Should be near (1.0, 1.0) since rssi matches first fingerprint
        x, y = result
        assert x < 5.0   # closer to left side

    def test_empty_calibration_returns_none(self):
        pos = FingerprintPositioner()
        readings = [APReading("aa:bb:01", "AP1", -65.0, 2437, 6)]
        assert pos.estimate(readings) is None
