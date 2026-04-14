"""Per-AP RSSI time-series management with rolling statistics."""

from __future__ import annotations

from collections import deque
from typing import Optional

from wifi_tracker.processing.filters import (
    KalmanFilter1D,
    exponential_moving_average,
    rolling_mean,
    rolling_variance,
)
from wifi_tracker.storage.models import APReading


class RSSITimeSeries:
    """Sliding window of RSSI readings with computed statistics for one AP."""

    def __init__(
        self,
        bssid: str,
        window_size: int = 10,
        ema_alpha: float = 0.3,
        kalman: Optional[KalmanFilter1D] = None,
    ) -> None:
        self.bssid = bssid
        self._window_size = window_size
        self._ema_alpha = ema_alpha
        self._raw: deque[float] = deque(maxlen=window_size)
        self._ema_val: Optional[float] = None
        self._kalman = kalman
        self._max_variance: float = 0.0

    def push(self, rssi_dbm: float) -> None:
        """Add a new RSSI reading; optionally filter through Kalman first."""
        val = self._kalman.update(rssi_dbm) if self._kalman else rssi_dbm
        self._raw.append(val)
        self._ema_val = exponential_moving_average(
            self._ema_val, val, self._ema_alpha
        )
        v = self.variance
        if v > self._max_variance:
            self._max_variance = v

    @property
    def variance(self) -> float:
        """Rolling variance over the current window (0.0 if < 2 samples)."""
        return rolling_variance(list(self._raw))

    @property
    def mean(self) -> float:
        return rolling_mean(list(self._raw))

    @property
    def ema(self) -> float:
        """Exponential moving average (returns latest raw if not yet computed)."""
        if self._ema_val is None:
            return self._raw[-1] if self._raw else 0.0
        return self._ema_val

    @property
    def normalized_variance(self) -> float:
        """Variance / max-observed-variance → 0–1 scale.

        Returns 0.0 until at least one non-zero variance has been seen.
        """
        if self._max_variance == 0.0:
            return 0.0
        return min(1.0, self.variance / self._max_variance)

    @property
    def sample_count(self) -> int:
        return len(self._raw)

    def stats(self) -> dict:
        return {
            "bssid": self.bssid,
            "mean": round(self.mean, 2),
            "variance": round(self.variance, 4),
            "ema": round(self.ema, 2),
            "normalized_variance": round(self.normalized_variance, 4),
            "samples": self.sample_count,
        }


class RSSIProcessor:
    """Maintain per-AP time series across a scan session."""

    def __init__(
        self,
        window_size: int = 10,
        ema_alpha: float = 0.3,
        kalman_enabled: bool = False,
    ) -> None:
        self._window_size = window_size
        self._ema_alpha = ema_alpha
        self._kalman_enabled = kalman_enabled
        self._series: dict[str, RSSITimeSeries] = {}

    def ingest(self, readings: list[APReading]) -> None:
        """Push new readings from one scan sweep into each AP's time series."""
        for r in readings:
            if r.bssid not in self._series:
                kalman = KalmanFilter1D() if self._kalman_enabled else None
                self._series[r.bssid] = RSSITimeSeries(
                    bssid=r.bssid,
                    window_size=self._window_size,
                    ema_alpha=self._ema_alpha,
                    kalman=kalman,
                )
            self._series[r.bssid].push(r.rssi_dbm)

    def get_series(self, bssid: str) -> Optional[RSSITimeSeries]:
        return self._series.get(bssid)

    def all_variances(self) -> dict[str, float]:
        """Return {bssid: variance} for all tracked APs."""
        return {bssid: ts.variance for bssid, ts in self._series.items()}

    def all_means(self) -> dict[str, float]:
        return {bssid: ts.mean for bssid, ts in self._series.items()}

    def snapshot(self) -> dict[str, dict]:
        """Full stats dict for all APs — useful for logging and export."""
        return {bssid: ts.stats() for bssid, ts in self._series.items()}

    def tracked_bssids(self) -> list[str]:
        return list(self._series.keys())
