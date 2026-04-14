"""Low-level signal filter utilities (pure Python, no I/O)."""

from __future__ import annotations

import math
from typing import Optional


def exponential_moving_average(
    prev: Optional[float], new_val: float, alpha: float
) -> float:
    """Return EMA: alpha*new_val + (1-alpha)*prev.

    If *prev* is None (first sample), returns *new_val* unchanged.
    """
    if prev is None:
        return new_val
    return alpha * new_val + (1.0 - alpha) * prev


def rolling_variance(window: list[float]) -> float:
    """Compute population variance of a fixed-size window.

    Returns 0.0 if fewer than 2 samples are present.
    Uses Welford's one-pass algorithm.
    """
    n = len(window)
    if n < 2:
        return 0.0
    mean = sum(window) / n
    return sum((x - mean) ** 2 for x in window) / n


def rolling_mean(window: list[float]) -> float:
    """Mean of a window; returns 0.0 for empty input."""
    if not window:
        return 0.0
    return sum(window) / len(window)


def median_filter(series: list[float], kernel_size: int = 3) -> list[float]:
    """Apply a 1D median filter to *series*.

    Edges are handled by clamping (replicating the nearest valid value).
    """
    if kernel_size < 1:
        return list(series)
    k = kernel_size // 2
    result = []
    for i, _ in enumerate(series):
        lo = max(0, i - k)
        hi = min(len(series), i + k + 1)
        window = sorted(series[lo:hi])
        mid = len(window) // 2
        result.append(window[mid])
    return result


class KalmanFilter1D:
    """Scalar Kalman filter for smoothing a noisy RSSI or distance value.

    State vector: [value], single measurement per step.

    Parameters
    ----------
    process_variance : float
        How much the true signal drifts between steps (Q).
    measurement_variance : float
        Noise variance of the sensor (R).
    """

    def __init__(
        self,
        process_variance: float = 1e-3,
        measurement_variance: float = 0.1,
    ) -> None:
        self._Q = process_variance
        self._R = measurement_variance
        self._x: Optional[float] = None   # estimated state
        self._P: float = 1.0              # estimated error covariance

    def update(self, measurement: float) -> float:
        """Ingest one measurement and return the filtered estimate."""
        if self._x is None:
            self._x = measurement
            return measurement

        # Predict
        x_pred = self._x
        P_pred = self._P + self._Q

        # Update
        K = P_pred / (P_pred + self._R)   # Kalman gain
        self._x = x_pred + K * (measurement - x_pred)
        self._P = (1.0 - K) * P_pred
        return self._x

    def reset(self) -> None:
        self._x = None
        self._P = 1.0
